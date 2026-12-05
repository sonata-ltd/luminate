//! WGPU evaluation of the exclusion-keyed glass graph.
//!
//! The adapter owns scheduling, stable graph caching and the coherent reader
//! lattices. GPU segments own the immutable actual root prefix and selected
//! source views captured at the run's original ordering boundary; the exact
//! context kernel owns sampling, coverage and Replace.

use std::sync::Arc;

use iced_animate::filter::chain::TexelRect;
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size, Vector};
use iced_wgpu::wgpu;

use super::{
    Plan, ResolveError, RunCache, RunScene, Tile, named_source_plane, prepare_run_scene, reach,
    reader_piece_regions, reader_region,
};
use crate::context_gpu::{FrozenSources, RootPrefix};
use crate::record::WgpuCacheStore;
use crate::runs::{GlassBackdrop, Run, RunOp};

#[path = "named_cache.rs"]
pub(crate) mod named_cache;

#[track_caller]
fn invalid_picture(region: Tile, bytes: usize) -> ResolveError {
    if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
        let caller = std::panic::Location::caller();
        eprintln!(
            "feedback graph InvalidPicture at {}:{} region={region:?} bytes={bytes}",
            caller.file(),
            caller.line(),
        );
    }
    ResolveError::InvalidPicture { region, bytes }
}

/// One bounded storage window of a logical graph picture. `region` is in
/// that picture's canonical reader/device lattice; no part-local origin is
/// allowed to replace it when a filter is split.
#[derive(Clone)]
pub(crate) struct StoredPart {
    /// Stable store token for this exact immutable native-storage view.
    /// R4's mip chain reads the token; `view` remains the graph's direct
    /// sampling handle.
    pub(crate) cache: crate::TextureCache,
    pub(crate) view: crate::stored_view::StoredView,
    /// Texels physically present in `view`, in the logical picture lattice.
    pub(crate) storage: Tile,
    /// Half-open centre-owner rectangle. Storage may overlap for filter
    /// kernels; ownership never does.
    pub(crate) owned: Tile,
}

/// One logical graph picture retained as bounded immutable windows. Parts
/// share one semantic store and have half-open, non-overlapping ownership;
/// the union `region` is the picture's complete requested support, including
/// offscreen reach needed by a parent filter.
#[derive(Clone)]
pub(crate) struct StoredPicture {
    pub(crate) parts: Arc<[StoredPart]>,
    pub(crate) region: Tile,
    /// One native mip owner for the complete logical F/G lattice. Every
    /// physical part shares it; allocation boundaries never re-anchor mip
    /// blocks or change footprint arithmetic.
    pub(crate) sampling: crate::snapshot_mip::Sampling,
}

impl StoredPicture {
    fn new(parts: Vec<StoredPart>, region: Tile) -> Result<Self, ResolveError> {
        let logical = size(region)?;
        let windows = parts
            .iter()
            .map(|part| {
                let origin = (
                    part.storage.x0.checked_sub(region.x0)?,
                    part.storage.y0.checked_sub(region.y0)?,
                );
                Some((part.cache.clone(), origin, size(part.storage).ok()?))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid_picture(region, 0))?;
        let sampling = crate::snapshot_mip::Sampling::filtered(logical, windows.clone());
        if sampling.is_none() && std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
            let windows: Vec<_> = windows
                .iter()
                .map(|(_, origin, size)| (*origin, *size))
                .collect();
            eprintln!(
                "feedback stored sampling rejected region={region:?} logical={logical:?} windows={windows:?}"
            );
        }
        let sampling = sampling.ok_or_else(|| invalid_picture(region, 0))?;
        Ok(Self {
            parts: parts.into(),
            region,
            sampling,
        })
    }

    fn one(
        store: &WgpuCacheStore,
        view: crate::stored_view::StoredView,
        region: Tile,
    ) -> Result<Self, ResolveError> {
        Self::new(vec![stored_part(store, view, region, region)?], region)
    }

    pub(crate) fn singular(&self) -> Option<&StoredPart> {
        (self.parts.len() == 1).then(|| &self.parts[0])
    }

    fn sample(
        &self,
        store: &WgpuCacheStore,
        cached: &std::cell::RefCell<ReadbackCache>,
        x: i64,
        y: i64,
    ) -> [u8; 4] {
        let Some((index, part)) = self.parts.iter().enumerate().find(|(_, part)| {
            x >= i64::from(part.owned.x0)
                && y >= i64::from(part.owned.y0)
                && x < i64::from(part.owned.x1)
                && y < i64::from(part.owned.y1)
        }) else {
            return [0; 4];
        };
        if let Some(pixel) = cached.borrow_mut().sample(index, part, x, y) {
            return pixel;
        }
        let Ok(width) = usize::try_from(part.storage.x1 - part.storage.x0) else {
            return [0; 4];
        };
        let Ok(size) = size(part.storage) else {
            return [0; 4];
        };
        let Some(bytes) = readback_bytes(size) else {
            return [0; 4];
        };
        cached.borrow_mut().prepare(bytes);
        crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_host_readbacks, 1);
        let rgba = crate::renderer::read_back(store.gpu(), part.view.render(), size);
        cached.borrow_mut().insert(ReadbackPart {
            index,
            width,
            bytes,
            rgba,
            last_used: 0,
        });
        let _ = cached.borrow_mut().sample(index, part, x, y);
        let cached = cached.borrow();
        let Some(cached) = cached.part(index) else {
            return [0; 4];
        };
        cached.pixel(part, x, y).unwrap_or([0; 4])
    }
}

/// Per-filter-evaluation retained immutable source-part cap. The cache is
/// deliberately local to one `StoredPicture` evaluation, never global.
const READBACK_CACHE_ENTRY_LIMIT: usize = 8;
/// Nominal resident RGBA bytes for the streamed fallback. A current part
/// larger than this gets a one-part effective budget, so its old one-part
/// reuse is preserved; this is a retention budget, not total staging memory.
const READBACK_CACHE_BYTE_LIMIT: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct ReadbackCache {
    parts: Vec<ReadbackPart>,
    bytes: usize,
    clock: u64,
}

impl ReadbackCache {
    fn part(&self, index: usize) -> Option<&ReadbackPart> {
        self.parts.iter().find(|part| part.index == index)
    }

    fn sample(&mut self, index: usize, part: &StoredPart, x: i64, y: i64) -> Option<[u8; 4]> {
        self.clock = self.clock.saturating_add(1);
        let cached = self.parts.iter_mut().find(|part| part.index == index)?;
        cached.last_used = self.clock;
        cached.pixel(part, x, y).inspect(|_| {
            crate::diagnostics::add(
                |local| &local.multipart_gpu_filter_input_readback_cache_hits,
                1,
            );
        })
    }

    /// Evict before allocating the next transfer. A part larger than the
    /// nominal budget gets a one-part effective budget, preserving the old
    /// one-part reuse guarantee without allowing another part beside it.
    fn prepare(&mut self, bytes: usize) {
        let budget = READBACK_CACHE_BYTE_LIMIT.max(bytes);
        while (!self.parts.is_empty())
            && (self.parts.len() >= READBACK_CACHE_ENTRY_LIMIT
                || self.bytes.saturating_add(bytes) > budget)
        {
            let Some(at) = self
                .parts
                .iter()
                .enumerate()
                .min_by_key(|(_, part)| part.last_used)
                .map(|(at, _)| at)
            else {
                break;
            };
            let removed = self.parts.swap_remove(at);
            self.bytes = self.bytes.saturating_sub(removed.bytes);
            crate::diagnostics::add(
                |local| &local.multipart_gpu_filter_input_readback_cache_evictions,
                1,
            );
        }
    }

    fn insert(&mut self, mut part: ReadbackPart) {
        self.clock = self.clock.saturating_add(1);
        part.last_used = self.clock;
        self.bytes = self.bytes.saturating_add(part.bytes);
        self.parts.push(part);
    }
}

impl ReadbackPart {
    fn pixel(&self, part: &StoredPart, x: i64, y: i64) -> Option<[u8; 4]> {
        let at = usize::try_from(y - i64::from(part.storage.y0))
            .ok()
            .and_then(|row| row.checked_mul(self.width))
            .and_then(|at| {
                usize::try_from(x - i64::from(part.storage.x0))
                    .ok()
                    .and_then(|column| at.checked_add(column))
            })
            .and_then(|at| at.checked_mul(4))?;
        self.rgba
            .get(at..at.saturating_add(4))
            .and_then(|bytes| bytes.try_into().ok())
    }
}

fn readback_bytes(size: Size<u32>) -> Option<usize> {
    usize::try_from(size.width)
        .ok()?
        .checked_mul(usize::try_from(size.height).ok()?)
        .and_then(|pixels| pixels.checked_mul(4))
}

fn stored_part(
    store: &WgpuCacheStore,
    view: crate::stored_view::StoredView,
    storage: Tile,
    owned: Tile,
) -> Result<StoredPart, ResolveError> {
    let cache = crate::TextureCache::new();
    let logical = size(storage)?;
    if !store.store_glass_view(&cache, view.clone(), logical) {
        if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
            let texture = view.render().texture();
            eprintln!(
                "feedback stored view rejected storage={storage:?} logical={logical:?} \
                 zero={} fit={} actual={:?} format={:?} cache_format={:?}",
                logical.width == 0 || logical.height == 0,
                store.fits(logical),
                texture.size(),
                texture.format(),
                crate::CACHE_FORMAT,
            );
        }
        return Err(invalid_picture(storage, 0));
    }
    Ok(StoredPart {
        cache,
        view,
        storage,
        owned,
    })
}

struct ReadbackPart {
    index: usize,
    width: usize,
    bytes: usize,
    rgba: Vec<u8>,
    last_used: u64,
}

/// How one retained graph lattice is placed for its final read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetainedMap {
    /// F already uses the global reader/run lattice recorded in
    /// `StoredPicture::region`.
    GlobalF,
    /// Post-C G is a local output store; its authored output role supplies
    /// placement, while the complete semantic G size supplies scale.
    RoleG,
}

pub(crate) fn multipart_role(
    stored: &StoredPicture,
    role: &crate::ContextPlane,
    to_device: Affine,
    placement: RetainedMap,
    canonical: Option<&crate::context_gpu::PlaneParams>,
) -> Result<(Vec<crate::ContextPlane>, crate::context_gpu::Shaded), ResolveError> {
    if stored.parts.len() > 1 {
        crate::diagnostics::add(|local| &local.multipart_gpu_filter_inputs, 1);
    }
    let parts = stored
        .parts
        .iter()
        .map(|part| (part.view.read(), part.storage, part.owned))
        .collect();
    let semantic = size(stored.region)?;
    let semantic_read = match (placement, role.warp) {
        (RetainedMap::RoleG, None) => Some(
            crate::context_gpu::semantic_role_read(role, to_device, semantic)
                .ok_or_else(|| invalid_picture(stored.region, 0))?,
        ),
        _ => None,
    };
    // F is stored in device coordinates. G starts at the role's local
    // output bounds, including any gutter or filter spill. After the warp
    // maps into the role grid, read G through that same local placement.
    let lattice_to_target = if placement == RetainedMap::RoleG && role.warp.is_some() {
        crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(role.transform))
            .then_after(crate::read::Map64::translate(
                f64::from(role.bounds.x),
                f64::from(role.bounds.y),
            ))
            .then_after(crate::read::Map64::scale(
                f64::from(role.bounds.width) / f64::from(semantic.width),
                f64::from(role.bounds.height) / f64::from(semantic.height),
            ))
    } else {
        crate::read::Map64::from_affine(Affine::IDENTITY)
    };
    let derived = canonical
        .is_none()
        .then(|| crate::context_gpu::canonical_role_params(role, to_device, semantic))
        .flatten();
    let (family, samples) = crate::context_gpu::multipart_lattice_read_samples(
        parts,
        stored.region,
        lattice_to_target,
        role,
        to_device,
        canonical.or(derived.as_ref()),
    )
    .ok_or_else(|| invalid_picture(stored.region, 0))?;
    // `StoredPicture::region` is the explicit semantic global F/G lattice.
    // The non-warp branch above derives its one target→local-F map from that
    // region and shares it across every physical window. Never overwrite it
    // with `canonical`: those params describe the initial P allocation and
    // therefore change scale when that unrelated allocation is tiled.
    let mut samples = samples;
    for (_, params) in samples.iter_mut().flatten() {
        params.enable_snapshot_geometry();
    }
    if let Some(read) = semantic_read {
        for (_, params) in samples.iter_mut().flatten() {
            params.set_source_read(read);
        }
    }
    let planes = samples
        .iter()
        .map(|_| {
            let mut plane = role.clone();
            plane.sample_family = family;
            plane
        })
        .collect();
    Ok((planes, samples))
}

/// The final target-pixel to full retained-lattice read. Allocation parts
/// do not enter it; R4 level selection and every D43 source window consume
/// the same canonical object.
pub(crate) fn retained_role_read(
    stored: &StoredPicture,
    role: &crate::ContextPlane,
    to_device: Affine,
    placement: RetainedMap,
    _canonical: Option<&crate::context_gpu::PlaneParams>,
) -> Option<crate::read::ReadMap> {
    if role.warp.is_some() {
        // The nonlinear P map needs a separately specified dual-F
        // footprint. Preserve its existing point route until that exists.
        return None;
    }
    // The primary D43 samples and its R4 footprint must consume the same
    // semantic target→local-F map. `region` is already in the global target
    // lattice; allocation sizes, P-window domains and cached source params
    // are deliberately absent.
    match placement {
        RetainedMap::GlobalF => crate::context_gpu::multipart_lattice_read_map(
            stored.region,
            crate::read::Map64::from_affine(Affine::IDENTITY),
        ),
        RetainedMap::RoleG => {
            crate::context_gpu::semantic_role_read(role, to_device, size(stored.region).ok()?)
        }
    }
}

/// One filtered reader-lattice picture retained directly as bounded GPU
/// windows.
#[derive(Clone)]
pub(crate) struct Picture {
    pub(crate) stored: StoredPicture,
    /// The intentional post-filter G for this exact exclusion-node F. It is
    /// retained in the same persistent graph cache so nested readers and
    /// settled top-level frames never rerun C or the authored CSS filter.
    pub(crate) post: Vec<PostPicture>,
}

#[derive(Clone)]
pub(crate) struct PostPicture {
    pub(crate) stored: StoredPicture,
}

fn region(node: &super::PlanNode) -> Result<Tile, ResolveError> {
    node.tiles
        .iter()
        .map(|(tile, _)| *tile)
        .reduce(|a, b| {
            Tile::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
        .ok_or_else(|| invalid_picture(Tile::new(0, 0, 0, 0), 0))
}

fn size(region: Tile) -> Result<Size<u32>, ResolveError> {
    let width = u32::try_from(region.x1.checked_sub(region.x0).unwrap_or_default()).ok();
    let height = u32::try_from(region.y1.checked_sub(region.y0).unwrap_or_default()).ok();
    match width.zip(height) {
        Some((width, height)) if width > 0 && height > 0 => Ok(Size::new(width, height)),
        _ => Err(invalid_picture(region, 0)),
    }
}

pub(crate) fn target(
    store: &WgpuCacheStore,
    region: Tile,
) -> Result<crate::stored_view::StoredView, ResolveError> {
    let size = size(region)?;
    if !store.fits(size) {
        let bytes = usize::try_from(size.width)
            .ok()
            .zip(usize::try_from(size.height).ok())
            .and_then(|(w, h)| w.checked_mul(h))
            .and_then(|n| n.checked_mul(4))
            .unwrap_or(0);
        return Err(ResolveError::Allocation { region, bytes });
    }
    let view = crate::stored_view::StoredView::create(
        &store.gpu().device,
        &wgpu::TextureDescriptor {
            label: Some("named glass reader lattice"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::CACHE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    );
    let mut encoder = store
        .gpu()
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("clear named glass reader lattice"),
        });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear named glass reader lattice"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: view.render(),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
    }
    store.gpu().queue.submit(Some(encoder.finish()));
    Ok(view)
}

/// `region` as row-major bounded storage windows. The simulated limit is
/// deliberately included: tests exercise the same multipart representation
/// without requiring a device whose physical maximum is unusually small.
fn bounded_windows(
    store: &WgpuCacheStore,
    region: Tile,
) -> Result<Vec<(Tile, Tile)>, ResolveError> {
    // Catmull-Rom uses at most two texels on each side of the owned region.
    const HALO: i64 = 2;

    // A simulated limit can be narrower than a reconstruction footprint.
    // It forces logical planning/streaming but is not a physical allocation
    // maximum: retain the smallest complete Catmull-Rom window when the real
    // device permits it. Against an actual device maximum, `min` keeps every
    // allocation within hardware limits.
    let physical = i64::from(store.gpu().device.limits().max_texture_dimension_2d);
    // The forced graph window is test-only and cannot bypass the effective
    // allocation side (including a simulated cap). Five is the smallest
    // complete allocation: one positive owned core plus a two-texel halo.
    let allocation_side = crate::effect::gpu::side_limit(&store.gpu().device).max(5);
    let side = crate::diagnostics::settings()
        .glass_tiles
        .map_or(allocation_side, i64::from)
        .min(allocation_side)
        .min(physical)
        .clamp(5, i64::from(i32::MAX));
    if region.x1 <= region.x0 || region.y1 <= region.y0 {
        return Err(invalid_picture(region, 0));
    }
    if i64::from(region.x1) - i64::from(region.x0) <= side
        && i64::from(region.y1) - i64::from(region.y0) <= side
    {
        return Ok(vec![(region, region)]);
    }
    // Maximum reconstruction support: Snap needs no halo, bilinear one
    // texel and Catmull-Rom two. Extra stored texels do not change the
    // logical sample; they only stop a part-local texture edge from
    // clamping taps that belong to its neighbour.
    let core = side
        .checked_sub(2 * HALO)
        .filter(|&side| side > 0)
        .ok_or(ResolveError::Allocation { region, bytes: 0 })?;
    let mut out = Vec::new();
    let mut y = i64::from(region.y0);
    while y < i64::from(region.y1) {
        let y1 = y.saturating_add(core).min(i64::from(region.y1));
        let mut x = i64::from(region.x0);
        while x < i64::from(region.x1) {
            let x1 = x.saturating_add(core).min(i64::from(region.x1));
            let owned = Tile::new(
                i32::try_from(x).map_err(|_| invalid_picture(region, 0))?,
                i32::try_from(y).map_err(|_| invalid_picture(region, 0))?,
                i32::try_from(x1).map_err(|_| invalid_picture(region, 0))?,
                i32::try_from(y1).map_err(|_| invalid_picture(region, 0))?,
            );
            let storage = Tile::new(
                owned.x0.saturating_sub(HALO as i32).max(region.x0),
                owned.y0.saturating_sub(HALO as i32).max(region.y0),
                owned.x1.saturating_add(HALO as i32).min(region.x1),
                owned.y1.saturating_add(HALO as i32).min(region.y1),
            );
            out.push((storage, owned));
            x = x1;
        }
        y = y1;
    }
    Ok(out)
}

const FILTER_WINDOW_HALO: i32 = 2;

fn storage_window(region: Tile, owned: Tile) -> Tile {
    Tile::new(
        owned.x0.saturating_sub(FILTER_WINDOW_HALO).max(region.x0),
        owned.y0.saturating_sub(FILTER_WINDOW_HALO).max(region.y0),
        owned.x1.saturating_add(FILTER_WINDOW_HALO).min(region.x1),
        owned.y1.saturating_add(FILTER_WINDOW_HALO).min(region.y1),
    )
}

fn rect_size(rect: TexelRect) -> Option<Size<u32>> {
    let width = u32::try_from(rect.x1.checked_sub(rect.x0)?).ok()?;
    let height = u32::try_from(rect.y1.checked_sub(rect.y0)?).ok()?;
    (width > 0 && height > 0).then_some(Size::new(width, height))
}

/// Bounded output windows for a multipart GPU filter. Subdivide when a
/// smaller output can bring the filter's dependencies within the device
/// limit. The caller streams windows whose dependencies still exceed it.
fn bounded_filter_windows(
    store: &WgpuCacheStore,
    region: Tile,
    source: TexelRect,
    job: &crate::effect::FilterJob,
) -> Result<Vec<(Tile, Tile)>, ResolveError> {
    let mut pending = bounded_windows(store, region)?;
    // Subdivision cannot shrink a mirrored spatial pass's native domains.
    // Try each bounded storage window once, streaming it if the box is too large.
    if job.mirror().is_some() && crate::effect::gpu::has_spatial_pass(job.plan()) {
        return Ok(pending);
    }
    let mut output = Vec::with_capacity(pending.len());
    while let Some((_, owned)) = pending.pop() {
        let storage = storage_window(region, owned);
        let tile_rect = TexelRect::new(
            i64::from(storage.x0),
            i64::from(storage.y0),
            i64::from(storage.x1),
            i64::from(storage.y1),
        );
        let window = job
            .output_window(tile_rect)
            .ok_or_else(|| invalid_picture(storage, 0))?;
        let needed = crate::effect::gpu::FilterPipelines::required_input(source, &window);
        if (needed.x0 >= needed.x1 || needed.y0 >= needed.y1)
            || (crate::effect::gpu::FilterPipelines::required_inputs_fit(
                source,
                &window,
                &store.gpu().device,
            ) && rect_size(job.in_source(needed)).is_some_and(|size| store.fits(size)))
        {
            output.push((storage, owned));
            continue;
        }

        let width = i64::from(owned.x1) - i64::from(owned.x0);
        let height = i64::from(owned.y1) - i64::from(owned.y0);
        if width <= 1 && height <= 1 {
            // A single output texel can still need a source support larger
            // than the backend side (for example, an unusually wide blur).
            // Keep this exact bounded window and let the caller use the
            // counted streamed reference path for this unavoidable case.
            output.push((storage, owned));
            continue;
        }
        let split_x = width >= height && width > 1;
        if split_x {
            let mid = owned.x0 + i32::try_from(width / 2).unwrap_or(1);
            pending.push((
                storage_window(region, Tile::new(owned.x0, owned.y0, mid, owned.y1)),
                Tile::new(owned.x0, owned.y0, mid, owned.y1),
            ));
            pending.push((
                storage_window(region, Tile::new(mid, owned.y0, owned.x1, owned.y1)),
                Tile::new(mid, owned.y0, owned.x1, owned.y1),
            ));
        } else {
            let mid = owned.y0 + i32::try_from(height / 2).unwrap_or(1);
            pending.push((
                storage_window(region, Tile::new(owned.x0, owned.y0, owned.x1, mid)),
                Tile::new(owned.x0, owned.y0, owned.x1, mid),
            ));
            pending.push((
                storage_window(region, Tile::new(owned.x0, mid, owned.x1, owned.y1)),
                Tile::new(owned.x0, mid, owned.x1, owned.y1),
            ));
        }
    }
    output.sort_by_key(|(_, owned)| (owned.y0, owned.x0));
    Ok(output)
}

struct AssembledFilterInput {
    /// Keeps the registered target owner alive through the filter submission.
    _cache: crate::TextureCache,
    view: crate::stored_view::StoredView,
}

fn owned_covers(parts: &[StoredPart], region: Tile) -> bool {
    owned_tiles_cover(parts.iter().map(|part| part.owned), region)
}

fn owned_tiles_cover(owned_parts: impl Iterator<Item = Tile>, region: Tile) -> bool {
    let owned_parts: Vec<_> = owned_parts.collect();
    let mut ys = vec![region.y0, region.y1];
    for owned in &owned_parts {
        let y0 = owned.y0.max(region.y0);
        let y1 = owned.y1.min(region.y1);
        if y0 < y1 {
            ys.push(y0);
            ys.push(y1);
        }
    }
    ys.sort_unstable();
    ys.dedup();
    for pair in ys.windows(2) {
        let (y0, y1) = (pair[0], pair[1]);
        if y0 >= y1 {
            continue;
        }
        let mut x = region.x0;
        let mut spans: Vec<(i32, i32)> = owned_parts
            .iter()
            .filter(|owned| owned.y0 <= y0 && owned.y1 >= y1)
            .map(|owned| (owned.x0.max(region.x0), owned.x1.min(region.x1)))
            .filter(|(x0, x1)| x0 < x1)
            .collect();
        spans.sort_unstable_by_key(|(x0, _)| *x0);
        for (x0, x1) in spans {
            if x0 != x {
                return false;
            }
            x = x.max(x1);
        }
        if x < region.x1 {
            return false;
        }
    }
    true
}

fn assemble_filter_input(
    store: &WgpuCacheStore,
    picture: &StoredPicture,
    source_local: TexelRect,
) -> Result<AssembledFilterInput, ResolveError> {
    let size = rect_size(source_local).ok_or_else(|| invalid_picture(picture.region, 0))?;
    let origin_x = picture
        .region
        .x0
        .checked_add(
            i32::try_from(source_local.x0).map_err(|_| invalid_picture(picture.region, 0))?,
        )
        .ok_or_else(|| invalid_picture(picture.region, 0))?;
    let origin_y = picture
        .region
        .y0
        .checked_add(
            i32::try_from(source_local.y0).map_err(|_| invalid_picture(picture.region, 0))?,
        )
        .ok_or_else(|| invalid_picture(picture.region, 0))?;
    let input = Tile::new(
        origin_x,
        origin_y,
        origin_x
            .checked_add(i32::try_from(size.width).map_err(|_| invalid_picture(picture.region, 0))?)
            .ok_or_else(|| invalid_picture(picture.region, 0))?,
        origin_y
            .checked_add(
                i32::try_from(size.height).map_err(|_| invalid_picture(picture.region, 0))?,
            )
            .ok_or_else(|| invalid_picture(picture.region, 0))?,
    );
    let finite = Tile::new(
        input.x0.max(picture.region.x0),
        input.y0.max(picture.region.y0),
        input.x1.min(picture.region.x1),
        input.y1.min(picture.region.y1),
    );
    if finite.x0 < finite.x1 && finite.y0 < finite.y1 && !owned_covers(&picture.parts, finite) {
        return Err(invalid_picture(finite, 0));
    }
    let cache = crate::TextureCache::new();
    let mut contributors = 0usize;
    for part in picture.parts.iter() {
        let offset_x = part.storage.x0.saturating_sub(input.x0);
        let offset_y = part.storage.y0.saturating_sub(input.y0);
        let owned = Tile::new(
            part.owned.x0.max(finite.x0),
            part.owned.y0.max(finite.y0),
            part.owned.x1.min(finite.x1),
            part.owned.y1.min(finite.y1),
        );
        let intersects = owned.x0 < owned.x1 && owned.y0 < owned.y1;
        if intersects {
            let clip_x0 = owned.x0.saturating_sub(input.x0);
            let clip_y0 = owned.y0.saturating_sub(input.y0);
            let clip_x1 = owned.x1.saturating_sub(input.x0);
            let clip_y1 = owned.y1.saturating_sub(input.y0);
            let clip = [
                u32::try_from(clip_x0).map_err(|_| invalid_picture(input, 0))?,
                u32::try_from(clip_y0).map_err(|_| invalid_picture(input, 0))?,
                u32::try_from(clip_x1.saturating_sub(clip_x0))
                    .map_err(|_| invalid_picture(input, 0))?,
                u32::try_from(clip_y1.saturating_sub(clip_y0))
                    .map_err(|_| invalid_picture(input, 0))?,
            ];
            if !store.snapshot_reduce_clipped(
                &part.cache,
                &cache,
                0,
                (offset_x, offset_y),
                size,
                1.0,
                Some(clip),
            ) {
                return Err(invalid_picture(input, 0));
            }
            contributors = contributors.saturating_add(1);
        }
    }
    if contributors == 0 {
        let view = target(store, input)?;
        crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_assemblies, 1);
        return Ok(AssembledFilterInput {
            _cache: cache,
            view,
        });
    }
    let (view, actual) = store
        .stored_view_and_size(cache.id())
        .ok_or_else(|| invalid_picture(input, 0))?;
    if actual != size {
        return Err(invalid_picture(input, 0));
    }
    crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_assemblies, 1);
    crate::diagnostics::add(
        |local| &local.multipart_gpu_filter_input_source_parts,
        contributors as u64,
    );
    Ok(AssembledFilterInput {
        _cache: cache,
        view,
    })
}

fn render_stored_picture(
    store: &WgpuCacheStore,
    region: Tile,
    mut draw: impl FnMut(Tile, &wgpu::TextureView) -> Result<(), ResolveError>,
) -> Result<StoredPicture, ResolveError> {
    let mut parts = Vec::new();
    for (storage, owned) in bounded_windows(store, region)? {
        let view = target(store, storage)?;
        draw(storage, view.render())?;
        parts.push(stored_part(store, view, storage, owned)?);
    }
    StoredPicture::new(parts, region)
}

fn device_cover(
    cache: crate::TextureCache,
    region: Tile,
    to_device: Affine,
) -> Result<crate::ContextPlane, ResolveError> {
    let exact_f32 = |value: i32| {
        let converted = value as f32;
        ((converted as i32) == value).then_some(converted)
    };
    let (Some(x), Some(y), Some(width), Some(height), Some(from_device)) = (
        exact_f32(region.x0),
        exact_f32(region.y0),
        region.x1.checked_sub(region.x0).and_then(exact_f32),
        region.y1.checked_sub(region.y0).and_then(exact_f32),
        to_device.inverse(),
    ) else {
        return Err(invalid_picture(region, 0));
    };
    let unit = Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0));
    let to_region = Affine::with_translation(Vector::new(x, y)) * Affine::with_scale(width, height);
    let mut plane =
        crate::ContextPlane::new(cache, unit, unit, Matrix3d::from(from_device * to_region));
    plane.support = Some(crate::runs::FLAT_SUPPORT);
    Ok(plane)
}

fn prefix_region(prefix: &RootPrefix) -> Result<Tile, ResolveError> {
    Tile::from_grid(prefix.grid, prefix.size)
}

fn initialise_from_prefix(
    store: &WgpuCacheStore,
    run: &Run,
    to_device: Affine,
    prefix: &RootPrefix,
    region: Tile,
    output: &wgpu::TextureView,
) -> Result<(), ResolveError> {
    use crate::context_gpu::RootStorage;
    let view = match &prefix.view {
        RootStorage::Whole(view) => view,
        RootStorage::Tiled(parts) => {
            parts.initialise_backdrop(store.gpu(), prefix.grid, region, output);
            return Ok(());
        }
    };
    let plane = device_cover(run.root.clone(), region, to_device)?;
    let context = crate::context::certified::Context::new(crate::context::exact_elements(
        std::slice::from_ref(&plane),
        to_device,
    ));
    let mut renderer = store.new_renderer();
    crate::context_gpu::render_retained(
        &mut renderer,
        context,
        vec![RunOp::Over],
        vec![crate::context_gpu::lattice_read_sample(
            view.read(),
            prefix_region(prefix)?,
        )],
        None,
        region,
        [region.x0, region.y0],
        output,
    );
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "validate all source pieces before capturing one backdrop"
)]
fn named_backdrop(
    store: &WgpuCacheStore,
    run: &Run,
    scene: &RunScene,
    dense: usize,
    region: Tile,
    to_device: Affine,
    frozen: &FrozenSources,
) -> Result<Picture, ResolveError> {
    let glass = &scene.glasses[dense];
    let payload = run.elements[glass.pieces[0]]
        .plane
        .glass
        .as_ref()
        .expect("validated glass payload");
    let GlassBackdrop::Named(filter_source) = &payload.backdrop else {
        return Err(ResolveError::unsupported(crate::Backend::Wgpu));
    };
    crate::diagnostics::add(|local| &local.named_gpu_backdrop_builds, 1);
    let resolved = crate::effect::FrostPlan::resolve(&payload.frost, filter_source.filter_scale)
        .ok_or(ResolveError::InvalidFilter)?;
    let regions = reader_piece_regions(run, &glass.pieces, to_device, Some(&resolved))?;
    // A picture-only placeholder can have a different representation from
    // a promoted reader and contributes no source samples.
    let reference = regions[0].0;
    let payload = run.elements[reference]
        .plane
        .glass
        .as_ref()
        .expect("validated glass piece");
    let GlassBackdrop::Named(named) = &payload.backdrop else {
        return Err(invalid_picture(region, 0));
    };
    if named.filter_scale != filter_source.filter_scale {
        return Err(invalid_picture(region, 0));
    }
    let Some(from_device) = to_device.inverse() else {
        return Err(invalid_picture(region, 0));
    };
    let unit = Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0));
    let mut geometry = Vec::with_capacity(regions.len());
    let mut sources = Vec::with_capacity(regions.len());
    let mut views = Vec::with_capacity(regions.len());
    let mut snapshot_areas = Vec::with_capacity(regions.len());
    for (piece, grown) in regions {
        let grown = if glass.inputs.len() > 1 {
            region
        } else {
            grown
        };
        let payload = run.elements[piece]
            .plane
            .glass
            .as_ref()
            .expect("validated glass piece");
        let GlassBackdrop::Named(part) = &payload.backdrop else {
            return Err(invalid_picture(region, 0));
        };
        // Every window is one retained view of the same selected source
        // grid and reader lattice. Their cache offsets/sizes may differ;
        // these semantic inputs may not.
        let same_grid = match (named.window, part.window) {
            (None, None) => true,
            (Some(a), Some(b)) => a[2..] == b[2..],
            _ => false,
        };
        if !same_grid
            || part.source_scale != named.source_scale
            || part.to_target != named.to_target
            || part.filter != named.filter
            || part.filter_scale != named.filter_scale
            || part.lattice_shift != named.lattice_shift
        {
            return Err(invalid_picture(region, 0));
        }
        let (view, source_size) = frozen
            .views
            .get(&part.cache.id())
            .cloned()
            .ok_or_else(|| invalid_picture(region, 0))?;
        if source_size != part.size {
            return Err(invalid_picture(region, 0));
        }
        let source = named_source_plane(part)?;
        let exact_f32 = |value: i32| {
            let converted = value as f32;
            ((converted as i32) == value).then_some(converted)
        };
        let (Some(x), Some(y), Some(width), Some(height)) = (
            exact_f32(grown.x0),
            exact_f32(grown.y0),
            grown.x1.checked_sub(grown.x0).and_then(exact_f32),
            grown.y1.checked_sub(grown.y0).and_then(exact_f32),
        ) else {
            return Err(invalid_picture(grown, 0));
        };
        let to_region =
            Affine::with_translation(Vector::new(x, y)) * Affine::with_scale(width, height);
        let mut cover = crate::ContextPlane::new(
            part.cache.clone(),
            unit,
            unit,
            Matrix3d::from(from_device * to_region),
        );
        cover.support = Some(crate::runs::FLAT_SUPPORT);
        if part.source_clip.is_some() {
            cover.clip =
                crate::clip::ClipPolygon::mapped_rect(source.transform.flatten(), source.content);
        }
        geometry.push(cover);
        sources.push(source);
        views.push(Some((view.read(), source_size)));
        let area = part.snapshot_areas.iter().find(|area| {
            area.origin == (grown.x0, grown.y0)
                && area.size.width == grown.x1.abs_diff(grown.x0)
                && area.size.height == grown.y1.abs_diff(grown.y0)
        });
        if !part.snapshot_areas.is_empty() && area.is_none() {
            return Err(invalid_picture(grown, 0));
        }
        let area = area
            .map(|area| {
                let (view, size) = frozen
                    .views
                    .get(&area.cache.id())
                    .cloned()
                    .ok_or_else(|| invalid_picture(grown, 0))?;
                if size != area.size {
                    return Err(invalid_picture(grown, 0));
                }
                Ok((view.read(), area.origin))
            })
            .transpose()?;
        snapshot_areas.push(area);
    }
    let context = crate::context::certified::Context::new(crate::context::exact_elements(
        &geometry, to_device,
    ));
    let samples = crate::context_gpu::ContextPrimitive::shading_reads(&sources, to_device, views);
    let ops = vec![RunOp::Replace { opacity: 1.0 }; geometry.len()];
    let stored = render_stored_picture(store, region, |tile, output| {
        let mut renderer = store.new_renderer();
        crate::context_gpu::render_retained_with_snapshot_areas(
            &mut renderer,
            context.clone(),
            ops.clone(),
            samples.clone(),
            snapshot_areas.clone(),
            None,
            tile,
            [tile.x0, tile.y0],
            output,
        );
        Ok(())
    })?;
    Ok(Picture {
        stored,
        post: Vec::new(),
    })
}

fn prepared_backdrop(
    store: &WgpuCacheStore,
    published: &crate::runs::PublishedGlass,
    reader: &crate::ContextPlane,
    node: &super::PlanNode,
    to_device: Affine,
    frozen: &FrozenSources,
) -> Result<Picture, ResolveError> {
    let [x0, y0, x1, y1] = published.picture.region;
    let region = Tile::new(x0, y0, x1, y1);
    let mut parts = Vec::with_capacity(published.picture.parts.len());
    for published in &published.picture.parts {
        let [sx0, sy0, sx1, sy1] = published.storage;
        let [ox0, oy0, ox1, oy1] = published.owned;
        let storage = Tile::new(sx0, sy0, sx1, sy1);
        let owned = Tile::new(ox0, oy0, ox1, oy1);
        let (view, size) = frozen
            .views
            .get(&published.cache.id())
            .cloned()
            .ok_or_else(|| invalid_picture(region, 0))?;
        if size != published.size || size != super::gpu::size(storage)? {
            return Err(invalid_picture(region, 0));
        }
        let h = published.to_device.0;
        let translation = h[0] == 1.0
            && h[1] == 0.0
            && h[3] == 0.0
            && h[4] == 1.0
            && h[6] == 0.0
            && h[7] == 0.0
            && h[8] == 1.0
            && h[2] == f64::from(sx0)
            && h[5] == f64::from(sy0);
        if !translation {
            return Err(invalid_picture(region, 0));
        }
        parts.push(StoredPart {
            cache: published.cache.clone(),
            view,
            storage,
            owned,
        });
    }
    if parts.is_empty() {
        return Err(invalid_picture(region, 0));
    }
    let current_reader = crate::read::Map64::from_affine(to_device)
        .then_after(crate::read::Map64::from_plane(reader.transform));
    let stored = if current_reader == published.reader_to_device {
        // Same semantic lattice: retain the exact original native allocation.
        StoredPicture::new(parts, region)?
    } else {
        // F belongs to the reader frame that produced this immutable publication.
        // A snapshot capture has a different device lattice. Rebase both native
        // taps and half-open ownership through one shared full-F ReadMap.
        let current_from_prior = current_reader.then_after(
            published
                .reader_to_device
                .inverse()
                .ok_or_else(|| invalid_picture(region, 0))?,
        );
        let destination = super::gpu::region(node)?;
        let cover = device_cover(reader.cache.clone(), destination, to_device)?;
        let inputs = parts
            .iter()
            .map(|part| (part.view.read(), part.storage, part.owned))
            .collect();
        let (family, samples) = crate::context_gpu::multipart_lattice_read_samples(
            inputs,
            region,
            current_from_prior,
            &cover,
            to_device,
            None,
        )
        .ok_or_else(|| invalid_picture(destination, 0))?;
        let planes = samples
            .iter()
            .map(|_| {
                let mut plane = cover.clone();
                plane.sample_family = family;
                plane
            })
            .collect::<Vec<_>>();
        let context = crate::context::certified::Context::new(crate::context::exact_elements(
            &planes, to_device,
        ));
        let ops = vec![RunOp::Replace { opacity: 1.0 }; planes.len()];
        render_stored_picture(store, destination, |tile, output| {
            let mut renderer = store.new_renderer();
            crate::context_gpu::render_retained(
                &mut renderer,
                context.clone(),
                ops.clone(),
                samples.clone(),
                None,
                tile,
                [tile.x0, tile.y0],
                output,
            );
            Ok(())
        })?
    };
    Ok(Picture {
        stored,
        post: Vec::new(),
    })
}

fn transparent_backdrop(
    store: &WgpuCacheStore,
    node: &super::PlanNode,
) -> Result<Picture, ResolveError> {
    let region = region(node)?;
    Ok(Picture {
        stored: render_stored_picture(store, region, |_, _| Ok(()))?,
        post: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn root_backdrop(
    store: &WgpuCacheStore,
    cache: &RunCache<Picture>,
    run: &Run,
    scene: &RunScene,
    plan: &Plan,
    dense: usize,
    node: &super::PlanNode,
    to_device: Affine,
    prefix: &RootPrefix,
    frozen: &FrozenSources,
    region: Tile,
) -> Result<Picture, ResolveError> {
    let prepared = super::prepare_group_planes(run)?;
    let views = prepared
        .planes
        .iter()
        .zip(&prepared.roles)
        .map(|(plane, role)| {
            let Some(group) = &role.group else {
                return Ok(frozen
                    .views
                    .get(&plane.cache.id())
                    .map(|(view, size)| (view.read(), *size)));
            };
            if !matches!(
                group.mode,
                crate::coverage::run::GroupMode::FilteredGroup
                    | crate::coverage::run::GroupMode::NamedFilteredGroup
            ) || group.role != crate::coverage::run::GroupRole::Picture
            {
                return Ok(frozen
                    .views
                    .get(&plane.cache.id())
                    .map(|(view, size)| (view.read(), *size)));
            }
            let Some((_, child)) = node
                .children
                .iter()
                .find(|(glass, _)| *glass == group.identity)
            else {
                return Ok(None);
            };
            let picture = cache
                .picture(run.root.id(), scene, &plan.nodes[*child])
                .ok_or(ResolveError::MissingNested {
                    glass: group.identity,
                    px: region.x0,
                    py: region.y0,
                })?;
            let post = role.post.and_then(|post| picture.post.get(post)).ok_or(
                ResolveError::MissingNested {
                    glass: group.identity,
                    px: region.x0,
                    py: region.y0,
                },
            )?;
            post.stored
                .singular()
                .map(|part| Ok((part.view.read(), size(part.storage)?)))
                .transpose()
        })
        .collect::<Result<Vec<_>, ResolveError>>()?;
    let canonical =
        crate::context_gpu::ContextPrimitive::shading_reads(&prepared.planes, to_device, views);
    let mut expanded_planes = Vec::new();
    let mut expanded_roles = Vec::new();
    let mut samples = Vec::new();
    for (plane, role) in prepared.roles.iter().enumerate() {
        let Some(group) = &role.group else {
            expanded_planes.push(prepared.planes[plane].clone());
            expanded_roles.push(role.clone());
            samples.push(canonical[plane].clone());
            continue;
        };
        if matches!(
            group.mode,
            crate::coverage::run::GroupMode::FilteredGroup
                | crate::coverage::run::GroupMode::NamedFilteredGroup
        ) && group.role == crate::coverage::run::GroupRole::Picture
        {
            let Some((_, child)) = node
                .children
                .iter()
                .find(|(glass, _)| *glass == group.identity)
            else {
                expanded_planes.push(prepared.planes[plane].clone());
                expanded_roles.push(role.clone());
                samples.push(None);
                continue;
            };
            let picture = cache
                .picture(run.root.id(), scene, &plan.nodes[*child])
                .ok_or(ResolveError::MissingNested {
                    glass: group.identity,
                    px: region.x0,
                    py: region.y0,
                })?;
            let post = role.post.and_then(|post| picture.post.get(post)).ok_or(
                ResolveError::MissingNested {
                    glass: group.identity,
                    px: region.x0,
                    py: region.y0,
                },
            )?;
            if post.stored.singular().is_some() {
                expanded_planes.push(prepared.planes[plane].clone());
                expanded_roles.push(role.clone());
                samples.push(canonical[plane].clone());
                continue;
            }
            let (picture_planes, picture_samples) = multipart_role(
                &post.stored,
                &prepared.planes[plane],
                to_device,
                RetainedMap::RoleG,
                canonical[plane].as_ref().map(|(_, params)| params),
            )?;
            for (picture_plane, picture_sample) in picture_planes.into_iter().zip(picture_samples) {
                expanded_planes.push(picture_plane);
                expanded_roles.push(role.clone());
                samples.push(picture_sample);
            }
            continue;
        }
        if group.role != crate::coverage::run::GroupRole::Reader {
            expanded_planes.push(prepared.planes[plane].clone());
            expanded_roles.push(role.clone());
            samples.push(canonical[plane].clone());
            continue;
        }
        let Some((_, child)) = node
            .children
            .iter()
            .find(|(glass, _)| *glass == group.identity)
        else {
            expanded_planes.push(prepared.planes[plane].clone());
            expanded_roles.push(role.clone());
            samples.push(None);
            continue;
        };
        let picture = cache
            .picture(run.root.id(), scene, &plan.nodes[*child])
            .ok_or(ResolveError::MissingNested {
                glass: group.identity,
                px: region.x0,
                py: region.y0,
            })?;
        let (reader_planes, reader_samples) = multipart_role(
            &picture.stored,
            &prepared.planes[plane],
            to_device,
            RetainedMap::GlobalF,
            canonical[plane].as_ref().map(|(_, params)| params),
        )?;
        for (reader_plane, reader_sample) in reader_planes.into_iter().zip(reader_samples) {
            expanded_planes.push(reader_plane);
            expanded_roles.push(role.clone());
            samples.push(reader_sample);
        }
    }
    let prepared = super::PreparedGroups {
        planes: expanded_planes,
        roles: expanded_roles,
    };
    let all_exact = crate::context::exact_elements(&prepared.planes, to_device);
    let pane = all_exact
        .iter()
        .find(|element| {
            prepared.roles[element.plane]
                .group
                .as_ref()
                .is_some_and(|group| {
                    group.identity == dense && group.role == crate::coverage::run::GroupRole::Reader
                })
        })
        .ok_or_else(|| invalid_picture(region, 0))?;
    let marker_footprint = crate::coverage::geometry::reader_marker(
        [region.x0, region.y0, region.x1, region.y1],
        &pane.footprint,
    )
    .map_err(|_| invalid_picture(region, 0))?
    .ok_or_else(|| invalid_picture(region, 0))?;
    let marker_plane = prepared.planes.len();
    let mut marker =
        crate::context::certified::Element::new(marker_plane, marker_footprint, pane.class)
            .ok_or_else(|| invalid_picture(region, 0))?;
    marker.block = pane.block;
    marker.painting = prepared.roles[pane.plane].painting;
    let mut exact: Vec<_> = all_exact
        .into_iter()
        .filter(|element| {
            let role = &prepared.roles[element.plane];
            // The marker replaces every role of this pane. The plan's
            // reduced exclusion set can omit the pane's own identity.
            if role.group.as_ref().is_some_and(|group| {
                group.identity == dense || node.excluded.contains(group.identity)
            }) {
                return false;
            }
            samples[element.plane].is_some()
        })
        .map(|mut element| {
            element.painting = prepared.roles[element.plane].painting;
            element
        })
        .collect();
    let marker_index = exact.len();
    exact.push(marker);
    samples.push(None);
    let mut ops: Vec<_> = prepared.planes.iter().map(|plane| plane.op).collect();
    ops.push(RunOp::Over);
    let mut groups: Vec<_> = prepared
        .roles
        .iter()
        .map(|role| role.group.clone())
        .collect();
    groups.push(None);
    let context = crate::context::certified::Context::new(exact);
    let stored = render_stored_picture(store, region, |tile, output| {
        if prefix.authored_scope.is_none() || prefix.history.is_some() {
            initialise_from_prefix(store, run, to_device, prefix, tile, output)?;
        }
        let mut renderer = store.new_renderer();
        crate::context_gpu::render_retained_grouped(
            &mut renderer,
            context.clone(),
            ops.clone(),
            samples.clone(),
            groups.clone(),
            Some(marker_index),
            tile,
            [tile.x0, tile.y0],
            output,
        );
        Ok(())
    })?;
    Ok(Picture {
        stored,
        post: Vec::new(),
    })
}

/// Filter distant B windows without assembling the intervening transparent pixels.
fn filter_input_windows(
    store: &WgpuCacheStore,
    backdrops: &[Picture],
    pane: Tile,
    plan: &crate::effect::FrostPlan,
    scale: f32,
    shift: (i64, i64),
) -> Result<Picture, ResolveError> {
    let input = backdrops
        .iter()
        .map(|picture| picture.stored.region)
        .reduce(Tile::union)
        .ok_or_else(|| invalid_picture(pane, 0))?;
    let windows: Vec<_> = backdrops
        .iter()
        .map(|picture| {
            (
                &picture.stored,
                std::cell::RefCell::new(ReadbackCache::default()),
            )
        })
        .collect();
    let mut parts = Vec::new();
    for (storage, owned) in bounded_windows(store, pane)? {
        let job = plan.job_over(storage.texels(), scale, shift);
        let view = store.filter_streamed_glass_picture(input.texels(), &job, |x, y| {
            windows
                .iter()
                .find(|(part, _)| part.region.contains(x, y))
                .map_or([0; 4], |(part, cache)| part.sample(store, cache, x, y))
        });
        parts.push(stored_part(store, view, storage, owned)?);
    }
    Ok(Picture {
        stored: StoredPicture::new(parts, pane)?,
        post: Vec::new(),
    })
}

#[allow(
    clippy::too_many_lines,
    reason = "the whole and multipart paths share one filter job"
)]
fn filter(
    store: &WgpuCacheStore,
    run: &Run,
    scene: &RunScene,
    dense: usize,
    backdrops: &[Picture],
    frozen: &FrozenSources,
    to_device: Affine,
) -> Result<Picture, ResolveError> {
    let payload = run.elements[scene.glasses[dense].pieces[0]]
        .plane
        .glass
        .as_ref()
        .expect("validated glass payload");
    let backdrop = backdrops.first().ok_or(ResolveError::InvalidFilter)?;
    let (scale, shift) = match &payload.backdrop {
        GlassBackdrop::Named(named) => {
            crate::diagnostics::add(|local| &local.named_gpu_filter_runs, 1);
            (named.filter_scale, named.lattice_shift)
        }
        GlassBackdrop::Prepared(_) | GlassBackdrop::NamedPrepared(_) => {
            return Ok(backdrop.clone());
        }
        GlassBackdrop::NamedTransparent => (1.0, (0, 0)),
        GlassBackdrop::Root => (
            frozen
                .scales
                .get(&payload.source.id())
                .copied()
                .ok_or(ResolveError::InvalidFilter)?,
            (0, 0),
        ),
    };
    let resolved = crate::effect::FrostPlan::resolve(&payload.frost, scale)
        .ok_or(ResolveError::InvalidFilter)?;
    let pane = reader_region(run, &scene.glasses[dense].pieces, to_device)?;
    if backdrops.len() > 1 {
        let filtered = filter_input_windows(store, backdrops, pane, &resolved, scale, shift)?;
        if matches!(payload.backdrop, GlassBackdrop::Named(_)) {
            crate::diagnostics::add(
                |local| &local.named_gpu_filter_stores,
                filtered.stored.parts.len() as u64,
            );
        }
        return Ok(filtered);
    }
    let source_size = size(backdrop.stored.region)?;
    let rect = TexelRect::new(
        i64::from(pane.x0) - i64::from(backdrop.stored.region.x0),
        i64::from(pane.y0) - i64::from(backdrop.stored.region.y0),
        i64::from(pane.x1) - i64::from(backdrop.stored.region.x0),
        i64::from(pane.y1) - i64::from(backdrop.stored.region.y0),
    );
    let anchor = (
        i64::from(backdrop.stored.region.x0) + shift.0,
        i64::from(backdrop.stored.region.y0) + shift.1,
    );
    let mut job = resolved.job_over(rect, scale, anchor);
    if payload.mirror {
        job = job.with_mirror(TexelRect::new(
            i64::from(pane.x0) - i64::from(backdrop.stored.region.x0),
            i64::from(pane.y0) - i64::from(backdrop.stored.region.y0),
            i64::from(pane.x1) - i64::from(backdrop.stored.region.x0),
            i64::from(pane.y1) - i64::from(backdrop.stored.region.y0),
        ));
    }
    if let Some(backdrop_part) = backdrop.stored.singular()
        && store.fits(source_size)
        && store.fits(job.size())
    {
        let view = store.filter_glass_picture(backdrop_part.view.read(), source_size, &job);
        if matches!(payload.backdrop, GlassBackdrop::Named(_)) {
            crate::diagnostics::add(|local| &local.named_gpu_filter_stores, 1);
        }
        return Ok(Picture {
            stored: StoredPicture::one(store, view, pane)?,
            post: Vec::new(),
        });
    }
    let target = job.target_rect();
    let target_region = Tile::new(
        i32::try_from(target.x0).map_err(|_| invalid_picture(pane, 0))?,
        i32::try_from(target.y0).map_err(|_| invalid_picture(pane, 0))?,
        i32::try_from(target.x1).map_err(|_| invalid_picture(pane, 0))?,
        i32::try_from(target.y1).map_err(|_| invalid_picture(pane, 0))?,
    );
    let source = TexelRect::new(
        0,
        0,
        i64::from(source_size.width),
        i64::from(source_size.height),
    );
    let cached = std::cell::RefCell::new(ReadbackCache::default());
    let mut parts = Vec::new();
    for (storage, owned) in bounded_filter_windows(store, target_region, source, &job)? {
        let tile_rect = TexelRect::new(
            i64::from(storage.x0),
            i64::from(storage.y0),
            i64::from(storage.x1),
            i64::from(storage.y1),
        );
        let window = job
            .output_window(tile_rect)
            .ok_or_else(|| invalid_picture(storage, 0))?;
        let needed = crate::effect::gpu::FilterPipelines::required_input(source, &window);
        let source_local = job.in_source(needed);
        let empty_input = needed.x0 >= needed.x1 || needed.y0 >= needed.y1;
        let all_intermediates_fit = crate::effect::gpu::FilterPipelines::required_inputs_fit(
            source,
            &window,
            &store.gpu().device,
        );
        let first_input_size = rect_size(source_local);
        if std::env::var_os("LUMINATE_TRACE_MULTIPART_GPU_FILTER").is_some() {
            eprintln!(
                "multipart filter window storage={storage:?} owned={owned:?} \
                 needed={needed:?} source_local={source_local:?} first_size={first_input_size:?} \
                 all_intermediates_fit={all_intermediates_fit} empty={empty_input}"
            );
        }
        let view = if !empty_input
            && all_intermediates_fit
            && first_input_size.is_some_and(|size| store.fits(size))
        {
            let assembled = assemble_filter_input(store, &backdrop.stored, source_local)?;
            store.filter_glass_picture_window(assembled.view.read(), needed, &window)
        } else {
            if !empty_input {
                crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_fallbacks, 1);
            }
            store.filter_streamed_glass_picture(source, &window, |x, y| {
                backdrop.stored.sample(
                    store,
                    &cached,
                    x.saturating_add(i64::from(backdrop.stored.region.x0)),
                    y.saturating_add(i64::from(backdrop.stored.region.y0)),
                )
            })
        };
        let global_storage = Tile::new(
            backdrop
                .stored
                .region
                .x0
                .checked_add(storage.x0)
                .ok_or_else(|| invalid_picture(storage, 0))?,
            backdrop
                .stored
                .region
                .y0
                .checked_add(storage.y0)
                .ok_or_else(|| invalid_picture(storage, 0))?,
            backdrop
                .stored
                .region
                .x0
                .checked_add(storage.x1)
                .ok_or_else(|| invalid_picture(storage, 0))?,
            backdrop
                .stored
                .region
                .y0
                .checked_add(storage.y1)
                .ok_or_else(|| invalid_picture(storage, 0))?,
        );
        let global_owned = Tile::new(
            backdrop.stored.region.x0.saturating_add(owned.x0),
            backdrop.stored.region.y0.saturating_add(owned.y0),
            backdrop.stored.region.x0.saturating_add(owned.x1),
            backdrop.stored.region.y0.saturating_add(owned.y1),
        );
        parts.push(stored_part(store, view, global_storage, global_owned)?);
        if matches!(payload.backdrop, GlassBackdrop::Named(_)) {
            crate::diagnostics::add(|local| &local.named_gpu_filter_stores, 1);
        }
    }
    Ok(Picture {
        stored: StoredPicture::new(parts, pane)?,
        post: Vec::new(),
    })
}

/// Stores this exact graph node's authored pre-filter group C at opacity one,
/// then runs its CSS filter into G. G is retained beside F in the same exact
/// graph-cache entry, so nested readers and settled frames use one result.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn post_filter(
    store: &Arc<WgpuCacheStore>,
    run: &Run,
    scene: &RunScene,
    dense: usize,
    filtered: &Picture,
    frozen: &FrozenSources,
    to_device: Affine,
) -> Result<Vec<PostPicture>, ResolveError> {
    let payload = run.elements[scene.glasses[dense].pieces[0]]
        .plane
        .glass
        .as_ref()
        .expect("validated glass payload");
    let Some(filter) = &payload.post_filter else {
        return Ok(Vec::new());
    };
    filter
        .parts
        .iter()
        .map(|part| post_filter_part(store, filter, part, filtered, frozen, to_device))
        .collect()
}

type SnapshotAreaRead = (crate::stored_view::ReadView, (i32, i32));

/// R4: prepare the native-storage area raster for this bounded C window.
/// The primary multipart F samples remain bound for D43 pixels; every
/// logical Reader piece shares the one secondary result.
fn filtered_snapshot_areas(
    store: &Arc<WgpuCacheStore>,
    sampling: &crate::snapshot_mip::Sampling,
    read: crate::read::ReadMap,
    origin: (i32, i32),
    size: Size<u32>,
    readers: usize,
    planes: usize,
) -> Result<Vec<Option<SnapshotAreaRead>>, ResolveError> {
    let region = Tile::new(
        origin.0,
        origin.1,
        origin.0.saturating_add(size.width.cast_signed()),
        origin.1.saturating_add(size.height.cast_signed()),
    );
    let Some(area) = prepare_snapshot_area(store, sampling, read, origin, size)? else {
        return Ok(Vec::new());
    };
    let (view, actual) = store
        .read_view_and_size(area.cache.id())
        .ok_or_else(|| invalid_picture(region, 0))?;
    if actual != size || readers > planes {
        return Err(invalid_picture(region, 0));
    }
    let mut areas = Vec::with_capacity(planes);
    areas.extend((0..readers).map(|_| Some((view.clone(), area.origin))));
    areas.resize(planes, None);
    Ok(areas)
}

/// Prepare one final R2/R4 area raster without changing the primary D43
/// source. Point-only reads retain canonical class/coverage metadata too.
pub(crate) fn prepare_snapshot_area(
    store: &Arc<WgpuCacheStore>,
    sampling: &crate::snapshot_mip::Sampling,
    read: crate::read::ReadMap,
    origin: (i32, i32),
    size: Size<u32>,
) -> Result<Option<crate::context::SnapshotArea>, ResolveError> {
    prepare_snapshot_geometry(
        store,
        sampling,
        read,
        origin,
        size,
        None,
        crate::FilterQuality::Bilinear,
        0,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "the raster key keeps distinct geometry and sampling inputs"
)]
pub(crate) fn prepare_snapshot_geometry(
    store: &Arc<WgpuCacheStore>,
    sampling: &crate::snapshot_mip::Sampling,
    read: crate::read::ReadMap,
    origin: (i32, i32),
    size: Size<u32>,
    mapping: Option<crate::snapshot_footprint_gpu::Mapping>,
    quality: crate::FilterQuality,
    family: u64,
) -> Result<Option<crate::context::SnapshotArea>, ResolveError> {
    let region = Tile::new(
        origin.0,
        origin.1,
        origin.0.saturating_add(size.width.cast_signed()),
        origin.1.saturating_add(size.height.cast_signed()),
    );
    let key = crate::snapshot_mip::RasterKey {
        store: store.area_identity(),
        geometry: crate::snapshot_footprint_gpu::Key {
            read,
            mapping: mapping.unwrap_or_else(bytemuck::Zeroable::zeroed),
            origin,
            size,
        },
        source_clip: sampling.source_clip,
        quality,
        family,
    };
    let result = store
        .prepare_snapshot_result(sampling, key, mapping.is_some())
        .ok_or_else(|| invalid_picture(region, 0))?;
    let cache = crate::TextureCache::new();
    if !store.store_snapshot_area(&cache, size, result) {
        return Err(ResolveError::Allocation {
            region,
            bytes: size.width as usize * size.height as usize * 4,
        });
    }
    Ok(Some(crate::context::SnapshotArea {
        cache,
        origin,
        size,
    }))
}

#[allow(
    clippy::too_many_lines,
    reason = "keep whole and streamed C with the same output job"
)]
fn post_filter_part(
    store: &Arc<WgpuCacheStore>,
    filter: &crate::runs::GroupFilter,
    part: &crate::runs::GroupFilterPart,
    filtered: &Picture,
    frozen: &FrozenSources,
    to_device: Affine,
) -> Result<PostPicture, ResolveError> {
    use crate::coverage::Q;
    use crate::coverage::run::{Group, GroupMode, GroupRole};

    let job = &part.job;
    let source_bounds = part.source_bounds;
    let dimension = |value: f32| {
        let rounded = value.round().max(1.0);
        (rounded.is_finite() && f64::from(rounded) <= f64::from(u32::MAX)).then_some(rounded as u32)
    };
    let source_size = dimension(source_bounds.width * job.scale())
        .zip(dimension(source_bounds.height * job.scale()))
        .map(|(width, height)| Size::new(width, height))
        .ok_or_else(|| invalid_picture(Tile::new(0, 0, 0, 0), 0))?;
    let x1 =
        i32::try_from(source_size.width).map_err(|_| invalid_picture(Tile::new(0, 0, 0, 0), 0))?;
    let y1 =
        i32::try_from(source_size.height).map_err(|_| invalid_picture(Tile::new(0, 0, 0, 0), 0))?;
    let region = Tile::new(0, 0, x1, y1);
    let to_store = Affine::with_scale(job.scale(), job.scale())
        * Affine::with_translation(Vector::new(-source_bounds.x, -source_bounds.y));
    let mut planes = Vec::with_capacity(1 + filter.local_pictures.len());
    planes.push(filter.local_reader.clone());
    planes.extend(filter.local_pictures.iter().cloned());
    let views = planes
        .iter()
        .map(|plane| {
            frozen
                .views
                .get(&plane.cache.id())
                .map(|(view, size)| (view.read(), *size))
        })
        .collect();
    let mut samples = crate::context_gpu::ContextPrimitive::shading_reads(&planes, to_store, views);
    let local_to_global = crate::read::Map64::from_affine(to_device)
        .then_after(crate::read::Map64::from_plane(filter.local_to_run));
    let global_f_to_c = crate::read::Map64::from_affine(to_store).then_after(
        local_to_global
            .inverse()
            .ok_or_else(|| invalid_picture(region, 0))?,
    );
    // Inactive Reader roles use this exact full-F map in every physical
    // sample piece. Active warp has a nonlinear canonical-P map and remains
    // on its established point path until that footprint is explicit.
    let r4_read = (planes[0].warp.is_none())
        .then(|| {
            crate::context_gpu::multipart_lattice_read_map(filtered.stored.region, global_f_to_c)
        })
        .flatten();
    let canonical = samples.first().cloned().flatten();
    let parts = filtered
        .stored
        .parts
        .iter()
        .map(|part| (part.view.read(), part.storage, part.owned))
        .collect();
    let (reader_family, reader_samples) = crate::context_gpu::multipart_lattice_read_samples(
        parts,
        filtered.stored.region,
        global_f_to_c,
        &planes[0],
        to_store,
        canonical.as_ref().map(|(_, params)| params),
    )
    .ok_or_else(|| invalid_picture(filtered.stored.region, 0))?;
    let reader = planes.remove(0);
    let picture_samples = samples.split_off(1);
    let mut expanded = Vec::with_capacity(reader_samples.len() + planes.len());
    for _ in 0..reader_samples.len() {
        let mut role = reader.clone();
        role.sample_family = reader_family;
        expanded.push(role);
    }
    expanded.append(&mut planes);
    planes = expanded;
    samples = reader_samples;
    samples.extend(picture_samples);
    let reader_count = filtered.stored.parts.len();
    let mut exact = crate::context::exact_elements(&planes, to_store);
    for element in &mut exact {
        element.painting = 0;
    }
    let one = Q::from_integer(1.into());
    let groups: Vec<_> = planes
        .iter()
        .enumerate()
        .map(|(plane, _)| {
            Some(Group {
                identity: 0,
                role: if plane < reader_count {
                    GroupRole::Reader
                } else {
                    GroupRole::Picture
                },
                mode: GroupMode::BackdropPicture,
                opacity: one.clone(),
            })
        })
        .collect();
    let context = crate::context::certified::Context::new(exact);
    let ops: Vec<_> = planes.iter().map(|plane| plane.op).collect();

    let output_region = Tile::new(
        0,
        0,
        i32::try_from(job.size().width).map_err(|_| invalid_picture(region, 0))?,
        i32::try_from(job.size().height).map_err(|_| invalid_picture(region, 0))?,
    );
    let output_windows = bounded_windows(store, output_region)?;
    if output_windows.len() > 1 {
        crate::diagnostics::add(|local| &local.multipart_gpu_filter_outputs, 1);
    }
    let target_rect = job.target_rect();
    let output_job = |storage: Tile| {
        let rect = TexelRect::new(
            target_rect.x0.saturating_add(i64::from(storage.x0)),
            target_rect.y0.saturating_add(i64::from(storage.y0)),
            target_rect.x0.saturating_add(i64::from(storage.x1)),
            target_rect.y0.saturating_add(i64::from(storage.y1)),
        );
        job.output_window(rect)
            .ok_or_else(|| invalid_picture(storage, 0))
    };

    // The ordinary path keeps C on the GPU as one bounded texture. The
    // streamed path is the same logical C and filter job, but renders and
    // reads only the input window containing the texel the exact executor
    // currently asks for. One cached window bounds resident CPU/GPU input
    // memory independently of C's area; errors are retained and returned,
    // never converted to transparent pixels or an unfiltered substitute.
    let stored = if !part.streamed && store.fits(source_size) {
        let target = target(store, region)?;
        let mut renderer = store.new_renderer();
        let snapshot_areas = match r4_read {
            Some(read) => filtered_snapshot_areas(
                store,
                &filtered.stored.sampling,
                read,
                (region.x0, region.y0),
                source_size,
                reader_count,
                planes.len(),
            )?,
            None => Vec::new(),
        };
        crate::context_gpu::render_retained_grouped_with_snapshot_areas(
            &mut renderer,
            context,
            ops,
            samples,
            snapshot_areas,
            groups,
            false,
            None,
            None,
            region,
            [0, 0],
            target.render(),
        );
        let mut parts = Vec::with_capacity(output_windows.len());
        for &(storage, owned) in &output_windows {
            let window = output_job(storage)?;
            parts.push(stored_part(
                store,
                store.filter_glass_picture(target.read(), source_size, &window),
                storage,
                owned,
            )?);
        }
        StoredPicture::new(parts, output_region)?
    } else {
        struct CachedTile {
            region: Tile,
            width: usize,
            rgba: Vec<u8>,
        }
        struct CachedTiles {
            tiles: std::collections::VecDeque<CachedTile>,
            bytes: usize,
        }
        impl CachedTiles {
            fn contains(&self, region: Tile) -> bool {
                self.tiles.iter().any(|tile| tile.region == region)
            }

            fn push(&mut self, tile: CachedTile) {
                const BUDGET: usize = 4 << 20;
                let bytes = tile.rgba.len();
                while !self.tiles.is_empty() && self.bytes.saturating_add(bytes) > BUDGET {
                    if let Some(evicted) = self.tiles.pop_front() {
                        self.bytes = self.bytes.saturating_sub(evicted.rgba.len());
                    }
                }
                self.bytes = self.bytes.saturating_add(bytes);
                self.tiles.push_back(tile);
            }

            fn sample(&mut self, region: Tile, x: i64, y: i64) -> Option<[u8; 4]> {
                let index = self.tiles.iter().position(|tile| tile.region == region)?;
                let tile = self.tiles.remove(index)?;
                let at = usize::try_from(y - i64::from(tile.region.y0))
                    .ok()
                    .and_then(|row| row.checked_mul(tile.width))
                    .and_then(|at| {
                        usize::try_from(x - i64::from(tile.region.x0))
                            .ok()
                            .and_then(|column| at.checked_add(column))
                    })
                    .and_then(|at| at.checked_mul(4));
                let texel = at
                    .and_then(|at| tile.rgba.get(at..at.saturating_add(4)))
                    .and_then(|bytes| bytes.try_into().ok());
                self.tiles.push_back(tile);
                texel
            }
        }
        crate::diagnostics::add(|local| &local.streamed_gpu_filter_parts, 1);
        let cached = std::cell::RefCell::new(CachedTiles {
            tiles: std::collections::VecDeque::new(),
            bytes: 0,
        });
        let failure = std::cell::RefCell::new(None::<ResolveError>);
        let side =
            crate::effect::gpu::side_limit(&store.gpu().device).clamp(1, i64::from(i32::MAX));
        let load = |x: i64, y: i64| -> [u8; 4] {
            if x < 0 || y < 0 || x >= i64::from(x1) || y >= i64::from(y1) {
                return [0; 4];
            }
            let tx0 = x.div_euclid(side).saturating_mul(side);
            let ty0 = y.div_euclid(side).saturating_mul(side);
            let tile = Tile::new(
                i32::try_from(tx0).unwrap_or(0),
                i32::try_from(ty0).unwrap_or(0),
                i32::try_from(tx0.saturating_add(side).min(i64::from(x1))).unwrap_or(x1),
                i32::try_from(ty0.saturating_add(side).min(i64::from(y1))).unwrap_or(y1),
            );
            let missing = !cached.borrow().contains(tile);
            if missing {
                let loaded = (|| {
                    let target = target(store, tile)?;
                    let mut renderer = store.new_renderer();
                    let snapshot_areas = match r4_read {
                        Some(read) => filtered_snapshot_areas(
                            store,
                            &filtered.stored.sampling,
                            read,
                            (tile.x0, tile.y0),
                            size(tile)?,
                            reader_count,
                            planes.len(),
                        )?,
                        None => Vec::new(),
                    };
                    crate::context_gpu::render_retained_grouped_with_snapshot_areas(
                        &mut renderer,
                        context.clone(),
                        ops.clone(),
                        samples.clone(),
                        snapshot_areas,
                        groups.clone(),
                        false,
                        None,
                        None,
                        tile,
                        [tile.x0, tile.y0],
                        target.render(),
                    );
                    let width =
                        usize::try_from(tile.x1 - tile.x0).map_err(|_| invalid_picture(tile, 0))?;
                    Ok(CachedTile {
                        region: tile,
                        width,
                        rgba: crate::renderer::read_back(store.gpu(), target.render(), size(tile)?),
                    })
                })();
                match loaded {
                    Ok(tile) => cached.borrow_mut().push(tile),
                    Err(error) => {
                        if failure.borrow().is_none() {
                            *failure.borrow_mut() = Some(error);
                        }
                        return [0; 4];
                    }
                }
            }
            cached.borrow_mut().sample(tile, x, y).unwrap_or([0; 4])
        };
        let mut parts = Vec::with_capacity(output_windows.len());
        for &(storage, owned) in &output_windows {
            let window = output_job(storage)?;
            parts.push(stored_part(
                store,
                store.filter_streamed_glass_picture(
                    TexelRect::new(0, 0, i64::from(x1), i64::from(y1)),
                    &window,
                    load,
                ),
                storage,
                owned,
            )?);
        }
        if let Some(error) = failure.into_inner() {
            return Err(error);
        }
        StoredPicture::new(parts, output_region)?
    };
    Ok(PostPicture { stored })
}

/// A graph or final-role failure, with the identity available at its evaluation site.
pub(crate) struct ReaderFailure {
    pub(crate) identity: Option<crate::TextureCacheId>,
    pub(crate) error: ResolveError,
}

impl ResolveError {
    pub(crate) fn for_reader(self, identity: crate::TextureCacheId) -> ReaderFailure {
        ReaderFailure {
            identity: Some(identity),
            error: self,
        }
    }
}

impl From<ResolveError> for ReaderFailure {
    fn from(error: ResolveError) -> Self {
        let identity = match error {
            ResolveError::ReaderBudget { identity }
            | ResolveError::EmptyReaderRegion { identity }
            | ResolveError::WrongRoot { identity, .. }
            | ResolveError::DuplicateIdentity { identity }
            | ResolveError::MissingPiece { identity, .. }
            | ResolveError::IncompletePlane { identity, .. }
            | ResolveError::EmptyPlane { identity } => Some(identity),
            _ => None,
        };
        Self { identity, error }
    }
}

/// Evaluates every top-level F for a deferred WGPU run. Prefix bytes never
/// leave the GPU; Named B is sampled independently and its retained F is
/// composited at the final Reader role over the actual prefix, while Root B
/// consumes its immutable view when that mode is enqueued.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn evaluate_run(
    store: &Arc<WgpuCacheStore>,
    cache: &mut RunCache<Picture>,
    frame: u64,
    run: &Run,
    to_device: Affine,
    prefix: &RootPrefix,
    frozen: &FrozenSources,
) -> Result<Vec<(crate::TextureCacheId, Picture, u64)>, ResolveError> {
    let keys = named_cache::Keys::new(store, run, to_device);
    evaluate_run_with_named_keys(store, cache, frame, run, to_device, prefix, frozen, &keys)
        .map_err(|failure| failure.error)
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "keep retained graph evaluation in plan order"
)]
pub(crate) fn evaluate_run_with_named_keys(
    store: &Arc<WgpuCacheStore>,
    cache: &mut RunCache<Picture>,
    frame: u64,
    run: &Run,
    to_device: Affine,
    prefix: &RootPrefix,
    frozen: &FrozenSources,
    named_keys: &named_cache::Keys,
) -> Result<Vec<(crate::TextureCacheId, Picture, u64)>, ReaderFailure> {
    let traced = |stage: &str, error: ResolveError| {
        if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
            eprintln!("feedback GPU graph failed stage={stage} error={error}");
        }
        error
    };
    let scene = {
        let _span = crate::timing::cpu_span("GPU glass evaluate prepare scene");
        let version = prefix.exact_version();
        prepare_run_scene(run, to_device, prefix_region(prefix)?, version, |id| {
            frozen.scales.get(&id).copied()
        })
    }
    .map_err(|error| traced("prepare_run_scene", error))?;
    let reach = {
        let _span = crate::timing::cpu_span("GPU glass evaluate reach");
        reach(&scene)
    };
    let plan = {
        let _span = crate::timing::cpu_span("GPU glass evaluate plan");
        Plan::build_run(&scene, &reach)
    }
    .map_err(|error| traced("plan", error))?;
    let versions = {
        let _span = crate::timing::cpu_span("GPU glass evaluate exact versions");
        plan.exact_run_versions(&scene)
    };
    if crate::timing::cpu_enabled() {
        eprintln!(
            "GPU glass evaluate work: elements={} glasses={} nodes={} tiles={}",
            run.elements.len(),
            scene.glasses.len(),
            plan.nodes.len(),
            plan.nodes
                .iter()
                .map(|node| node.tiles.len())
                .sum::<usize>()
        );
    }
    let root = run.root.id();
    for &index in &plan.order {
        let node = &plan.nodes[index];
        let cached = {
            let _span = crate::timing::cpu_span("GPU glass evaluate cache lookup");
            cache
                .get(root, &scene, node, &versions[index], frame)
                .is_some()
        };
        if cached {
            continue;
        }
        let payload = run.elements[scene.glasses[node.glass].pieces[0]]
            .plane
            .glass
            .as_ref()
            .expect("validated glass payload");
        let traced = |stage, error| traced(stage, error).for_reader(payload.identity);
        if crate::timing::cpu_enabled() {
            let kind = match &payload.backdrop {
                GlassBackdrop::Named(_) => "Named",
                GlassBackdrop::NamedPrepared(_) => "NamedPrepared",
                GlassBackdrop::Prepared(_) => "Prepared",
                GlassBackdrop::NamedTransparent => "NamedTransparent",
                GlassBackdrop::Root => "Root",
            };
            let requested = region(node).map_err(|error| error.for_reader(payload.identity))?;
            let windows = scene.glasses[node.glass]
                .inputs
                .iter()
                .try_fold(0, |count, &input| {
                    bounded_windows(store, input).map(|windows| count + windows.len())
                })
                .map_err(|error| error.for_reader(payload.identity))?;
            eprintln!(
                "GPU glass backdrop work: frame={frame} root={root:?} identity={:?} source={:?} kind={kind} region={requested:?} windows={windows} pieces={} prefix_grid={:?} prefix_size={:?} prefix_version={} reader={:?}",
                payload.identity,
                payload.source.id(),
                scene.glasses[node.glass].pieces.len(),
                prefix.grid,
                prefix.size,
                prefix.version,
                crate::read::Map64::from_affine(to_device)
                    .then_after(crate::read::Map64::from_plane(payload.reader.transform)),
            );
        }
        let requested = region(node).map_err(|error| error.for_reader(payload.identity))?;
        let named_key = named_keys
            .get(payload.identity)
            .filter(|key| key.matches_input(requested))
            .filter(|_| named_cache::available(run, &scene.glasses[node.glass].pieces, frozen));
        let shared = named_key.and_then(|key| {
            store
                .named_f
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(key)
        });
        let mut filtered = if let Some(stored) = shared {
            Picture {
                stored,
                post: Vec::new(),
            }
        } else {
            let backdrops = {
                let _span = crate::timing::cpu_span("GPU glass evaluate backdrop");
                match &payload.backdrop {
                    GlassBackdrop::Named(_) => scene.glasses[node.glass]
                        .inputs
                        .iter()
                        .map(|&input| {
                            named_backdrop(store, run, &scene, node.glass, input, to_device, frozen)
                        })
                        .collect::<Result<_, _>>()
                        .map_err(|error| traced("named_backdrop", error))?,
                    GlassBackdrop::NamedPrepared(published)
                    | GlassBackdrop::Prepared(published) => vec![
                        prepared_backdrop(
                            store,
                            published,
                            &payload.reader,
                            node,
                            to_device,
                            frozen,
                        )
                        .map_err(|error| traced("prepared_backdrop", error))?,
                    ],
                    GlassBackdrop::NamedTransparent => vec![
                        transparent_backdrop(store, node)
                            .map_err(|error| traced("transparent_backdrop", error))?,
                    ],
                    GlassBackdrop::Root => scene.glasses[node.glass]
                        .inputs
                        .iter()
                        .map(|&input| {
                            root_backdrop(
                                store, cache, run, &scene, &plan, node.glass, node, to_device,
                                prefix, frozen, input,
                            )
                        })
                        .collect::<Result<_, _>>()
                        .map_err(|error| traced("root_backdrop", error))?,
                }
            };
            let filtered = {
                let _span = crate::timing::cpu_span("GPU glass evaluate filter");
                filter(
                    store, run, &scene, node.glass, &backdrops, frozen, to_device,
                )
            }
            .map_err(|error| traced("filter", error))?;
            if !matches!(
                payload.backdrop,
                GlassBackdrop::Prepared(_) | GlassBackdrop::NamedPrepared(_)
            ) {
                crate::diagnostics::add(|local| &local.canonical_gpu_backdrop_filter_runs, 1);
            }
            if let Some(key) = named_key {
                store
                    .named_f
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(key.clone(), filtered.stored.clone());
            }
            filtered
        };
        filtered.post = {
            let _span = crate::timing::cpu_span("GPU glass evaluate postfilter");
            post_filter(store, run, &scene, node.glass, &filtered, frozen, to_device)
        }
        .map_err(|error| traced("post_filter", error))?;
        let _span = crate::timing::cpu_span("GPU glass evaluate cache insert");
        cache.insert(
            root,
            &scene,
            node,
            Arc::clone(&versions[index]),
            filtered,
            frame,
        );
    }

    let mut pictures = Vec::with_capacity(scene.glasses.len());
    for (dense, glass) in scene.glasses.iter().enumerate() {
        let picture = cache
            .picture(root, &scene, &plan.nodes[plan.roots[dense]])
            .cloned()
            .ok_or(ResolveError::MissingNested {
                glass: dense,
                px: 0,
                py: 0,
            })?;
        pictures.push((glass.identity, picture, glass.version));
    }
    let _ = cache.finish(frame);
    Ok(pictures)
}

#[cfg(test)]
#[path = "prepared_gpu_tests.rs"]
mod prepared_tests;

#[cfg(test)]
#[path = "named_sharing_gpu_tests.rs"]
mod named_sharing_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Explicit finite geometry avoids a widget's grown Reader capture
    /// accidentally contributing to an allegedly exterior filter window.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn multipart_all_exterior_assembly_clears_without_contributors() {
        let _permit = crate::gpu_permit::acquire();
        let _probe = crate::compositor::ProbeLock::acquire();
        let gpu = iced_test::futures::futures::executor::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                flags: crate::compositor::instance_flags(),
                ..wgpu::InstanceDescriptor::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .expect("GPU adapter");
            crate::compositor::request_gpu(
                &adapter,
                crate::compositor::headless_format(),
                None,
                iced_graphics::Shell::headless(),
                "exterior assembly regression",
            )
            .await
            .expect("GPU device")
        });
        let store = WgpuCacheStore::new(gpu, iced_core::Font::DEFAULT, iced_core::Pixels(16.0));
        let region = Tile::new(100, -20, 108, -18);
        let mut parts = Vec::new();
        for owned in [Tile::new(100, -20, 104, -18), Tile::new(104, -20, 108, -18)] {
            let view = target(&store, owned).expect("source target");
            store.gpu().queue.write_texture(
                view.render().texture().as_image_copy(),
                &[255; 32],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16),
                    rows_per_image: Some(2),
                },
                wgpu::Extent3d {
                    width: 4,
                    height: 2,
                    depth_or_array_layers: 1,
                },
            );
            parts.push(stored_part(&store, view, owned, owned).expect("source part"));
        }
        let picture = StoredPicture::new(parts, region).expect("finite multipart picture");
        let before = (
            crate::testing::multipart_gpu_filter_input_assemblies(),
            crate::testing::multipart_gpu_filter_input_source_parts(),
            crate::testing::multipart_gpu_filter_input_host_readbacks(),
        );
        // Local [32,36) means global [132,136): disjoint from BOTH owners.
        let assembled = assemble_filter_input(&store, &picture, TexelRect::new(32, 0, 36, 2))
            .expect("exterior assembly succeeds");
        let rgba =
            crate::renderer::read_back(store.gpu(), assembled.view.render(), Size::new(4, 2));
        assert_eq!(
            rgba,
            vec![0; 32],
            "finite exterior is transparent despite opaque source parts"
        );
        assert_eq!(
            crate::testing::multipart_gpu_filter_input_assemblies() - before.0,
            1
        );
        assert_eq!(
            crate::testing::multipart_gpu_filter_input_source_parts() - before.1,
            0
        );
        assert_eq!(
            crate::testing::multipart_gpu_filter_input_host_readbacks() - before.2,
            0
        );
    }

    #[test]
    fn owned_tiles_require_exact_gap_free_nonoverlap_partition() {
        let region = Tile::new(0, 0, 4, 1);
        let contiguous = [Tile::new(0, 0, 2, 1), Tile::new(2, 0, 4, 1)];
        assert!(owned_tiles_cover(contiguous.into_iter(), region));

        // Fail-first gap: x=2..3 is absent and must not become transparent.
        let gap = [Tile::new(0, 0, 2, 1), Tile::new(3, 0, 4, 1)];
        assert!(!owned_tiles_cover(gap.into_iter(), region));

        // Fail-first overlap: two owners claim x=1, so placement order would
        // otherwise silently choose a non-canonical gutter value.
        let overlap = [Tile::new(0, 0, 2, 1), Tile::new(1, 0, 4, 1)];
        assert!(!owned_tiles_cover(overlap.into_iter(), region));

        // Physical surplus outside the logical picture is clipped before
        // copying; only the finite intersection participates in ownership.
        let surplus = [Tile::new(-2, 0, 2, 1), Tile::new(2, 0, 6, 1)];
        assert!(owned_tiles_cover(surplus.into_iter(), region));
    }

    #[test]
    fn streamed_readback_cache_bounds_entries_and_retains_oversized_current_part() {
        let mut cache = ReadbackCache::default();
        let half = READBACK_CACHE_BYTE_LIMIT / 2;
        cache.prepare(half);
        cache.insert(ReadbackPart {
            index: 0,
            width: half / 4,
            bytes: half,
            rgba: vec![0; half],
            last_used: 0,
        });
        cache.prepare(half);
        cache.insert(ReadbackPart {
            index: 1,
            width: half / 4,
            bytes: half,
            rgba: vec![0; half],
            last_used: 0,
        });
        assert_eq!(cache.parts.len(), 2);
        assert_eq!(cache.bytes, READBACK_CACHE_BYTE_LIMIT);

        let oversized = READBACK_CACHE_BYTE_LIMIT + 17;
        cache.prepare(oversized);
        assert!(cache.parts.is_empty());
        cache.insert(ReadbackPart {
            index: 2,
            width: oversized / 4,
            bytes: oversized,
            rgba: vec![0; oversized],
            last_used: 0,
        });
        assert_eq!(cache.parts.len(), 1);
        assert_eq!(cache.bytes, oversized);

        // A later ordinary part evicts the oversized current part before its
        // transfer, restoring the nominal resident-byte budget.
        cache.prepare(1);
        assert!(cache.parts.is_empty());
        assert_eq!(cache.bytes, 0);
    }
}
