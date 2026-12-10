//! WGPU evaluation of the exclusion-keyed glass graph.
//!
//! The adapter owns scheduling, stable graph caching and the coherent reader
//! lattices. GPU segments own the immutable actual root prefix and selected
//! source views captured at the run's original ordering boundary; the exact
//! context kernel owns sampling, coverage and Replace.

use std::sync::Arc;

use crate::effect::TexelRect;
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size, Vector};
use iced_wgpu::wgpu;

use super::{
    CachedPictureBytes, GlassBackdrop, GroupRole, Plan, ReaderFailure, ResolveError, Run, RunCache,
    RunOp, RunScene, Tile, prepare_run_scene_attributed, reader_piece_regions, reader_region,
};
use crate::context_gpu::{FrozenSources, RetainedOptions, RootPrefix};
use crate::record::WgpuCacheStore;

#[path = "named_cache.rs"]
pub(crate) mod named_cache;

#[track_caller]
fn invalid_picture(region: Tile, bytes: usize) -> ResolveError {
    let caller = std::panic::Location::caller();
    log::trace!(
        target: "iced_texture_cache::glass",
        "InvalidPicture at {}:{} region={region:?} bytes={bytes}",
        caller.file(),
        caller.line(),
    );
    ResolveError::InvalidPicture { region, bytes }
}

/// One bounded storage window of a logical graph picture. `region` is in
/// that picture's canonical reader/device lattice; no part-local origin is
/// allowed to replace it when a filter is split.
#[derive(Clone)]
pub(crate) struct StoredPart {
    /// Stable store token for this exact immutable native-storage view.
    /// The reader's mip chain reads the token; `view` remains the graph's direct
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
    pub(crate) sampling: crate::snapshot::Sampling,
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
        let sampling = crate::snapshot::Sampling::filtered(logical, windows.clone());
        if sampling.is_none() {
            let windows: Vec<_> = windows
                .iter()
                .map(|(_, origin, size)| (*origin, *size))
                .collect();
            log::trace!(
                target: "iced_texture_cache::glass",
                "stored sampling rejected region={region:?} logical={logical:?} windows={windows:?}"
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
        {
            let texture = view.render().texture();
            log::trace!(
                target: "iced_texture_cache::glass",
                "stored view rejected storage={storage:?} logical={logical:?} \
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

/// The parts of a picture as the multipart sampler reads them: each part's
/// view, storage and ownership, with every owned edge that lies on the
/// picture's outer edge pushed out without bound. Ownership splits the
/// picture between its parts; it must not cut the picture itself. A sample
/// past the region then clamps to the edge texels of the part along that
/// edge, as a single whole part (read without ownership) clamps, so how a
/// picture is split never changes what is read past its edge.
fn sampling_parts(
    parts: &[StoredPart],
    region: Tile,
) -> Vec<(crate::stored_view::ReadView, Tile, Tile)> {
    let open = |edge: i32, outer: i32, unbounded: i32| if edge == outer { unbounded } else { edge };
    parts
        .iter()
        .map(|part| {
            let owned = Tile::new(
                open(part.owned.x0, region.x0, i32::MIN),
                open(part.owned.y0, region.y0, i32::MIN),
                open(part.owned.x1, region.x1, i32::MAX),
                open(part.owned.y1, region.y1, i32::MAX),
            );
            (part.view.read(), part.storage, owned)
        })
        .collect()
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
    let parts = sampling_parts(&stored.parts, stored.region);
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

fn reader_mask_plane(role: &crate::ContextPlane, bounds: Rectangle) -> crate::ContextPlane {
    let mut mask_plane = role.clone();
    mask_plane.bounds = bounds;
    mask_plane.filter = crate::FilterQuality::Bilinear;
    mask_plane.window = None;
    mask_plane.sample_grid = None;
    mask_plane.sample_owned = None;
    mask_plane.mip_window = None;
    mask_plane.sample_family = 0;
    mask_plane
}

/// Expands a `GroupMode::MaskedFilteredGroup` (`op == 6`) `Reader` role into
/// one plane per bounded [`ReaderMaskPart`](crate::mask::ReaderMaskPart) tile.
///
/// A single-tile mask uses the direct `shading_reads` fast path. A multi-tile
/// mask shares one logical lattice through [`multipart_lattice_read_samples`]
/// with outer edges opened and interior boundaries split by half-open
/// `owned` bounds so every pixel writes `masks.r` once with zero bilinear seams.
pub(crate) fn expand_reader_alpha_mask(
    reader_mask: &[crate::mask::ReaderMaskPart],
    role: &crate::ContextPlane,
    to_device: Affine,
    frozen: &FrozenSources,
    missing_glass: usize,
    missing_origin: [i32; 2],
) -> Result<(Vec<crate::ContextPlane>, crate::context_gpu::Shaded), ResolveError> {
    let missing = || ResolveError::MissingNested {
        glass: missing_glass,
        px: missing_origin[0],
        py: missing_origin[1],
    };
    if reader_mask.is_empty() {
        return Err(missing());
    }
    if let [part] = reader_mask {
        let (mask_view, mask_size) = frozen
            .masks
            .get(&part.mask.handle.id())
            .ok_or_else(missing)?;
        let mask_plane = reader_mask_plane(role, part.bounds);
        let mut shaded = crate::context_gpu::ContextPrimitive::shading_reads(
            std::slice::from_ref(&mask_plane),
            to_device,
            &[Some((mask_view.read(), *mask_size))],
        );
        return Ok((vec![mask_plane], vec![shaded.pop().flatten()]));
    }
    expand_multipart_reader_alpha_mask(reader_mask, role, to_device, frozen, missing)
}

fn expand_multipart_reader_alpha_mask(
    reader_mask: &[crate::mask::ReaderMaskPart],
    role: &crate::ContextPlane,
    to_device: Affine,
    frozen: &FrozenSources,
    missing: impl Fn() -> ResolveError,
) -> Result<(Vec<crate::ContextPlane>, crate::context_gpu::Shaded), ResolveError> {
    let (full_x0, full_y0, full_x1, full_y1, full_bounds) = reader_mask.iter().fold(
        (i64::MAX, i64::MAX, i64::MIN, i64::MIN, None::<Rectangle>),
        |(x0, y0, x1, y1, bounds), part| {
            (
                x0.min(part.storage.x0),
                y0.min(part.storage.y0),
                x1.max(part.storage.x1),
                y1.max(part.storage.y1),
                Some(bounds.map_or(part.bounds, |acc| acc.union(&part.bounds))),
            )
        },
    );
    let full_bounds = full_bounds.ok_or_else(&missing)?;
    let to_tile = |rect: crate::effect::TexelRect| -> Result<Tile, ResolveError> {
        let err = |_| invalid_picture(Tile::new(0, 0, 0, 0), 0);
        Ok(Tile::new(
            i32::try_from(rect.x0).map_err(err)?,
            i32::try_from(rect.y0).map_err(err)?,
            i32::try_from(rect.x1).map_err(err)?,
            i32::try_from(rect.y1).map_err(err)?,
        ))
    };
    let full_tile = to_tile(crate::effect::TexelRect::new(
        full_x0, full_y0, full_x1, full_y1,
    ))?;
    let semantic = size(full_tile)?;
    let role_plane = reader_mask_plane(role, full_bounds);

    let open = |edge: i32, outer: i32, unbounded: i32| if edge == outer { unbounded } else { edge };
    let mut parts = Vec::with_capacity(reader_mask.len());
    for part in reader_mask {
        let (mask_view, _) = frozen
            .masks
            .get(&part.mask.handle.id())
            .ok_or_else(&missing)?;
        let storage = to_tile(part.storage)?;
        let owned_raw = to_tile(part.owned.unwrap_or(part.storage))?;
        let owned = Tile::new(
            open(owned_raw.x0, full_tile.x0, i32::MIN),
            open(owned_raw.y0, full_tile.y0, i32::MIN),
            open(owned_raw.x1, full_tile.x1, i32::MAX),
            open(owned_raw.y1, full_tile.y1, i32::MAX),
        );
        parts.push((mask_view.read(), storage, owned));
    }

    let texel_to_local =
        crate::read::Map64::translate(f64::from(full_bounds.x), f64::from(full_bounds.y))
            .then_after(crate::read::Map64::scale(
                f64::from(full_bounds.width) / f64::from(semantic.width),
                f64::from(full_bounds.height) / f64::from(semantic.height),
            ))
            .then_after(crate::read::Map64::translate(
                -f64::from(full_tile.x0),
                -f64::from(full_tile.y0),
            ));
    let lattice_to_target = crate::read::Map64::from_affine(to_device)
        .then_after(crate::read::Map64::from_plane(role_plane.transform))
        .then_after(texel_to_local);
    let derived = crate::context_gpu::canonical_role_params(&role_plane, to_device, semantic);
    let (family, samples) = crate::context_gpu::multipart_lattice_read_samples(
        parts,
        full_tile,
        lattice_to_target,
        &role_plane,
        to_device,
        derived.as_ref(),
    )
    .ok_or_else(|| invalid_picture(full_tile, 0))?;
    let planes = samples
        .iter()
        .map(|_| {
            let mut plane = role_plane.clone();
            plane.sample_family = family;
            plane
        })
        .collect();
    Ok((planes, samples))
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

impl CachedPictureBytes for Picture {
    fn resident_bytes(&self) -> u64 {
        let stored_bytes = |stored: &StoredPicture| -> u64 {
            stored.parts.iter().fold(0_u64, |acc, part| {
                acc.saturating_add(part.storage.rgba8_bytes().unwrap_or(0))
            })
        };
        stored_bytes(&self.stored).saturating_add(self.post.iter().fold(0_u64, |acc, post| {
            acc.saturating_add(stored_bytes(&post.stored))
        }))
    }
}

fn region(scene: &RunScene, node: &super::PlanNode) -> Result<Tile, ResolveError> {
    scene.glasses[node.glass]
        .inputs
        .iter()
        .copied()
        .reduce(Tile::union)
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

fn target_uninitialized(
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
    Ok(crate::stored_view::StoredView::create(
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
    ))
}

fn clear_target_view(gpu: &crate::record::GpuContext, view: &wgpu::TextureView) {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("clear named glass reader lattice"),
        });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear named glass reader lattice"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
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
    gpu.queue.submit(Some(encoder.finish()));
}

pub(crate) fn target(
    store: &WgpuCacheStore,
    region: Tile,
) -> Result<crate::stored_view::StoredView, ResolveError> {
    let view = target_uninitialized(store, region)?;
    clear_target_view(store.gpu(), view.render());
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
    let pending = bounded_windows(store, region)?;
    let device = &store.gpu().device;
    refine_filter_windows(
        pending,
        region,
        source,
        job,
        |size| store.fits(size),
        |src, window| crate::effect::gpu::FilterPipelines::required_inputs_fit(src, window, device),
    )
}

fn refine_filter_windows(
    mut pending: Vec<(Tile, Tile)>,
    region: Tile,
    source: TexelRect,
    job: &crate::effect::FilterJob,
    fits_size: impl Fn(Size<u32>) -> bool,
    inputs_fit: impl Fn(TexelRect, &crate::effect::FilterJob) -> bool,
) -> Result<Vec<(Tile, Tile)>, ResolveError> {
    let window_fits = |storage: Tile| -> Result<bool, ResolveError> {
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
        Ok((needed.x0 >= needed.x1 || needed.y0 >= needed.y1)
            || (inputs_fit(source, &window)
                && rect_size(job.in_source(needed)).is_some_and(&fits_size)))
    };
    let mut output = Vec::with_capacity(pending.len());
    while let Some((_, owned)) = pending.pop() {
        let storage = storage_window(region, owned);
        if window_fits(storage)? {
            output.push((storage, owned));
            continue;
        }

        let width = i64::from(owned.x1) - i64::from(owned.x0);
        let height = i64::from(owned.y1) - i64::from(owned.y0);
        if width <= 1 && height <= 1 {
            output.push((storage, owned));
            continue;
        }
        // Before bisecting, check whether even a minimal 1×1 output texel at
        // the centre of `owned` already exceeds the fit limits. If so, further
        // subdivision cannot fit on GPU and would explode into width×height 1×1
        // tiles; emit this coarse window directly for streaming instead.
        let cx = owned.x0 + i32::try_from(width / 2).unwrap_or(0);
        let cy = owned.y0 + i32::try_from(height / 2).unwrap_or(0);
        let unit_storage = storage_window(region, Tile::new(cx, cy, cx + 1, cy + 1));
        if !window_fits(unit_storage)? {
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
        let view = target_uninitialized(store, storage)?;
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
    plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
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
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<(), ResolveError> {
    let view = &prefix.view;
    let plane = device_cover(run.root.clone(), region, to_device)?;
    let shaded = vec![crate::context_gpu::lattice_read_sample(
        &view.read(),
        prefix_region(prefix)?,
    )];
    let ops = [RunOp::Over];
    let groups = [None];
    crate::context_gpu::render_retained_planes(
        store.gpu(),
        &RetainedOptions {
            planes: std::slice::from_ref(&plane),
            to_device,
            painting_order: None,
            marker: None,
            ops: &ops,
            groups: &groups,
            shaded: &shaded,
            clear_target: true,
            clear: [0.0; 4],
            region,
            grid: [region.x0, region.y0],
        },
        output,
        budget,
    );
    Ok(())
}

/// The cut of a named source's cover: the source's own quad `content`
/// through `map`. A source seen through perspective that crosses the eye's
/// plane is cut there twice over: once by the quad's near clip and once by
/// the read's own near cut (`read_cut`, the visible-area edge the shader
/// takes as coverage). Both are the same edge, so the polygon's near edge is
/// pushed out along the quad's sides past everything the cover can draw
/// (`reach`, in the polygon's space): the read alone applies the visibility,
/// once. Without a near clip, or without a read cut, the quad is the cut.
fn source_cover_clip(
    map: iced_animate::transform::Homography,
    content: Rectangle,
    reach: Option<Rectangle>,
    read_cut: bool,
) -> Option<crate::clip::ClipPolygon> {
    let quad = || crate::clip::ClipPolygon::mapped_rect(map, content);
    let Some(reach) = reach.filter(|_| read_cut) else {
        return quad();
    };
    let rows = map.to_array().map(f64::from);
    let corners = [
        (content.x, content.y),
        (content.x + content.width, content.y),
        (content.x + content.width, content.y + content.height),
        (content.x, content.y + content.height),
    ]
    .map(|(x, y)| {
        let (x, y) = (f64::from(x), f64::from(y));
        [
            rows[0] * x + rows[1] * y + rows[2],
            rows[3] * x + rows[4] * y + rows[5],
            rows[6] * x + rows[7] * y + rows[8],
        ]
    });
    let clipped = iced_animate::transform::clip_near_edges(&corners);
    let count = clipped.len();
    let Some(cut) = clipped.iter().position(|(_, edge)| edge.is_none()) else {
        return quad();
    };
    if count < 3 {
        return quad();
    }
    let mut points: Vec<(f64, f64)> = clipped
        .iter()
        .map(|([x, y, w], _)| (x / w, y / w))
        .collect();
    // The cut runs from `start` to `end`; `before` precedes `start` and
    // `after` follows `end` along the quad's sides.
    let (start, end) = (cut, (cut + 1) % count);
    let (before, after) = ((cut + count - 1) % count, (cut + 2) % count);
    let centre = (
        f64::from(reach.x) + f64::from(reach.width) * 0.5,
        f64::from(reach.y) + f64::from(reach.height) * 0.5,
    );
    let distance = |(x, y): (f64, f64)| (x - centre.0).hypot(y - centre.1);
    let far = 4.0
        * (f64::from(reach.width).hypot(f64::from(reach.height))
            + distance(points[start]).max(distance(points[end]))
            + 1.0);
    let push = |from: (f64, f64), to: (f64, f64)| {
        let (dx, dy) = (to.0 - from.0, to.1 - from.1);
        let length = dx.hypot(dy);
        (length > 0.0 && length.is_finite())
            .then(|| (to.0 + dx / length * far, to.1 + dy / length * far))
    };
    let (Some(pushed_a), Some(pushed_b)) = (
        push(points[before], points[start]),
        push(points[after], points[end]),
    ) else {
        return quad();
    };
    points[start] = pushed_a;
    points[end] = pushed_b;
    // The quad's sides diverge towards the eye's plane; should they not
    // (the pushed polygon is not convex), keep the quad.
    let turn = |i: usize| {
        let (from, at, to) = (points[i], points[(i + 1) % count], points[(i + 2) % count]);
        (at.0 - from.0) * (to.1 - at.1) - (at.1 - from.1) * (to.0 - at.0)
    };
    let first = turn(0).signum();
    if (0..count).any(|i| turn(i).signum() != first) {
        return quad();
    }
    let points: Vec<Point> = points
        .into_iter()
        .map(|(x, y)| Point::new(x as f32, y as f32))
        .collect();
    crate::clip::ClipPolygon::new(&points)
}

#[allow(
    clippy::too_many_arguments,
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
    budget: &mut iced_animate::transform::scene::Budget,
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
        // A minified read samples the source's pooled mip window (resolved
        // when the run was drawn), as the software path and ordinary planes do.
        let source = super::named_sampling_plane(part)?;
        let (view, source_size) = frozen
            .views
            .get(&source.cache.id())
            .cloned()
            .ok_or_else(|| invalid_picture(region, 0))?;
        if source_size != part.mip.as_ref().map_or(part.size, |mip| mip.size) {
            return Err(invalid_picture(region, 0));
        }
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
        cover.support = Some(crate::glass_graph::FLAT_SUPPORT);
        // The cover spans the grown region, and a sample read through it
        // clamps to the source's edge texels; past the source's own quad
        // (its clip, or its whole grid turned with it) B is transparent, so
        // the cover is cut there as the software path draws the source.
        let read_cut = crate::context_gpu::canonical_role_params(&source, to_device, source_size)
            .is_some_and(|params| params.w[3] > 0.0);
        cover.clip = source_cover_clip(
            source.transform.flatten(),
            source.content,
            from_device.map_bounds(Rectangle::new(Point::new(x, y), Size::new(width, height))),
            read_cut,
        );
        geometry.push(cover);
        sources.push(source);
        views.push(Some((view.read(), source_size)));
    }
    let samples = crate::context_gpu::ContextPrimitive::shading_reads(&sources, to_device, &views);
    let ops = vec![
        RunOp::Replace {
            opacity: 1.0,
            blend: iced_animate::compositing::BlendMode::Normal,
        };
        geometry.len()
    ];
    let groups = vec![None; geometry.len()];
    let stored = render_stored_picture(store, region, |tile, output| {
        crate::context_gpu::render_retained_planes(
            store.gpu(),
            &RetainedOptions {
                planes: &geometry,
                to_device,
                painting_order: None,
                marker: None,
                ops: &ops,
                groups: &groups,
                shaded: &samples,
                clear_target: true,
                clear: [0.0; 4],
                region: tile,
                grid: [tile.x0, tile.y0],
            },
            output,
            budget,
        );
        Ok(())
    })?;
    Ok(Picture {
        stored,
        post: Vec::new(),
    })
}

#[allow(clippy::too_many_lines)]
fn prepared_backdrop(
    store: &WgpuCacheStore,
    published: &crate::glass_graph::PublishedGlass,
    reader: &crate::ContextPlane,
    destination: Tile,
    to_device: Affine,
    frozen: &FrozenSources,
    budget: &mut iced_animate::transform::scene::Budget,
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
        let cover = device_cover(reader.cache.clone(), destination, to_device)?;
        let inputs = sampling_parts(&parts, region);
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
        let ops = vec![
            RunOp::Replace {
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
            };
            planes.len()
        ];
        let groups = vec![None; planes.len()];
        render_stored_picture(store, destination, |tile, output| {
            crate::context_gpu::render_retained_planes(
                store.gpu(),
                &RetainedOptions {
                    planes: &planes,
                    to_device,
                    painting_order: None,
                    marker: None,
                    ops: &ops,
                    groups: &groups,
                    shaded: &samples,
                    clear_target: true,
                    clear: [0.0; 4],
                    region: tile,
                    grid: [tile.x0, tile.y0],
                },
                output,
                budget,
            );
            Ok(())
        })?
    };
    Ok(Picture {
        stored,
        post: Vec::new(),
    })
}

fn transparent_backdrop(store: &WgpuCacheStore, region: Tile) -> Result<Picture, ResolveError> {
    Ok(Picture {
        stored: render_stored_picture(store, region, |_, output| {
            clear_target_view(store.gpu(), output);
            Ok(())
        })?,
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
    budget: &mut iced_animate::transform::scene::Budget,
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
                crate::glass_graph::GroupMode::FilteredGroup
                    | crate::glass_graph::GroupMode::MaskedFilteredGroup
                    | crate::glass_graph::GroupMode::NamedFilteredGroup
            ) || group.role != crate::glass_graph::GroupRole::Picture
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
        crate::context_gpu::ContextPrimitive::shading_reads(&prepared.planes, to_device, &views);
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
            crate::glass_graph::GroupMode::FilteredGroup
                | crate::glass_graph::GroupMode::MaskedFilteredGroup
                | crate::glass_graph::GroupMode::NamedFilteredGroup
        ) && group.role == crate::glass_graph::GroupRole::Picture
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
        if group.role != crate::glass_graph::GroupRole::Reader {
            expanded_planes.push(prepared.planes[plane].clone());
            expanded_roles.push(role.clone());
            samples.push(canonical[plane].clone());
            continue;
        }
        if group.mode == crate::glass_graph::GroupMode::MaskedFilteredGroup {
            let glass = run.elements[role.original].plane.glass.as_ref().ok_or(
                ResolveError::MissingNested {
                    glass: group.identity,
                    px: region.x0,
                    py: region.y0,
                },
            )?;
            let reader_mask = glass
                .post_filter
                .as_ref()
                .map(|filter| filter.reader_mask.as_slice())
                .unwrap_or_default();
            let (mask_planes, mask_samples) = expand_reader_alpha_mask(
                reader_mask,
                &prepared.planes[plane],
                to_device,
                frozen,
                group.identity,
                [region.x0, region.y0],
            )?;
            for (mask_plane, mask_sample) in mask_planes.into_iter().zip(mask_samples) {
                expanded_planes.push(mask_plane);
                expanded_roles.push(role.clone());
                samples.push(mask_sample);
            }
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
    let pane_index = prepared
        .roles
        .iter()
        .position(|role| {
            role.group
                .as_ref()
                .is_some_and(|group| group.identity == dense && group.role == GroupRole::Reader)
        })
        .ok_or_else(|| invalid_picture(region, 0))?;
    let marker_plane = prepared.planes[pane_index].clone();
    let marker_painting = prepared.roles[pane_index].painting;
    let mut active_planes = Vec::with_capacity(prepared.planes.len() + 1);
    let mut active_painting = Vec::with_capacity(prepared.planes.len() + 1);
    let mut active_ops = Vec::with_capacity(prepared.planes.len() + 1);
    let mut active_groups = Vec::with_capacity(prepared.planes.len() + 1);
    let mut active_samples = Vec::with_capacity(prepared.planes.len() + 1);
    for (idx, plane) in prepared.planes.into_iter().enumerate() {
        let role = &prepared.roles[idx];
        if role
            .group
            .as_ref()
            .is_some_and(|group| group.identity == dense || node.excluded.contains(group.identity))
        {
            continue;
        }
        if samples[idx].is_none() {
            continue;
        }
        active_ops.push(plane.op);
        active_planes.push(plane);
        active_painting.push(role.painting);
        active_groups.push(role.group);
        active_samples.push(samples[idx].clone());
    }
    let marker_index = active_planes.len();
    active_planes.push(marker_plane);
    active_painting.push(marker_painting);
    active_ops.push(RunOp::Over);
    active_groups.push(None);
    active_samples.push(None);
    let stored = render_stored_picture(store, region, |tile, output| {
        initialise_from_prefix(store, run, to_device, prefix, tile, output, budget)?;
        crate::context_gpu::render_retained_planes(
            store.gpu(),
            &RetainedOptions {
                planes: &active_planes,
                to_device,
                painting_order: Some(&active_painting),
                marker: Some(marker_index),
                ops: &active_ops,
                groups: &active_groups,
                shaded: &active_samples,
                clear_target: false,
                clear: prefix.clear,
                region: tile,
                grid: [tile.x0, tile.y0],
            },
            output,
            budget,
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
        let view = store
            .filter_streamed_glass_picture(input.texels(), &job, |x, y| {
                windows
                    .iter()
                    .find(|(part, _)| part.region.contains(x, y))
                    .map_or([0; 4], |(part, cache)| part.sample(store, cache, x, y))
            })
            .ok_or_else(|| invalid_picture(storage, 0))?;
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
        GlassBackdrop::Prepared(_)
        | GlassBackdrop::NamedPrepared(_)
        | GlassBackdrop::NamedTransparent => {
            return Ok(backdrop.clone());
        }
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
    if let Some(mirror) = scene.glasses[dense].mirror_box {
        job = job.with_mirror(TexelRect::new(
            i64::from(mirror.x0) - i64::from(backdrop.stored.region.x0),
            i64::from(mirror.y0) - i64::from(backdrop.stored.region.y0),
            i64::from(mirror.x1) - i64::from(backdrop.stored.region.x0),
            i64::from(mirror.y1) - i64::from(backdrop.stored.region.y0),
        ));
    }
    if let Some(backdrop_part) = backdrop.stored.singular()
        && store.fits(source_size)
        && store.fits(job.size())
    {
        let view = store
            .filter_glass_picture(&backdrop_part.view.read(), source_size, &job)
            .ok_or_else(|| invalid_picture(pane, 0))?;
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
        {
            log::trace!(
                target: "iced_texture_cache::glass",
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
            store
                .filter_glass_picture_window(&assembled.view.read(), needed, &window)
                .ok_or_else(|| invalid_picture(storage, 0))?
        } else {
            if !empty_input {
                crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_fallbacks, 1);
            }
            store
                .filter_streamed_glass_picture(source, &window, |x, y| {
                    backdrop.stored.sample(
                        store,
                        &cached,
                        x.saturating_add(i64::from(backdrop.stored.region.x0)),
                        y.saturating_add(i64::from(backdrop.stored.region.y0)),
                    )
                })
                .ok_or_else(|| invalid_picture(storage, 0))?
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
    budget: &mut iced_animate::transform::scene::Budget,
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
        .map(|part| post_filter_part(store, filter, part, filtered, frozen, to_device, budget))
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "keep whole and streamed C with the same output job"
)]
fn post_filter_part(
    store: &Arc<WgpuCacheStore>,
    filter: &crate::glass_graph::GroupFilter,
    part: &crate::glass_graph::GroupFilterPart,
    filtered: &Picture,
    frozen: &FrozenSources,
    to_device: Affine,
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<PostPicture, ResolveError> {
    use crate::glass_graph::{Group, GroupMode, GroupRole};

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
    let views: Vec<_> = planes
        .iter()
        .map(|plane| {
            frozen
                .views
                .get(&plane.cache.id())
                .map(|(view, size)| (view.read(), *size))
        })
        .collect();
    let mut samples =
        crate::context_gpu::ContextPrimitive::shading_reads(&planes, to_store, &views);
    let local_to_global = crate::read::Map64::from_affine(to_device)
        .then_after(crate::read::Map64::from_plane(filter.local_to_run));
    let global_f_to_c = crate::read::Map64::from_affine(to_store).then_after(
        local_to_global
            .inverse()
            .ok_or_else(|| invalid_picture(region, 0))?,
    );
    let canonical = samples.first().cloned().flatten();
    let parts = sampling_parts(&filtered.stored.parts, filtered.stored.region);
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
    let painting = vec![0; planes.len()];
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
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
            })
        })
        .collect();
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
        let target = target_uninitialized(store, region)?;
        crate::context_gpu::render_retained_planes(
            store.gpu(),
            &RetainedOptions {
                planes: &planes,
                to_device: to_store,
                painting_order: Some(&painting),
                marker: None,
                ops: &ops,
                groups: &groups,
                shaded: &samples,
                clear_target: true,
                clear: [0.0; 4],
                region,
                grid: [0, 0],
            },
            target.render(),
            budget,
        );
        let mut parts = Vec::with_capacity(output_windows.len());
        for &(storage, owned) in &output_windows {
            let window = output_job(storage)?;
            let gpu_mask = match window.alpha_mask() {
                Some(mask) => {
                    let (view, mask_size) = frozen
                        .masks
                        .get(&mask.handle.id())
                        .ok_or_else(|| invalid_picture(storage, 0))?;
                    Some(crate::effect::gpu::GpuAlphaMask {
                        view: view.render(),
                        size: *mask_size,
                        origin: mask.origin,
                    })
                }
                None => None,
            };
            parts.push(stored_part(
                store,
                store
                    .filter_glass_picture_masked(&target.read(), source_size, &window, gpu_mask)
                    .ok_or_else(|| invalid_picture(storage, 0))?,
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
        let budget_cell = std::cell::RefCell::new(*budget);
        let side = crate::effect::gpu::side_limit(&store.gpu().device).clamp(1, 256);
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
                    let target = target_uninitialized(store, tile)?;
                    crate::context_gpu::render_retained_planes(
                        store.gpu(),
                        &RetainedOptions {
                            planes: &planes,
                            to_device: to_store,
                            painting_order: Some(&painting),
                            marker: None,
                            ops: &ops,
                            groups: &groups,
                            shaded: &samples,
                            clear_target: true,
                            clear: [0.0; 4],
                            region: tile,
                            grid: [tile.x0, tile.y0],
                        },
                        target.render(),
                        &mut budget_cell.borrow_mut(),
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
            let gpu_mask = match window.alpha_mask() {
                Some(mask) => {
                    let (view, mask_size) = frozen
                        .masks
                        .get(&mask.handle.id())
                        .ok_or_else(|| invalid_picture(storage, 0))?;
                    Some(crate::effect::gpu::GpuAlphaMask {
                        view: view.render(),
                        size: *mask_size,
                        origin: mask.origin,
                    })
                }
                None => None,
            };
            parts.push(stored_part(
                store,
                store
                    .filter_streamed_glass_picture_masked(
                        TexelRect::new(0, 0, i64::from(x1), i64::from(y1)),
                        &window,
                        gpu_mask,
                        load,
                    )
                    .ok_or_else(|| invalid_picture(storage, 0))?,
                storage,
                owned,
            )?);
        }
        *budget = budget_cell.into_inner();
        if let Some(error) = failure.into_inner() {
            return Err(error);
        }
        StoredPicture::new(parts, output_region)?
    };
    Ok(PostPicture { stored })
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
    let scene = prepare_scene(run, to_device, prefix_region(prefix)?, frozen)
        .map_err(|failure| failure.error)?;
    let mut budget = iced_animate::transform::scene::Budget::default();
    evaluate_run_with_named_keys(
        store,
        cache,
        frame,
        run,
        &scene,
        to_device,
        Some(prefix),
        frozen,
        &keys,
        &mut budget,
    )
    .map_err(|failure| failure.error)
}

/// Prepares a deferred run's glass planes against the whole target
/// `target` (where the window prefix exists).
pub(crate) fn prepare_scene(
    run: &Run,
    to_device: Affine,
    target: Tile,
    frozen: &FrozenSources,
) -> Result<RunScene, ReaderFailure> {
    let _span = crate::timing::cpu_span("GPU glass evaluate prepare scene");
    prepare_run_scene_attributed(run, to_device, target, |id| frozen.scales.get(&id).copied())
}

/// Evaluates every filtered backdrop of a prepared deferred run, in plan
/// order. `prefix` covers at least [`super::root_input_region`].
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "keep the run's evaluation in plan order"
)]
pub(crate) fn evaluate_run_with_named_keys(
    store: &Arc<WgpuCacheStore>,
    cache: &mut RunCache<Picture>,
    frame: u64,
    run: &Run,
    scene: &RunScene,
    to_device: Affine,
    prefix: Option<&RootPrefix>,
    frozen: &FrozenSources,
    named_keys: &named_cache::Keys,
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<Vec<(crate::TextureCacheId, Picture, u64)>, ReaderFailure> {
    let traced = |stage: &str, error: ResolveError| {
        log::trace!(target: "iced_texture_cache::glass", "GPU glass run failed at {stage}: {error}");
        error
    };
    let plan = Plan::build(scene);
    log::trace!(
        target: "iced_texture_cache::glass",
        "GPU glass run: elements={} glasses={}",
        run.elements.len(),
        scene.glasses.len(),
    );
    let root = run.root.id();
    for &index in &plan.order {
        let node = &plan.nodes[index];
        let cached = {
            let _span = crate::timing::cpu_span("GPU glass evaluate cache lookup");
            cache.get(root, scene, node, frame).is_some()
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
        let requested = region(scene, node).map_err(|error| error.for_reader(payload.identity))?;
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
                            named_backdrop(
                                store, run, scene, node.glass, input, to_device, frozen, budget,
                            )
                        })
                        .collect::<Result<_, _>>()
                        .map_err(|error| traced("named_backdrop", error))?,
                    GlassBackdrop::NamedPrepared(published)
                    | GlassBackdrop::Prepared(published) => vec![
                        prepared_backdrop(
                            store,
                            published,
                            &payload.reader,
                            requested,
                            to_device,
                            frozen,
                            budget,
                        )
                        .map_err(|error| traced("prepared_backdrop", error))?,
                    ],
                    GlassBackdrop::NamedTransparent => vec![
                        transparent_backdrop(store, requested)
                            .map_err(|error| traced("transparent_backdrop", error))?,
                    ],
                    GlassBackdrop::Root => scene.glasses[node.glass]
                        .inputs
                        .iter()
                        .map(|&input| {
                            let prefix = prefix.ok_or_else(|| invalid_picture(input, 0))?;
                            root_backdrop(
                                store, cache, run, scene, &plan, node.glass, node, to_device,
                                prefix, frozen, input, budget,
                            )
                        })
                        .collect::<Result<_, _>>()
                        .map_err(|error| traced("root_backdrop", error))?,
                }
            };
            let filtered = {
                let _span = crate::timing::cpu_span("GPU glass evaluate filter");
                filter(store, run, scene, node.glass, &backdrops, frozen, to_device)
            }
            .map_err(|error| traced("filter", error))?;
            if !matches!(
                payload.backdrop,
                GlassBackdrop::Prepared(_)
                    | GlassBackdrop::NamedPrepared(_)
                    | GlassBackdrop::NamedTransparent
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
            post_filter(
                store, run, scene, node.glass, &filtered, frozen, to_device, budget,
            )
        }
        .map_err(|error| traced("post_filter", error))?;
        let _span = crate::timing::cpu_span("GPU glass evaluate cache insert");
        cache.insert(root, scene, node, filtered, frame);
    }

    let mut pictures = Vec::with_capacity(scene.glasses.len());
    for (dense, glass) in scene.glasses.iter().enumerate() {
        let picture = cache
            .picture(root, scene, &plan.nodes[plan.roots[dense]])
            .cloned()
            .ok_or_else(|| {
                ResolveError::MissingNested {
                    glass: dense,
                    px: 0,
                    py: 0,
                }
                .for_reader(glass.identity)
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

    #[test]
    fn bounded_filter_windows_does_not_explode_to_1x1_when_unit_exceeds_limit() {
        use iced_animate::filter::FilterList;
        let frost = crate::Frost {
            radius: 32.0,
            corners: iced_animate::Corners::ZERO,
            filter: FilterList::none(),
        };
        let plan = crate::effect::FrostPlan::resolve(&frost, 1.0).expect("valid blur");
        let region = Tile::new(0, 0, 128, 128);
        let source = TexelRect::new(0, 0, 128, 128);
        let job = plan.job_over(region.texels(), 1.0, (0, 0));
        // Simulate a tight side limit smaller than even a 1×1 output texel's
        // blur reach so no 1×1 subdivision could ever fit on the GPU.
        let tight_limit = 16_u32;
        let coarse = vec![(region, region)];
        let windows = refine_filter_windows(
            coarse.clone(),
            region,
            source,
            &job,
            |size| size.width <= tight_limit && size.height <= tight_limit,
            |_src, _window| false,
        )
        .expect("refinement succeeds");
        assert_eq!(
            windows, coarse,
            "when even a 1×1 output exceeds side_limit, emit the coarse window for streaming \
             instead of bisecting into 16,384 1×1 tiles"
        );
    }
}
