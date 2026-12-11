//! WGPU backend for the unified O(N) paint-order glass evaluator (`GpuBackend`).
//!
//! Evaluates plain batches, glass panes, 3D blocks, and CSS isolation scopes in
//! one linear paint-order pass directly onto the running GPU target while
//! preserving swapchain `COPY_SRC`-only safety, multipart >8192 px streaming,
//! cross-run immutable named-`F` sharing (`named_cache`), and all diagnostic
//! counters.

use std::collections::HashMap;
use std::sync::Arc;

use crate::effect::TexelRect;
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size, Vector};
use iced_wgpu::wgpu;

use super::eval::{self, GlassBackend, PostFilterSetup, PreparedGlass, PreparedRebase};
use super::{
    CachedPictureBytes, GlassBackdrop, GlassPicture, GlassPicturePart, Group, GroupMode,
    GroupPlane, GroupRole, PreparedGroups, PublishedGlass, ResolveError, Run, RunOp, Tile,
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
    /// One native mip owner for the complete logical F/G lattice.
    pub(crate) sampling: crate::snapshot::Sampling,
}

impl StoredPicture {
    fn new(parts: Vec<StoredPart>, region: Tile) -> Result<Self, ResolveError> {
        let logical = region.size()?;
        let windows = parts
            .iter()
            .map(|part| {
                let origin = (
                    part.storage.x0.checked_sub(region.x0)?,
                    part.storage.y0.checked_sub(region.y0)?,
                );
                Some((part.cache.clone(), origin, part.storage.size().ok()?))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid_picture(region, 0))?;
        let sampling = crate::snapshot::Sampling::filtered(logical, windows)
            .ok_or_else(|| invalid_picture(region, 0))?;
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
        let Some((index, part)) = self
            .parts
            .iter()
            .enumerate()
            .find(|(_, part)| part.owned.contains(x, y))
        else {
            return [0; 4];
        };
        if let Some(pixel) = cached.borrow_mut().sample(index, part, x, y) {
            return pixel;
        }
        let Ok(width) = usize::try_from(part.storage.x1 - part.storage.x0) else {
            return [0; 4];
        };
        let Ok(part_size) = part.storage.size() else {
            return [0; 4];
        };
        let Some(bytes) = usize::try_from(part_size.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(part_size.height).ok()?))
            .and_then(|n| n.checked_mul(4))
        else {
            return [0; 4];
        };
        cached.borrow_mut().prepare(bytes);
        crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_host_readbacks, 1);
        let rgba = crate::renderer::read_back(store.gpu(), part.view.render(), part_size);
        cached.borrow_mut().insert(ReadbackPart {
            index,
            width,
            bytes,
            rgba,
            last_used: 0,
        });
        let _ = cached.borrow_mut().sample(index, part, x, y);
        cached
            .borrow()
            .part(index)
            .and_then(|cached| cached.pixel(part, x, y))
            .unwrap_or([0; 4])
    }
}

fn sample_rgba_bytes(rgba: &[u8], origin: Tile, width: usize, x: i64, y: i64) -> Option<[u8; 4]> {
    let at = usize::try_from(y - i64::from(origin.y0))
        .ok()
        .and_then(|row| row.checked_mul(width))
        .and_then(|at| {
            usize::try_from(x - i64::from(origin.x0))
                .ok()?
                .checked_add(at)
        })
        .and_then(|at| at.checked_mul(4))?;
    rgba.get(at..at.saturating_add(4))?.try_into().ok()
}

/// Per-filter-evaluation retained immutable source-part cap.
const READBACK_CACHE_ENTRY_LIMIT: usize = 8;
/// Nominal resident RGBA bytes for the streamed fallback.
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

    fn prepare(&mut self, bytes: usize) {
        let budget = READBACK_CACHE_BYTE_LIMIT.max(bytes);
        while !self.parts.is_empty()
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

struct ReadbackPart {
    index: usize,
    width: usize,
    bytes: usize,
    rgba: Vec<u8>,
    last_used: u64,
}

impl ReadbackPart {
    fn pixel(&self, part: &StoredPart, x: i64, y: i64) -> Option<[u8; 4]> {
        sample_rgba_bytes(&self.rgba, part.storage, self.width, x, y)
    }
}

fn stored_part(
    store: &WgpuCacheStore,
    view: crate::stored_view::StoredView,
    storage: Tile,
    owned: Tile,
) -> Result<StoredPart, ResolveError> {
    let cache = crate::TextureCache::new();
    let logical = storage.size()?;
    if !store.store_glass_view(&cache, view.clone(), logical) {
        return Err(invalid_picture(storage, 0));
    }
    Ok(StoredPart {
        cache,
        view,
        storage,
        owned,
    })
}

/// How one retained graph lattice is placed for its final read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RetainedMap {
    /// `F` already uses the global reader/run lattice recorded in
    /// `StoredPicture::region`.
    GlobalF,
    /// Post-`C` `G` is a local output store; its authored output role supplies
    /// placement, while the complete semantic `G` size supplies scale.
    RoleG,
}

/// Pushes every owned edge lying on the picture's outer boundary out without
/// bound so splitting a picture never changes clamping past its edge.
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

fn multipart_role(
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
    let semantic = stored.region.size()?;
    let semantic_read = match (placement, role.warp) {
        (RetainedMap::RoleG, None) => Some(
            crate::context_gpu::semantic_role_read(role, to_device, semantic)
                .ok_or_else(|| invalid_picture(stored.region, 0))?,
        ),
        _ => None,
    };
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
    let (family, mut samples) = crate::context_gpu::multipart_lattice_read_samples(
        parts,
        stored.region,
        lattice_to_target,
        role,
        to_device,
        canonical.or(derived.as_ref()),
    )
    .ok_or_else(|| invalid_picture(stored.region, 0))?;
    if let Some(read) = semantic_read {
        for (_, params) in samples.iter_mut().flatten() {
            params.set_source_read(read);
        }
    }
    let planes = (0..samples.len())
        .map(|_| {
            let mut plane = role.clone();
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
    /// Post-`C` CSS filter outputs `G` retained beside `F` in the cache entry.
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

fn rgba_texture_desc(
    label: &'static str,
    dim: Size<u32>,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: dim.width,
            height: dim.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::CACHE_FORMAT,
        usage,
        view_formats: &[],
    }
}

fn target_uninitialized(
    store: &WgpuCacheStore,
    region: Tile,
) -> Result<crate::stored_view::StoredView, ResolveError> {
    let dim = region.size()?;
    if !store.fits(dim) {
        return Err(ResolveError::Allocation {
            region,
            bytes: region.rgba8_bytes().unwrap_or(0) as usize,
        });
    }
    let desc = rgba_texture_desc(
        "named glass reader lattice",
        dim,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
    );
    Ok(crate::stored_view::StoredView::create(
        &store.gpu().device,
        &desc,
    ))
}

fn clear_target_view(gpu: &crate::record::GpuContext, view: &wgpu::TextureView) {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("clear named glass reader lattice"),
        });
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
    }));
    gpu.queue.submit(Some(encoder.finish()));
}

#[cfg(test)]
pub(crate) fn target(
    store: &WgpuCacheStore,
    region: Tile,
) -> Result<crate::stored_view::StoredView, ResolveError> {
    let view = target_uninitialized(store, region)?;
    clear_target_view(store.gpu(), view.render());
    Ok(view)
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

/// `region` as row-major bounded storage windows.
fn bounded_windows(
    store: &WgpuCacheStore,
    region: Tile,
) -> Result<Vec<(Tile, Tile)>, ResolveError> {
    let physical = i64::from(store.gpu().device.limits().max_texture_dimension_2d);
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
    let core = side
        .checked_sub(2 * i64::from(FILTER_WINDOW_HALO))
        .filter(|&s| s > 0)
        .ok_or(ResolveError::Allocation { region, bytes: 0 })?;
    let mut out = Vec::new();
    let mut y = i64::from(region.y0);
    while y < i64::from(region.y1) {
        let y1 = y.saturating_add(core).min(i64::from(region.y1));
        let mut x = i64::from(region.x0);
        while x < i64::from(region.x1) {
            let x1 = x.saturating_add(core).min(i64::from(region.x1));
            let owned = Tile::from_texels(TexelRect::new(x, y, x1, y1))
                .ok_or_else(|| invalid_picture(region, 0))?;
            out.push((storage_window(region, owned), owned));
            x = x1;
        }
        y = y1;
    }
    Ok(out)
}

fn rect_size(rect: TexelRect) -> Option<Size<u32>> {
    let width = u32::try_from(rect.x1.checked_sub(rect.x0)?).ok()?;
    let height = u32::try_from(rect.y1.checked_sub(rect.y0)?).ok()?;
    (width > 0 && height > 0).then_some(Size::new(width, height))
}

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
        |dim| store.fits(dim),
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
        let window = job
            .output_window(storage.texels())
            .ok_or_else(|| invalid_picture(storage, 0))?;
        let needed = crate::effect::gpu::FilterPipelines::required_input(source, &window);
        Ok((needed.x0 >= needed.x1 || needed.y0 >= needed.y1)
            || (inputs_fit(source, &window)
                && rect_size(job.in_source(needed)).is_some_and(&fits_size)))
    };
    let mut output = Vec::with_capacity(pending.len());
    while let Some((_, owned)) = pending.pop() {
        let storage = storage_window(region, owned);
        let width = i64::from(owned.x1) - i64::from(owned.x0);
        let height = i64::from(owned.y1) - i64::from(owned.y0);
        if window_fits(storage)? || (width <= 1 && height <= 1) {
            output.push((storage, owned));
            continue;
        }
        let cx = owned.x0 + i32::try_from(width / 2).unwrap_or(0);
        let cy = owned.y0 + i32::try_from(height / 2).unwrap_or(0);
        if !window_fits(storage_window(region, Tile::new(cx, cy, cx + 1, cy + 1)))? {
            output.push((storage, owned));
            continue;
        }
        let halves = if width >= height && width > 1 {
            let mid = owned.x0 + i32::try_from(width / 2).unwrap_or(1);
            [
                Tile::new(owned.x0, owned.y0, mid, owned.y1),
                Tile::new(mid, owned.y0, owned.x1, owned.y1),
            ]
        } else {
            let mid = owned.y0 + i32::try_from(height / 2).unwrap_or(1);
            [
                Tile::new(owned.x0, owned.y0, owned.x1, mid),
                Tile::new(owned.x0, mid, owned.x1, owned.y1),
            ]
        };
        for sub in halves {
            pending.push((storage_window(region, sub), sub));
        }
    }
    output.sort_by_key(|(_, owned)| (owned.y0, owned.x0));
    Ok(output)
}

struct AssembledFilterInput {
    _cache: crate::TextureCache,
    view: crate::stored_view::StoredView,
}

fn owned_tiles_cover(owned_parts: impl Iterator<Item = Tile>, region: Tile) -> bool {
    let owned_parts: Vec<_> = owned_parts.collect();
    let mut ys = vec![region.y0, region.y1];
    for owned in &owned_parts {
        let (y0, y1) = (owned.y0.max(region.y0), owned.y1.min(region.y1));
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
    let dim = rect_size(source_local).ok_or_else(|| invalid_picture(picture.region, 0))?;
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
    let input = Tile::from_grid([origin_x, origin_y], dim)?;
    let finite = input.intersect(picture.region);
    if let Some(finite) = finite
        && !owned_tiles_cover(picture.parts.iter().map(|p| p.owned), finite)
    {
        return Err(invalid_picture(finite, 0));
    }
    let cache = crate::TextureCache::new();
    let mut contributors = 0usize;
    if let Some(finite) = finite {
        for part in picture.parts.iter() {
            let Some(owned) = part.owned.intersect(finite) else {
                continue;
            };
            let clip = [
                u32::try_from(owned.x0.saturating_sub(input.x0))
                    .map_err(|_| invalid_picture(input, 0))?,
                u32::try_from(owned.y0.saturating_sub(input.y0))
                    .map_err(|_| invalid_picture(input, 0))?,
                owned.x0.abs_diff(owned.x1),
                owned.y0.abs_diff(owned.y1),
            ];
            if !store.snapshot_reduce_clipped(
                &part.cache,
                &cache,
                0,
                (
                    part.storage.x0.saturating_sub(input.x0),
                    part.storage.y0.saturating_sub(input.y0),
                ),
                dim,
                1.0,
                Some(clip),
            ) {
                return Err(invalid_picture(input, 0));
            }
            contributors = contributors.saturating_add(1);
        }
    }
    if contributors == 0 {
        let view = target_uninitialized(store, input)?;
        clear_target_view(store.gpu(), view.render());
        crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_assemblies, 1);
        return Ok(AssembledFilterInput {
            _cache: cache,
            view,
        });
    }
    let (view, actual) = store
        .stored_view_and_size(cache.id())
        .ok_or_else(|| invalid_picture(input, 0))?;
    if actual != dim {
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

#[allow(clippy::too_many_arguments)]
fn render_simple_planes(
    gpu: &crate::record::GpuContext,
    planes: &[crate::ContextPlane],
    samples: &crate::context_gpu::Shaded,
    to_device: Affine,
    region: Tile,
    clear_target: bool,
    output: &wgpu::TextureView,
    budget: &mut iced_animate::transform::scene::Budget,
) {
    let ops = vec![RunOp::Over; planes.len()];
    let groups = vec![None; planes.len()];
    crate::context_gpu::render_retained_planes(
        gpu,
        &RetainedOptions {
            planes,
            to_device,
            painting_order: None,
            marker: None,
            ops: &ops,
            groups: &groups,
            shaded: samples,
            clear_target,
            region,
            grid: [region.x0, region.y0],
            active_isolation: &[],
        },
        output,
        budget,
    );
}

#[allow(clippy::too_many_arguments)]
fn composite_lattice_view(
    store: &WgpuCacheStore,
    run: &Run,
    to_device: Affine,
    read_view: &crate::stored_view::ReadView,
    src_region: Tile,
    dst_region: Tile,
    output: &wgpu::TextureView,
    clear_target: bool,
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<(), ResolveError> {
    let plane = device_cover(run.root.clone(), dst_region, to_device)?;
    let shaded = vec![crate::context_gpu::lattice_read_sample(
        read_view, src_region,
    )];
    render_simple_planes(
        store.gpu(),
        std::slice::from_ref(&plane),
        &shaded,
        to_device,
        dst_region,
        clear_target,
        output,
        budget,
    );
    Ok(())
}

/// The cut of a named source's cover: the source's own quad `content`
/// through `map`. A source seen through perspective that crosses the eye's
/// plane is cut there twice over; pushing out the near edge ensures the read
/// alone applies visibility once.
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
    let Some(cut) = clipped
        .iter()
        .position(|(_, edge)| edge.is_none())
        .filter(|_| count >= 3)
    else {
        return quad();
    };
    let mut points: Vec<(f64, f64)> = clipped
        .iter()
        .map(|([x, y, w], _)| (x / w, y / w))
        .collect();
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

struct ValidatedNamedPiece {
    grown: Tile,
    source: crate::ContextPlane,
    part_cache: crate::TextureCache,
    view: crate::stored_view::StoredView,
    source_size: Size<u32>,
    key: (crate::TextureCacheId, Option<[u32; 4]>, Option<[u32; 4]>),
}

fn validate_named_pieces(
    run: &Run,
    pane: &PreparedGlass,
    to_device: Affine,
    frozen: &FrozenSources,
) -> Result<Vec<ValidatedNamedPiece>, ResolveError> {
    let GlassBackdrop::Named(filter_source) = &pane.payload(run).backdrop else {
        return Err(ResolveError::InvalidFilter);
    };
    let regions = eval::named_piece_regions(run, pane, to_device)?;
    let GlassBackdrop::Named(named) = &run.elements[regions[0].0]
        .plane
        .glass
        .as_ref()
        .expect("validated glass piece")
        .backdrop
    else {
        return Err(invalid_picture(pane.output, 0));
    };
    if named.filter_scale != filter_source.filter_scale || to_device.inverse().is_none() {
        return Err(invalid_picture(pane.output, 0));
    }
    let mut out = Vec::with_capacity(regions.len());
    for (piece, grown) in regions {
        let GlassBackdrop::Named(part) = &run.elements[piece]
            .plane
            .glass
            .as_ref()
            .expect("validated glass piece")
            .backdrop
        else {
            return Err(invalid_picture(pane.output, 0));
        };
        if !eval::named_parts_compatible(named, part) {
            return Err(invalid_picture(pane.output, 0));
        }
        let source = super::named_sampling_plane(part)?;
        let (view, source_size) = frozen
            .views
            .get(&source.cache.id())
            .cloned()
            .ok_or_else(|| invalid_picture(pane.output, 0))?;
        if source_size != part.mip.as_ref().map_or(part.size, |mip| mip.size) {
            return Err(invalid_picture(pane.output, 0));
        }
        out.push(ValidatedNamedPiece {
            grown,
            source: source.clone(),
            part_cache: part.cache.clone(),
            view,
            source_size,
            key: (
                source.cache.id(),
                part.window.map(|w| w.map(f32::to_bits)),
                part.sample_owned.map(|o| o.map(f32::to_bits)),
            ),
        });
    }
    Ok(out)
}

fn named_backdrop_window(
    store: &WgpuCacheStore,
    pieces: &[ValidatedNamedPiece],
    multi_input: bool,
    region: Tile,
    to_device: Affine,
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<StoredPicture, ResolveError> {
    crate::diagnostics::add(|local| &local.named_gpu_backdrop_builds, 1);
    let from_device = to_device
        .inverse()
        .ok_or_else(|| invalid_picture(region, 0))?;
    let mut dedup: Vec<(Tile, &ValidatedNamedPiece)> = Vec::with_capacity(pieces.len());
    for entry in pieces {
        let grown = if multi_input { region } else { entry.grown };
        if let Some((existing_grown, _)) = dedup.iter_mut().find(|(_, e)| e.key == entry.key) {
            *existing_grown = existing_grown.union(grown);
        } else {
            dedup.push((grown, entry));
        }
    }
    let mut geometry = Vec::with_capacity(dedup.len());
    let mut sources = Vec::with_capacity(dedup.len());
    let mut views = Vec::with_capacity(dedup.len());
    for (grown, entry) in dedup {
        let mut cover = device_cover(entry.part_cache.clone(), grown, to_device)?;
        let read_cut =
            crate::context_gpu::canonical_role_params(&entry.source, to_device, entry.source_size)
                .is_some_and(|params| params.w[3] > 0.0);
        cover.clip = source_cover_clip(
            entry.source.transform.flatten(),
            entry.source.content,
            from_device.map_bounds(grown.to_rect()),
            read_cut,
        );
        geometry.push(cover);
        sources.push(entry.source.clone());
        views.push(Some((entry.view.read(), entry.source_size)));
    }
    let samples = crate::context_gpu::ContextPrimitive::shading_reads(&sources, to_device, &views);
    render_stored_picture(store, region, |tile, output| {
        render_simple_planes(
            store.gpu(),
            &geometry,
            &samples,
            to_device,
            tile,
            true,
            output,
            budget,
        );
        Ok(())
    })
}

fn validate_prepared_parts(
    published: &PublishedGlass,
    region: Tile,
    frozen: &FrozenSources,
) -> Result<Vec<StoredPart>, ResolveError> {
    published
        .picture
        .parts
        .iter()
        .map(|part| {
            let [sx0, sy0, sx1, sy1] = part.storage;
            let [ox0, oy0, ox1, oy1] = part.owned;
            let storage = Tile::new(sx0, sy0, sx1, sy1);
            let owned = Tile::new(ox0, oy0, ox1, oy1);
            let (view, actual) = frozen
                .views
                .get(&part.cache.id())
                .cloned()
                .ok_or_else(|| invalid_picture(region, 0))?;
            if actual != part.size || actual != storage.size()? {
                return Err(invalid_picture(region, 0));
            }
            Ok(StoredPart {
                cache: part.cache.clone(),
                view,
                storage,
                owned,
            })
        })
        .collect()
}

fn prepared_backdrop(
    store: &WgpuCacheStore,
    published: &PublishedGlass,
    reader: &crate::ContextPlane,
    destination: Tile,
    to_device: Affine,
    frozen: &FrozenSources,
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<Picture, ResolveError> {
    let rebase = PreparedRebase::new(published, reader, destination, to_device)?;
    let region = rebase.prior_region;
    let parts = validate_prepared_parts(published, region, frozen)?;
    let stored = if rebase.same_lattice {
        StoredPicture::new(parts, region)?
    } else {
        let cover = device_cover(reader.cache.clone(), destination, to_device)?;
        let (family, samples) = crate::context_gpu::multipart_lattice_read_samples(
            sampling_parts(&parts, region),
            region,
            rebase.current_from_prior,
            &cover,
            to_device,
            None,
        )
        .ok_or_else(|| invalid_picture(destination, 0))?;
        let planes: Vec<_> = (0..samples.len())
            .map(|_| {
                let mut plane = cover.clone();
                plane.sample_family = family;
                plane
            })
            .collect();
        render_stored_picture(store, destination, |tile, output| {
            render_simple_planes(
                store.gpu(),
                &planes,
                &samples,
                to_device,
                tile,
                true,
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

fn filter_input_windows(
    store: &WgpuCacheStore,
    backdrops: &[StoredPicture],
    pane: Tile,
    plan: &crate::effect::FrostPlan,
    scale: f32,
    shift: (i64, i64),
) -> Result<Picture, ResolveError> {
    let input = backdrops
        .iter()
        .map(|picture| picture.region)
        .reduce(Tile::union)
        .ok_or_else(|| invalid_picture(pane, 0))?;
    let windows: Vec<_> = backdrops
        .iter()
        .map(|picture| (picture, std::cell::RefCell::new(ReadbackCache::default())))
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

fn filter_single_view(
    store: &WgpuCacheStore,
    view: &crate::stored_view::ReadView,
    source_size: Size<u32>,
    is_named: bool,
    pane: Tile,
    job: &crate::effect::FilterJob,
) -> Result<Picture, ResolveError> {
    let out = store
        .filter_glass_picture(view, source_size, job)
        .ok_or_else(|| invalid_picture(pane, 0))?;
    if is_named {
        crate::diagnostics::add(|local| &local.named_gpu_filter_stores, 1);
    }
    Ok(Picture {
        stored: StoredPicture::one(store, out, pane)?,
        post: Vec::new(),
    })
}

fn filter_single_backdrop(
    store: &WgpuCacheStore,
    backdrop: &StoredPicture,
    is_named: bool,
    pane: Tile,
    job: &crate::effect::FilterJob,
) -> Result<Picture, ResolveError> {
    let source_size = backdrop.region.size()?;
    if let Some(backdrop_part) = backdrop.singular()
        && store.fits(source_size)
        && store.fits(job.size())
    {
        return filter_single_view(
            store,
            &backdrop_part.view.read(),
            source_size,
            is_named,
            pane,
            job,
        );
    }
    let target_region =
        Tile::from_texels(job.target_rect()).ok_or_else(|| invalid_picture(pane, 0))?;
    let source = TexelRect::new(
        0,
        0,
        i64::from(source_size.width),
        i64::from(source_size.height),
    );
    let cached = std::cell::RefCell::new(ReadbackCache::default());
    let mut parts = Vec::new();
    for (storage, owned) in bounded_filter_windows(store, target_region, source, job)? {
        let window = job
            .output_window(storage.texels())
            .ok_or_else(|| invalid_picture(storage, 0))?;
        let needed = crate::effect::gpu::FilterPipelines::required_input(source, &window);
        let source_local = job.in_source(needed);
        let empty_input = needed.x0 >= needed.x1 || needed.y0 >= needed.y1;
        let view = if !empty_input
            && crate::effect::gpu::FilterPipelines::required_inputs_fit(
                source,
                &window,
                &store.gpu().device,
            )
            && rect_size(source_local).is_some_and(|dim| store.fits(dim))
        {
            let assembled = assemble_filter_input(store, backdrop, source_local)?;
            store
                .filter_glass_picture_window(&assembled.view.read(), needed, &window)
                .ok_or_else(|| invalid_picture(storage, 0))?
        } else {
            if !empty_input {
                crate::diagnostics::add(|local| &local.multipart_gpu_filter_input_fallbacks, 1);
            }
            store
                .filter_streamed_glass_picture(source, &window, |x, y| {
                    backdrop.sample(
                        store,
                        &cached,
                        x.saturating_add(i64::from(backdrop.region.x0)),
                        y.saturating_add(i64::from(backdrop.region.y0)),
                    )
                })
                .ok_or_else(|| invalid_picture(storage, 0))?
        };
        let (bx0, by0) = (backdrop.region.x0, backdrop.region.y0);
        let global_storage = storage
            .shift(bx0, by0)
            .ok_or_else(|| invalid_picture(storage, 0))?;
        let global_owned = Tile::new(
            bx0.saturating_add(owned.x0),
            by0.saturating_add(owned.y0),
            bx0.saturating_add(owned.x1),
            by0.saturating_add(owned.y1),
        );
        parts.push(stored_part(store, view, global_storage, global_owned)?);
        if is_named {
            crate::diagnostics::add(|local| &local.named_gpu_filter_stores, 1);
        }
    }
    Ok(Picture {
        stored: StoredPicture::new(parts, pane)?,
        post: Vec::new(),
    })
}

struct StreamTileCache {
    tiles: std::collections::VecDeque<(Tile, usize, Vec<u8>)>,
    bytes: usize,
}

impl StreamTileCache {
    fn contains(&self, region: Tile) -> bool {
        self.tiles.iter().any(|(r, _, _)| *r == region)
    }

    fn push(&mut self, region: Tile, width: usize, rgba: Vec<u8>) {
        const BUDGET: usize = 4 << 20;
        let bytes = rgba.len();
        while !self.tiles.is_empty() && self.bytes.saturating_add(bytes) > BUDGET {
            if let Some((_, _, evicted)) = self.tiles.pop_front() {
                self.bytes = self.bytes.saturating_sub(evicted.len());
            }
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.tiles.push_back((region, width, rgba));
    }

    fn sample(&mut self, region: Tile, x: i64, y: i64) -> Option<[u8; 4]> {
        let idx = self.tiles.iter().position(|(r, _, _)| *r == region)?;
        let entry = self.tiles.remove(idx)?;
        let texel = sample_rgba_bytes(&entry.2, entry.0, entry.1, x, y);
        self.tiles.push_back(entry);
        texel
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "keep whole and streamed C with the same output job"
)]
fn post_filter_part(
    store: &Arc<WgpuCacheStore>,
    filter: &super::GroupFilter,
    part: &super::GroupFilterPart,
    filtered: &Picture,
    frozen: &FrozenSources,
    to_device: Affine,
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<PostPicture, ResolveError> {
    let setup = PostFilterSetup::new(filter, part, to_device)?;
    let job = &part.job;
    let views: Vec<_> = setup
        .planes
        .iter()
        .map(|plane| {
            frozen
                .views
                .get(&plane.cache.id())
                .map(|(view, dim)| (view.read(), *dim))
        })
        .collect();
    let mut samples =
        crate::context_gpu::ContextPrimitive::shading_reads(&setup.planes, setup.to_store, &views);
    let canonical = samples.first().cloned().flatten();
    let (reader_family, reader_samples) = crate::context_gpu::multipart_lattice_read_samples(
        sampling_parts(&filtered.stored.parts, filtered.stored.region),
        filtered.stored.region,
        setup.c_to_global,
        &setup.planes[0],
        setup.to_store,
        canonical.as_ref().map(|(_, params)| params),
    )
    .ok_or_else(|| invalid_picture(filtered.stored.region, 0))?;
    let mut planes = setup.planes;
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

    let painting = vec![0; planes.len()];
    let groups = eval::post_filter_groups(filtered.stored.parts.len(), planes.len());
    let ops: Vec<_> = planes.iter().map(|plane| plane.op).collect();
    let render_c_tile =
        |tile: Tile, dst: &wgpu::TextureView, b: &mut iced_animate::transform::scene::Budget| {
            crate::context_gpu::render_retained_planes(
                store.gpu(),
                &RetainedOptions {
                    planes: &planes,
                    to_device: setup.to_store,
                    painting_order: Some(&painting),
                    marker: None,
                    ops: &ops,
                    groups: &groups,
                    shaded: &samples,
                    clear_target: true,
                    region: tile,
                    grid: [tile.x0, tile.y0],
                    active_isolation: &[],
                },
                dst,
                b,
            );
        };

    let output_windows = bounded_windows(store, setup.output_region)?;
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
    let resolve_mask = |window: &crate::effect::FilterJob,
                        storage: Tile|
     -> Result<Option<crate::effect::gpu::GpuAlphaMask<'_>>, ResolveError> {
        window
            .alpha_mask()
            .map(|mask| {
                let (view, mask_size) = frozen
                    .masks
                    .get(&mask.handle.id())
                    .ok_or_else(|| invalid_picture(storage, 0))?;
                Ok(crate::effect::gpu::GpuAlphaMask {
                    view: view.render(),
                    size: *mask_size,
                    origin: mask.origin,
                })
            })
            .transpose()
    };

    let build_outputs =
        |filter_window: &mut dyn FnMut(
            &crate::effect::FilterJob,
            Option<crate::effect::gpu::GpuAlphaMask<'_>>,
        ) -> Option<crate::stored_view::StoredView>|
         -> Result<StoredPicture, ResolveError> {
            let mut out_parts = Vec::with_capacity(output_windows.len());
            for &(storage, owned) in &output_windows {
                let window = output_job(storage)?;
                let gpu_mask = resolve_mask(&window, storage)?;
                let view =
                    filter_window(&window, gpu_mask).ok_or_else(|| invalid_picture(storage, 0))?;
                out_parts.push(stored_part(store, view, storage, owned)?);
            }
            StoredPicture::new(out_parts, setup.output_region)
        };

    let stored = if !part.streamed && store.fits(setup.source_size) {
        let c_target = target_uninitialized(store, setup.source_region)?;
        render_c_tile(setup.source_region, c_target.render(), budget);
        let c_read = c_target.read();
        build_outputs(&mut |window, gpu_mask| {
            store.filter_glass_picture_masked(&c_read, setup.source_size, window, gpu_mask)
        })?
    } else {
        crate::diagnostics::add(|local| &local.streamed_gpu_filter_parts, 1);
        let (x1, y1) = (setup.source_region.x1, setup.source_region.y1);
        let cached = std::cell::RefCell::new(StreamTileCache {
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
            if !cached.borrow().contains(tile) {
                let loaded = (|| {
                    let c_target = target_uninitialized(store, tile)?;
                    render_c_tile(tile, c_target.render(), &mut budget_cell.borrow_mut());
                    let width =
                        usize::try_from(tile.x1 - tile.x0).map_err(|_| invalid_picture(tile, 0))?;
                    let rgba =
                        crate::renderer::read_back(store.gpu(), c_target.render(), tile.size()?);
                    Ok((width, rgba))
                })();
                match loaded {
                    Ok((width, rgba)) => cached.borrow_mut().push(tile, width, rgba),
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
        let stored = build_outputs(&mut |window, gpu_mask| {
            store.filter_streamed_glass_picture_masked(
                setup.source_region.texels(),
                window,
                gpu_mask,
                load,
            )
        })?;
        *budget = budget_cell.into_inner();
        if let Some(error) = failure.into_inner() {
            return Err(error);
        }
        stored
    };
    Ok(PostPicture { stored })
}

// ---------------------------------------------------------------------------
// Unified O(N) WGPU Paint-Order Backend (`GpuBackend`)
// ---------------------------------------------------------------------------

struct GpuIsoSurface {
    tex: crate::stored_view::StoredView,
    needs_clear: bool,
}

struct ExpandedGroup {
    planes: Vec<crate::ContextPlane>,
    roles: Vec<GroupPlane>,
    samples: crate::context_gpu::Shaded,
}

struct GpuOverhangRecord {
    expanded: ExpandedGroup,
    bbox: Tile,
    isolation: Vec<u32>,
}

/// Unfiltered backdrop passed from acquisition into [`GpuBackend::filter_backdrop`].
pub(crate) enum GpuBackdrop {
    /// Single-window fast-path texture in `CACHE_FORMAT` copied directly from
    /// the running target with zero shader passes and zero `TextureCache`
    /// registration.
    Direct {
        view: crate::stored_view::StoredView,
        region: Tile,
    },
    /// General path: one or more `StoredPicture`s (named, multipart, format
    /// conversion, isolation-flattened, or disjoint input windows).
    Pictures(Vec<StoredPicture>),
}

/// Single-pass WGPU backend implementing [`GlassBackend`].
pub(crate) struct GpuBackend<'a> {
    store: &'a Arc<WgpuCacheStore>,
    target: &'a wgpu::TextureView,
    target_format: wgpu::TextureFormat,
    whole: Tile,
    grid: [i32; 2],
    shown_tile: Option<Tile>,
    frozen: &'a FrozenSources,
    named_keys: &'a named_cache::Keys,
    budget: &'a mut iced_animate::transform::scene::Budget,
    iso_stack: Vec<(u32, GpuIsoSurface)>,
    overhang: Vec<GpuOverhangRecord>,
    #[cfg(test)]
    captured_pictures: Vec<(crate::TextureCacheId, Picture, u64)>,
}

#[allow(clippy::too_many_lines)]
fn expand_grouped_planes(
    run: &Run,
    grouped: &PreparedGroups,
    pictures: &HashMap<usize, Picture>,
    frozen: &FrozenSources,
    to_device: Affine,
    grid: [i32; 2],
) -> Result<ExpandedGroup, ResolveError> {
    let frozen_view = |plane: &crate::ContextPlane| {
        frozen
            .views
            .get(&plane.cache.id())
            .map(|(view, dim)| (view.read(), *dim))
    };
    let views: Vec<_> = grouped
        .planes
        .iter()
        .zip(&grouped.roles)
        .map(|(plane, role)| {
            if let Some(group) = &role.group
                && group.mode == GroupMode::FilteredGroup
                && group.role == GroupRole::Picture
            {
                let Some(picture) = pictures.get(&group.identity) else {
                    return Ok(None);
                };
                let post = role.post.and_then(|post| picture.post.get(post)).ok_or(
                    ResolveError::MissingNested {
                        glass: group.identity,
                        px: grid[0],
                        py: grid[1],
                    },
                )?;
                return post
                    .stored
                    .singular()
                    .map(|part| Ok((part.view.read(), part.storage.size()?)))
                    .transpose();
            }
            Ok(frozen_view(plane))
        })
        .collect::<Result<Vec<_>, ResolveError>>()?;
    let canonical =
        crate::context_gpu::ContextPrimitive::shading_reads(&grouped.planes, to_device, &views);

    let mut planes = Vec::with_capacity(grouped.planes.len());
    let mut roles = Vec::with_capacity(grouped.roles.len());
    let mut samples = Vec::with_capacity(grouped.planes.len());
    for (index, role) in grouped.roles.iter().enumerate() {
        let group = role.group.as_ref();
        match group.map(|g| (g.role, g.mode)) {
            Some((GroupRole::Reader, _)) => {
                let group = group.expect("matched Some");
                let Some(picture) = pictures.get(&group.identity) else {
                    planes.push(grouped.planes[index].clone());
                    roles.push(role.clone());
                    samples.push(None);
                    continue;
                };
                let (reader_planes, reader_samples) = multipart_role(
                    &picture.stored,
                    &grouped.planes[index],
                    to_device,
                    RetainedMap::GlobalF,
                    canonical[index].as_ref().map(|(_, params)| params),
                )?;
                let glass = run.elements[role.original]
                    .plane
                    .glass
                    .as_ref()
                    .expect("reader payload");
                let standalone_over = group.blend.is_normal()
                    && glass.picture.is_none()
                    && glass.post_filter.is_none()
                    && !grouped.roles.iter().any(|candidate| {
                        candidate.group.as_ref().is_some_and(|c| {
                            c.identity == group.identity && c.role == GroupRole::Picture
                        })
                    });
                for (mut plane, mut sample) in reader_planes.into_iter().zip(reader_samples) {
                    let mut final_role = role.clone();
                    if standalone_over {
                        let opacity = group.opacity.clamp(0.0, 1.0);
                        plane.opacity = opacity;
                        if let Some((_, params)) = sample.as_mut() {
                            params.extra[0] = opacity;
                        }
                        final_role.group = None;
                    }
                    planes.push(plane);
                    roles.push(final_role);
                    samples.push(sample);
                }
            }
            Some((GroupRole::Picture, GroupMode::FilteredGroup)) => {
                let group = group.expect("matched Some");
                let Some(picture) = pictures.get(&group.identity) else {
                    planes.push(grouped.planes[index].clone());
                    roles.push(role.clone());
                    samples.push(None);
                    continue;
                };
                let post = role.post.and_then(|post| picture.post.get(post)).ok_or(
                    ResolveError::MissingNested {
                        glass: group.identity,
                        px: grid[0],
                        py: grid[1],
                    },
                )?;
                if post.stored.singular().is_some() {
                    planes.push(grouped.planes[index].clone());
                    roles.push(role.clone());
                    samples.push(canonical[index].clone());
                } else {
                    let (picture_planes, picture_samples) = multipart_role(
                        &post.stored,
                        &grouped.planes[index],
                        to_device,
                        RetainedMap::RoleG,
                        canonical[index].as_ref().map(|(_, params)| params),
                    )?;
                    for (plane, sample) in picture_planes.into_iter().zip(picture_samples) {
                        planes.push(plane);
                        roles.push(role.clone());
                        samples.push(sample);
                    }
                }
            }
            _ => {
                planes.push(grouped.planes[index].clone());
                roles.push(role.clone());
                samples.push(canonical[index].clone());
            }
        }
    }
    Ok(ExpandedGroup {
        planes,
        roles,
        samples,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_expanded(
    gpu: &crate::record::GpuContext,
    expanded: &ExpandedGroup,
    to_device: Affine,
    marker: Option<usize>,
    target: &wgpu::TextureView,
    clear_target: bool,
    region: Tile,
    grid: [i32; 2],
    active_isolation: &[u32],
    budget: &mut iced_animate::transform::scene::Budget,
) {
    let painting: Vec<usize> = expanded.roles.iter().map(|role| role.painting).collect();
    let ops: Vec<RunOp> = expanded.planes.iter().map(|plane| plane.op).collect();
    let groups: Vec<Option<Group>> = expanded.roles.iter().map(|role| role.group).collect();
    crate::context_gpu::render_retained_planes(
        gpu,
        &RetainedOptions {
            planes: &expanded.planes,
            to_device,
            painting_order: Some(&painting),
            marker,
            ops: &ops,
            groups: &groups,
            shaded: &expanded.samples,
            clear_target,
            region,
            grid,
            active_isolation,
        },
        target,
        budget,
    );
}

fn take_iso_target<'a>(
    surface: Option<&'a mut GpuIsoSurface>,
    base: &'a wgpu::TextureView,
) -> (&'a wgpu::TextureView, bool) {
    match surface {
        Some(layer) => {
            let clear = layer.needs_clear;
            layer.needs_clear = false;
            (layer.tex.render().as_ref(), clear)
        }
        None => (base, false),
    }
}

fn pop_gpu_iso_layer(
    gpu: &crate::record::GpuContext,
    top: &GpuIsoSurface,
    parent: Option<&mut GpuIsoSurface>,
    base: &wgpu::TextureView,
    region: Tile,
    grid: [i32; 2],
) {
    if top.needs_clear {
        return;
    }
    let (dst, dst_clear) = take_iso_target(parent, base);
    crate::context_gpu::composite_isolation_over(
        gpu,
        top.tex.render(),
        dst,
        dst_clear,
        region,
        grid,
    );
}

fn copy_target_window(
    gpu: &crate::record::GpuContext,
    src: &wgpu::Texture,
    src_origin: [u32; 2],
    dst: &wgpu::Texture,
    dim: Size<u32>,
    label: &'static str,
) {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: src,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: src_origin[0],
                y: src_origin[1],
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        dst.as_image_copy(),
        wgpu::Extent3d {
            width: dim.width,
            height: dim.height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));
}

impl<'a> GpuBackend<'a> {
    /// Creates a new single-pass WGPU backend targeting `target` directly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        store: &'a Arc<WgpuCacheStore>,
        target: &'a wgpu::TextureView,
        grid: [i32; 2],
        output_region: Tile,
        frozen: &'a FrozenSources,
        named_keys: &'a named_cache::Keys,
        budget: &'a mut iced_animate::transform::scene::Budget,
    ) -> Result<Self, ResolveError> {
        let texture = target.texture();
        let target_size = Size::new(texture.width(), texture.height());
        let whole = Tile::from_grid(grid, target_size)?;
        let shown_tile = (output_region.x0 < output_region.x1
            && output_region.y0 < output_region.y1)
            .then_some(output_region)
            .and_then(|tile| tile.intersect(whole));
        Ok(Self {
            store,
            target,
            target_format: texture.format(),
            whole,
            grid,
            shown_tile,
            frozen,
            named_keys,
            budget,
            iso_stack: Vec::new(),
            overhang: Vec::new(),
            #[cfg(test)]
            captured_pictures: Vec::new(),
        })
    }

    fn replay_overhang_strip(
        &mut self,
        strip: Tile,
        storage: Tile,
        dst: &wgpu::TextureView,
        to_device: Affine,
    ) {
        let gpu = self.store.gpu();
        let storage_w = storage.x0.abs_diff(storage.x1);
        let storage_h = storage.y0.abs_diff(storage.y1);
        let grid = [storage.x0, storage.y0];
        let mut strip_iso: Vec<(u32, GpuIsoSurface)> = Vec::new();
        for record in &self.overhang {
            if record.bbox.intersect(strip).is_none() {
                continue;
            }
            eval::sync_iso_stack(
                &mut strip_iso,
                &record.isolation,
                |top, parent| pop_gpu_iso_layer(gpu, &top, parent, dst, strip, grid),
                |_| GpuIsoSurface {
                    tex: crate::context_gpu::scratch_texture(
                        gpu,
                        storage_w,
                        storage_h,
                        crate::CACHE_FORMAT,
                        "overhang isolation layer",
                    ),
                    needs_clear: true,
                },
            );
            let (cur_dst, cur_clear) = take_iso_target(strip_iso.last_mut().map(|(_, s)| s), dst);
            render_expanded(
                gpu,
                &record.expanded,
                to_device,
                None,
                cur_dst,
                cur_clear,
                strip,
                grid,
                &record.isolation,
                self.budget,
            );
        }
        eval::sync_iso_stack(
            &mut strip_iso,
            &[],
            |top, parent| pop_gpu_iso_layer(gpu, &top, parent, dst, strip, grid),
            |_| unreachable!(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_storage_from_running(
        &mut self,
        run: &Run,
        to_device: Affine,
        prefix: Option<&RootPrefix>,
        storage: Tile,
        dst_view: &wgpu::TextureView,
        iso_layer_count: usize,
    ) -> Result<(), ResolveError> {
        let gpu = self.store.gpu();
        if self.target_format == crate::CACHE_FORMAT
            && storage.intersect(self.whole) == Some(storage)
        {
            copy_target_window(
                gpu,
                self.target.texture(),
                [
                    storage.x0.abs_diff(self.whole.x0),
                    storage.y0.abs_diff(self.whole.y0),
                ],
                dst_view.texture(),
                storage.size()?,
                "copy running target window",
            );
        } else if let Some(prefix) = prefix
            && let Ok(prefix_tile) = Tile::from_grid(prefix.grid, prefix.size)
            && storage.intersect(prefix_tile).is_some()
        {
            composite_lattice_view(
                self.store,
                run,
                to_device,
                &prefix.view.read(),
                prefix_tile,
                storage,
                dst_view,
                true,
                self.budget,
            )?;
        } else {
            clear_target_view(gpu, dst_view);
        }

        let active_views: Vec<crate::stored_view::ReadView> = self.iso_stack[..iso_layer_count]
            .iter()
            .filter(|(_, layer)| !layer.needs_clear)
            .map(|(_, layer)| layer.tex.read())
            .collect();
        if storage.intersect(self.whole).is_some() {
            for read_view in &active_views {
                composite_lattice_view(
                    self.store,
                    run,
                    to_device,
                    read_view,
                    self.whole,
                    storage,
                    dst_view,
                    false,
                    self.budget,
                )?;
            }
        }
        if !self.overhang.is_empty() {
            for strip in eval::complement_strips(storage, self.shown_tile)
                .into_iter()
                .flatten()
            {
                self.replay_overhang_strip(strip, storage, dst_view, to_device);
            }
        }
        Ok(())
    }

    fn capture_prefix_for(&self, input: Tile) -> Option<RootPrefix> {
        if self.target_format == crate::CACHE_FORMAT && input.intersect(self.whole) == Some(input) {
            return None;
        }
        let overlap = input.intersect(self.whole)?;
        Some(RootPrefix::capture_window(
            self.store.gpu(),
            self.target,
            self.grid,
            [
                overlap.x0.abs_diff(self.whole.x0),
                overlap.y0.abs_diff(self.whole.y0),
            ],
            Size::new(
                overlap.x0.abs_diff(overlap.x1),
                overlap.y0.abs_diff(overlap.y1),
            ),
        ))
    }

    fn capture_running_windows(
        &mut self,
        pane: &PreparedGlass,
        mut fill_window: impl FnMut(
            &mut Self,
            Option<&RootPrefix>,
            Tile,
            &wgpu::TextureView,
        ) -> Result<(), ResolveError>,
    ) -> Result<GpuBackdrop, ResolveError> {
        let mut backdrops = Vec::with_capacity(pane.inputs.len());
        for &input in &pane.inputs {
            let prefix = self.capture_prefix_for(input);
            let mut parts = Vec::new();
            for (storage, owned) in bounded_windows(self.store, input)? {
                let view = target_uninitialized(self.store, storage)?;
                fill_window(self, prefix.as_ref(), storage, view.render())?;
                parts.push(stored_part(self.store, view, storage, owned)?);
            }
            backdrops.push(StoredPicture::new(parts, input)?);
        }
        Ok(GpuBackdrop::Pictures(backdrops))
    }

    fn named_cache_key(&self, run: &Run, pane: &PreparedGlass) -> Option<named_cache::Key> {
        let requested = pane.input_union().ok()?;
        self.named_keys
            .get(pane.identity)
            .filter(|key| key.matches_input(requested))
            .filter(|_| named_cache::available(run, &pane.pieces, self.frozen))
            .cloned()
    }
}

impl GlassBackend for GpuBackend<'_> {
    type Picture = Picture;
    type Backdrop = GpuBackdrop;

    fn validate_pane(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        rebase: Option<&PreparedRebase>,
        post_setups: &[PostFilterSetup],
        to_device: Affine,
    ) -> Result<(), ResolveError> {
        let _ = bounded_windows(self.store, pane.output)?;
        for &input in &pane.inputs {
            let _ = bounded_windows(self.store, input)?;
        }
        let payload = pane.payload(run);
        match &payload.backdrop {
            GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
                let rebase = rebase.expect("validated rebase");
                let _ = validate_prepared_parts(published, rebase.prior_region, self.frozen)?;
                if !rebase.same_lattice {
                    let _ = device_cover(payload.reader.cache.clone(), pane.output, to_device)?;
                }
            }
            GlassBackdrop::Named(_) => {
                let _ = validate_named_pieces(run, pane, to_device, self.frozen)?;
            }
            GlassBackdrop::Root => {
                if !self.frozen.scales.contains_key(&payload.source.id()) {
                    return Err(ResolveError::InvalidFilter);
                }
            }
            GlassBackdrop::NamedTransparent => {}
        }
        if let Some(filter) = &payload.post_filter {
            for (part, setup) in filter.parts.iter().zip(post_setups) {
                let _ = bounded_windows(self.store, setup.output_region)?;
                if let Some(mask) = part.job.alpha_mask()
                    && !self.frozen.masks.contains_key(&mask.handle.id())
                {
                    return Err(invalid_picture(setup.source_region, 0));
                }
            }
        }
        Ok(())
    }

    fn sync_isolation(&mut self, want: &[u32]) -> Result<(), ResolveError> {
        let gpu = self.store.gpu();
        let target = self.target;
        let target_w = target.texture().width();
        let target_h = target.texture().height();
        let target_format = self.target_format;
        let shown_tile = self.shown_tile;
        let grid = self.grid;
        eval::sync_iso_stack(
            &mut self.iso_stack,
            want,
            |top, parent| {
                if let Some(region) = shown_tile {
                    pop_gpu_iso_layer(gpu, &top, parent, target, region, grid);
                }
            },
            |_| GpuIsoSurface {
                tex: crate::context_gpu::scratch_texture(
                    gpu,
                    target_w,
                    target_h,
                    target_format,
                    "isolation layer",
                ),
                needs_clear: true,
            },
        );
        Ok(())
    }

    fn snapshot_root_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        to_device: Affine,
    ) -> Result<GpuBackdrop, ResolveError> {
        // Fast path: single input window wholly inside target, matching
        // CACHE_FORMAT, no open isolation/overhang, fits in one allocation ->
        // one hardware copy_texture_to_texture (COPY_SRC only, zero shaders).
        if let [input] = pane.inputs.as_slice() {
            let dim = input.size()?;
            let windows = bounded_windows(self.store, *input)?;
            if windows.len() == 1
                && windows[0] == (*input, *input)
                && self.target_format == crate::CACHE_FORMAT
                && input.intersect(self.whole) == Some(*input)
                && self.iso_stack.is_empty()
                && self.overhang.is_empty()
                && self.store.fits(dim)
            {
                let gpu = self.store.gpu();
                let desc = rgba_texture_desc(
                    "glass root input fast copy",
                    dim,
                    wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                );
                let view = gpu.scratch.take(&gpu.device, &desc);
                copy_target_window(
                    gpu,
                    self.target.texture(),
                    [
                        input.x0.abs_diff(self.whole.x0),
                        input.y0.abs_diff(self.whole.y0),
                    ],
                    view.render().texture(),
                    dim,
                    "copy glass root backdrop window",
                );
                return Ok(GpuBackdrop::Direct {
                    view,
                    region: *input,
                });
            }
        }

        let iso_count = self.iso_stack.len();
        self.capture_running_windows(pane, |this, prefix, storage, dst| {
            this.populate_storage_from_running(run, to_device, prefix, storage, dst, iso_count)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn snapshot_3d_root_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        glass_idx: usize,
        excluded: &[usize],
        grouped: &PreparedGroups,
        block_pictures: &HashMap<usize, Picture>,
        isolation: &[u32],
        to_device: Affine,
    ) -> Result<GpuBackdrop, ResolveError> {
        let expanded = expand_grouped_planes(
            run,
            grouped,
            block_pictures,
            self.frozen,
            to_device,
            self.grid,
        )?;
        let marker_source_idx = eval::block_marker_index(grouped, glass_idx, pane.output)?;
        let mut active = ExpandedGroup {
            planes: Vec::with_capacity(expanded.planes.len() + 1),
            roles: Vec::with_capacity(expanded.roles.len() + 1),
            samples: Vec::with_capacity(expanded.samples.len() + 1),
        };
        for ((plane, role), sample) in expanded
            .planes
            .into_iter()
            .zip(expanded.roles)
            .zip(expanded.samples)
        {
            if role.group.as_ref().is_some_and(|group| {
                group.identity == glass_idx
                    || excluded.contains(&group.identity)
                    || !block_pictures.contains_key(&group.identity)
            }) || sample.is_none()
            {
                continue;
            }
            active.planes.push(plane);
            active.roles.push(role);
            active.samples.push(sample);
        }
        let marker_index = active.planes.len();
        let mut marker_plane = grouped.planes[marker_source_idx].clone();
        marker_plane.op = RunOp::Over;
        active.planes.push(marker_plane);
        active.roles.push(GroupPlane {
            original: grouped.roles[marker_source_idx].original,
            painting: grouped.roles[marker_source_idx].painting,
            group: None,
            post: None,
        });
        active.samples.push(None);

        self.capture_running_windows(pane, |this, prefix, storage, dst| {
            if let Some((_, top_layer)) = this.iso_stack.last() {
                let dim = storage.size()?;
                let top_tex = crate::context_gpu::scratch_texture(
                    this.store.gpu(),
                    dim.width,
                    dim.height,
                    crate::CACHE_FORMAT,
                    "3d block top isolation",
                );
                if top_layer.needs_clear || storage.intersect(this.whole).is_none() {
                    clear_target_view(this.store.gpu(), top_tex.render());
                } else {
                    composite_lattice_view(
                        this.store,
                        run,
                        to_device,
                        &top_layer.tex.read(),
                        this.whole,
                        storage,
                        top_tex.render(),
                        true,
                        this.budget,
                    )?;
                }
                render_expanded(
                    this.store.gpu(),
                    &active,
                    to_device,
                    Some(marker_index),
                    top_tex.render(),
                    false,
                    storage,
                    [storage.x0, storage.y0],
                    isolation,
                    this.budget,
                );
                let lower_count = this.iso_stack.len() - 1;
                this.populate_storage_from_running(
                    run,
                    to_device,
                    prefix,
                    storage,
                    dst,
                    lower_count,
                )?;
                crate::context_gpu::composite_isolation_over(
                    this.store.gpu(),
                    top_tex.render(),
                    dst,
                    false,
                    storage,
                    [storage.x0, storage.y0],
                );
            } else {
                this.populate_storage_from_running(run, to_device, prefix, storage, dst, 0)?;
                render_expanded(
                    this.store.gpu(),
                    &active,
                    to_device,
                    Some(marker_index),
                    dst,
                    false,
                    storage,
                    [storage.x0, storage.y0],
                    &[],
                    this.budget,
                );
            }
            Ok(())
        })
    }

    fn capture_named_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        to_device: Affine,
    ) -> Result<GpuBackdrop, ResolveError> {
        let pieces = validate_named_pieces(run, pane, to_device, self.frozen)?;
        let multi_input = pane.inputs.len() > 1;
        let backdrops = pane
            .inputs
            .iter()
            .map(|&input| {
                named_backdrop_window(
                    self.store,
                    &pieces,
                    multi_input,
                    input,
                    to_device,
                    self.budget,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(GpuBackdrop::Pictures(backdrops))
    }

    fn acquire_prepared_picture(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        published: &PublishedGlass,
        to_device: Affine,
    ) -> Result<Picture, ResolveError> {
        prepared_backdrop(
            self.store,
            published,
            &pane.payload(run).reader,
            pane.input_union()?,
            to_device,
            self.frozen,
            self.budget,
        )
    }

    fn acquire_transparent_picture(
        &mut self,
        pane: &PreparedGlass,
    ) -> Result<Picture, ResolveError> {
        let requested = pane.input_union()?;
        Ok(Picture {
            stored: render_stored_picture(self.store, requested, |_, output| {
                clear_target_view(self.store.gpu(), output);
                Ok(())
            })?,
            post: Vec::new(),
        })
    }

    fn lookup_shared_named(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        _to_device: Affine,
    ) -> Option<Picture> {
        let key = self.named_cache_key(run, pane)?;
        let stored = self
            .store
            .named_f
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)?;
        Some(Picture {
            stored,
            post: Vec::new(),
        })
    }

    fn insert_shared_named(&mut self, run: &Run, pane: &PreparedGlass, picture: &Picture) {
        if let Some(key) = self.named_cache_key(run, pane) {
            self.store
                .named_f
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(key, picture.stored.clone());
        }
    }

    fn filter_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        backdrop: GpuBackdrop,
        _to_device: Affine,
    ) -> Result<Picture, ResolveError> {
        let _span = crate::timing::cpu_span("GPU glass evaluate filter");
        let payload = pane.payload(run);
        let (is_named, scale, shift) = match &payload.backdrop {
            GlassBackdrop::Named(named) => {
                crate::diagnostics::add(|local| &local.named_gpu_filter_runs, 1);
                (true, named.filter_scale, named.lattice_shift)
            }
            GlassBackdrop::Root => (false, pane.filter_scale, (0, 0)),
            GlassBackdrop::Prepared(_)
            | GlassBackdrop::NamedPrepared(_)
            | GlassBackdrop::NamedTransparent => return Err(ResolveError::InvalidFilter),
        };
        let resolved = crate::effect::FrostPlan::resolve(&payload.frost, scale)
            .ok_or(ResolveError::InvalidFilter)?;

        let filtered = match backdrop {
            GpuBackdrop::Direct { view, region } => {
                let source_size = region.size()?;
                let job = pane.frost_job(&resolved, region, scale, shift)?;
                if self.store.fits(source_size) && self.store.fits(job.size()) {
                    filter_single_view(
                        self.store,
                        &view.read(),
                        source_size,
                        is_named,
                        pane.output,
                        &job,
                    )?
                } else {
                    let stored = StoredPicture::one(self.store, view, region)?;
                    filter_single_backdrop(self.store, &stored, is_named, pane.output, &job)?
                }
            }
            GpuBackdrop::Pictures(backdrops) => {
                if backdrops.len() > 1 {
                    let filtered = filter_input_windows(
                        self.store,
                        &backdrops,
                        pane.output,
                        &resolved,
                        scale,
                        shift,
                    )?;
                    if is_named {
                        crate::diagnostics::add(
                            |local| &local.named_gpu_filter_stores,
                            filtered.stored.parts.len() as u64,
                        );
                    }
                    filtered
                } else {
                    let single = backdrops.first().ok_or(ResolveError::InvalidFilter)?;
                    let job = pane.frost_job(&resolved, single.region, scale, shift)?;
                    filter_single_backdrop(self.store, single, is_named, pane.output, &job)?
                }
            }
        };
        crate::diagnostics::add(|local| &local.canonical_gpu_backdrop_filter_runs, 1);
        Ok(filtered)
    }

    fn run_post_filter(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        picture: &mut Picture,
        to_device: Affine,
    ) -> Result<(), ResolveError> {
        let _span = crate::timing::cpu_span("GPU glass evaluate postfilter");
        let Some(filter) = &pane.payload(run).post_filter else {
            return Ok(());
        };
        picture.post = filter
            .parts
            .iter()
            .map(|part| {
                post_filter_part(
                    self.store,
                    filter,
                    part,
                    picture,
                    self.frozen,
                    to_device,
                    self.budget,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(())
    }

    fn composite_grouped(
        &mut self,
        run: &Run,
        grouped: PreparedGroups,
        pictures: HashMap<usize, Picture>,
        isolation: &[u32],
        to_device: Affine,
    ) -> Result<(), ResolveError> {
        let expanded =
            expand_grouped_planes(run, &grouped, &pictures, self.frozen, to_device, self.grid)?;
        if let Some(region) = self.shown_tile {
            let (dst, clear) =
                take_iso_target(self.iso_stack.last_mut().map(|(_, s)| s), self.target);
            render_expanded(
                self.store.gpu(),
                &expanded,
                to_device,
                None,
                dst,
                clear,
                region,
                self.grid,
                isolation,
                self.budget,
            );
        }
        if let Some(bbox) = eval::union_visible_bbox(&expanded.planes, to_device)
            && eval::tile_extends_outside(bbox, self.shown_tile)
        {
            self.overhang.push(GpuOverhangRecord {
                expanded,
                bbox,
                isolation: isolation.to_vec(),
            });
        }
        Ok(())
    }

    fn is_published_part_resident(&self, id: crate::TextureCacheId) -> bool {
        self.store.stored_view_and_size(id).is_some()
    }

    fn store_publication_picture(
        &mut self,
        _pane: &PreparedGlass,
        picture: &Picture,
    ) -> Result<GlassPicture, ResolveError> {
        let mut parts = Vec::with_capacity(picture.stored.parts.len());
        for part in picture.stored.parts.iter() {
            let part_size = part.storage.size()?;
            let cache = crate::TextureCache::new();
            if !self
                .store
                .store_glass_view(&cache, part.view.clone(), part_size)
            {
                return Err(ResolveError::Allocation {
                    region: picture.stored.region,
                    bytes: 0,
                });
            }
            parts.push(GlassPicturePart {
                cache,
                to_device: crate::read::Map64::translate(
                    f64::from(part.storage.x0),
                    f64::from(part.storage.y0),
                ),
                size: part_size,
                storage: [
                    part.storage.x0,
                    part.storage.y0,
                    part.storage.x1,
                    part.storage.y1,
                ],
                owned: [part.owned.x0, part.owned.y0, part.owned.x1, part.owned.y1],
            });
        }
        Ok(GlassPicture {
            parts,
            region: [
                picture.stored.region.x0,
                picture.stored.region.y0,
                picture.stored.region.x1,
                picture.stored.region.y1,
            ],
            post: Vec::new(),
        })
    }

    #[cfg(test)]
    fn record_resolved_picture(&mut self, pane: &PreparedGlass, picture: &Picture) {
        self.captured_pictures
            .push((pane.identity, picture.clone(), pane.semantic_version));
    }
}

#[cfg(test)]
use super::RunCache;

/// Test harness wrapper over [`eval::prepare_paint_run`] + [`GpuBackend`] +
/// [`eval::evaluate_paint_run`] used by `named_sharing_gpu_tests.rs`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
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
    let whole = Tile::from_grid(prefix.grid, prefix.size)?;
    let prepared =
        eval::prepare_paint_run(run, to_device, whole, |id| frozen.scales.get(&id).copied())
            .map_err(|failure| failure.error)?;
    let mut budget = iced_animate::transform::scene::Budget::default();
    let mut backend = GpuBackend::new(
        store,
        prefix.view.render(),
        prefix.grid,
        Tile::new(0, 0, 0, 0),
        frozen,
        &keys,
        &mut budget,
    )?;
    eval::evaluate_paint_run(&mut backend, run, &prepared, cache, frame, to_device)
        .map_err(|failure| failure.error)?;
    let _ = cache.finish(frame);
    Ok(backend.captured_pictures)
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

        let gap = [Tile::new(0, 0, 2, 1), Tile::new(3, 0, 4, 1)];
        assert!(!owned_tiles_cover(gap.into_iter(), region));

        let overlap = [Tile::new(0, 0, 2, 1), Tile::new(1, 0, 4, 1)];
        assert!(!owned_tiles_cover(overlap.into_iter(), region));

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
        let tight_limit = 16_u32;
        let coarse = vec![(region, region)];
        let windows = refine_filter_windows(
            coarse.clone(),
            region,
            source,
            &job,
            |dim| dim.width <= tight_limit && dim.height <= tight_limit,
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
