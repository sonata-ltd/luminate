//! Software (`tiny-skia`) backend for the unified O(N) paint-order glass
//! evaluator (`SoftBackend`) plus coherent premultiplied RGBA8 picture helpers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use iced_animate::transform::Affine;
use iced_core::{Point, Rectangle, Size};

use super::eval::{self, GlassBackend, PostFilterSetup, PreparedGlass, PreparedRebase};
use super::{
    GlassBackdrop, GlassPicture, Group, GroupMode, GroupPlane, GroupRole, PreparedGroups,
    PublishedGlass, ResolveError, Run, Tile, named_source_plane,
};
use crate::context::ContextPlane;
use crate::resample::{Kernel, Texels};
use crate::texture_cache::TextureCache;

thread_local! {
    static BACKDROP_FILTER_EXECUTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn backdrop_filter_executions() -> u64 {
    BACKDROP_FILTER_EXECUTIONS.with(std::cell::Cell::get)
}

/// One coherent premultiplied encoded-RGBA8 (or BGRA8 for `post_bgra`) picture
/// in a device/reader lattice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Picture {
    pub(crate) region: Tile,
    pub(crate) rgba: Vec<u8>,
}

/// One software graph node retained across frames in [`super::RunCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CachedPicture {
    /// Filtered backdrop `F` in premultiplied encoded RGBA8.
    pub(crate) filtered: Picture,
    /// Post-C CSS filter outputs `G`, stored directly in premultiplied BGRA8 so
    /// [`crate::context::sample_at`] reads them without intermediate channel
    /// swaps or ephemeral `TinySkiaCacheStore` entries.
    pub(crate) post_bgra: Vec<Picture>,
}

impl super::CachedPictureBytes for CachedPicture {
    fn resident_bytes(&self) -> u64 {
        (self.filtered.rgba.len() as u64).saturating_add(
            self.post_bgra
                .iter()
                .fold(0_u64, |acc, p| acc.saturating_add(p.rgba.len() as u64)),
        )
    }
}

impl Picture {
    pub(crate) fn new(region: Tile, rgba: Vec<u8>) -> Result<Self, ResolveError> {
        let expected = region
            .size()
            .ok()
            .and_then(|dim| {
                usize::try_from(dim.width)
                    .ok()
                    .zip(usize::try_from(dim.height).ok())
            })
            .and_then(|(w, h)| w.checked_mul(h)?.checked_mul(4));
        if expected != Some(rgba.len()) {
            return Err(ResolveError::InvalidPicture {
                region,
                bytes: rgba.len(),
            });
        }
        Ok(Self { region, rgba })
    }

    pub(crate) fn sample(&self, px: i32, py: i32) -> Option<[u8; 4]> {
        if !self.region.contains(i64::from(px), i64::from(py)) {
            return None;
        }
        let width = usize::try_from(self.region.x1 - self.region.x0).ok()?;
        let x = usize::try_from(px - self.region.x0).ok()?;
        let y = usize::try_from(py - self.region.y0).ok()?;
        let at = y.checked_mul(width)?.checked_add(x)?.checked_mul(4)?;
        self.rgba.get(at..at + 4)?.try_into().ok()
    }
}

fn swap_rb(bytes: &mut [u8]) {
    for texel in bytes.as_chunks_mut::<4>().0 {
        texel.swap(0, 2);
    }
}

/// Stores one coherent reader-lattice picture from a per-texel evaluator.
pub(crate) fn picture(
    region: Tile,
    pixel: &dyn Fn(i32, i32) -> Result<[u8; 4], ResolveError>,
) -> Result<Picture, ResolveError> {
    let dim = region.size()?;
    let bytes = usize::try_from(dim.width)
        .ok()
        .zip(usize::try_from(dim.height).ok())
        .and_then(|(w, h)| w.checked_mul(h)?.checked_mul(4))
        .ok_or(ResolveError::Allocation { region, bytes: 0 })?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(bytes)
        .map_err(|_| ResolveError::Allocation { region, bytes })?;
    for py in region.y0..region.y1 {
        for px in region.x0..region.x1 {
            rgba.extend_from_slice(&pixel(px, py)?);
        }
    }
    Picture::new(region, rgba)
}

/// Runs a software `FilterJob` over an RGBA8 `picture` with an optional alpha
/// mask; returns RGBA8 when `to_rgba` is true, or BGRA8 otherwise.
fn run_bgra_filter(
    input: &Picture,
    job: &crate::effect::FilterJob,
    output: Tile,
    alpha_mask: Option<crate::effect::AlphaMaskSlice<'_>>,
    to_rgba: bool,
) -> Result<Picture, ResolveError> {
    let dim = input.region.size()?;
    let mut bgra = input.rgba.clone();
    swap_rb(&mut bgra);
    let mut out = if alpha_mask.is_some() {
        crate::effect::run_software_masked(&bgra, dim, job, alpha_mask)
    } else {
        crate::effect::run_software(&bgra, dim, job)
    };
    if to_rgba {
        swap_rb(&mut out);
    }
    Picture::new(output, out)
}

/// Evaluates disjoint input windows on their common absolute lattice.
pub(crate) fn filter_inputs(
    backdrops: &[Picture],
    frost: &crate::Frost,
    scale: f32,
    pane: &PreparedGlass,
    shift: (i64, i64),
) -> Result<Picture, ResolveError> {
    let plan =
        crate::effect::FrostPlan::resolve(frost, scale).ok_or(ResolveError::InvalidFilter)?;
    if let [single] = backdrops {
        let job = pane.frost_job(&plan, single.region, scale, shift)?;
        BACKDROP_FILTER_EXECUTIONS.with(|count| count.set(count.get() + 1));
        return run_bgra_filter(single, &job, pane.output, None, true);
    }
    debug_assert!(pane.mirror_box.is_none());
    let source = backdrops
        .iter()
        .map(|part| part.region)
        .reduce(Tile::union)
        .ok_or(ResolveError::InvalidFilter)?;
    let job = plan.job_over(pane.output.texels(), scale, shift);
    BACKDROP_FILTER_EXECUTIONS.with(|count| count.set(count.get() + 1));
    let rgba = crate::effect::run_transfer_streamed(source.texels(), &job, |x, y| {
        backdrops
            .iter()
            .find(|part| part.region.contains(x, y))
            .and_then(|part| part.sample(x as i32, y as i32))
            .unwrap_or([0; 4])
    });
    Picture::new(pane.output, rgba)
}

// ---------------------------------------------------------------------------
// Unified O(N) Software Paint-Order Backend (`SoftBackend`)
// ---------------------------------------------------------------------------

/// Precomputed mapping from target pixels into a coherent RGBA8 `F` picture.
#[derive(Clone)]
struct ReaderSampleMap {
    glass_idx: usize,
    read: crate::read::ReadMap,
    region: Tile,
}

impl ReaderSampleMap {
    fn from_map(
        glass_idx: usize,
        region: Tile,
        global_to_target: crate::read::Map64,
    ) -> Option<Self> {
        let dim = region.size().ok()?;
        let layer = Rectangle::with_size(Size::new(dim.width as f32, dim.height as f32));
        let texture_to_target = global_to_target.then_after(crate::read::Map64::translate(
            f64::from(region.x0),
            f64::from(region.y0),
        ));
        let read = crate::read::ReadMap::new(
            texture_to_target,
            layer,
            (dim.width as f32, dim.height as f32),
        )?;
        Some(Self {
            glass_idx,
            read,
            region,
        })
    }

    fn sample(&self, picture: &Picture, px: i32, py: i32) -> [f64; 4] {
        let Some((x, y)) = self.read.eval((i64::from(px), i64::from(py))) else {
            return [0.0; 4];
        };
        let gx = x + self.region.x0 as f32;
        let gy = y + self.region.y0 as f32;
        if gx < self.region.x0 as f32
            || gy < self.region.y0 as f32
            || gx >= self.region.x1 as f32
            || gy >= self.region.y1 as f32
        {
            return [0.0; 4];
        }
        let width = (self.region.x1 - self.region.x0) as u32;
        let height = (self.region.y1 - self.region.y0) as u32;
        let texels = Texels {
            bytes: &picture.rgba,
            size: Size::new(width, height),
        };
        let rgba = texels.sample_window(
            Kernel::Bilinear,
            x,
            y,
            (0, 0),
            (width as f32, height as f32),
        );
        rgba.map(|c| f64::from(c) / 255.0)
    }
}

/// Retained geometry and pictures for a step whose device bbox extends outside
/// `shown_tile`, replayed sparsely only when a later root backdrop reads beyond
/// `shown_tile`.
struct OverhangRecord {
    planes: Vec<ContextPlane>,
    roles: Vec<GroupPlane>,
    pictures: HashMap<usize, CachedPicture>,
    reader_maps: Vec<Option<ReaderSampleMap>>,
    bbox: Tile,
    isolation: Vec<u32>,
}

/// Single-pass software (`tiny-skia`) backend implementing [`GlassBackend`].
///
/// Accumulates plain batches, glass panes, 3D blocks, and CSS isolation scopes
/// directly in `f64` with zero intermediate 8-bit rounding between panes, then
/// converts once to RGBA8 upon completion.
pub(crate) struct SoftBackend<'a, R: crate::record::SnapshotRenderer> {
    store: Arc<crate::record::TinySkiaCacheStore>,
    order_budget: Arc<Mutex<iced_animate::transform::scene::Budget>>,
    renderer: &'a mut R,
    whole: Tile,
    size: Size<u32>,
    grid: (i32, i32),
    shown: Option<Rectangle>,
    shown_tile: Option<Tile>,
    accum: Vec<[f64; 4]>,
    iso_stack: Vec<(u32, Vec<[f64; 4]>)>,
    overhang: Vec<OverhangRecord>,
    touched: bool,
}

fn tile_fits_cpu(region: Tile) -> bool {
    region.size().is_ok_and(|dim| {
        dim.width <= crate::record::CPU_MAX_DIMENSION
            && dim.height <= crate::record::CPU_MAX_DIMENSION
            && u64::from(dim.width) * u64::from(dim.height) * 4 <= crate::record::CPU_MAX_BYTES
    })
}

fn over_f64(dst: &mut [f64; 4], src: [f64; 4]) {
    let keep = (1.0 - src[3]).clamp(0.0, 1.0);
    for c in 0..4 {
        dst[c] = src[c] + keep * dst[c];
    }
}

fn over_slice_f64(dst: &mut [[f64; 4]], src: &[[f64; 4]]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        over_f64(d, s);
    }
}

fn build_reader_maps(
    run: &Run,
    grouped: &PreparedGroups,
    pictures: &HashMap<usize, CachedPicture>,
    to_device: Affine,
) -> Vec<Option<ReaderSampleMap>> {
    grouped
        .roles
        .iter()
        .enumerate()
        .map(|(plane_idx, role)| {
            let group = role.group.as_ref()?;
            if group.role != GroupRole::Reader || group.mode == GroupMode::FilteredGroup {
                return None;
            }
            let picture = pictures.get(&group.identity)?;
            let glass = run.elements[role.original].plane.glass.as_ref()?;
            let original_to_device = crate::read::Map64::from_affine(to_device).then_after(
                crate::read::Map64::from_homography(glass.reader.transform.flatten()),
            );
            let final_to_device = crate::read::Map64::from_affine(to_device).then_after(
                crate::read::Map64::from_homography(grouped.planes[plane_idx].transform.flatten()),
            );
            let global_to_target = final_to_device.then_after(original_to_device.inverse()?);
            ReaderSampleMap::from_map(group.identity, picture.filtered.region, global_to_target)
        })
        .collect()
}

/// Composites `prepared` (`planes`, `roles`, `pictures`, `reader_maps`) onto
/// `target` in `f64`, resolving normal plane caches from `store` and
/// post-filter `G` outputs directly from `pictures`.
#[allow(clippy::too_many_arguments)]
fn composite_grouped_into_f64(
    store: &crate::record::TinySkiaCacheStore,
    prepared: &crate::context::Prepared,
    planes: &[ContextPlane],
    roles: &[GroupPlane],
    pictures: &HashMap<usize, CachedPicture>,
    reader_maps: &[Option<ReaderSampleMap>],
    target: &mut [[f64; 4]],
    size: Size<u32>,
    grid: (i32, i32),
    active_isolation: &[u32],
) {
    let groups: Vec<Option<Group>> = roles.iter().map(|role| role.group).collect();
    let mut store_caches: Vec<TextureCache> = Vec::with_capacity(planes.len());
    let mut store_slot: Vec<Option<usize>> = Vec::with_capacity(planes.len());
    for (idx, plane) in planes.iter().enumerate() {
        let is_post = roles
            .get(idx)
            .and_then(|r| r.group.as_ref())
            .is_some_and(|g| g.mode == GroupMode::FilteredGroup && g.role == GroupRole::Picture);
        if is_post || reader_maps.get(idx).and_then(Option::as_ref).is_some() {
            store_slot.push(None);
        } else {
            store_slot.push(Some(store_caches.len()));
            store_caches.push(plane.cache.clone());
        }
    }

    store.with_textures(&store_caches, |store_textures| {
        let plane_textures: Vec<Option<Texels<'_>>> = (0..planes.len())
            .map(|idx| {
                if let Some(slot) = store_slot[idx] {
                    return store_textures[slot];
                }
                let role = roles.get(idx)?;
                let group = role.group.as_ref()?;
                if group.mode == GroupMode::FilteredGroup && group.role == GroupRole::Picture {
                    let pic = pictures.get(&group.identity)?.post_bgra.get(role.post?)?;
                    return Some(Texels {
                        bytes: &pic.rgba,
                        size: pic.region.size().ok()?,
                    });
                }
                None
            })
            .collect();

        crate::context::composite_over_f64(
            prepared,
            planes,
            &groups,
            &|plane_idx, px, py| {
                if plane_idx >= planes.len() {
                    return [0.0; 4];
                }
                if let Some(map) = reader_maps.get(plane_idx).and_then(Option::as_ref) {
                    return pictures
                        .get(&map.glass_idx)
                        .map_or([0.0; 4], |pic| map.sample(&pic.filtered, px, py));
                }
                let bgra =
                    crate::context::sample_at(prepared, planes, &plane_textures, plane_idx, px, py);
                [
                    bgra[2] / 255.0,
                    bgra[1] / 255.0,
                    bgra[0] / 255.0,
                    bgra[3] / 255.0,
                ]
            },
            target,
            size,
            grid,
            active_isolation,
        );
    });
}

impl<'a, R: crate::record::SnapshotRenderer> SoftBackend<'a, R> {
    /// Creates a new `SoftBackend` initialised once from the immutable `prefix`
    /// RGBA8 target buffer (`physical`, device origin `grid`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        store: Arc<crate::record::TinySkiaCacheStore>,
        order_budget: Arc<Mutex<iced_animate::transform::scene::Budget>>,
        renderer: &'a mut R,
        prefix: &[u8],
        physical: Size<u32>,
        grid: (i32, i32),
        run_clip: Rectangle,
        to_device: Affine,
    ) -> Result<Self, ResolveError> {
        let whole = Tile::from_grid([grid.0, grid.1], physical)?;
        let full = Rectangle::new(
            Point::new(grid.0 as f32, grid.1 as f32),
            Size::new(physical.width as f32, physical.height as f32),
        );
        let shown = to_device
            .map_bounds(run_clip)
            .and_then(|clip| clip.intersection(&full));
        let shown_tile = shown.and_then(|clip| Tile::from_shown(clip, whole));
        let texels = (physical.width as usize)
            .checked_mul(physical.height as usize)
            .ok_or(ResolveError::Allocation {
                region: whole,
                bytes: 0,
            })?;
        let mut accum = Vec::with_capacity(texels);
        for chunk in prefix.as_chunks::<4>().0.iter().take(texels) {
            accum.push(chunk.map(|c| f64::from(c) / 255.0));
        }
        accum.resize(texels, [0.0; 4]);
        Ok(Self {
            store,
            order_budget,
            renderer,
            whole,
            size: physical,
            grid,
            shown,
            shown_tile,
            accum,
            iso_stack: Vec::new(),
            overhang: Vec::new(),
            touched: false,
        })
    }

    /// Converts the accumulated `f64` running surface once into packed
    /// premultiplied RGBA8, or returns `None` when nothing drew onto `shown`.
    pub(crate) fn into_rgba8(self) -> Option<Vec<u8>> {
        debug_assert!(
            self.iso_stack.is_empty(),
            "isolation stack must be flushed before finalising SoftBackend"
        );
        if !self.touched {
            return None;
        }
        let mut rgba = Vec::with_capacity(self.accum.len() * 4);
        for value in self.accum {
            rgba.extend_from_slice(&crate::context::f64_to_rgba8(value));
        }
        Some(rgba)
    }

    fn prepare_planes(
        &self,
        planes: &[ContextPlane],
        to_device: Affine,
        bounds: Rectangle,
        paintings: Option<&[usize]>,
        marker: Option<usize>,
    ) -> Option<crate::context::Prepared> {
        let mut budget = *self
            .order_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prepared = crate::context::prepare_with_options(
            planes,
            to_device,
            bounds,
            paintings,
            marker,
            &mut budget,
        );
        *self
            .order_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = budget;
        prepared
    }

    fn replay_overhang_strip(
        &self,
        strip: Tile,
        buf: &mut [[f64; 4]],
        buf_size: Size<u32>,
        buf_grid: (i32, i32),
        to_device: Affine,
    ) {
        let strip_rect = strip.to_rect();
        let sw = (strip.x1 - strip.x0) as usize;
        let sh = (strip.y1 - strip.y0) as usize;
        let bw = buf_size.width as usize;
        let mut strip_iso: Vec<(u32, Vec<[f64; 4]>)> = Vec::new();
        let pop_strip =
            |top: Vec<[f64; 4]>, parent: Option<&mut Vec<[f64; 4]>>, base: &mut [[f64; 4]]| {
                if let Some(parent) = parent {
                    over_slice_f64(parent, &top);
                } else {
                    for py in strip.y0..strip.y1 {
                        let src_row = (py - strip.y0) as usize * sw;
                        let dst_row = (py - buf_grid.1) as usize * bw;
                        for px in strip.x0..strip.x1 {
                            over_f64(
                                &mut base[dst_row + (px - buf_grid.0) as usize],
                                top[src_row + (px - strip.x0) as usize],
                            );
                        }
                    }
                }
            };

        for record in &self.overhang {
            if record.bbox.intersect(strip).is_none() {
                continue;
            }
            eval::sync_iso_stack(
                &mut strip_iso,
                &record.isolation,
                |top, parent| pop_strip(top, parent, buf),
                |_| vec![[0.0; 4]; sw * sh],
            );
            let paintings: Vec<usize> = record.roles.iter().map(|r| r.painting).collect();
            let Some(prepared) = self.prepare_planes(
                &record.planes,
                to_device,
                strip_rect,
                Some(&paintings),
                None,
            ) else {
                continue;
            };
            let (target, t_size, t_grid) = match strip_iso.last_mut() {
                Some((_, layer)) => (
                    layer.as_mut_slice(),
                    Size::new(sw as u32, sh as u32),
                    (strip.x0, strip.y0),
                ),
                None => (&mut *buf, buf_size, buf_grid),
            };
            composite_grouped_into_f64(
                &self.store,
                &prepared,
                &record.planes,
                &record.roles,
                &record.pictures,
                &record.reader_maps,
                target,
                t_size,
                t_grid,
                &record.isolation,
            );
        }
        eval::sync_iso_stack(
            &mut strip_iso,
            &[],
            |top, parent| pop_strip(top, parent, buf),
            |_| unreachable!(),
        );
    }

    fn flatten_f64_region(
        &self,
        region: Tile,
        iso_count: usize,
        to_device: Affine,
    ) -> Result<Vec<[f64; 4]>, ResolveError> {
        let dim = region.size()?;
        let texels = (dim.width as usize)
            .checked_mul(dim.height as usize)
            .ok_or(ResolveError::Allocation { region, bytes: 0 })?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(texels)
            .map_err(|_| ResolveError::Allocation {
                region,
                bytes: texels.saturating_mul(std::mem::size_of::<[f64; 4]>()),
            })?;
        buf.resize(texels, [0.0_f64; 4]);

        let w = dim.width as usize;
        let whole_w = self.size.width as usize;
        let layers = &self.iso_stack[..iso_count];
        if let Some(overlap) = region.intersect(self.whole) {
            for py in overlap.y0..overlap.y1 {
                let src_row = (py - self.whole.y0) as usize * whole_w;
                let dst_row = (py - region.y0) as usize * w;
                for px in overlap.x0..overlap.x1 {
                    let src_idx = src_row + (px - self.whole.x0) as usize;
                    let mut val = self.accum[src_idx];
                    for (_, layer) in layers {
                        over_f64(&mut val, layer[src_idx]);
                    }
                    buf[dst_row + (px - region.x0) as usize] = val;
                }
            }
        }
        if !self.overhang.is_empty() {
            for strip in eval::complement_strips(region, self.shown_tile)
                .into_iter()
                .flatten()
            {
                self.replay_overhang_strip(strip, &mut buf, dim, (region.x0, region.y0), to_device);
            }
        }
        Ok(buf)
    }

    fn f64_buf_to_picture(region: Tile, buf: &[[f64; 4]]) -> Result<Picture, ResolveError> {
        let bytes = buf
            .len()
            .checked_mul(4)
            .ok_or(ResolveError::Allocation { region, bytes: 0 })?;
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(bytes)
            .map_err(|_| ResolveError::Allocation { region, bytes })?;
        for &pixel in buf {
            rgba.extend_from_slice(&crate::context::f64_to_rgba8(pixel));
        }
        Picture::new(region, rgba)
    }

    fn run_post_filter_part(
        &self,
        filter: &super::GroupFilter,
        part: &super::GroupFilterPart,
        filtered: &Picture,
        to_device: Affine,
    ) -> Result<Picture, ResolveError> {
        let setup = PostFilterSetup::new(filter, part, to_device)?;
        let job = &part.job;
        let full = Rectangle::with_size(Size::new(
            setup.source_size.width as f32,
            setup.source_size.height as f32,
        ));
        let prepared = self
            .prepare_planes(&setup.planes, setup.to_store, full, None, None)
            .ok_or_else(|| ResolveError::invalid_picture(setup.source_region))?;
        let groups = eval::post_filter_groups(1, setup.planes.len());
        let reader_map = ReaderSampleMap::from_map(0, filtered.region, setup.c_to_global)
            .ok_or_else(|| ResolveError::invalid_picture(setup.source_region))?;

        let caches: Vec<TextureCache> = setup.planes.iter().map(|p| p.cache.clone()).collect();
        self.store.with_textures(&caches, |textures| {
            let sample_rgba = |plane: usize, px: i32, py: i32| -> [f64; 4] {
                if plane == 0 {
                    return reader_map.sample(filtered, px, py);
                }
                let bgra =
                    crate::context::sample_at(&prepared, &setup.planes, textures, plane, px, py);
                [
                    bgra[2] / 255.0,
                    bgra[1] / 255.0,
                    bgra[0] / 255.0,
                    bgra[3] / 255.0,
                ]
            };

            let held_mask = job
                .alpha_mask()
                .map(|mask_job| {
                    let (bytes, mask_size) = self
                        .store
                        .alpha_mask(mask_job.handle.id())
                        .ok_or_else(|| ResolveError::invalid_picture(setup.source_region))?;
                    Ok::<_, ResolveError>((bytes, mask_size, mask_job.origin))
                })
                .transpose()?;
            let mask_slice = held_mask.as_ref().map(|(bytes, mask_size, origin)| {
                crate::effect::AlphaMaskSlice {
                    bytes: bytes.as_slice(),
                    size: *mask_size,
                    origin: *origin,
                }
            });

            if !part.streamed {
                let mut rgba =
                    vec![
                        0_u8;
                        setup.source_size.width as usize * setup.source_size.height as usize * 4
                    ];
                crate::context::composite_over(
                    &prepared,
                    &setup.planes,
                    &groups,
                    &sample_rgba,
                    &mut rgba,
                    setup.source_size,
                    (0, 0),
                );
                return run_bgra_filter(
                    &Picture::new(setup.source_region, rgba)?,
                    job,
                    setup.output_region,
                    mask_slice,
                    false,
                );
            }

            let source = setup.source_region.texels();
            let out_bgra =
                crate::effect::run_software_streamed_masked(source, job, mask_slice, |x, y| {
                    let (Ok(px), Ok(py)) = (i32::try_from(x), i32::try_from(y)) else {
                        return [0; 4];
                    };
                    let mut rgba = crate::context::composite_pixel_rgba(
                        &prepared,
                        &setup.planes,
                        &groups,
                        &sample_rgba,
                        px,
                        py,
                    );
                    rgba.swap(0, 2);
                    rgba
                });
            Picture::new(setup.output_region, out_bgra)
        })
    }
}

impl<R: crate::record::SnapshotRenderer> GlassBackend for SoftBackend<'_, R> {
    type Picture = CachedPicture;
    type Backdrop = Vec<Picture>;

    fn validate_pane(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        _rebase: Option<&PreparedRebase>,
        post_setups: &[PostFilterSetup],
        to_device: Affine,
    ) -> Result<(), ResolveError> {
        if !tile_fits_cpu(pane.output) {
            return Err(ResolveError::Allocation {
                region: pane.output,
                bytes: pane.output.rgba8_bytes().unwrap_or(0) as usize,
            });
        }
        let payload = pane.payload(run);
        match &payload.backdrop {
            GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
                if published
                    .picture
                    .parts
                    .iter()
                    .any(|part| self.store.texture_size(part.cache.id()).is_none())
                {
                    return Err(ResolveError::invalid_picture(pane.output));
                }
            }
            GlassBackdrop::Named(_) => {
                for (piece, region) in eval::named_piece_regions(run, pane, to_device)? {
                    let piece_payload = run.elements[piece]
                        .plane
                        .glass
                        .as_ref()
                        .expect("validated glass piece");
                    let GlassBackdrop::Named(part) = &piece_payload.backdrop else {
                        return Err(ResolveError::invalid_picture(region));
                    };
                    let _ = named_source_plane(part)?;
                }
            }
            GlassBackdrop::Root | GlassBackdrop::NamedTransparent => {}
        }
        if let Some(filter) = &payload.post_filter {
            for (part, setup) in filter.parts.iter().zip(post_setups) {
                if !tile_fits_cpu(setup.output_region) {
                    return Err(ResolveError::Allocation {
                        region: setup.output_region,
                        bytes: setup.output_region.rgba8_bytes().unwrap_or(0) as usize,
                    });
                }
                if let Some(mask) = part.job.alpha_mask()
                    && self.store.alpha_mask(mask.handle.id()).is_none()
                {
                    return Err(ResolveError::invalid_picture(setup.source_region));
                }
            }
        }
        Ok(())
    }

    fn sync_isolation(&mut self, want: &[u32]) -> Result<(), ResolveError> {
        let texels = self.accum.len();
        let accum = &mut self.accum;
        eval::sync_iso_stack(
            &mut self.iso_stack,
            want,
            |top, parent| {
                let dst = parent.map_or(accum.as_mut_slice(), Vec::as_mut_slice);
                over_slice_f64(dst, &top);
            },
            |_| vec![[0.0_f64; 4]; texels],
        );
        Ok(())
    }

    fn snapshot_root_backdrop(
        &mut self,
        _run: &Run,
        pane: &PreparedGlass,
        to_device: Affine,
    ) -> Result<Vec<Picture>, ResolveError> {
        pane.inputs
            .iter()
            .map(|&input| {
                let buf = self.flatten_f64_region(input, self.iso_stack.len(), to_device)?;
                Self::f64_buf_to_picture(input, &buf)
            })
            .collect()
    }

    fn snapshot_3d_root_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        glass_idx: usize,
        excluded: &[usize],
        grouped: &PreparedGroups,
        block_pictures: &HashMap<usize, CachedPicture>,
        isolation: &[u32],
        to_device: Affine,
    ) -> Result<Vec<Picture>, ResolveError> {
        let marker_source_idx = eval::block_marker_index(grouped, glass_idx, pane.output)?;

        let mut active_planes = grouped.planes.clone();
        for (idx, plane) in active_planes.iter_mut().enumerate() {
            if let Some(group) = &grouped.roles[idx].group
                && (excluded.contains(&group.identity)
                    || !block_pictures.contains_key(&group.identity))
            {
                plane.sample_only = true;
            }
        }
        let marker_index = active_planes.len();
        let mut marker_plane = grouped.planes[marker_source_idx].clone();
        marker_plane.sample_only = false;
        active_planes.push(marker_plane);

        let mut roles = grouped.roles.clone();
        roles.push(GroupPlane {
            original: grouped.roles[marker_source_idx].original,
            painting: pane.painting,
            group: None,
            post: None,
        });
        let paintings: Vec<usize> = roles.iter().map(|r| r.painting).collect();
        let mut reader_maps = build_reader_maps(run, grouped, block_pictures, to_device);
        reader_maps.push(None);

        let mut backdrops = Vec::with_capacity(pane.inputs.len());
        for &input in &pane.inputs {
            let dim = input.size()?;
            let prepared = self.prepare_planes(
                &active_planes,
                to_device,
                input.to_rect(),
                Some(&paintings),
                Some(marker_index),
            );
            let buf = if let Some((_, top_layer)) = self.iso_stack.last() {
                // Inside an open isolation scope, earlier planes in this 3D
                // block blend against the open isolation layer first, then
                // flatten source-over onto the outer layers.
                let w = dim.width as usize;
                let whole_w = self.size.width as usize;
                let mut top_buf = vec![[0.0_f64; 4]; w * dim.height as usize];
                if let Some(overlap) = input.intersect(self.whole) {
                    for py in overlap.y0..overlap.y1 {
                        let src_row = (py - self.whole.y0) as usize * whole_w;
                        let dst_row = (py - input.y0) as usize * w;
                        for px in overlap.x0..overlap.x1 {
                            top_buf[dst_row + (px - input.x0) as usize] =
                                top_layer[src_row + (px - self.whole.x0) as usize];
                        }
                    }
                }
                if let Some(prepared) = &prepared {
                    composite_grouped_into_f64(
                        &self.store,
                        prepared,
                        &active_planes,
                        &roles,
                        block_pictures,
                        &reader_maps,
                        &mut top_buf,
                        dim,
                        (input.x0, input.y0),
                        isolation,
                    );
                }
                let mut buf =
                    self.flatten_f64_region(input, self.iso_stack.len() - 1, to_device)?;
                over_slice_f64(&mut buf, &top_buf);
                buf
            } else {
                let mut buf = self.flatten_f64_region(input, 0, to_device)?;
                if let Some(prepared) = &prepared {
                    composite_grouped_into_f64(
                        &self.store,
                        prepared,
                        &active_planes,
                        &roles,
                        block_pictures,
                        &reader_maps,
                        &mut buf,
                        dim,
                        (input.x0, input.y0),
                        &[],
                    );
                }
                buf
            };
            backdrops.push(Self::f64_buf_to_picture(input, &buf)?);
        }
        Ok(backdrops)
    }

    fn capture_named_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        to_device: Affine,
    ) -> Result<Vec<Picture>, ResolveError> {
        let regions = eval::named_piece_regions(run, pane, to_device)?;
        let mut texture_planes: Vec<ContextPlane> = Vec::new();
        let mut windows = Vec::with_capacity(pane.inputs.len());
        for &window in &pane.inputs {
            let mut inputs = Vec::with_capacity(regions.len());
            for &(piece, region) in &regions {
                let region = if pane.inputs.len() > 1 {
                    window
                } else {
                    region
                };
                let piece_payload = run.elements[piece]
                    .plane
                    .glass
                    .as_ref()
                    .expect("validated glass piece");
                let GlassBackdrop::Named(part) = &piece_payload.backdrop else {
                    return Err(ResolveError::invalid_picture(region));
                };
                let mut plane = named_source_plane(part)?;
                let region_rect = region.to_rect();
                let prepared = self.prepare_planes(
                    std::slice::from_ref(&plane),
                    to_device,
                    region_rect,
                    None,
                    None,
                );
                let mut source_size = part.size;
                if let Some((mip, mip_bounds)) = eval::resolve_mip_window_for(
                    self.renderer,
                    &plane,
                    to_device,
                    source_size,
                    region_rect,
                ) {
                    source_size = mip.size;
                    eval::apply_mip_window(&mut plane, mip, mip_bounds);
                }
                let read = crate::sampling::WindowRead::new(&plane, to_device, source_size);
                let texture = texture_planes.len();
                texture_planes.push(plane.clone());
                inputs.push((plane, prepared, texture, read));
            }
            windows.push((window, inputs));
        }

        self.store
            .with_context_textures(&texture_planes, |textures| {
                let mut out = Vec::with_capacity(windows.len());
                for (window, inputs) in &windows {
                    out.push(picture(*window, &|px, py| {
                        let Some(owner) = crate::sampling::owner_if_retained(
                            0,
                            (i64::from(px), i64::from(py)),
                            |index| inputs[index].0.sample_family,
                            |index| inputs[index].3,
                            inputs.len(),
                        ) else {
                            return Ok([0; 4]);
                        };
                        let (source_plane, source_prepared, texture, read) = &inputs[owner];
                        let Some(source_prepared) = source_prepared else {
                            return Ok([0; 4]);
                        };
                        Ok(crate::context::named_source_pixel(
                            source_prepared,
                            source_plane,
                            textures[*texture],
                            *read,
                            px,
                            py,
                        ))
                    })?);
                }
                Ok(out)
            })
    }

    fn acquire_prepared_picture(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        published: &PublishedGlass,
        to_device: Affine,
    ) -> Result<CachedPicture, ResolveError> {
        let payload = pane.payload(run);
        let region = pane.output;
        let rebase = PreparedRebase::new(published, &payload.reader, region, to_device)?;
        let prior_width = (rebase.prior_region.x1 - rebase.prior_region.x0) as f32;
        let prior_height = (rebase.prior_region.y1 - rebase.prior_region.y0) as f32;
        let (rx0, ry0) = (rebase.prior_region.x0, rebase.prior_region.y0);
        let caches: Vec<TextureCache> = published
            .picture
            .parts
            .iter()
            .map(|part| part.cache.clone())
            .collect();

        let filtered = self.store.with_textures(&caches, |textures| {
            picture(region, &|px, py| {
                let Some((ox, oy)) = rebase.ownership_read.eval((i64::from(px), i64::from(py)))
                else {
                    return Ok([0; 4]);
                };
                if ox < 0.0 || oy < 0.0 || ox >= prior_width || oy >= prior_height {
                    return Ok([0; 4]);
                }
                let x = ox.clamp(0.5, (prior_width - 0.5).max(0.5)) - 0.5;
                let y = oy.clamp(0.5, (prior_height - 0.5).max(0.5)) - 0.5;
                let (x0, y0) = (x.floor(), y.floor());
                let (fx, fy) = (x - x0, y - y0);
                let mut bgra = [0.0_f32; 4];
                for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
                    if wy == 0.0 {
                        continue;
                    }
                    for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                        let weight = wx * wy;
                        if weight == 0.0 {
                            continue;
                        }
                        let tx = i64::from(rx0) + x0 as i64 + dx;
                        let ty = i64::from(ry0) + y0 as i64 + dy;
                        let (part_idx, part) = published
                            .picture
                            .parts
                            .iter()
                            .enumerate()
                            .find(|(_, part)| {
                                let [left, top, right, bottom] = part.owned;
                                tx >= i64::from(left)
                                    && ty >= i64::from(top)
                                    && tx < i64::from(right)
                                    && ty < i64::from(bottom)
                            })
                            .ok_or_else(|| ResolveError::invalid_picture(region))?;
                        let texels = textures[part_idx]
                            .ok_or_else(|| ResolveError::invalid_picture(region))?;
                        let lx = tx - i64::from(part.storage[0]);
                        let ly = ty - i64::from(part.storage[1]);
                        if lx < 0
                            || ly < 0
                            || lx >= i64::from(texels.size.width)
                            || ly >= i64::from(texels.size.height)
                        {
                            return Err(ResolveError::InvalidPicture {
                                region,
                                bytes: texels.bytes.len(),
                            });
                        }
                        let at = (ly as usize * texels.size.width as usize + lx as usize) * 4;
                        for (index, channel) in bgra.iter_mut().enumerate() {
                            *channel += f32::from(texels.bytes[at + index]) * weight;
                        }
                    }
                }
                let mut rgba = [0; 4];
                for (byte, channel) in rgba.iter_mut().zip(bgra) {
                    if !(channel.is_finite() && (0.0..=255.0).contains(&channel)) {
                        return Err(ResolveError::invalid_picture(region));
                    }
                    *byte = channel.round() as u8;
                }
                rgba.swap(0, 2);
                Ok(rgba)
            })
        })?;
        Ok(CachedPicture {
            filtered,
            post_bgra: Vec::new(),
        })
    }

    fn acquire_transparent_picture(
        &mut self,
        pane: &PreparedGlass,
    ) -> Result<CachedPicture, ResolveError> {
        Ok(CachedPicture {
            filtered: picture(pane.output, &|_, _| Ok([0; 4]))?,
            post_bgra: Vec::new(),
        })
    }

    fn filter_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        backdrops: Vec<Picture>,
        _to_device: Affine,
    ) -> Result<CachedPicture, ResolveError> {
        let payload = pane.payload(run);
        let shift = match &payload.backdrop {
            GlassBackdrop::Named(named) => named.lattice_shift,
            _ => (0, 0),
        };
        let filtered = filter_inputs(&backdrops, &payload.frost, pane.filter_scale, pane, shift)?;
        Ok(CachedPicture {
            filtered,
            post_bgra: Vec::new(),
        })
    }

    fn run_post_filter(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        picture: &mut CachedPicture,
        to_device: Affine,
    ) -> Result<(), ResolveError> {
        let Some(filter) = &pane.payload(run).post_filter else {
            return Ok(());
        };
        picture.post_bgra = filter
            .parts
            .iter()
            .map(|part| self.run_post_filter_part(filter, part, &picture.filtered, to_device))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(())
    }

    fn composite_grouped(
        &mut self,
        run: &Run,
        grouped: PreparedGroups,
        pictures: HashMap<usize, CachedPicture>,
        isolation: &[u32],
        to_device: Affine,
    ) -> Result<(), ResolveError> {
        let reader_maps = if pictures.is_empty() {
            vec![None; grouped.planes.len()]
        } else {
            build_reader_maps(run, &grouped, &pictures, to_device)
        };
        if let Some(shown) = self.shown {
            let paintings: Vec<usize> = grouped.roles.iter().map(|r| r.painting).collect();
            if let Some(prepared) =
                self.prepare_planes(&grouped.planes, to_device, shown, Some(&paintings), None)
            {
                let target = match self.iso_stack.last_mut() {
                    Some((_, layer)) => layer.as_mut_slice(),
                    None => self.accum.as_mut_slice(),
                };
                composite_grouped_into_f64(
                    &self.store,
                    &prepared,
                    &grouped.planes,
                    &grouped.roles,
                    &pictures,
                    &reader_maps,
                    target,
                    self.size,
                    self.grid,
                    isolation,
                );
                self.touched = true;
            }
        }
        if let Some(bbox) = eval::union_visible_bbox(&grouped.planes, to_device)
            && eval::tile_extends_outside(bbox, self.shown_tile)
        {
            self.overhang.push(OverhangRecord {
                planes: grouped.planes,
                roles: grouped.roles,
                pictures,
                reader_maps,
                bbox,
                isolation: isolation.to_vec(),
            });
        }
        Ok(())
    }

    fn is_published_part_resident(&self, id: crate::TextureCacheId) -> bool {
        self.store.texture_size(id).is_some()
    }

    fn store_publication_picture(
        &mut self,
        pane: &PreparedGlass,
        picture: &CachedPicture,
    ) -> Result<GlassPicture, ResolveError> {
        let texture = TextureCache::new();
        if !self
            .store
            .store_glass_picture(&texture, &picture.filtered, pane.filter_scale)
        {
            return Err(ResolveError::Allocation {
                region: picture.filtered.region,
                bytes: picture.filtered.rgba.len(),
            });
        }
        let region = picture.filtered.region;
        let dim = region.size()?;
        Ok(GlassPicture::one(
            texture,
            crate::read::Map64::translate(f64::from(region.x0), f64::from(region.y0)),
            dim,
            [region.x0, region.y0, region.x1, region.y1],
            Vec::new(),
        ))
    }

    fn pin_publication(&mut self, published: &PublishedGlass) {
        for part in &published.picture.parts {
            self.store.set_evictable(part.cache.id(), false);
        }
    }
}

#[cfg(test)]
mod tests {
    use iced_animate::filter::FilterList;

    use super::*;

    #[test]
    fn filter_reach_crosses_the_visible_plane_bounds_in_one_picture() {
        let region = Tile::new(-4, -4, 5, 5);
        let mut rgba = vec![0_u8; 9 * 9 * 4];
        let centre = (4 * 9 + 4) * 4;
        rgba[centre..centre + 4].copy_from_slice(&[255, 0, 0, 255]);
        let input = Picture::new(region, rgba).unwrap();
        let frost = crate::Frost {
            radius: 1.0,
            corners: iced_animate::Corners::ZERO,
            filter: FilterList::none(),
        };
        let plan = crate::effect::FrostPlan::resolve(&frost, 1.0).unwrap();
        let job = plan.job_over(
            crate::effect::TexelRect::new(0, 0, 9, 9),
            1.0,
            (i64::from(region.x0), i64::from(region.y0)),
        );
        let filtered = run_bgra_filter(&input, &job, region, None, true).unwrap();
        let centre = filtered.sample(0, 0).unwrap();
        let left = filtered.sample(-1, 0).unwrap();
        let right = filtered.sample(1, 0).unwrap();
        assert!(centre[3] > 0);
        assert_eq!(left, right);
        assert!(left[3] > 0);
    }
}
