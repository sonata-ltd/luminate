//! Unified O(N) paint-order glass evaluator shared by the software (`tiny-skia`)
//! and WGPU backends.
//!
//! Instead of constructing a whole-run O(N²) dependency graph and rasterising
//! the frame twice, [`prepare_paint_run`] partitions a composition run linearly
//! into paint-order [`PaintStep`]s:
//!
//! - [`PaintStep::PlainBatch`]: consecutive non-glass blocks sharing one CSS
//!   `isolation: isolate` stack, composited in a single pass onto the running
//!   surface `S` (or the active isolation layer).
//! - [`PaintStep::GlassPane`]: one logical glass pane in its own block (the
//!   common 2D case), resolved in place from the current running surface `S`
//!   (or its named/prepared source) and composited directly onto `S` per W3C
//!   Filter Effects Level 2 §2.1 Step 7.
//! - [`PaintStep::Block3d`]: a single contiguous `preserve-3d` block that mixes
//!   glass with other planes (or multiple crossing glass panes); back-to-front
//!   ordering with cycle breaking by painting order runs strictly within that
//!   one small block.

use std::collections::HashMap;

use iced_animate::compositing::BlendMode;
use iced_animate::transform::{Affine, Homography, Matrix3d};
use iced_core::{Rectangle, Size, Vector};

use super::{
    CachedPictureBytes, ExactVersion, GlassBackdrop, GlassPicture, GlassPlane, GlassPublication,
    Group, GroupFilter, GroupFilterPart, GroupMode, GroupPlane, GroupRole, PreparedGroups,
    PublishedGlass, ReaderFailure, ResolveError, Run, RunCache, RunOp, Tile, backdrop_version,
    charge_pane, fresh_root_version, marker_plane, named_input_region, nonempty_reader_box,
    reader_mirror_box, reader_piece_regions, reads_root, storage_windows,
};

/// Validated, backend-independent specification of one logical glass pane in a
/// prepared paint run.
#[derive(Debug, Clone)]
pub(crate) struct PreparedGlass {
    /// Stable pane identity (`GlassPlane::identity`).
    pub(crate) identity: crate::TextureCacheId,
    /// Painting-order indices in `Run::elements` belonging to this pane.
    pub(crate) pieces: Vec<usize>,
    /// Un-grown, clipped device-lattice output footprint (`F` output).
    pub(crate) output: Tile,
    /// Disjoint backdrop input windows on the device lattice (`B` inputs).
    pub(crate) inputs: Vec<Tile>,
    /// Effective mirror reflection bounds when `BackdropEdge::Mirror` is active.
    pub(crate) mirror_box: Option<Tile>,
    /// Scale factor used to resolve `FrostPlan` (`1.0` for Prepared/Transparent).
    pub(crate) filter_scale: f32,
    /// Exact 128-bit digest for cacheable non-root backdrops; `None` for `Root`.
    pub(crate) exact_version: Option<ExactVersion>,
    /// Published semantic version (`exact_version.0[0]` or fresh serial for `Root`).
    pub(crate) semantic_version: u64,
    /// Whether this pane reads the window prefix (`GlassBackdrop::Root`).
    pub(crate) reads_root: bool,
    /// Logical painting rank (`pieces[0]`).
    pub(crate) painting: usize,
    /// Authoritative group opacity in `0..=1`.
    pub(crate) opacity: f32,
    /// Authoritative CSS `mix-blend-mode`.
    pub(crate) blend: BlendMode,
}

impl PreparedGlass {
    /// Returns the validated [`GlassPlane`] payload from this pane's primary piece.
    pub(crate) fn payload<'a>(&self, run: &'a Run) -> &'a GlassPlane {
        run.elements[self.pieces[0]]
            .plane
            .glass
            .as_ref()
            .expect("validated glass payload")
    }

    /// Returns the union of this pane's backdrop input windows.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) fn input_union(&self) -> Result<Tile, ResolveError> {
        self.inputs
            .iter()
            .copied()
            .reduce(Tile::union)
            .ok_or_else(|| ResolveError::invalid_picture(self.output))
    }

    /// Builds the `FilterJob` mapping `input_region` to `self.output` with
    /// optional `mirror_box` and `shift` (shared by CPU and GPU backends).
    #[cfg_attr(not(any(feature = "tiny-skia", feature = "wgpu")), allow(dead_code))]
    pub(crate) fn frost_job(
        &self,
        plan: &crate::effect::FrostPlan,
        input_region: Tile,
        scale: f32,
        shift: (i64, i64),
    ) -> Result<crate::effect::FilterJob, ResolveError> {
        use crate::effect::TexelRect;

        let rel = |tile: Tile| {
            TexelRect::new(
                i64::from(tile.x0) - i64::from(input_region.x0),
                i64::from(tile.y0) - i64::from(input_region.y0),
                i64::from(tile.x1) - i64::from(input_region.x0),
                i64::from(tile.y1) - i64::from(input_region.y0),
            )
        };
        let anchor = (
            i64::from(input_region.x0)
                .checked_add(shift.0)
                .ok_or(ResolveError::InvalidFilter)?,
            i64::from(input_region.y0)
                .checked_add(shift.1)
                .ok_or(ResolveError::InvalidFilter)?,
        );
        let mut job = plan.job_over(rel(self.output), scale, anchor);
        if let Some(mirror) = self.mirror_box {
            job = job.with_mirror(rel(mirror));
        }
        Ok(job)
    }
}

/// One paint-order step in a prepared composition run.
#[derive(Debug, Clone)]
pub(crate) enum PaintStep {
    /// Coalesced consecutive non-glass elements sharing one `isolation` stack.
    PlainBatch {
        /// Indices into `Run::elements`, in painting order.
        elements: Vec<usize>,
        /// Active CSS `isolation: isolate` ancestor stack.
        isolation: Vec<u32>,
    },
    /// One logical glass pane in its own block (the common 2D UI case).
    GlassPane {
        /// Index into [`PreparedRun::panes`].
        glass_idx: usize,
        /// All `Run::elements` indices in this block (pane pieces plus any
        /// `sample_only` sibling witnesses), in painting order.
        elements: Vec<usize>,
        /// Active CSS `isolation: isolate` ancestor stack.
        isolation: Vec<u32>,
    },
    /// A contiguous `block` containing at least one glass pane together with
    /// another glass pane or at least one visible non-glass element (e.g. a
    /// `preserve-3d` rendering context).
    Block3d {
        /// Shared `RunElement::block` identifier.
        #[cfg_attr(not(test), allow(dead_code))]
        block: u32,
        /// All `Run::elements` indices in this block, in painting order.
        elements: Vec<usize>,
        /// Indices into [`PreparedRun::panes`] belonging to this block.
        glass_indices: Vec<usize>,
        /// Common CSS `isolation: isolate` prefix for this block.
        isolation: Vec<u32>,
    },
}

/// Complete backend-independent paint-order plan for one composition run.
#[derive(Debug, Clone)]
pub(crate) struct PreparedRun {
    /// Validated logical glass panes, indexed by `glass_idx`.
    pub(crate) panes: Vec<PreparedGlass>,
    /// Ordered paint steps (total elements across all steps is `O(N)`).
    pub(crate) steps: Vec<PaintStep>,
}

impl PreparedRun {
    /// Union of input windows for every glass pane that reads the window
    /// prefix (`GlassBackdrop::Root`), or `None` when none does.
    #[cfg(test)]
    pub(crate) fn root_input_region(&self) -> Option<Tile> {
        self.panes
            .iter()
            .filter(|pane| pane.reads_root)
            .flat_map(|pane| pane.inputs.iter().copied())
            .reduce(Tile::union)
    }
}

/// One glass pane scheduled inside a [`PaintStep::Block3d`], together with the
/// dense `glass_idx` panes in the SAME block excluded from its backdrop
/// (itself plus any later members of a 3D cycle broken by painting order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OrderedBlockGlass {
    /// Index into [`PreparedRun::panes`].
    pub(crate) glass_idx: usize,
    /// Dense `glass_idx` values excluded when evaluating this pane's backdrop.
    pub(crate) excluded: Vec<usize>,
}

/// Validated geometry for replaying or rebasing a [`PublishedGlass`] picture
/// into the current target lattice (shared by CPU and GPU backends).
#[derive(Debug, Clone)]
pub(crate) struct PreparedRebase {
    /// Prior publication's logical device-lattice region.
    pub(crate) prior_region: Tile,
    /// True when the current reader transform matches the published frame.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) same_lattice: bool,
    /// Homography mapping prior publication lattice coordinates into the current
    /// target lattice.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) current_from_prior: crate::read::Map64,
    /// Sampling read map from current target texels to prior region-local
    /// coordinates `[0..prior_width, 0..prior_height]`.
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) ownership_read: crate::read::ReadMap,
}

impl PreparedRebase {
    /// Validates `published`'s part storage/transforms and derives the rebase
    /// map into the current `reader` frame.
    pub(crate) fn new(
        published: &PublishedGlass,
        reader: &crate::ContextPlane,
        destination: Tile,
        to_device: Affine,
    ) -> Result<Self, ResolveError> {
        let invalid = || ResolveError::invalid_picture(destination);
        let [rx0, ry0, rx1, ry1] = published.picture.region;
        if rx0 >= rx1 || ry0 >= ry1 || published.picture.parts.is_empty() {
            return Err(invalid());
        }
        let prior_region = Tile::new(rx0, ry0, rx1, ry1);
        for part in &published.picture.parts {
            let [sx0, sy0, sx1, sy1] = part.storage;
            if i64::from(sx1) - i64::from(sx0) != i64::from(part.size.width)
                || i64::from(sy1) - i64::from(sy0) != i64::from(part.size.height)
                || part.size.width == 0
                || part.size.height == 0
                || part.to_device != crate::read::Map64::translate(f64::from(sx0), f64::from(sy0))
            {
                return Err(invalid());
            }
        }
        let current_reader = crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(reader.transform));
        let same_lattice = current_reader == published.reader_to_device;
        let current_from_prior = if same_lattice {
            crate::read::Map64::translate(0.0, 0.0)
        } else {
            current_reader.then_after(published.reader_to_device.inverse().ok_or_else(invalid)?)
        };
        let prior_rect = prior_region.to_rect();
        let ownership_read = crate::read::ReadMap::new(
            current_from_prior,
            prior_rect,
            (prior_rect.width, prior_rect.height),
        )
        .ok_or_else(invalid)?;
        Ok(Self {
            prior_region,
            same_lattice,
            current_from_prior,
            ownership_read,
        })
    }
}

/// Validated local-space geometry for one [`GroupFilterPart`] (`C -> G`),
/// shared by CPU and GPU backends.
#[derive(Debug, Clone)]
pub(crate) struct PostFilterSetup {
    /// Pixel size of the local `C = P over F` intermediate surface.
    pub(crate) source_size: Size<u32>,
    /// `[0, 0, source_size.width, source_size.height]`.
    pub(crate) source_region: Tile,
    /// `[0, 0, job.size().width, job.size().height]`.
    pub(crate) output_region: Tile,
    /// Affine mapping from group-local layout coordinates into `C` store texels.
    pub(crate) to_store: Affine,
    /// Homography mapping global device coordinates into `C` store texels.
    pub(crate) c_to_global: crate::read::Map64,
    /// Local planes `[local_reader, ..local_pictures]` for forming `C`.
    pub(crate) planes: Vec<crate::ContextPlane>,
}

impl PostFilterSetup {
    /// Validates `part` dimensions and computes the `C` store transforms.
    pub(crate) fn new(
        filter: &GroupFilter,
        part: &GroupFilterPart,
        to_device: Affine,
    ) -> Result<Self, ResolveError> {
        let zero = Tile::new(0, 0, 0, 0);
        let job = &part.job;
        let source_bounds = part.source_bounds;
        let dim = |value: f32| {
            let rounded = value.round().max(1.0);
            (rounded.is_finite() && f64::from(rounded) <= f64::from(u32::MAX))
                .then_some(rounded as u32)
        };
        let source_size = dim(source_bounds.width * job.scale())
            .zip(dim(source_bounds.height * job.scale()))
            .map(|(width, height)| Size::new(width, height))
            .ok_or_else(|| ResolveError::invalid_picture(zero))?;
        let source_region = Tile::from_grid([0, 0], source_size)?;
        let output_region = Tile::from_grid([0, 0], job.size())?;
        let _ = output_region.size()?;
        let to_store = Affine::with_scale(job.scale(), job.scale())
            * Affine::with_translation(Vector::new(-source_bounds.x, -source_bounds.y));
        let local_to_global = crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(filter.local_to_run));
        let c_to_global = crate::read::Map64::from_affine(to_store).then_after(
            local_to_global
                .inverse()
                .ok_or_else(|| ResolveError::invalid_picture(source_region))?,
        );
        let mut planes = Vec::with_capacity(1 + filter.local_pictures.len());
        planes.push(filter.local_reader.clone());
        planes.extend(filter.local_pictures.iter().cloned());
        Ok(Self {
            source_size,
            source_region,
            output_region,
            to_store,
            c_to_global,
            planes,
        })
    }
}

/// Builds the synthetic [`Group`] slice for local `C = P over F` compositing:
/// the first `reader_count` planes are [`GroupRole::Reader`] and the rest are
/// [`GroupRole::Picture`].
#[cfg_attr(not(any(feature = "tiny-skia", feature = "wgpu")), allow(dead_code))]
pub(crate) fn post_filter_groups(reader_count: usize, total: usize) -> Vec<Option<Group>> {
    (0..total)
        .map(|index| {
            Some(Group {
                identity: 0,
                role: if index < reader_count {
                    GroupRole::Reader
                } else {
                    GroupRole::Picture
                },
                mode: GroupMode::BackdropPicture,
                opacity: 1.0,
                blend: BlendMode::Normal,
            })
        })
        .collect()
}

/// Returns `true` when two named-backdrop source pieces belong to the same
/// grid, scale, placement, filter, and lattice-shift regime.
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) fn named_parts_compatible(
    a: &crate::node::NamedGlassSource,
    b: &crate::node::NamedGlassSource,
) -> bool {
    let same_grid = match (a.window, b.window) {
        (None, None) => true,
        (Some(wa), Some(wb)) => wa[2..] == wb[2..],
        _ => false,
    };
    same_grid
        && b.source_scale == a.source_scale
        && b.to_target == a.to_target
        && b.filter == a.filter
        && b.filter_scale == a.filter_scale
        && b.lattice_shift == a.lattice_shift
}

/// Resolves the pooled mip window for a single plane carrying a snapshot over
/// `device_rect`, returning `(mip, mip_bounds)` when a mip level is selected.
pub(crate) fn resolve_mip_window_for<R: crate::record::SnapshotRenderer>(
    renderer: &mut R,
    plane: &crate::ContextPlane,
    to_device: Affine,
    source_size: Size<u32>,
    device_rect: Rectangle,
) -> Option<(crate::snapshot::Window, Rectangle)> {
    let sampling = plane.snapshot.as_ref()?;
    let read = crate::sampling::WindowRead::new(plane, to_device, source_size)?;
    let centre = (
        device_rect.x + device_rect.width * 0.5,
        device_rect.y + device_rect.height * 0.5,
    );
    sampling.resolve_mip_window(
        renderer,
        &read.read,
        read.domain,
        read.grid,
        device_rect,
        centre,
        plane.layer(),
    )
}

/// Applies a resolved pooled mip window to `plane` in place.
pub(crate) fn apply_mip_window(
    plane: &mut crate::ContextPlane,
    mip: crate::snapshot::Window,
    mip_bounds: Rectangle,
) {
    plane.bounds = mip_bounds;
    plane.window = None;
    plane.sample_grid = None;
    plane.mip_window = Some((mip.origin, mip.level_size));
    plane.cache = mip.cache;
}

/// Resolves pooled mip windows on non-glass planes carrying a version-owned
/// snapshot (shared by `TinySkiaRenderer` and `WgpuRenderer`).
pub(crate) fn resolve_plane_mips<'a, R: crate::record::SnapshotRenderer>(
    renderer: &mut R,
    planes: impl IntoIterator<Item = &'a mut crate::ContextPlane>,
    to_device: Affine,
    shown: Rectangle,
    use_layer_bounds: bool,
    texture_size: impl Fn(&R, crate::TextureCacheId) -> Option<Size<u32>>,
) {
    for plane in planes {
        if plane.glass.is_some() || plane.snapshot.is_none() {
            continue;
        }
        let Some(size) = texture_size(renderer, plane.cache.id()) else {
            continue;
        };
        let source_rect = if use_layer_bounds {
            plane.layer()
        } else {
            plane.content
        };
        let Some(raster) = (Homography::from(to_device) * plane.transform.flatten())
            .map_bounds(source_rect)
            .and_then(|projected| projected.intersection(&shown))
        else {
            continue;
        };
        if let Some((mip, mip_bounds)) =
            resolve_mip_window_for(renderer, plane, to_device, size, raster)
        {
            apply_mip_window(plane, mip, mip_bounds);
        }
    }
}

/// Synchronises a CSS `isolation: isolate` layer stack `(id, layer)` to `want`,
/// popping layers past the longest common prefix and pushing new layers for the
/// remaining suffix (shared by CPU and GPU main & overhang-replay stacks).
#[cfg_attr(not(any(feature = "tiny-skia", feature = "wgpu")), allow(dead_code))]
pub(crate) fn sync_iso_stack<T>(
    stack: &mut Vec<(u32, T)>,
    want: &[u32],
    mut pop_one: impl FnMut(T, Option<&mut T>),
    mut push_one: impl FnMut(u32) -> T,
) {
    let lcp = stack
        .iter()
        .zip(want)
        .take_while(|((id, _), want_id)| id == *want_id)
        .count();
    while stack.len() > lcp {
        if let Some((_, top)) = stack.pop() {
            let parent = stack.last_mut().map(|(_, layer)| layer);
            pop_one(top, parent);
        }
    }
    while stack.len() < want.len() {
        let id = want[stack.len()];
        let layer = push_one(id);
        stack.push((id, layer));
    }
}

/// Resolves the grown named-backdrop piece regions for a `GlassBackdrop::Named`
/// pane (shared by CPU and GPU named validation & capture).
#[cfg_attr(not(any(feature = "tiny-skia", feature = "wgpu")), allow(dead_code))]
pub(crate) fn named_piece_regions(
    run: &Run,
    pane: &PreparedGlass,
    to_device: Affine,
) -> Result<Vec<(usize, Tile)>, ResolveError> {
    let payload = pane.payload(run);
    let GlassBackdrop::Named(named) = &payload.backdrop else {
        return Err(ResolveError::InvalidFilter);
    };
    let resolved = crate::effect::FrostPlan::resolve(&payload.frost, named.filter_scale)
        .ok_or(ResolveError::InvalidFilter)?;
    reader_piece_regions(run, &pane.pieces, to_device, Some(&resolved))
}

/// Computes the union device bounding box of all visible (non-`sample_only`)
/// planes in `planes`, or `None` when none has a non-empty device box.
pub(crate) fn union_visible_bbox(
    planes: &[crate::ContextPlane],
    to_device: Affine,
) -> Option<Tile> {
    planes
        .iter()
        .filter(|plane| !plane.sample_only)
        .filter_map(|plane| crate::context::plane_device_bbox(plane, to_device))
        .filter(|&bbox| nonempty_reader_box(bbox))
        .map(|bbox| Tile::new(bbox[0], bbox[1], bbox[2], bbox[3]))
        .reduce(Tile::union)
}

/// Returns `true` when `tile` extends outside `inner` (or `inner` is `None`).
pub(crate) fn tile_extends_outside(tile: Tile, inner: Option<Tile>) -> bool {
    inner.is_none_or(|inner| {
        tile.x0 < inner.x0 || tile.y0 < inner.y0 || tile.x1 > inner.x1 || tile.y1 > inner.y1
    })
}

/// Locates the best [`GroupRole::Reader`] plane in `grouped` for `glass_idx`
/// to serve as the depth marker inside a 3D block.
pub(crate) fn block_marker_index(
    grouped: &PreparedGroups,
    glass_idx: usize,
    region: Tile,
) -> Result<usize, ResolveError> {
    let is_reader = |role: &GroupPlane| {
        role.group
            .as_ref()
            .is_some_and(|g| g.identity == glass_idx && g.role == GroupRole::Reader)
    };
    grouped
        .roles
        .iter()
        .enumerate()
        .find(|(idx, role)| {
            is_reader(role)
                && grouped.planes[*idx].bounds.width > 0.0
                && grouped.planes[*idx].bounds.height > 0.0
        })
        .or_else(|| {
            grouped
                .roles
                .iter()
                .enumerate()
                .find(|(_, role)| is_reader(role))
        })
        .map(|(idx, _)| idx)
        .ok_or_else(|| ResolveError::invalid_picture(region))
}

/// Partitions `outer \ inner` into up to four disjoint non-empty strips so
/// overhanging pixels outside the cached target can be evaluated without
/// touching `outer ∩ inner`.
pub(crate) fn complement_strips(outer: Tile, inner: Option<Tile>) -> [Option<Tile>; 4] {
    let Some(cut) = inner.and_then(|tile| outer.intersect(tile)) else {
        return [Some(outer), None, None, None];
    };
    let tile = |x0: i32, y0: i32, x1: i32, y1: i32| {
        (x0 < x1 && y0 < y1).then(|| Tile::new(x0, y0, x1, y1))
    };
    [
        tile(outer.x0, outer.y0, outer.x1, cut.y0),
        tile(outer.x0, cut.y1, outer.x1, outer.y1),
        tile(outer.x0, cut.y0, cut.x0, cut.y1),
        tile(cut.x1, cut.y0, outer.x1, cut.y1),
    ]
}

fn publication_metadata(
    run: &Run,
    pane: &PreparedGlass,
    to_device: Affine,
) -> Option<(GlassPublication, u64, u64, crate::read::Map64)> {
    let payload = pane.payload(run);
    // A capture replays an immutable previous-frame token into a different
    // target lattice; its rebased output must never overwrite the live token.
    if matches!(
        payload.backdrop,
        GlassBackdrop::Prepared(_) | GlassBackdrop::NamedPrepared(_)
    ) {
        return None;
    }
    let publication = payload.publication.clone()?;
    let (source_epoch, placement_epoch) = match &payload.backdrop {
        GlassBackdrop::Named(named) => (named.epoch, named.placement_epoch),
        GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
            (published.source_epoch, published.placement_epoch)
        }
        GlassBackdrop::NamedTransparent | GlassBackdrop::Root => (pane.semantic_version, 0),
    };
    let reader_to_device = crate::read::Map64::from_affine(to_device)
        .then_after(crate::read::Map64::from_plane(payload.reader.transform));
    Some((publication, source_epoch, placement_epoch, reader_to_device))
}

struct PendingPublication {
    slot: GlassPublication,
    published: PublishedGlass,
}

fn build_publication<B: GlassBackend>(
    backend: &mut B,
    run: &Run,
    pane: &PreparedGlass,
    picture: &B::Picture,
    to_device: Affine,
) -> Result<Option<PendingPublication>, ResolveError> {
    let Some((slot, source_epoch, placement_epoch, reader_to_device)) =
        publication_metadata(run, pane, to_device)
    else {
        return Ok(None);
    };
    if let Some(existing) = slot.snapshot().filter(|existing| {
        existing.semantic_version == pane.semantic_version
            && existing.source_epoch == source_epoch
            && existing.placement_epoch == placement_epoch
            && existing.reader_to_device == reader_to_device
            && !existing.picture.parts.is_empty()
            && existing
                .picture
                .parts
                .iter()
                .all(|part| backend.is_published_part_resident(part.cache.id()))
    }) {
        return Ok(Some(PendingPublication {
            slot,
            published: existing,
        }));
    }
    let stored = backend.store_publication_picture(pane, picture)?;
    Ok(Some(PendingPublication {
        slot,
        published: PublishedGlass {
            picture: stored,
            reader_to_device,
            source_epoch,
            placement_epoch,
            semantic_version: pane.semantic_version,
        },
    }))
}

fn longest_common_prefix<'a>(a: &'a [u32], b: &[u32]) -> &'a [u32] {
    let len = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    &a[..len]
}

fn extends_outside(bbox: [i32; 4], bounds: Tile) -> bool {
    bbox[0] < bounds.x0 || bbox[1] < bounds.y0 || bbox[2] > bounds.x1 || bbox[3] > bounds.y1
}

/// Single linear O(N) pass that validates every glass element, charges per-pane
/// reader storage budgets, computes disjoint input windows, and partitions the
/// run into paint-order [`PaintStep`]s (with NO O(N²) dependency graph).
#[allow(
    clippy::too_many_lines,
    reason = "single linear pass validates panes, computes footprints and partitions steps"
)]
pub(crate) fn prepare_paint_run(
    run: &Run,
    to_device: Affine,
    whole: Tile,
    source_scale: impl Fn(crate::TextureCacheId) -> Option<f32>,
) -> Result<PreparedRun, ReaderFailure> {
    struct GlassAccum {
        identity: crate::TextureCacheId,
        pieces: Vec<usize>,
        block: u32,
        support: Option<Matrix3d>,
        opacity_bits: u32,
        opacity: f32,
        blend: BlendMode,
        block_run: usize,
    }

    struct BlockRun {
        block: u32,
        elements: Vec<usize>,
        glass_indices: Vec<usize>,
        has_visible_plain: bool,
        isolation: Vec<u32>,
        same_isolation: bool,
    }

    let mut id_to_idx: HashMap<crate::TextureCacheId, usize> = HashMap::new();
    let mut accums: Vec<GlassAccum> = Vec::new();
    let mut root_sources: Vec<Tile> = vec![whole];
    let mut push_overhang = |plane: &crate::ContextPlane| {
        if let Some(bbox) = crate::context::plane_device_bbox(plane, to_device)
            && nonempty_reader_box(bbox)
            && extends_outside(bbox, whole)
        {
            root_sources.push(Tile::new(bbox[0], bbox[1], bbox[2], bbox[3]));
        }
    };

    let mut block_runs: Vec<BlockRun> = Vec::new();
    for (index, element) in run.elements.iter().enumerate() {
        let current_run_idx = match block_runs.last() {
            Some(last) if last.block == element.block => block_runs.len() - 1,
            _ => {
                block_runs.push(BlockRun {
                    block: element.block,
                    elements: Vec::new(),
                    glass_indices: Vec::new(),
                    has_visible_plain: false,
                    isolation: element.plane.isolation.clone(),
                    same_isolation: true,
                });
                block_runs.len() - 1
            }
        };
        let block_run = &mut block_runs[current_run_idx];
        if block_run.isolation != element.plane.isolation {
            block_run.same_isolation = false;
            let lcp_len =
                longest_common_prefix(&block_run.isolation, &element.plane.isolation).len();
            block_run.isolation.truncate(lcp_len);
        }
        block_run.elements.push(index);

        let Some(glass) = &element.plane.glass else {
            if !element.plane.sample_only {
                block_run.has_visible_plain = true;
                push_overhang(&element.plane);
            }
            continue;
        };

        if glass.root != run.root.id() {
            return Err(ResolveError::WrongRoot {
                identity: glass.identity,
                named: glass.root,
                run: run.root.id(),
            }
            .into());
        }
        let RunOp::Glass { opacity, blend } = element.plane.op else {
            return Err(ResolveError::InvalidOpacity { element: index }.for_reader(glass.identity));
        };
        if !(opacity.is_finite() && (0.0..=1.0).contains(&opacity)) {
            return Err(ResolveError::InvalidOpacity { element: index }.for_reader(glass.identity));
        }
        if glass.reader.support != element.plane.support {
            return Err(ResolveError::InvalidGroup { element: index }.for_reader(glass.identity));
        }
        let opacity_bits = opacity.to_bits();
        let glass_idx = if let Some(&existing_idx) = id_to_idx.get(&glass.identity) {
            let existing = &mut accums[existing_idx];
            if existing.block != element.block
                || existing.block_run != current_run_idx
                || existing.support != element.plane.support
                || existing.opacity_bits != opacity_bits
                || existing.blend != blend
            {
                return Err(
                    ResolveError::InvalidGroup { element: index }.for_reader(glass.identity)
                );
            }
            existing.pieces.push(index);
            existing_idx
        } else {
            let new_idx = accums.len();
            id_to_idx.insert(glass.identity, new_idx);
            accums.push(GlassAccum {
                identity: glass.identity,
                pieces: vec![index],
                block: element.block,
                support: element.plane.support,
                opacity_bits,
                opacity,
                blend,
                block_run: current_run_idx,
            });
            block_run.glass_indices.push(new_idx);
            new_idx
        };

        // Track overhanging reader, picture, and post-filter output extents.
        if !(element.plane.sample_only && glass.picture.is_none()) {
            let reader_plane = if glass.picture.is_none() {
                &element.plane
            } else {
                &glass.reader
            };
            push_overhang(reader_plane);
            if let Some(filter) = &glass.post_filter {
                if accums[glass_idx].pieces[0] == index {
                    for output_plane in &filter.output_planes {
                        push_overhang(output_plane);
                    }
                }
            } else if glass.picture.is_some() {
                push_overhang(&element.plane);
            }
        }
    }

    let mut panes = Vec::with_capacity(accums.len());
    for accum in accums {
        let identity = accum.identity;
        let first = accum.pieces[0];
        let payload = run.elements[first]
            .plane
            .glass
            .as_ref()
            .expect("collected glass payload");
        let is_root = reads_root(&payload.backdrop);
        let filter_scale = match &payload.backdrop {
            GlassBackdrop::Named(named) => named.filter_scale,
            GlassBackdrop::Root => source_scale(payload.source.id())
                .ok_or_else(|| ResolveError::InvalidFilter.for_reader(identity))?,
            GlassBackdrop::Prepared(_)
            | GlassBackdrop::NamedPrepared(_)
            | GlassBackdrop::NamedTransparent => 1.0,
        };
        let plan = if matches!(
            payload.backdrop,
            GlassBackdrop::Prepared(_)
                | GlassBackdrop::NamedPrepared(_)
                | GlassBackdrop::NamedTransparent
        ) {
            None
        } else {
            Some(
                crate::effect::FrostPlan::resolve(&payload.frost, filter_scale)
                    .ok_or_else(|| ResolveError::InvalidFilter.for_reader(identity))?,
            )
        };

        let mut output: Option<Tile> = None;
        let mut piece_inputs = Vec::with_capacity(accum.pieces.len());
        for &piece in &accum.pieces {
            let Some(bbox) =
                crate::context::plane_device_bbox(&marker_plane(run, piece), to_device)
            else {
                continue;
            };
            if !nonempty_reader_box(bbox) {
                continue;
            }
            let tile = Tile::new(bbox[0], bbox[1], bbox[2], bbox[3]);
            output = Some(output.map_or(tile, |acc| acc.union(tile)));
            let glass = run.elements[piece]
                .plane
                .glass
                .as_ref()
                .expect("collected reader");
            let part = match &plan {
                Some(plan) if matches!(glass.backdrop, GlassBackdrop::Named(_)) => {
                    named_input_region(tile, glass, plan, to_device)
                        .map_err(|err| err.for_reader(identity))?
                }
                _ => tile,
            };
            piece_inputs.push(part);
        }
        let Some(output) = output else {
            return Err(ResolveError::EmptyReaderRegion { identity }.into());
        };

        let (inputs, mirror_box) = match &plan {
            Some(plan) if !payload.mirror => {
                let sources = if is_root {
                    root_sources.as_slice()
                } else {
                    piece_inputs.as_slice()
                };
                (storage_windows(output, plan, sources), None)
            }
            Some(plan) => {
                let border = reader_mirror_box(run, &accum.pieces, to_device)
                    .map_err(|err| err.for_reader(identity))?;
                let effective_border = if is_root {
                    border.intersect(whole).unwrap_or(output)
                } else {
                    border
                };
                let shift = match &payload.backdrop {
                    GlassBackdrop::Named(named) => named.lattice_shift,
                    _ => (0, 0),
                };
                let shift_rect = |rect: crate::effect::TexelRect, (dx, dy): (i64, i64)| {
                    crate::effect::TexelRect::new(
                        rect.x0.saturating_add(dx),
                        rect.y0.saturating_add(dy),
                        rect.x1.saturating_add(dx),
                        rect.y1.saturating_add(dy),
                    )
                };
                let visible_output = output.intersect(effective_border).unwrap_or(output);
                let needed = shift_rect(
                    plan.mirrored_input(
                        shift_rect(effective_border.texels(), shift),
                        shift_rect(visible_output.texels(), shift),
                    ),
                    (-shift.0, -shift.1),
                );
                let captured = Tile::from_texels(needed)
                    .and_then(|tile| tile.intersect(effective_border))
                    .unwrap_or(visible_output);
                (vec![captured.union(visible_output)], Some(effective_border))
            }
            None => (vec![output], None),
        };
        if inputs.is_empty() {
            return Err(ResolveError::EmptyReaderRegion { identity }.into());
        }

        let retained = inputs
            .iter()
            .try_fold(0_u64, |acc, tile| acc.checked_add(tile.rgba8_bytes()?));
        charge_pane(
            retained.and_then(|bytes| bytes.checked_add(output.rgba8_bytes()?)),
            identity,
        )
        .map_err(|err| err.for_reader(identity))?;

        let (exact_version, semantic_version) = if is_root {
            (None, fresh_root_version())
        } else {
            let exact = backdrop_version(run, identity, &accum.pieces, to_device);
            (Some(exact), exact.0[0])
        };
        panes.push(PreparedGlass {
            identity,
            pieces: accum.pieces,
            output,
            inputs,
            mirror_box,
            filter_scale,
            exact_version,
            semantic_version,
            reads_root: is_root,
            painting: first,
            opacity: accum.opacity,
            blend: accum.blend,
        });
    }

    let mut steps: Vec<PaintStep> = Vec::with_capacity(block_runs.len());
    for block_run in block_runs {
        if block_run.glass_indices.is_empty() {
            if block_run.same_isolation
                && let Some(PaintStep::PlainBatch {
                    elements,
                    isolation,
                }) = steps.last_mut()
                && *isolation == block_run.isolation
            {
                elements.extend(block_run.elements);
                continue;
            }
            steps.push(PaintStep::PlainBatch {
                elements: block_run.elements,
                isolation: block_run.isolation,
            });
        } else if block_run.glass_indices.len() == 1
            && !block_run.has_visible_plain
            && block_run.same_isolation
        {
            steps.push(PaintStep::GlassPane {
                glass_idx: block_run.glass_indices[0],
                elements: block_run.elements,
                isolation: block_run.isolation,
            });
        } else {
            steps.push(PaintStep::Block3d {
                block: block_run.block,
                elements: block_run.elements,
                glass_indices: block_run.glass_indices,
                isolation: block_run.isolation,
            });
        }
    }

    Ok(PreparedRun { panes, steps })
}

/// Expands `elements` (for a `PlainBatch`, `GlassPane`, or `Block3d`) into
/// ordinary and grouped coverage roles, setting `group.identity` to each pane's
/// `glass_idx` in [`PreparedRun::panes`].
pub(crate) fn prepare_group_planes(
    run: &Run,
    panes: &[PreparedGlass],
    elements: &[usize],
    glass_indices: &[usize],
) -> PreparedGroups {
    let id_to_idx: HashMap<crate::TextureCacheId, (usize, u64)> = glass_indices
        .iter()
        .map(|&glass_idx| {
            (
                panes[glass_idx].identity,
                (glass_idx, crate::sampling::fresh_family()),
            )
        })
        .collect();

    let cap = if glass_indices.is_empty() {
        elements.len()
    } else {
        elements.len() * 2
    };
    let mut planes = Vec::with_capacity(cap);
    let mut roles = Vec::with_capacity(cap);
    for &original in elements {
        let element = &run.elements[original];
        let Some(glass) = &element.plane.glass else {
            let mut plane = element.plane.clone();
            plane.block = element.block;
            planes.push(plane);
            roles.push(GroupPlane {
                original,
                painting: original,
                group: None,
                post: None,
            });
            continue;
        };
        let &(glass_idx, reader_family) = id_to_idx
            .get(&glass.identity)
            .expect("validated glass identity");
        expand_one_glass_piece(
            run,
            original,
            &panes[glass_idx],
            glass_idx,
            reader_family,
            &mut planes,
            &mut roles,
        );
    }
    PreparedGroups { planes, roles }
}

fn expand_one_glass_piece(
    run: &Run,
    original: usize,
    pane: &PreparedGlass,
    glass_idx: usize,
    reader_family: u64,
    planes: &mut Vec<crate::ContextPlane>,
    roles: &mut Vec<GroupPlane>,
) {
    let element = &run.elements[original];
    let glass = element
        .plane
        .glass
        .as_ref()
        .expect("validated glass element");
    if element.plane.sample_only && glass.picture.is_none() {
        return;
    }
    let mode = if glass.post_filter.is_some() {
        GroupMode::FilteredGroup
    } else {
        GroupMode::BackdropPicture
    };
    let push_role = |mut plane: crate::ContextPlane,
                     role: GroupRole,
                     post: Option<usize>,
                     planes: &mut Vec<crate::ContextPlane>,
                     roles: &mut Vec<GroupPlane>| {
        plane.block = element.block;
        plane.isolation.clone_from(&element.plane.isolation);
        plane.glass = None;
        plane.op = RunOp::Over;
        plane.opacity = 1.0;
        planes.push(plane);
        roles.push(GroupPlane {
            original,
            painting: pane.painting,
            group: Some(Group {
                identity: glass_idx,
                role,
                mode,
                opacity: pane.opacity,
                blend: pane.blend,
            }),
            post,
        });
    };

    let mut reader = if glass.picture.is_none() {
        element.plane.clone()
    } else {
        (*glass.reader).clone()
    };
    let samples_reader =
        glass.picture.is_none() || (reader.bounds.width > 0.0 && reader.bounds.height > 0.0);
    reader.sample_family = if samples_reader { reader_family } else { 0 };
    push_role(reader, GroupRole::Reader, None, planes, roles);

    if let Some(filter) = &glass.post_filter {
        if pane.painting == original {
            for (post, output) in filter.output_planes.iter().enumerate() {
                push_role(
                    output.clone(),
                    GroupRole::Picture,
                    Some(post),
                    planes,
                    roles,
                );
            }
        }
    } else if let Some(picture) = &glass.picture {
        let mut plane = element.plane.clone();
        plane.cache.clone_from(picture);
        push_role(plane, GroupRole::Picture, None, planes, roles);
    }
}

/// Orders the glass panes inside a single [`PaintStep::Block3d`] back-to-front,
/// breaking any 3D mutual-behind cycles by painting order (`pane.painting`).
///
/// Only called for `Block3d` steps; never touches panes outside the block.
pub(crate) fn order_3d_block_glasses(
    run: &Run,
    panes: &[PreparedGlass],
    grouped: &PreparedGroups,
    glass_indices: &[usize],
    to_device: Affine,
) -> Vec<OrderedBlockGlass> {
    let k = glass_indices.len();
    if k <= 1 {
        return glass_indices
            .iter()
            .map(|&g| OrderedBlockGlass {
                glass_idx: g,
                excluded: vec![g],
            })
            .collect();
    }

    let grouped_bboxes: Vec<Option<[i32; 4]>> = grouped
        .planes
        .iter()
        .map(|plane| crate::context::plane_device_bbox(plane, to_device))
        .collect();
    let local_of: HashMap<usize, usize> = glass_indices
        .iter()
        .enumerate()
        .map(|(local, &glass_idx)| (glass_idx, local))
        .collect();

    let mut behind: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (a, &ga) in glass_indices.iter().enumerate() {
        let pane_a = &panes[ga];
        if !pane_a.reads_root {
            continue;
        }
        let marker_piece = pane_a
            .pieces
            .iter()
            .copied()
            .find(|&piece| {
                crate::context::plane_device_bbox(&marker_plane(run, piece), to_device)
                    .is_some_and(nonempty_reader_box)
            })
            .unwrap_or(pane_a.pieces[0]);
        let marker = marker_plane(run, marker_piece);

        for (idx, role) in grouped.roles.iter().enumerate() {
            let Some(group) = &role.group else {
                continue;
            };
            let is_reader_or_filtered_picture = group.role == GroupRole::Reader
                || (group.role == GroupRole::Picture && group.mode == GroupMode::FilteredGroup);
            if !is_reader_or_filtered_picture || group.identity == ga {
                continue;
            }
            let Some(&b) = local_of.get(&group.identity) else {
                continue;
            };
            if behind[a].contains(&b) {
                continue;
            }
            let Some(bbox) = grouped_bboxes[idx] else {
                continue;
            };
            let overlaps = pane_a.inputs.iter().any(|input| {
                bbox[0] < input.x1 && bbox[2] > input.x0 && bbox[1] < input.y1 && bbox[3] > input.y0
            });
            if overlaps
                && crate::context::can_be_behind(
                    &grouped.planes[idx],
                    role.painting,
                    &marker,
                    pane_a.painting,
                    to_device,
                    bbox,
                )
            {
                behind[a].push(b);
            }
        }
    }

    let mut remaining: Vec<usize> = (0..k).collect();
    remaining.sort_by_key(|&local| (panes[glass_indices[local]].painting, local));
    let mut done = vec![false; k];
    let mut order = Vec::with_capacity(k);
    while !remaining.is_empty() {
        let ready = remaining
            .iter()
            .position(|&a| behind[a].iter().all(|&b| b == a || done[b]));
        let a = remaining.remove(ready.unwrap_or(0));
        let ga = glass_indices[a];
        let mut excluded = vec![ga];
        for &b in &behind[a] {
            if b != a && !done[b] {
                excluded.push(glass_indices[b]);
            }
        }
        done[a] = true;
        order.push(OrderedBlockGlass {
            glass_idx: ga,
            excluded,
        });
    }
    order
}

/// Backend contract for the unified O(N) paint-order glass evaluator.
///
/// Implemented by [`super::soft::SoftBackend`] (CPU `tiny-skia`) and by
/// [`super::gpu::GpuBackend`] (WGPU). All paint-order orchestration, caching,
/// 3D-block scheduling, and atomic publication commits live once in
/// [`evaluate_paint_run`].
pub(crate) trait GlassBackend {
    /// Complete evaluated glass picture (filtered backdrop `F` plus optional
    /// post-filter outputs `G`), held in [`RunCache`] for cacheable panes.
    type Picture: Clone + CachedPictureBytes;

    /// Unfiltered backdrop input(s) passed from backdrop acquisition into
    /// [`Self::filter_backdrop`].
    type Backdrop;

    /// Pre-validates backend-specific pane constraints BEFORE any step mutates
    /// the running target so [`super::admit_run_with`] can degrade or drop a
    /// failing pane cleanly. Shared `PreparedRebase` and `PostFilterSetup`
    /// checks have already run.
    fn validate_pane(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        rebase: Option<&PreparedRebase>,
        post_setups: &[PostFilterSetup],
        to_device: Affine,
    ) -> Result<(), ResolveError>;

    /// Synchronises the active CSS `isolation: isolate` stack to `want`.
    fn sync_isolation(&mut self, want: &[u32]) -> Result<(), ResolveError>;

    /// Captures the unfiltered root backdrop over `pane.inputs` from the
    /// current running surface `S` flattened with open isolation layers (plus
    /// any overhanging earlier planes outside the target).
    fn snapshot_root_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        to_device: Affine,
    ) -> Result<Self::Backdrop, ResolveError>;

    /// Captures the depth-filtered root backdrop for one root glass pane inside
    /// a [`PaintStep::Block3d`]: combines the running surface before the block
    /// with only this block's non-excluded planes behind `glass_idx`'s marker.
    #[allow(clippy::too_many_arguments)]
    fn snapshot_3d_root_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        glass_idx: usize,
        excluded: &[usize],
        grouped: &PreparedGroups,
        block_pictures: &HashMap<usize, Self::Picture>,
        isolation: &[u32],
        to_device: Affine,
    ) -> Result<Self::Backdrop, ResolveError>;

    /// Captures the unfiltered named-source backdrop over `pane.inputs`.
    fn capture_named_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        to_device: Affine,
    ) -> Result<Self::Backdrop, ResolveError>;

    /// Acquires (and rebases if needed) an already-published `Prepared` or
    /// `NamedPrepared` filtered picture `F`.
    fn acquire_prepared_picture(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        published: &PublishedGlass,
        to_device: Affine,
    ) -> Result<Self::Picture, ResolveError>;

    /// Acquires a transparent filtered picture `F` for a `NamedTransparent` pane.
    fn acquire_transparent_picture(
        &mut self,
        pane: &PreparedGlass,
    ) -> Result<Self::Picture, ResolveError>;

    /// Optional cross-run shared named-`F` cache lookup (used by WGPU's
    /// `named_cache`; CPU defaults to `None`).
    fn lookup_shared_named(
        &mut self,
        _run: &Run,
        _pane: &PreparedGlass,
        _to_device: Affine,
    ) -> Option<Self::Picture> {
        None
    }

    /// Optional cross-run shared named-`F` cache insertion (used by WGPU's
    /// `named_cache`; CPU defaults to a no-op).
    fn insert_shared_named(&mut self, _run: &Run, _pane: &PreparedGlass, _picture: &Self::Picture) {
    }

    /// Runs the pane's backdrop `Frost` filter on `backdrop` to produce `F`.
    fn filter_backdrop(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        backdrop: Self::Backdrop,
        to_device: Affine,
    ) -> Result<Self::Picture, ResolveError>;

    /// Runs the pane's authored post-C CSS filter (`C = P over F -> G`) when
    /// present, attaching the resulting `G` outputs to `picture`.
    fn run_post_filter(
        &mut self,
        run: &Run,
        pane: &PreparedGlass,
        picture: &mut Self::Picture,
        to_device: Affine,
    ) -> Result<(), ResolveError>;

    /// Composites a prepared group of planes (a plain batch, one glass pane, or
    /// one 3D block) onto the active layer (`iso_stack.last()` or base `S`) and
    /// records overhang when its visible bbox extends outside the target.
    fn composite_grouped(
        &mut self,
        run: &Run,
        grouped: PreparedGroups,
        pictures: HashMap<usize, Self::Picture>,
        isolation: &[u32],
        to_device: Affine,
    ) -> Result<(), ResolveError>;

    /// Returns whether a previously published part texture remains resident.
    fn is_published_part_resident(&self, id: crate::TextureCacheId) -> bool;

    /// Stores `picture`'s filtered `F` into the backend's texture store and
    /// returns the corresponding [`GlassPicture`] publication descriptor.
    fn store_publication_picture(
        &mut self,
        pane: &PreparedGlass,
        picture: &Self::Picture,
    ) -> Result<GlassPicture, ResolveError>;

    /// Optional hook to pin committed publication textures against eviction
    /// once the entire run has succeeded.
    fn pin_publication(&mut self, _published: &PublishedGlass) {}

    /// Test-only hook invoked whenever a glass pane's picture is resolved.
    #[cfg(test)]
    fn record_resolved_picture(&mut self, _pane: &PreparedGlass, _picture: &Self::Picture) {}
}

fn validate_pane_common(
    run: &Run,
    pane: &PreparedGlass,
    to_device: Affine,
) -> Result<(Option<PreparedRebase>, Vec<PostFilterSetup>), ResolveError> {
    let payload = pane.payload(run);
    let rebase = match &payload.backdrop {
        GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => Some(
            PreparedRebase::new(published, &payload.reader, pane.output, to_device)?,
        ),
        GlassBackdrop::Named(_) | GlassBackdrop::Root | GlassBackdrop::NamedTransparent => None,
    };
    let mut post_setups = Vec::new();
    if let Some(filter) = &payload.post_filter {
        post_setups.reserve(filter.parts.len());
        for part in &filter.parts {
            post_setups.push(PostFilterSetup::new(filter, part, to_device)?);
        }
    }
    Ok((rebase, post_setups))
}

fn resolve_glass_pane_with<B: GlassBackend>(
    backend: &mut B,
    run: &Run,
    pane: &PreparedGlass,
    cache: &mut RunCache<B::Picture>,
    frame: u64,
    to_device: Affine,
    acquire_root: impl FnOnce(&mut B) -> Result<B::Backdrop, ResolveError>,
) -> Result<B::Picture, ResolveError> {
    let root_id = run.root.id();
    let payload = pane.payload(run);
    let weak_pub = || {
        payload
            .publication
            .as_ref()
            .map(GlassPublication::downgrade)
    };
    let picture = if let Some(exact) = pane.exact_version
        && let Some(cached) = cache.get_by_key(root_id, pane.identity, exact, weak_pub(), frame)
    {
        cached.clone()
    } else {
        let mut picture = match &payload.backdrop {
            GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
                backend.acquire_prepared_picture(run, pane, published, to_device)?
            }
            GlassBackdrop::NamedTransparent => backend.acquire_transparent_picture(pane)?,
            GlassBackdrop::Named(_) => {
                if let Some(shared) = backend.lookup_shared_named(run, pane, to_device) {
                    shared
                } else {
                    let backdrop = backend.capture_named_backdrop(run, pane, to_device)?;
                    let filtered = backend.filter_backdrop(run, pane, backdrop, to_device)?;
                    backend.insert_shared_named(run, pane, &filtered);
                    filtered
                }
            }
            GlassBackdrop::Root => {
                let backdrop = acquire_root(backend)?;
                backend.filter_backdrop(run, pane, backdrop, to_device)?
            }
        };
        if payload.post_filter.is_some() {
            backend.run_post_filter(run, pane, &mut picture, to_device)?;
        }
        if let Some(exact) = pane.exact_version {
            cache.insert_by_key(
                root_id,
                pane.identity,
                exact,
                weak_pub(),
                picture.clone(),
                frame,
            );
        }
        picture
    };
    #[cfg(test)]
    backend.record_resolved_picture(pane, &picture);
    Ok(picture)
}

#[cfg(debug_assertions)]
fn snapshot_replay_publications(
    run: &Run,
    panes: &[PreparedGlass],
) -> Vec<(GlassPublication, Option<PublishedGlass>)> {
    panes
        .iter()
        .filter_map(|pane| {
            let payload = run.elements[pane.pieces[0]].plane.glass.as_ref()?;
            if !matches!(
                payload.backdrop,
                GlassBackdrop::Prepared(_) | GlassBackdrop::NamedPrepared(_)
            ) {
                return None;
            }
            let publication = payload.publication.clone()?;
            let before = publication.snapshot();
            Some((publication, before))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn evaluate_3d_block<B: GlassBackend>(
    backend: &mut B,
    run: &Run,
    prepared: &PreparedRun,
    elements: &[usize],
    glass_indices: &[usize],
    isolation: &[u32],
    cache: &mut RunCache<B::Picture>,
    frame: u64,
    to_device: Affine,
    publications: &mut Vec<PendingPublication>,
) -> Result<(), ReaderFailure> {
    backend.sync_isolation(isolation)?;
    let grouped = prepare_group_planes(run, &prepared.panes, elements, glass_indices);
    let order = order_3d_block_glasses(run, &prepared.panes, &grouped, glass_indices, to_device);
    let mut block_pictures: HashMap<usize, B::Picture> =
        HashMap::with_capacity(glass_indices.len());
    for OrderedBlockGlass {
        glass_idx,
        excluded,
    } in order
    {
        let pane = &prepared.panes[glass_idx];
        let pic = resolve_glass_pane_with(backend, run, pane, cache, frame, to_device, |backend| {
            backend.snapshot_3d_root_backdrop(
                run,
                pane,
                glass_idx,
                &excluded,
                &grouped,
                &block_pictures,
                isolation,
                to_device,
            )
        })
        .map_err(|err| err.for_reader(pane.identity))?;
        if let Some(publication) = build_publication(backend, run, pane, &pic, to_device)
            .map_err(|err| err.for_reader(pane.identity))?
        {
            publications.push(publication);
        }
        block_pictures.insert(glass_idx, pic);
    }
    backend.composite_grouped(run, grouped, block_pictures, isolation, to_device)?;
    Ok(())
}

/// Unified single-pass O(N) paint-order evaluator shared by CPU and GPU.
///
/// 1. Pre-validates every glass pane before mutating the running surface.
/// 2. Walks `prepared.steps` once in painting order, compositing plain batches,
///    glass panes, and 3D blocks directly onto the running surface `S`.
/// 3. Flushes open CSS isolation layers back onto `S`.
/// 4. Atomically pins and commits all publications only after full run success.
pub(crate) fn evaluate_paint_run<B: GlassBackend>(
    backend: &mut B,
    run: &Run,
    prepared: &PreparedRun,
    cache: &mut RunCache<B::Picture>,
    frame: u64,
    to_device: Affine,
) -> Result<(), ReaderFailure> {
    // 1. Pre-validate every pane BEFORE mutating the running target.
    for pane in &prepared.panes {
        let (rebase, post_setups) = validate_pane_common(run, pane, to_device)
            .map_err(|err| err.for_reader(pane.identity))?;
        backend
            .validate_pane(run, pane, rebase.as_ref(), &post_setups, to_device)
            .map_err(|err| err.for_reader(pane.identity))?;
    }

    #[cfg(debug_assertions)]
    let replay_publications = snapshot_replay_publications(run, &prepared.panes);

    let mut publications: Vec<PendingPublication> = Vec::new();

    // 2. Single linear paint-order walk.
    for step in &prepared.steps {
        match step {
            PaintStep::PlainBatch {
                elements,
                isolation,
            } => {
                backend.sync_isolation(isolation)?;
                let grouped = prepare_group_planes(run, &prepared.panes, elements, &[]);
                backend.composite_grouped(run, grouped, HashMap::new(), isolation, to_device)?;
            }
            PaintStep::GlassPane {
                glass_idx,
                elements,
                isolation,
            } => {
                let pane = &prepared.panes[*glass_idx];
                backend
                    .sync_isolation(isolation)
                    .map_err(|err| err.for_reader(pane.identity))?;
                let picture = resolve_glass_pane_with(
                    backend,
                    run,
                    pane,
                    cache,
                    frame,
                    to_device,
                    |backend| backend.snapshot_root_backdrop(run, pane, to_device),
                )
                .map_err(|err| err.for_reader(pane.identity))?;
                if let Some(publication) =
                    build_publication(backend, run, pane, &picture, to_device)
                        .map_err(|err| err.for_reader(pane.identity))?
                {
                    publications.push(publication);
                }
                let grouped = prepare_group_planes(run, &prepared.panes, elements, &[*glass_idx]);
                let mut pictures = HashMap::with_capacity(1);
                pictures.insert(*glass_idx, picture);
                backend
                    .composite_grouped(run, grouped, pictures, isolation, to_device)
                    .map_err(|err| err.for_reader(pane.identity))?;
            }
            PaintStep::Block3d {
                elements,
                glass_indices,
                isolation,
                ..
            } => {
                evaluate_3d_block(
                    backend,
                    run,
                    prepared,
                    elements,
                    glass_indices,
                    isolation,
                    cache,
                    frame,
                    to_device,
                    &mut publications,
                )?;
            }
        }
    }

    // 3. Flush open isolation scopes back onto the base surface `S`.
    backend.sync_isolation(&[])?;

    // 4. Atomic commit point for all pane publications.
    for publication in &publications {
        backend.pin_publication(&publication.published);
    }
    for publication in publications {
        publication.slot.publish(publication.published);
    }

    #[cfg(debug_assertions)]
    for (publication, before) in replay_publications {
        assert_eq!(
            publication.snapshot(),
            before,
            "each capture window must retain the complete original live F token and reader frame"
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glass_graph::{GlassPlane, RunElement};
    use iced_animate::filter::FilterList;
    use iced_core::{Degrees, Point};

    const CANVAS: Tile = Tile {
        x0: 0,
        y0: 0,
        x1: 200,
        y1: 200,
    };

    fn plain_element(block: u32, bounds: Rectangle, isolation: Vec<u32>) -> RunElement {
        let mut plane = crate::ContextPlane::new(
            crate::TextureCache::new(),
            bounds,
            bounds,
            Matrix3d::IDENTITY,
        );
        plane.isolation = isolation;
        RunElement { plane, block }
    }

    fn glass_element(
        root: crate::TextureCacheId,
        identity: crate::TextureCacheId,
        block: u32,
        bounds: Rectangle,
        transform: Matrix3d,
        isolation: Vec<u32>,
    ) -> RunElement {
        let cache = crate::TextureCache::new();
        let mut plane = crate::ContextPlane::new(cache.clone(), bounds, bounds, transform);
        plane.support = Some(transform);
        plane.isolation = isolation;
        plane.op = RunOp::Glass {
            opacity: 1.0,
            blend: BlendMode::Normal,
        };
        plane.glass = Some(GlassPlane {
            identity,
            root,
            backdrop: GlassBackdrop::Root,
            reader: Box::new(plane.clone()),
            source: cache,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 4.0,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
            mirror: false,
            filtered: None,
        });
        RunElement { plane, block }
    }

    #[test]
    fn prepare_paint_run_coalesces_plain_batches_and_separates_glass_and_3d() {
        let root = crate::TextureCache::new();
        let rect = Rectangle::new(Point::new(10.0, 10.0), Size::new(40.0, 40.0));
        let id_a = crate::TextureCache::new().id();
        let id_b = crate::TextureCache::new().id();
        let id_c = crate::TextureCache::new().id();

        let run = Run {
            root: root.clone(),
            elements: vec![
                plain_element(0, rect, vec![]),
                plain_element(1, rect, vec![]),
                plain_element(2, rect, vec![7]),
                glass_element(root.id(), id_a, 3, rect, Matrix3d::IDENTITY, vec![7]),
                plain_element(4, rect, vec![]),
                glass_element(root.id(), id_b, 4, rect, Matrix3d::IDENTITY, vec![]),
                glass_element(root.id(), id_c, 4, rect, Matrix3d::IDENTITY, vec![]),
            ],
            clip: Rectangle::with_size(Size::new(200.0, 200.0)),
        };

        let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
        assert_eq!(prepared.panes.len(), 3);
        assert_eq!(prepared.steps.len(), 4);
        assert!(matches!(
            &prepared.steps[0],
            PaintStep::PlainBatch { elements, isolation }
                if elements == &[0, 1] && isolation.is_empty()
        ));
        assert!(matches!(
            &prepared.steps[1],
            PaintStep::PlainBatch { elements, isolation }
                if elements == &[2] && isolation == &[7]
        ));
        assert!(matches!(
            &prepared.steps[2],
            PaintStep::GlassPane { glass_idx: 0, elements, isolation }
                if elements == &[3] && isolation == &[7]
        ));
        assert!(matches!(
            &prepared.steps[3],
            PaintStep::Block3d { block: 4, elements, glass_indices, isolation }
                if elements == &[4, 5, 6] && glass_indices == &[1, 2] && isolation.is_empty()
        ));
    }

    #[test]
    fn order_3d_block_glasses_breaks_crossing_cycle_by_painting_order() {
        let root = crate::TextureCache::new();
        let rect = Rectangle::new(Point::new(20.0, 20.0), Size::new(60.0, 60.0));
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };
        let id_first = crate::TextureCache::new().id();
        let id_second = crate::TextureCache::new().id();
        let run = Run {
            root: root.clone(),
            elements: vec![
                glass_element(root.id(), id_first, 0, rect, around(45.0), vec![]),
                glass_element(root.id(), id_second, 0, rect, around(-45.0), vec![]),
            ],
            clip: Rectangle::with_size(Size::new(200.0, 200.0)),
        };
        let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
        let grouped = prepare_group_planes(&run, &prepared.panes, &[0, 1], &[0, 1]);
        let order =
            order_3d_block_glasses(&run, &prepared.panes, &grouped, &[0, 1], Affine::IDENTITY);
        assert_eq!(order.len(), 2);
        assert_eq!(order[0].glass_idx, 0);
        assert!(order[0].excluded.contains(&0));
        assert!(order[0].excluded.contains(&1));
        assert_eq!(order[1].glass_idx, 1);
        assert_eq!(order[1].excluded, vec![1]);
    }

    #[test]
    fn complement_strips_partition_outer_minus_inner_without_overlap() {
        let outer = Tile::new(-10, -20, 110, 120);
        let inner = Tile::new(0, 0, 100, 100);
        let strips: Vec<Tile> = complement_strips(outer, Some(inner))
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(strips.len(), 4);
        let strip_area: i64 = strips
            .iter()
            .map(|t| i64::from(t.x1 - t.x0) * i64::from(t.y1 - t.y0))
            .sum();
        let outer_area = i64::from(outer.x1 - outer.x0) * i64::from(outer.y1 - outer.y0);
        let inner_area = i64::from(inner.x1 - inner.x0) * i64::from(inner.y1 - inner.y0);
        assert_eq!(strip_area, outer_area - inner_area);
        for strip in &strips {
            assert!(strip.intersect(inner).is_none());
        }
    }
}
