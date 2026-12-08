//! Named glass source placement and recording dependency tracking.
//!
//! Every pane of glass — whether reading an immutable snapshot
//! ([`snapshot_sources`]) or a live store texture ([`live_source`]) — resolves
//! into a [`NamedSource`] in the current target's lattice and runs through the
//! unified [`crate::glass_graph`] pipeline.
//!
//! Inside a recording (G5), the lattice is the recording's texel grid: the
//! source is placed through the recording's placement this frame
//! (`node::PLACEMENTS`, else where its texture was last composited). A
//! recording holding glass notes what each pane read ([`note_drawn`]) and
//! records again once that changes or becomes placeable: checked when it is
//! about to record ([`recording`]) and at each frame boundary
//! ([`frame_boundary`]).

use std::cell::RefCell;

use iced_animate::transform::{Affine, Homography};
use iced_core::{Point, Rectangle, Size};

use crate::filter::FilterQuality;
use crate::record::{GlassRead, SnapshotRenderer};
use crate::texture_cache::{TextureCache, TextureCacheId};

thread_local! {
    /// The recordings running now, innermost last ([`recording`]).
    static ACTIVE: RefCell<Vec<Active>> = const { RefCell::new(Vec::new()) };

    /// The glass each running recording has drawn so far, innermost last
    /// ([`collecting`], [`note_drawn`]).
    static COLLECT: RefCell<Vec<(TextureCacheId, Vec<Dep>)>> =
        const { RefCell::new(Vec::new()) };
}

/// A recording running now: its texture, size, scale and grid
/// (`record_in_grid`'s).
#[derive(Debug, Clone, Copy)]
struct Active {
    id: TextureCacheId,
    scale: f32,
    grid: (i32, i32),
}

/// The glass a recorded texture holds, alive while the texture's cache is:
/// the recording it was drawn into, and what each pane read. Owned by the
/// store's [`SceneRuntime`](super::SceneRuntime) so it drops with the store.
pub(super) struct Held {
    liveness: std::sync::Weak<crate::texture_cache::Inner>,
    target: Target,
    deps: Vec<Dep>,
}

/// Where a store's textures were placed, as glass reads it (each backend's
/// store: while drawing, and at its frame boundary).
pub(crate) trait Places {
    /// Where the texture of `id` was last placed, in the logical pixels of
    /// the recording it was placed inside when that was not composited
    /// since, else of the window: see [`PlacedTexture`](crate::record::PlacedTexture).
    fn placed_within(&self, id: TextureCacheId) -> Option<crate::record::PlacedTexture>;
    /// What a pane of glass over `id` reads, on its own device lattice; `None` when nothing
    /// placed is there to read.
    fn glass_read(&self, id: TextureCacheId) -> Option<GlassRead>;
}

/// Coordinate provenance retained with a selected named source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum NamedSourceSpace {
    /// Placement was resolved against the recording/window target already.
    Target,
    /// Placement is authored beside the Reader in its current renderer scope.
    Scope,
}

/// The selected, temporally stable input of a named glass read, resolved
/// into the target in which the pane is being drawn. This is the same
/// snapshot-or-live selection and placement/lattice calculation the
/// canonical derivative uses; the glass plan carries it instead of
/// reconstructing a named source from the pane or target prefix.
///
/// Exposed as an opaque renderer handoff through
/// [`ResolvedFrostedSource`](crate::ResolvedFrostedSource). Source selection and
/// version ownership remain controlled by the renderer that resolves the read.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NamedSource {
    /// Stable public source identity. `cache` may be a fresh immutable
    /// snapshot-window allocation for the same semantic source/version.
    pub(crate) source: TextureCacheId,
    /// The selected flattened/snapshot texture, not necessarily the public
    /// handle named by the widget.
    pub(crate) cache: TextureCache,
    pub(crate) size: Size<u32>,
    /// Texels per source-local unit, retained for grid-window reads.
    pub(crate) source_scale: f32,
    /// The coordinate provenance of `to_target` and `destination_clip`.
    pub(crate) space: NamedSourceSpace,
    /// Normalised selected-source coordinates to this target's logical
    /// coordinates, through the current recording ancestry when any.
    pub(crate) to_target: iced_animate::transform::Matrix3d,
    pub(crate) filter: FilterQuality,
    /// Frost resolves in the reader target's device lattice.
    pub(crate) filter_scale: f32,
    /// The window-device lattice origin in this target's grid.
    pub(crate) lattice_shift: (i64, i64),
    /// A glass input cut from a tiled layer. The plan must either preserve
    /// this grid map exactly or fail explicitly; it is never a plain image.
    pub(crate) window: Option<[f32; 4]>,
    /// Storage pieces belonging to one semantic source read. Zero means
    /// this is not a split sampling family.
    pub(crate) sample_family: u64,
    /// Half-open source-layout rectangle owned by this storage window.
    pub(crate) sample_owned: Option<[f32; 4]>,
    /// Backend-prepared sampling map independent of the Reader's coverage
    /// geometry. Wgpu uses this after a native snapshot footprint has been
    /// integrated into an exact device-raster window.
    pub(crate) sample_read: Option<crate::read::ReadMap>,
    /// Version-owned native snapshot bytes. Live same-store reads have no
    /// immutable mip owner and retain the established point/filter path.
    pub(crate) snapshot: Option<crate::snapshot::Sampling>,
    /// The pooled mip window a minified read of `snapshot` samples
    /// instead of the native texels, resolved by the backend for one draw
    /// (`None`: the read is not minified, or nothing resolved it).
    pub(crate) mip: Option<crate::glass_graph::NamedMip>,
    /// Input crop in the canonical source plane, applied before Frost.
    pub(crate) source_clip: Option<Rectangle>,
    /// Output crop in the current target, applied after Frost.
    pub(crate) destination_clip: Option<crate::clip::ClipPolygon>,
    /// The selected source rasterisation/snapshot version.
    pub(crate) epoch: u64,
    /// The exact source-to-target map and target lattice epoch captured
    /// with `epoch`; retained publications never substitute a newer map.
    pub(crate) placement_epoch: u64,
}

fn snapshot_source_placement(
    places: &dyn Places,
    input: &crate::record::FrostedSnapshotInput,
    target: Option<Target>,
    pane: Rectangle,
    pane_transform: iced_animate::transform::Transform,
) -> Option<(Homography, Homography)> {
    let unit_to_source =
        Homography::from(Affine::with_translation(iced_core::Vector::new(
            input.extent.x,
            input.extent.y,
        ))) * Homography::from(Affine::with_scale(input.extent.width, input.extent.height));
    let anchor_to_target = match input.placement.anchor {
        crate::effect::Anchor::Window => match target {
            Some(target) => target_to_window(places, target, true)?.inverse()?,
            None => Homography::IDENTITY,
        },
        crate::effect::Anchor::Pane => {
            pane_transform.flatten()
                * Homography::from(Affine::with_translation(iced_core::Vector::new(
                    pane.x, pane.y,
                )))
        }
    };
    let to_target = anchor_to_target * input.placement.source_to_anchor * unit_to_source;
    to_target.inverse()?;
    Some((to_target, anchor_to_target))
}

fn snapshot_source_clip(input: &crate::record::FrostedSnapshotInput) -> Option<Rectangle> {
    let whole = Rectangle::with_size(input.extent.size());
    input.placement.source_clip.map(|clip| {
        let relative = Rectangle::new(
            iced_core::Point::new(clip.x - input.extent.x, clip.y - input.extent.y),
            clip.size(),
        );
        relative.intersection(&whole).unwrap_or(Rectangle::new(
            iced_core::Point::ORIGIN,
            iced_core::Size::ZERO,
        ))
    })
}

fn snapshot_content_epoch(input: &crate::record::FrostedSnapshotInput) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (input.version.generation, input.version.content).hash(&mut hasher);
    hasher.finish()
}

/// Resolves every immutable snapshot window into the current reader target.
/// All returned planes share one source grid, placement and coherent
/// generation/Vc/Vp; their cache handles are storage only.
pub(crate) fn snapshot_sources(
    places: &dyn Places,
    input: &crate::record::FrostedSnapshotInput,
    recording: Option<TextureCacheId>,
    grid: (i32, i32),
    filter_scale: f32,
    pane: Rectangle,
    pane_transform: iced_animate::transform::Transform,
) -> Option<Vec<NamedSource>> {
    use std::hash::{Hash, Hasher};

    if !(input.scale.is_finite()
        && input.scale > 0.0
        && filter_scale.is_finite()
        && filter_scale > 0.0
        && crate::geometry::is_finite(input.extent)
        && input.extent.width > 0.0
        && input.extent.height > 0.0)
    {
        return None;
    }
    let target = recording.map(|id| Target {
        id,
        grid,
        scale: filter_scale,
    });
    let (to_target, anchor_to_target) =
        snapshot_source_placement(places, input, target, pane, pane_transform)?;
    let destination_clip = match input.placement.destination_clip {
        None => None,
        Some(clip) => match crate::clip::ClipPolygon::mapped_rect(anchor_to_target, clip) {
            Some(clip) => Some(clip),
            // A valid authored crop whose image is wholly behind the eye is
            // an empty output, not an invalid source or an uncropped pane.
            None => return Some(Vec::new()),
        },
    };
    let source_clip = snapshot_source_clip(input);
    let lattice_shift = lattice_shift(places, target);
    let whole_width = (input.extent.width * input.scale).round();
    let whole_height = (input.extent.height * input.scale).round();
    if !(whole_width.is_finite()
        && whole_height.is_finite()
        && whole_width > 0.0
        && whole_height > 0.0)
    {
        return None;
    }
    let epoch = snapshot_content_epoch(input);
    let placement_epoch = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (input.version.generation, input.version.placement).hash(&mut hasher);
        for component in to_target.to_array() {
            component.to_bits().hash(&mut hasher);
        }
        lattice_shift.hash(&mut hasher);
        target
            .map(|target| (target.id, target.grid, target.scale.to_bits()))
            .hash(&mut hasher);
        hasher.finish()
    };
    let sample_family = crate::sampling::fresh_family();
    input
        .windows
        .iter()
        .map(|window| {
            let grid_x = window.grid.0 as f32;
            let grid_y = window.grid.1 as f32;
            (window.size.width > 0
                && window.size.height > 0
                && grid_x as i32 == window.grid.0
                && grid_y as i32 == window.grid.1)
                .then(|| NamedSource {
                    source: input.source,
                    cache: window.cache.clone(),
                    size: window.size,
                    source_scale: input.scale,
                    space: match input.placement.anchor {
                        crate::effect::Anchor::Window => NamedSourceSpace::Target,
                        crate::effect::Anchor::Pane => NamedSourceSpace::Scope,
                    },
                    to_target: super::matrix_of_homography(to_target),
                    filter: input.quality,
                    filter_scale,
                    lattice_shift,
                    window: Some([grid_x, grid_y, whole_width, whole_height]),
                    sample_family,
                    // `Part::own` is measured in the snapshot extent's
                    // layout space, while `named_source_plane` exposes the
                    // canonical source lattice with its extent corner at
                    // `(0, 0)`. Keep ownership in that same plane space or
                    // a placed snapshot would leave an extent-origin-sized
                    // transparent gap before its first storage window.
                    sample_owned: window.owned.map(|[x0, y0, x1, y1]| {
                        [
                            x0 - input.extent.x,
                            y0 - input.extent.y,
                            x1 - input.extent.x,
                            y1 - input.extent.y,
                        ]
                    }),
                    sample_read: None,
                    mip: None,
                    snapshot: Some(crate::snapshot::Sampling {
                        filtered: false,
                        pixels: std::sync::Arc::clone(&input.pixels),
                        source_clip: source_clip.map(|clip| {
                            [clip.x, clip.y, clip.x + clip.width, clip.y + clip.height]
                        }),
                    }),
                    source_clip,
                    destination_clip: destination_clip.clone(),
                    epoch,
                    placement_epoch,
                })
        })
        .collect()
}

/// Resolves a live store texture (`read`) into a [`NamedSource`] in the
/// current target's lattice so direct [`TextureRenderer::draw_frosted`] calls
/// run through the unified glass graph.
pub(crate) fn live_source(
    places: &dyn Places,
    source_id: TextureCacheId,
    read: &GlassRead,
    recording: Option<TextureCacheId>,
    grid: (i32, i32),
    filter_scale: f32,
) -> Option<NamedSource> {
    if !(read.scale.is_finite()
        && read.scale > 0.0
        && filter_scale.is_finite()
        && filter_scale > 0.0
        && read.size.width > 0
        && read.size.height > 0)
    {
        return None;
    }
    let target = recording.map(|id| Target {
        id,
        grid,
        scale: filter_scale,
    });
    let to_target = source_in_target(places, read, target, true)?;
    to_target.inverse()?;
    let shift = lattice_shift(places, target);
    let placement_epoch = hash_of((
        to_target.to_array().map(f32::to_bits),
        shift,
        target.map(|t| (t.id, t.grid, t.scale.to_bits())),
    ));
    Some(NamedSource {
        source: source_id,
        cache: read.cache.clone(),
        size: read.size,
        source_scale: read.scale,
        space: NamedSourceSpace::Target,
        to_target: super::matrix_of_homography(to_target),
        filter: FilterQuality::Bilinear,
        filter_scale,
        lattice_shift: shift,
        window: read.window,
        sample_family: 0,
        sample_owned: None,
        sample_read: None,
        mip: None,
        snapshot: None,
        source_clip: None,
        destination_clip: None,
        epoch: read.epoch,
        placement_epoch,
    })
}

/// What a pane of glass drawn into a recording read (G5, finish pass
/// GLASS): its source, and a stamp of where that source lay in the
/// recording's grid (or that it could not be placed there), or, for a
/// source drawn into the same recording (`internal`), of its rasterisation
/// only — it moves with the recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dep {
    source: TextureCacheId,
    internal: bool,
    placeable: bool,
    stamp: u64,
}

/// The recording a pane of glass is drawn into: its texture, grid and
/// scale.
#[derive(Debug, Clone, Copy)]
struct Target {
    id: TextureCacheId,
    grid: (i32, i32),
    scale: f32,
}

#[allow(clippy::cast_precision_loss)] // whole texels within `i32`
fn grid_translation(grid: (i32, i32), scale: f32) -> iced_core::Vector {
    let s = scale.max(f32::MIN_POSITIVE);
    iced_core::Vector::new(grid.0 as f32 / s, grid.1 as f32 / s)
}

fn grid_shift(grid: (i32, i32), scale: f32) -> Homography {
    Homography::from(Affine::with_translation(grid_translation(grid, scale)))
}

/// The map from the own logical pixels of texture `id` (from its corner) to
/// the window's logical pixels: with `this_frame`, for a recording running
/// now that its owner placed (`node::PLACEMENTS`), through that placement;
/// else through where the texture was last placed, and through the
/// recording that was in, if any. `None` when nothing placed it.
fn own_to_window(places: &dyn Places, id: TextureCacheId, this_frame: bool) -> Option<Homography> {
    // The map accumulated from `id` to `current`'s own coordinates. A
    // recording can be nested arbitrarily deeply; only revisiting the same
    // identity is a cycle. There is no nesting cap, and an iterative walk
    // does not bring one back through the call stack.
    let mut current = id;
    let mut ancestry = std::collections::HashSet::new();
    let mut suffix = Homography::IDENTITY;
    loop {
        if !ancestry.insert(current) {
            return None;
        }
        let active = ACTIVE.with(|active| {
            active
                .borrow()
                .iter()
                .rev()
                .find(|a| a.id == current)
                .copied()
        });
        if let Some(active) = active.filter(|_| this_frame) {
            let placed = super::PLACEMENTS.with(|placements| {
                placements
                    .borrow()
                    .iter()
                    .rev()
                    .find(|(placed, _)| *placed == current)
                    .map(|(_, placed)| *placed)
            });
            if let Some(placed) = placed {
                return Some(placed * grid_shift(active.grid, active.scale) * suffix);
            }
        }
        let placed = places.placed_within(current)?;
        #[allow(clippy::cast_precision_loss)] // a texture's side
        let base = placed.placement
            * Homography::from(Affine::with_scale(
                placed.scale / placed.size.width.max(1) as f32,
                placed.scale / placed.size.height.max(1) as f32,
            ));
        suffix = base * suffix;
        match placed.within {
            None => return Some(suffix),
            Some(within) => current = within,
        }
    }
}

/// Where the source `read` names lies in `target`'s logical grid (the
/// coordinates its drawing computes in, `renderer.transformation()`'s), or
/// in the window's outside any recording: the map from its normalised
/// coordinates (`this_frame`: see [`own_to_window`]). `None` when it cannot
/// be placed there.
fn source_in_target(
    places: &dyn Places,
    read: &GlassRead,
    target: Option<Target>,
    this_frame: bool,
) -> Option<Homography> {
    let in_window = || match read.placed_in {
        None => Some(read.placement),
        Some(within) => Some(own_to_window(places, within, this_frame)? * read.placement),
    };
    match target {
        None => in_window(),
        Some(target) if read.placed_in == Some(target.id) => {
            Some(grid_shift(target.grid, target.scale) * read.placement)
        }
        Some(target) => {
            Some(target_to_window(places, target, this_frame)?.inverse()? * in_window()?)
        }
    }
}

fn target_to_window(places: &dyn Places, target: Target, this_frame: bool) -> Option<Homography> {
    let from_grid = Affine::with_translation(-grid_translation(target.grid, target.scale));
    Some(own_to_window(places, target.id, this_frame)? * Homography::from(from_grid))
}

/// What a pane of glass over `source` drawn into `target` reads, by where
/// textures were last placed (not this frame's placements, which a frame
/// boundary does not see, so that the two agree bit for bit): see [`Dep`].
fn dep_of(places: &dyn Places, source: TextureCacheId, target: Target) -> Dep {
    let Some(read) = places.glass_read(source) else {
        return Dep {
            source,
            internal: false,
            placeable: false,
            stamp: 0,
        };
    };
    if read.placed_in == Some(target.id) {
        return Dep {
            source,
            internal: true,
            placeable: true,
            stamp: hash_of((read.cache.id(), read.epoch)),
        };
    }
    let placed = source_in_target(places, &read, Some(target), false);
    Dep {
        source,
        internal: false,
        placeable: placed.is_some(),
        stamp: hash_of((
            read.cache.id(),
            read.epoch,
            (read.size.width, read.size.height),
            read.scale.to_bits(),
            read.window.map(|window| window.map(f32::to_bits)),
            placed.map(|placed| placed.to_array().map(f32::to_bits)),
        )),
    }
}

/// Whether what a pane of glass drawn into `target` read when it was
/// recorded (`was`) no longer holds: the source moved in the recording's
/// grid, was rasterised again, or became placeable there. A source that
/// cannot be placed now (inside another recording not composited yet)
/// keeps what was drawn until it can.
fn stale(places: &dyn Places, was: &Dep, target: Target) -> bool {
    if was.internal {
        // Drawn into the same recording: it moves with it; only a new
        // rasterisation (or its loss) changes what the glass shows.
        let rasterised = places
            .glass_read(was.source)
            .map(|read| hash_of((read.cache.id(), read.epoch)));
        return rasterised != Some(was.stamp);
    }
    let now = dep_of(places, was.source, target);
    now.placeable && now != *was
}

/// A record of a texture running ([`recording`]) until dropped.
#[must_use]
pub(crate) struct Running(());

impl Drop for Running {
    fn drop(&mut self) {
        ACTIVE.with(|active| {
            let _ = active.borrow_mut().pop();
        });
    }
}

/// A record of `cache` into store `store` (`scale` and `grid` as
/// `record_in_grid`'s) starts, running ([`ACTIVE`]) until the result is
/// dropped: glass drawn into it is placed through its placement this frame
/// (G5). First, if glass it holds read anything that changed since
/// ([`stale`]: a source composited earlier this frame moved, say), `cache`
/// is invalidated so that it records now rather than a frame later, at the
/// boundary's check ([`frame_boundary`], which covers what is not recorded
/// again unless invalidated).
pub(crate) fn recording(
    places: &dyn Places,
    store: &super::SnapshotStore,
    cache: &TextureCache,
    scale: f32,
    grid: (i32, i32),
) -> Running {
    let id = cache.id();
    let stale_now = {
        let holds = store.glass_holds();
        holds
            .get(&id)
            .is_some_and(|held| held.deps.iter().any(|dep| stale(places, dep, held.target)))
    };
    if stale_now {
        cache.invalidate();
    }
    ACTIVE.with(|active| active.borrow_mut().push(Active { id, scale, grid }));
    Running(())
}

/// Runs `draw`, the drawing of a record of `cache` (`scale`, `grid`) into
/// store `store` (inside [`recording`], only when it records): the glass
/// drawn there ([`note_drawn`]) is what the texture holds from now on, and
/// it is recorded again once that changes ([`frame_boundary`]).
pub(crate) fn collecting<T>(
    store: &super::SnapshotStore,
    cache: &TextureCache,
    scale: f32,
    grid: (i32, i32),
    draw: impl FnOnce() -> T,
) -> T {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            let _ = COLLECT.try_with(|collect| {
                let _ = collect.borrow_mut().pop();
            });
        }
    }
    let id = cache.id();
    COLLECT.with(|collect| collect.borrow_mut().push((id, Vec::new())));
    let pop = Pop;
    let out = draw();
    let deps = COLLECT.with(|collect| collect.borrow_mut().pop().map(|(_, deps)| deps));
    std::mem::forget(pop);
    let mut holds = store.glass_holds();
    match deps {
        Some(deps) if !deps.is_empty() => {
            let _ = holds.insert(
                id,
                Held {
                    liveness: cache.liveness(),
                    target: Target { id, grid, scale },
                    deps,
                },
            );
        }
        _ => {
            let _ = holds.remove(&id);
        }
    }
    out
}

/// A pane of glass over `source` is drawn now: inside a recording, what it
/// reads is noted as what that recording holds ([`collecting`]).
pub(crate) fn note_drawn<R: SnapshotRenderer>(
    renderer: &R,
    places: &dyn Places,
    source: TextureCacheId,
) {
    let Some((id, _)) = renderer.recording() else {
        return;
    };
    let target = Target {
        id,
        grid: renderer.recording_grid(),
        scale: renderer.scale_factor(),
    };
    let dep = dep_of(places, source, target);
    COLLECT.with(|collect| {
        if let Some((recording, deps)) = collect.borrow_mut().last_mut()
            && *recording == id
        {
            deps.push(dep);
        }
    });
}

/// A frame boundary of the store `store` (its `begin_frame`): a recording
/// holding glass whose read no longer holds ([`stale`]: its source moved in
/// the recording's grid, was rasterised again, or became placeable there) is
/// invalidated so that it records again next frame.
pub(crate) fn frame_boundary(store: &super::SnapshotStore, places: &dyn Places) {
    let stale_caches: Vec<TextureCache> = {
        let mut holds = store.glass_holds();
        holds.retain(|_, held| held.liveness.strong_count() > 0);
        holds
            .iter()
            .filter(|(_, held)| held.deps.iter().any(|dep| stale(places, dep, held.target)))
            .filter_map(|(id, held)| TextureCache::from_weak(*id, &held.liveness))
            .collect()
    };
    for cache in stale_caches {
        cache.invalidate();
    }
}

fn hash_of(value: impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Where the window's device lattice origin lies in `target`'s grid, as
/// the whole device pixels to add to the grid's coordinates to have the
/// window's: the reductions of a derivative drawn into a recording are
/// anchored at the device lattice's origin, so that glass
/// inside a recording placed on whole device pixels reduces the texels the
/// window's would. `(0, 0)` outside a recording, and for one not placed by
/// a whole translation at unit scale (its lattice is its own).
fn lattice_shift(places: &dyn Places, target: Option<Target>) -> (i64, i64) {
    let Some(target) = target else {
        return (0, 0);
    };
    let Some(to_window) = target_to_window(places, target, true).and_then(Homography::to_affine)
    else {
        return (0, 0);
    };
    let [sx, ky, kx, sy, tx, ty] = to_window.to_array();
    #[allow(clippy::float_cmp)] // exactness is the test
    if !(sx == 1.0 && sy == 1.0 && ky == 0.0 && kx == 0.0) {
        return (0, 0);
    }
    super::grid_offset(Point::ORIGIN, Point::new(tx, ty), target.scale)
        .map_or((0, 0), |(x, y)| (i64::from(x), i64::from(y)))
}

#[cfg(test)]
mod ancestry_tests {
    use std::collections::HashMap;

    use iced_animate::transform::Homography;
    use iced_core::Size;

    use super::{GlassRead, Places, TextureCache, TextureCacheId, own_to_window};
    use crate::record::PlacedTexture;

    #[derive(Default)]
    struct Placements(HashMap<TextureCacheId, PlacedTexture>);

    impl Places for Placements {
        fn placed_within(&self, id: TextureCacheId) -> Option<PlacedTexture> {
            self.0.get(&id).copied()
        }

        fn glass_read(&self, _id: TextureCacheId) -> Option<GlassRead> {
            None
        }
    }

    fn placed(within: Option<TextureCacheId>) -> PlacedTexture {
        PlacedTexture {
            placement: Homography::IDENTITY,
            within,
            size: Size::new(1, 1),
            scale: 1.0,
        }
    }

    /// The removed implementation's control, scoped to this test module.
    /// It is intentionally recursive and refuses after 32 ancestors.
    fn old_capped_own_to_window(
        places: &Placements,
        id: TextureCacheId,
        depth: u32,
    ) -> Option<Homography> {
        if depth > 32 {
            return None;
        }
        let placed = places.placed_within(id)?;
        #[allow(clippy::cast_precision_loss)]
        let base = placed.placement
            * Homography::from(iced_animate::transform::Affine::with_scale(
                placed.scale / placed.size.width.max(1) as f32,
                placed.scale / placed.size.height.max(1) as f32,
            ));
        match placed.within {
            None => Some(base),
            Some(within) if within == id => None,
            Some(within) => Some(old_capped_own_to_window(places, within, depth + 1)? * base),
        }
    }

    /// A former `depth > 32` guard rejected this finite chain even though
    /// every identity is distinct. There is no nesting cap; ancestry, not depth, decides whether placement recurses.
    #[test]
    fn an_acyclic_recording_chain_has_no_depth_limit() {
        let caches: Vec<TextureCache> = (0..65).map(|_| TextureCache::new()).collect();
        let mut places = Placements::default();
        for pair in caches.windows(2) {
            let _ = places.0.insert(pair[0].id(), placed(Some(pair[1].id())));
        }
        let _ = places
            .0
            .insert(caches.last().expect("a last cache").id(), placed(None));

        assert_eq!(
            old_capped_own_to_window(&places, caches[0].id(), 0),
            None,
            "fail-first control: the removed cap rejects this finite chain"
        );
        assert_eq!(
            own_to_window(&places, caches[0].id(), false),
            Some(Homography::IDENTITY)
        );
    }

    #[test]
    fn a_recording_ancestry_cycle_is_unplaceable() {
        let a = TextureCache::new();
        let b = TextureCache::new();
        let mut places = Placements::default();
        let _ = places.0.insert(a.id(), placed(Some(b.id())));
        let _ = places.0.insert(b.id(), placed(Some(a.id())));

        assert_eq!(own_to_window(&places, a.id(), false), None);
    }
}
