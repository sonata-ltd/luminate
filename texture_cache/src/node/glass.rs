//! D56: canonical glass (D44 points 1–4).
//!
//! A pane of glass reads its source in the reader's DEVICE lattice: the
//! source is sampled into the device pixels of the target the pane is drawn
//! into, with the source read's kernel (D43), stored once (8 bits), and
//! filtered there with the chain's reductions anchored at the lattice's
//! origin; the pane then reads the filtered picture as a whole-texel copy,
//! cut to its own shape by the backend's glass mask (its map, corners and
//! edges, as before). The old glass order filtered the source in ITS
//! texels and resampled the filtered result (D84: 109 steps apart on wgpu
//! at a 240 | 0 step under `invert`).
//!
//! The derivative is the optimised path, not the grid: shared and cached.
//! It is kept per (source, chain, kernel, device scale): over the whole
//! source grown by the chain's reach when that fits one texture, so moving,
//! turning or stretching the pane costs no filtering, and re-made only when
//! the source is rasterised again or placed elsewhere (its epoch and
//! placement are its stamp). Where the source is too large, over the pane's
//! device box grown by the reach (keyed by the box too). Both read the same
//! texels: a filter region equals the crop of the whole (`filter_resources`
//! and the strict `filter_tiles` assertions, FILTERS' D95 prerequisites).
//!
//! Where the old order IS the canonical one — the source's texels on the
//! device's (a whole translation at the recorded scale) — the store's
//! derivative is kept (`record::lattice_anchor`, D57.0: anchored at the
//! device lattice's origin too). `testing::canonical_glass_everywhere`
//! takes this branch there as well.
//!
//! Inside a recording (G5, finish pass GLASS) the lattice is the
//! recording's texel grid: the source is placed in it through the
//! recording's placement this frame (`node::PLACEMENTS`, else where its
//! texture was last composited), never the store's derivative (placed in
//! the window's pixels). A recording holding glass notes what each pane
//! read ([`note_drawn`]) and records again once that changes or becomes
//! placeable: checked when it is about to record ([`recording`]) and at
//! each frame boundary ([`frame_boundary`]).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use iced_animate::filter::chain::TexelRect;
use iced_animate::transform::{Affine, Homography, Transform};
use iced_core::{Point, Rectangle, Size};

use crate::filter::FilterQuality;
use crate::record::{Composite, Frost, GlassRead, Record, TextureRenderer};
use crate::texture_cache::{TextureCache, TextureCacheId};

type Reader = (
    TextureCacheId,
    FilterQuality,
    bool,
    Option<super::SnapshotVersion>,
);

thread_local! {
    /// The reader a glass read is drawn for (`draw_named_backdrop`): the
    /// source it reads, its quality, and whether the read is a snapshot read
    /// (D19), whose source read honours the reader's kernel (D43) as the
    /// grid's (`Behind::Snapshot`) does. `None`, or another source (a
    /// `frosted` pane drawn while the read flattens its source, say):
    /// the source is read with the kernel it is composited with.
    static READER: Cell<Option<Reader>> = const { Cell::new(None) };

    /// The canonical derivatives, by key: kept while drawn, let go of after
    /// [`KEEP`] frames unused.
    static DERIVATIVES: RefCell<HashMap<Key, Derived>> = RefCell::new(HashMap::new());

    static BUILDS: Cell<u64> = const { Cell::new(0) };

    /// Records that drew glass into their texture ([`holding_records`]).
    static HOLDING_RECORDS: Cell<u64> = const { Cell::new(0) };

    /// Canonical derivative builds tried ([`attempts`]), and the testing
    /// hook that fails their filter run ([`fail_filter`]).
    static ATTEMPTS: Cell<u64> = const { Cell::new(0) };
    static FAIL_FILTER: Cell<bool> = const { Cell::new(false) };

    /// The stable identity of the pane currently calling `draw_frosted`.
    /// `Frosted` owns it in widget tree state, so rebuilding the view keeps
    /// the identity while two panes reading one source remain distinct.
    static PANE: Cell<Option<TextureCacheId>> = const { Cell::new(None) };

    /// The recordings running now, innermost last ([`recording`]).
    static ACTIVE: RefCell<Vec<Active>> = const { RefCell::new(Vec::new()) };

    /// The glass each running recording has drawn so far, innermost last
    /// ([`collecting`], [`note_drawn`]).
    static COLLECT: RefCell<Vec<(TextureCacheId, Vec<Dep>)>> =
        const { RefCell::new(Vec::new()) };

    /// The glass each recorded texture holds, by (store, texture): what it
    /// read, so that it is recorded again once that changes ([`recording`]).
    static HOLDS: RefCell<HashMap<(usize, TextureCacheId), Held>> =
        RefCell::new(HashMap::new());
}

/// The current glass plane's identity. Direct `TextureRenderer` users have
/// no widget-tree state, so their source is the stable fallback; `Frosted`
/// always installs its own identity.
pub(crate) fn plane(source: TextureCacheId) -> TextureCacheId {
    PANE.with(Cell::get).unwrap_or(source)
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
/// the recording it was drawn into, and what each pane read.
struct Held {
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
    /// What a pane of glass over `id` reads (D56); `None` when nothing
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
/// into the target in which the pane is being drawn. This is the same D19/
/// D20 snapshot-or-live selection and D56 placement/lattice calculation the
/// canonical derivative uses; the phase-4 graph carries it instead of
/// reconstructing a named source from the pane or target prefix.
///
/// Exposed as an opaque renderer handoff through
/// [`ResolvedFrostedSource`](crate::ResolvedFrostedSource). Source selection and
/// version ownership remain controlled by the renderer that resolves the read.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedSource {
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
    /// Frost resolves in the reader target's device lattice (D56).
    pub(crate) filter_scale: f32,
    /// The window-device lattice origin in this target's grid (D57.0).
    pub(crate) lattice_shift: (i64, i64),
    /// A glass input cut from a tiled layer. Phase 4 must either preserve
    /// this grid map exactly or fail explicitly; it is never a plain image.
    pub(crate) window: Option<[f32; 4]>,
    /// D83 storage pieces belonging to one semantic source read. Zero means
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
    pub(crate) snapshot: Option<crate::snapshot_mip::Sampling>,
    /// R2-F results in the reader's device lattice. D43 pixels still sample
    /// `cache`; this secondary raster is selected per pixel by the backend.
    pub(crate) snapshot_area: Option<crate::context::SnapshotArea>,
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

/// Resolves one named read using the canonical glass machinery. `recording`
/// is the current target cache (if drawing into one), and `grid` is its
/// `record_in_grid` origin.
pub(crate) fn named_source(
    places: &dyn Places,
    store: usize,
    source: TextureCacheId,
    recording: Option<TextureCacheId>,
    grid: (i32, i32),
    scale: f32,
) -> Option<NamedSource> {
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let read = places.glass_read(source)?;
    let target = recording.map(|id| Target { id, grid, scale });
    let placement = source_in_target(places, &read, target, true)?;
    let own = super::layer_entry(store, source).map_or(FilterQuality::Bilinear, |layer| {
        layer.picture.composite.quality
    });
    let reader = READER.with(Cell::get);
    let filter = match reader {
        Some((read, quality, true, _)) if read == source => quality,
        _ => own,
    };
    let lattice_shift = lattice_shift(places, target);
    let placement_epoch = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for component in placement.to_array() {
            component.to_bits().hash(&mut hasher);
        }
        lattice_shift.hash(&mut hasher);
        target
            .map(|target| (target.id, target.grid, target.scale.to_bits()))
            .hash(&mut hasher);
        if let Some((read, _, true, Some(version))) = reader
            && read == source
        {
            (version.generation, version.placement).hash(&mut hasher);
        }
        hasher.finish()
    };
    let epoch = if let Some((read, _, true, Some(version))) = reader
        && read == source
    {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (version.generation, version.content).hash(&mut hasher);
        hasher.finish()
    } else {
        read.epoch
    };
    Some(NamedSource {
        source,
        cache: read.cache,
        size: read.size,
        source_scale: read.scale,
        space: NamedSourceSpace::Target,
        to_target: super::matrix_of_homography(placement),
        filter,
        filter_scale: scale,
        lattice_shift,
        window: read.window,
        sample_family: 0,
        sample_owned: None,
        sample_read: None,
        snapshot: None,
        snapshot_area: None,
        source_clip: None,
        destination_clip: None,
        epoch,
        placement_epoch,
    })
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
    let source_to_anchor = input.placement.reader_to_source.inverse()?;
    let source_placement = source_to_anchor * unit_to_source;
    let to_target = match input.placement.anchor {
        crate::effect::Anchor::Window => {
            let probe = GlassRead {
                cache: input.windows.first()?.cache.clone(),
                size: input.windows.first()?.size,
                scale: input.scale,
                placement: source_placement,
                placed_in: None,
                epoch: input.version.content,
                window: None,
            };
            source_in_target(places, &probe, target, true)?
        }
        crate::effect::Anchor::Pane => {
            pane_transform.flatten()
                * Homography::from(Affine::with_translation(iced_core::Vector::new(
                    pane.x, pane.y,
                )))
                * source_placement
        }
    };
    Some((to_target, source_placement))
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
    let (to_target, source_placement) =
        snapshot_source_placement(places, input, target, pane, pane_transform)?;
    let anchor_to_target = to_target * source_placement.inverse()?;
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
                    snapshot: Some(crate::snapshot_mip::Sampling {
                        filtered: false,
                        pixels: std::sync::Arc::clone(&input.pixels),
                        source_clip: source_clip.map(|clip| {
                            [clip.x, clip.y, clip.x + clip.width, clip.y + clip.height]
                        }),
                    }),
                    snapshot_area: None,
                    source_clip,
                    destination_clip: destination_clip.clone(),
                    epoch,
                    placement_epoch,
                })
        })
        .collect()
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
fn grid_shift(grid: (i32, i32), scale: f32) -> Homography {
    let s = scale.max(f32::MIN_POSITIVE);
    Homography::from(Affine::with_translation(iced_core::Vector::new(
        grid.0 as f32 / s,
        grid.1 as f32 / s,
    )))
}

/// The map from the own logical pixels of texture `id` (from its corner) to
/// the window's logical pixels: with `this_frame`, for a recording running
/// now that its owner placed (`node::PLACEMENTS`), through that placement;
/// else through where the texture was last placed, and through the
/// recording that was in, if any. `None` when nothing placed it.
fn own_to_window(places: &dyn Places, id: TextureCacheId, this_frame: bool) -> Option<Homography> {
    // The map accumulated from `id` to `current`'s own coordinates. A
    // recording can be nested arbitrarily deeply; only revisiting the same
    // identity is a cycle. D109 permits no nesting cap, and an iterative walk
    // avoids replacing that cap with the call stack's.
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
            let grid_to_window = own_to_window(places, target.id, this_frame)?
                * grid_shift((-target.grid.0, -target.grid.1), target.scale);
            Some(grid_to_window.inverse()? * in_window()?)
        }
    }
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
    store: usize,
    cache: &TextureCache,
    scale: f32,
    grid: (i32, i32),
) -> Running {
    let id = cache.id();
    let stale_now = HOLDS.with(|holds| {
        holds
            .borrow()
            .get(&(store, id))
            .is_some_and(|held| held.deps.iter().any(|dep| stale(places, dep, held.target)))
    });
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
    store: usize,
    cache: &TextureCache,
    scale: f32,
    grid: (i32, i32),
    draw: impl FnOnce() -> T,
) -> T {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            COLLECT.with(|collect| {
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
    HOLDS.with(|holds| {
        let mut holds = holds.borrow_mut();
        match deps {
            Some(deps) if !deps.is_empty() => {
                HOLDING_RECORDS.with(|records| records.set(records.get() + 1));
                let _ = holds.insert(
                    (store, id),
                    Held {
                        liveness: cache.liveness(),
                        target: Target { id, grid, scale },
                        deps,
                    },
                );
            }
            _ => {
                let _ = holds.remove(&(store, id));
            }
        }
    });
    out
}

/// A pane of glass over `source` is drawn now: inside a recording, what it
/// reads is noted as what that recording holds ([`collecting`]).
pub(crate) fn note_drawn<R: TextureRenderer>(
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

/// Which canonical derivative: the store, the target, the source as glass names it, the
/// chain, the source read's kernel, the device scale, and, for one cut to a
/// pane, the pane's device box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    store: usize,
    /// The recording the pane is drawn into, whose grid is the lattice;
    /// `None`: the window.
    target: Option<TextureCacheId>,
    source: TextureCacheId,
    chain: u64,
    kernel: u64,
    scale: u32,
    pane: Option<[i64; 4]>,
}

/// A canonical derivative: the source sampled into the lattice, its
/// filtered picture over `out` (device pixels), what it was made from, and
/// the frame boundaries of its store passed since it was last drawn.
struct Derived {
    input: TextureCache,
    filtered: TextureCache,
    stamp: u64,
    out: TexelRect,
    idle: u32,
    /// What a build failed for (its stamp and extent), until one succeeds.
    failed: Option<(u64, TexelRect)>,
}

/// Frames a canonical derivative is kept unused: a pane redrawn every frame
/// uses its own every frame; one cut to a moving pane is made per position
/// and must not pile up (`GLASS_KEEP`'s 16 frames would hold 16 of them).
const KEEP: u32 = 2;

/// A frame boundary of the store `store` (its `begin_frame`): its canonical
/// derivatives not drawn for [`KEEP`] frames are let go, their textures with
/// them, whether or not any glass is drawn again, and a dropped store's all
/// (review round GLASS, GATE's GL-R1: they were aged only when canonical
/// glass was drawn, so a page's derivative stayed after its glass was gone,
/// and a dropped store's for the thread's life).
///
/// And a recording holding glass whose read no longer holds ([`stale`]: its
/// source moved in the recording's grid, was rasterised again, or became
/// placeable there) is invalidated, so that it records again next frame
/// (G5, finish pass GLASS: it was drawn only when first recorded). Checked
/// here, where every composite of the frame has placed what it drew: a
/// retained member is not recorded again unless something invalidates it.
pub(crate) fn frame_boundary(store: usize, places: &dyn Places) {
    // A dropped store's go whole (D27's `dropped_stores`, as the notings).
    let dropped = super::dropped_stores().clone();
    DERIVATIVES.with(|derivatives| {
        derivatives.borrow_mut().retain(|key, derived| {
            if key.store != store {
                return !dropped.contains(&key.store);
            }
            derived.idle += 1;
            derived.idle <= KEEP
        });
    });
    // What a recording holds goes with its texture's cache, and its store.
    let stale_caches: Vec<TextureCache> = HOLDS.with(|holds| {
        let mut holds = holds.borrow_mut();
        holds.retain(|(of, _), held| !dropped.contains(of) && held.liveness.strong_count() > 0);
        holds
            .iter()
            .filter(|((of, _), held)| {
                *of == store && held.deps.iter().any(|dep| stale(places, dep, held.target))
            })
            .filter_map(|((_, id), held)| TextureCache::from_weak(*id, &held.liveness))
            .collect()
    });
    for cache in stale_caches {
        cache.invalidate();
    }
}

/// Texels of transparency past where the chain draws, so that the pane's
/// read never reaches the derivative's edge where anything is drawn.
const MARGIN: i64 = 2;

/// Canonical derivatives made so far (each a record of the source into the
/// lattice and one filter run): a diagnostic for the measurements (D103)
/// and the D91 gate (glass exercised).
pub(crate) fn builds() -> u64 {
    BUILDS.with(Cell::get)
}

/// Canonical derivative builds tried so far on this thread, failed or not:
/// a diagnostic (GL-R4).
pub(crate) fn attempts() -> u64 {
    ATTEMPTS.with(Cell::get)
}

/// A testing hook: with `on`, every canonical derivative's filter run on
/// this thread fails, as a store's refusal would.
pub(crate) fn fail_filter(on: bool) {
    FAIL_FILTER.with(|fail| fail.set(on));
}

/// Records that drew glass into their texture so far, on this thread: a
/// diagnostic (G5's settling).
pub(crate) fn holding_records() -> u64 {
    HOLDING_RECORDS.with(Cell::get)
}

/// Canonical derivatives held now, on every store of this thread.
pub(crate) fn held() -> usize {
    DERIVATIVES.with(|derivatives| derivatives.borrow().len())
}

fn hash_of(value: impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// `[floor(lo), ceil(hi))` in whole pixels, in `f64`; `None` when not
/// finite or past `2^40`.
fn whole(lo: f32, hi: f32) -> Option<(i64, i64)> {
    let (a, b) = (f64::from(lo).floor(), f64::from(hi).ceil());
    let limit = 2_f64.powi(40);
    #[allow(clippy::cast_possible_truncation)] // checked below 2^40
    (a.is_finite() && b.is_finite() && a.abs() < limit && b.abs() < limit)
        .then_some((a as i64, b as i64))
}

fn size_of(rect: TexelRect) -> Option<Size<u32>> {
    Some(Size::new(
        u32::try_from(rect.x1 - rect.x0).ok().filter(|w| *w > 0)?,
        u32::try_from(rect.y1 - rect.y0).ok().filter(|h| *h > 0)?,
    ))
}

/// Outward to whole multiples of `block` of the lattice whose origin is at
/// `-shift` (see [`lattice_shift`]).
fn aligned(rect: TexelRect, block: i64, shift: (i64, i64)) -> TexelRect {
    let block = block.max(1);
    let snap_down = |v: i64, s: i64| (v + s).div_euclid(block) * block - s;
    let snap_up = |v: i64, s: i64| -((-(v + s)).div_euclid(block)) * block - s;
    TexelRect::new(
        snap_down(rect.x0, shift.0),
        snap_down(rect.y0, shift.1),
        snap_up(rect.x1, shift.0),
        snap_up(rect.y1, shift.1),
    )
}

/// Device pixels as a rectangle of the window's logical pixels.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn logical(rect: TexelRect, scale: f32) -> Rectangle {
    let s = f64::from(scale);
    let (x0, y0) = (rect.x0 as f64 / s, rect.y0 as f64 / s);
    Rectangle {
        x: x0 as f32,
        y: y0 as f32,
        width: ((rect.x1 as f64 / s) - x0) as f32,
        height: ((rect.y1 as f64 / s) - y0) as f32,
    }
}

/// What canonical glass gives a backend's `draw_frosted`.
pub(crate) enum Canonical {
    /// The store's derivative is canonical here, or this branch does not
    /// apply (a glass input cut from a tiled layer, a derivative past one
    /// texture even cut to the pane): draw the store's.
    Store,
    /// Nothing to draw (a map collapses, nothing finite).
    Nothing,
    /// The filtered picture, read as a whole-texel copy.
    Ready(CanonicalGlass),
}

/// A canonical derivative to read: its texture, where it lies (its
/// normalised coordinates to the window's logical pixels, the `f32` map
/// glass's mask and projection are built from), the exact `f64` map from
/// its normalised coordinates to device pixels (a whole translation and its
/// size: a copy, `read::ReadMap`), and its stamp.
#[derive(Debug, Clone)]
pub(crate) struct CanonicalGlass {
    pub(crate) filtered: TextureCache,
    pub(crate) placement: Homography,
    pub(crate) to_device: crate::read::Map64,
    #[cfg(feature = "tiny-skia")]
    pub(crate) stamp: u64,
}

/// The canonical derivative for a pane of glass at `bounds` under
/// `transform` (in the renderer's current space) over `source`, made or
/// taken from the cache (see the module).
#[allow(clippy::too_many_lines)] // one derivative, read top to bottom
pub(crate) fn canonical_glass<R: TextureRenderer>(
    renderer: &mut R,
    places: &dyn Places,
    source: &TextureCache,
    read: &GlassRead,
    bounds: Rectangle,
    transform: Transform,
    frost: &Frost,
) -> Canonical {
    let scale = renderer.scale_factor();
    // A glass input cut from a tiled layer is read in the layer's grid: the
    // store's derivative, as before.
    if read.window.is_some() || !(scale.is_finite() && scale > 0.0) {
        return Canonical::Store;
    }
    let Some(resolved) = crate::effect::FrostPlan::resolve(frost, scale) else {
        return Canonical::Store;
    };
    // Inside a recording the lattice is the recording's texel grid, and the
    // source is placed in it through the recording's placement this frame
    // (G5, finish pass GLASS: it was placed as if the recording were the
    // window); a source that cannot be placed there yet draws nothing, and
    // the recording records again once it can (`recording`).
    let target = renderer.recording().map(|(id, _)| Target {
        id,
        grid: renderer.recording_grid(),
        scale,
    });
    let Some(placement) = source_in_target(places, read, target, true) else {
        return Canonical::Nothing;
    };
    let shift = lattice_shift(places, target);
    let (block, reach) = (resolved.block(), resolved.reach());
    let device_scale = Affine::with_scale(scale, scale);
    let source_device = Homography::from(device_scale) * placement;
    let everywhere = crate::diagnostics::settings().canonical_glass_everywhere;
    // The store's derivative is placed in the window's pixels: never read
    // inside a recording.
    #[allow(clippy::float_cmp)] // the scale recorded is the scale read
    if !everywhere
        && target.is_none()
        && read.placed_in.is_none()
        && read.scale == scale
        && crate::record::on_device_lattice(source_device, read.size).is_some()
    {
        return Canonical::Store;
    }

    // The source's kernel: the reader's for a snapshot read (D43, as
    // `Behind::Snapshot`), else the one the source is composited with (as
    // `render_source` draws it), bilinear for a texture no layer draws.
    let store = renderer.frames_of();
    let own = super::layer_entry(store, source.id()).map_or(FilterQuality::Bilinear, |layer| {
        layer.picture.composite.quality
    });
    let kernel = match READER.with(Cell::get) {
        Some((read, quality, true, _)) if read == source.id() => quality,
        _ => own,
    };

    // The source in device pixels, and the pane's device box.
    let unit = Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0));
    let quad = source_device.bounds_of(unit);
    let pane_map = Homography::from(device_scale * Affine::from(renderer.transformation()))
        * transform.flatten();
    let pane_box = pane_map.bounds_of(bounds);
    if !crate::geometry::is_finite(quad) || !crate::geometry::is_finite(pane_box) {
        return Canonical::Nothing;
    }
    let (Some((sx0, sx1)), Some((sy0, sy1)), Some((px0, px1)), Some((py0, py1))) = (
        whole(quad.x, quad.x + quad.width),
        whole(quad.y, quad.y + quad.height),
        whole(pane_box.x, pane_box.x + pane_box.width),
        whole(pane_box.y, pane_box.y + pane_box.height),
    ) else {
        return Canonical::Nothing;
    };
    // A pixel more each side: the source's own edge ramp.
    let source_px = TexelRect::new(sx0 - 1, sy0 - 1, sx1 + 1, sy1 + 1);
    let pane = TexelRect::new(px0 - 1, py0 - 1, px1.max(px0 + 1) + 1, py1.max(py0 + 1) + 1);

    // Shared: over the source grown by where the chain draws.
    let shared = {
        let input = aligned(source_px, block, shift);
        size_of(input).and_then(|size_in| {
            let grown = resolved.grown(size_in, (input.x0 + shift.0, input.y0 + shift.1))?;
            let out = TexelRect::new(
                input.x0 + grown.x0 - MARGIN,
                input.y0 + grown.y0 - MARGIN,
                input.x0 + grown.x1 + MARGIN,
                input.y0 + grown.y1 + MARGIN,
            );
            let size_out = size_of(out)?;
            (renderer.fits(size_in) && renderer.fits(size_out)).then_some((input, out, None))
        })
    };
    // Else cut to the pane: its device box, read past by the reach.
    let regions = shared.or_else(|| {
        let out = TexelRect::new(
            pane.x0 - MARGIN,
            pane.y0 - MARGIN,
            pane.x1 + MARGIN,
            pane.y1 + MARGIN,
        );
        let input = aligned(
            TexelRect::new(
                out.x0 - reach,
                out.y0 - reach,
                out.x1 + reach,
                out.y1 + reach,
            ),
            block,
            shift,
        );
        let (size_in, size_out) = (size_of(input)?, size_of(out)?);
        (renderer.fits(size_in) && renderer.fits(size_out)).then_some((
            input,
            out,
            Some([pane.x0, pane.y0, pane.x1, pane.y1]),
        ))
    });
    let Some((input, out, cut)) = regions else {
        return Canonical::Store;
    };

    let key = Key {
        store,
        target: target.map(|target| target.id),
        source: source.id(),
        chain: resolved.chain(),
        kernel: hash_of(format!("{kernel:?}")),
        scale: scale.to_bits(),
        pane: cut,
    };
    let stamp = hash_of((
        read.cache.id(),
        read.epoch,
        (read.size.width, read.size.height),
        placement.to_array().map(f32::to_bits),
        (input.x0, input.y0, input.x1, input.y1),
        (out.x0, out.y0, out.x1, out.y1),
        shift,
    ));
    let composite =
        Composite::new(kernel).transform(Transform::from(super::matrix_of_homography(placement)));
    let texture = read.cache.clone();
    derive(
        renderer,
        key,
        stamp,
        (input, out, shift),
        &resolved,
        |r: &mut R, viewport| {
            r.draw_cached_in_viewport(&texture, unit, unit, viewport, composite);
        },
    )
}

/// The canonical derivative `key` over the lattice's texels `input` (what
/// the filter reads) and `out` (what it writes), made again when `stamp`
/// changed: `draw` samples the source into the lattice (D44 point 1) —
/// drawing into a window of the target's device grid, `viewport` its
/// logical pixels — then it is stored once and filtered there with the
/// reductions anchored at the lattice's origin (points 2 and 3; `shift`
/// places that origin: see [`lattice_shift`]), and read as a whole-texel
/// copy (point 4).
#[allow(clippy::too_many_lines)] // one derivative, read top to bottom
fn derive<R: TextureRenderer>(
    renderer: &mut R,
    key: Key,
    stamp: u64,
    (input, out, shift): (TexelRect, TexelRect, (i64, i64)),
    resolved: &crate::effect::FrostPlan,
    draw: impl FnOnce(&mut R, Rectangle),
) -> Canonical {
    let scale = renderer.scale_factor();
    let (Some(size_in), Some(size_out)) = (size_of(input), size_of(out)) else {
        return Canonical::Store;
    };
    let (input_cache, filtered, current, failed) = DERIVATIVES.with(|derivatives| {
        let mut derivatives = derivatives.borrow_mut();
        let derived = derivatives.entry(key).or_insert_with(|| Derived {
            input: TextureCache::new(),
            filtered: TextureCache::new(),
            stamp: 0,
            out,
            idle: 0,
            failed: None,
        });
        derived.idle = 0;
        (
            derived.input.clone(),
            derived.filtered.clone(),
            derived.stamp == stamp && derived.out == out,
            derived.failed == Some((stamp, out)),
        )
    });
    // A build that failed for what it reads now is not tried again until
    // that changes (GATE's GL-R4: it re-recorded and re-filtered every
    // frame): the store's, as when it failed.
    if failed {
        return Canonical::Store;
    }
    let fail = |result: Canonical| {
        DERIVATIVES.with(|derivatives| {
            if let Some(derived) = derivatives.borrow_mut().get_mut(&key) {
                derived.failed = Some((stamp, out));
            }
        });
        result
    };

    if !current || !renderer.holds(&filtered) {
        ATTEMPTS.with(|attempts| attempts.set(attempts.get() + 1));
        input_cache.invalidate();
        // The source sampled into the device lattice (D44 point 1): its
        // texture composited at its placement into the window `input` of
        // the window's device grid (`record_in_grid`: inside, the window's
        // logical pixels), placing nothing.
        // Past `i32` the grid cannot place it: the store's (GATE's GL-R5).
        let (Ok(gx), Ok(gy)) = (i32::try_from(input.x0), i32::try_from(input.y0)) else {
            return Canonical::Store;
        };
        let grid = (gx, gy);
        let viewport = logical(input, scale).expand(1.0);
        let record = renderer.record_in_grid(&input_cache, size_in, scale, grid, |r| {
            crate::record::without_placing(|| draw(r, viewport));
        });
        if matches!(record, Record::Uncacheable) {
            return fail(Canonical::Store);
        }
        // Stored once, then filtered in the lattice, the reductions anchored
        // at its origin (D44 points 2 and 3).
        let job = resolved.job_over(
            TexelRect::new(
                out.x0 - input.x0,
                out.y0 - input.y0,
                out.x1 - input.x0,
                out.y1 - input.y0,
            ),
            scale,
            (input.x0 + shift.0, input.y0 + shift.1),
        );
        if FAIL_FILTER.with(Cell::get) || !renderer.filter_texture(&input_cache, &filtered, &job) {
            return fail(Canonical::Store);
        }
        // The input is read only by the filter run: the store frees it once
        // a frame passes without a use. The filtered picture lives while
        // its entry does (the backends read it without compositing it, so
        // the store would see no use): `KEEP` frames after its last read.
        renderer.set_evictable(&input_cache, true);
        BUILDS.with(|builds| builds.set(builds.get() + 1));
        DERIVATIVES.with(|derivatives| {
            if let Some(derived) = derivatives.borrow_mut().get_mut(&key) {
                derived.stamp = stamp;
                derived.out = out;
                derived.failed = None;
            }
        });
    }

    // Read as a whole-texel copy (D44 point 4): placed on whole device
    // pixels, exactly in `f64`, its `f32` map for the mask and projection.
    #[allow(clippy::cast_precision_loss)] // whole pixels below 2^40
    let to_device = crate::read::Map64::translate(out.x0 as f64, out.y0 as f64).then_after(
        crate::read::Map64::scale(f64::from(size_out.width), f64::from(size_out.height)),
    );
    let area = logical(out, scale);
    let placement = Homography::from(
        Affine::with_translation(iced_core::Vector::new(area.x, area.y))
            * Affine::with_scale(area.width, area.height),
    );
    Canonical::Ready(CanonicalGlass {
        filtered,
        placement,
        to_device,
        #[cfg(feature = "tiny-skia")]
        stamp,
    })
}

/// D56 for a pane of glass over a tiled layer (finish pass GLASS): the
/// layer's flattened picture — its tiles and members, as it composites them
/// (its own kernel) — sampled into the pane's lattice over the pane's
/// device box grown by the reach, stored once, filtered there, and read as
/// a whole-texel copy: [`canonical_glass`]'s order, cut to the pane. It was
/// read in cells of the layer's texel grid, filtered there and resampled
/// (the old order). [`Canonical::Store`] (the cells, `draw_frosted_tiled`)
/// where this does not apply: the layer's own texels on the lattice (the
/// cells' order is the canonical one there), a layer with a CSS filter (read
/// as it paints, filtered in its lattice: OPEN), a live warp, or a pane
/// whose derivative is past one texture.
#[allow(clippy::too_many_lines)] // one derivative, read top to bottom
pub(crate) fn canonical_tiled<R: TextureRenderer>(
    renderer: &mut R,
    places: &dyn Places,
    tiled: &super::TiledSource,
    bounds: Rectangle,
    transform: Transform,
    frost: &Frost,
) -> Canonical {
    let scale = renderer.scale_factor();
    if !(scale.is_finite() && scale > 0.0) {
        return Canonical::Store;
    }
    let Some(node) = tiled.node.upgrade() else {
        return Canonical::Store;
    };
    let layer = tiled.picture.clone();
    if !layer.filter.is_identity()
        || layer.composite.warp.is_live()
        || crate::diagnostics::settings().glass_in_cells
    {
        return Canonical::Store;
    }
    let Some(resolved) = crate::effect::FrostPlan::resolve(frost, scale) else {
        return Canonical::Store;
    };
    // From the layer's layout space to the target's logical grid: the
    // window's, or a recording's through its placement this frame (G5).
    let target = renderer.recording().map(|(id, _)| Target {
        id,
        grid: renderer.recording_grid(),
        scale,
    });
    let from_window = match target {
        None => Some(Homography::from(Affine::IDENTITY)),
        Some(target) => own_to_window(places, target.id, true)
            .map(|own| own * grid_shift((-target.grid.0, -target.grid.1), target.scale))
            .and_then(Homography::inverse),
    };
    let Some(to_target) =
        from_window.and_then(|from| Some(from * super::to_root(renderer, tiled)?))
    else {
        return Canonical::Nothing;
    };
    let shift = lattice_shift(places, target);
    let device_scale = Affine::with_scale(scale, scale);
    let layer_device = Homography::from(device_scale) * to_target;
    // The layer's texels on the lattice at its own scale: the cells read
    // what the lattice holds, in the canonical order already (D57.0).
    let texel = Affine::with_scale(
        1.0 / layer.geometry.texture_scale,
        1.0 / layer.geometry.texture_scale,
    );
    let everywhere = crate::diagnostics::settings().canonical_glass_everywhere;
    #[allow(clippy::float_cmp)] // the scale recorded is the scale read
    if !everywhere
        && target.is_none()
        && layer.geometry.texture_scale == scale
        && is_whole_translation(layer_device * Homography::from(texel))
    {
        return Canonical::Store;
    }

    // The pane's device box, and the lattice's texels the derivative covers.
    let pane_map = Homography::from(device_scale * Affine::from(renderer.transformation()))
        * transform.flatten();
    let pane_box = pane_map.bounds_of(bounds);
    if !crate::geometry::is_finite(pane_box) {
        return Canonical::Nothing;
    }
    let (Some((px0, px1)), Some((py0, py1))) = (
        whole(pane_box.x, pane_box.x + pane_box.width),
        whole(pane_box.y, pane_box.y + pane_box.height),
    ) else {
        return Canonical::Nothing;
    };
    let pane = TexelRect::new(px0 - 1, py0 - 1, px1.max(px0 + 1) + 1, py1.max(py0 + 1) + 1);
    let (block, reach) = (resolved.block(), resolved.reach());
    let out = TexelRect::new(
        pane.x0 - MARGIN,
        pane.y0 - MARGIN,
        pane.x1 + MARGIN,
        pane.y1 + MARGIN,
    );
    let input = aligned(
        TexelRect::new(
            out.x0 - reach,
            out.y0 - reach,
            out.x1 + reach,
            out.y1 + reach,
        ),
        block,
        shift,
    );
    let (Some(size_in), Some(size_out)) = (size_of(input), size_of(out)) else {
        return Canonical::Store;
    };
    if !(renderer.fits(size_in) && renderer.fits(size_out)) {
        return Canonical::Store;
    }

    // What of the layer the input shows (its preimage), on the picture the
    // cells read (`draw_frosted_tiled`): grown to its members' overflow, or
    // a window of a grid longer than one.
    let viewport = logical(input, scale);
    let Some(seen) = to_target
        .inverse()
        .and_then(|back| crate::clip::ClipPolygon::mapped_rect(back, viewport.expand(1.0)))
        .map(|seen| seen.bounds())
    else {
        return Canonical::Nothing;
    };
    let picture = if !tiled.keeps {
        super::surface_picture(&node, &layer, seen)
    } else if super::fits_grid(layer.geometry.cache_bounds, layer.geometry.texture_scale) {
        layer.clone()
    } else {
        let extent = layer.geometry.cache_bounds;
        let (region, fitted) = super::window_around(
            super::Edges::of(extent),
            Some(seen),
            extent,
            layer.geometry.texture_scale,
        );
        super::regrid(&layer, region, fitted)
    };
    let map = to_target.to_array();
    let kernel = layer.composite.quality;
    let key = Key {
        store: renderer.frames_of(),
        target: target.map(|target| target.id),
        source: node.own.borrow().id(),
        chain: resolved.chain(),
        kernel: hash_of(format!("{kernel:?}")),
        scale: scale.to_bits(),
        pane: Some([pane.x0, pane.y0, pane.x1, pane.y1]),
    };
    let stamp = hash_of((
        super::glass_stamp(&node, &picture, seen, size_in, &map),
        tiled.keeps,
        (input.x0, input.y0, input.x1, input.y1),
        (out.x0, out.y0, out.x1, out.y1),
    ));
    let _ = size_out;
    let carried = super::matrix_of_homography(to_target);
    derive(
        renderer,
        key,
        stamp,
        (input, out, shift),
        &resolved,
        |r: &mut R, viewport| {
            draw_flattened_into(
                &node,
                &picture,
                r,
                seen,
                tiled.keeps,
                carried,
                kernel,
                viewport,
            );
        },
    )
}

/// Where the window's device lattice origin lies in `target`'s grid, as
/// the whole device pixels to add to the grid's coordinates to have the
/// window's: the reductions of a derivative drawn into a recording are
/// anchored there (D57.0: at the device lattice's origin), so that glass
/// inside a recording placed on whole device pixels reduces the texels the
/// window's would (finish pass GLASS: anchored at the recording's own
/// corner, a blur's reductions fell 3 texels off at a scale of 1.25, 1 step
/// over 5–37 px). `(0, 0)` outside a recording, and for one not placed by
/// a whole translation at unit scale (its lattice is its own).
fn lattice_shift(places: &dyn Places, target: Option<Target>) -> (i64, i64) {
    let Some(target) = target else {
        return (0, 0);
    };
    let Some(to_window) = own_to_window(places, target.id, true)
        .map(|own| own * grid_shift((-target.grid.0, -target.grid.1), target.scale))
        .and_then(Homography::to_affine)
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

/// Whether `map` is a whole translation (unit scale, no turn).
fn is_whole_translation(map: Homography) -> bool {
    map.to_affine().is_some_and(|affine| {
        let [sx, ky, kx, sy, tx, ty] = affine.to_array();
        #[allow(clippy::float_cmp)] // exactness is the test
        let whole = sx == 1.0
            && sy == 1.0
            && ky == 0.0
            && kx == 0.0
            && tx.fract() == 0.0
            && ty.fract() == 0.0;
        whole
    })
}

/// A layer's flattened picture over `region` of its layout space (as
/// `node::draw_flattened` draws it), carried into the current space by
/// `carried` and composited with `kernel`, as the layer composites itself:
/// its tiles, then its members (unless `keeps`); `viewport` in the current
/// space.
#[allow(clippy::too_many_arguments)]
fn draw_flattened_into<R: TextureRenderer>(
    node: &std::rc::Rc<super::Node>,
    picture: &super::Picture,
    renderer: &mut R,
    region: Rectangle,
    keeps: bool,
    carried: iced_animate::transform::Matrix3d,
    kernel: FilterQuality,
    viewport: Rectangle,
) {
    let composite = Composite::new(kernel).transform(Transform::from(carried));
    if node.strategy.get() == super::Strategy::Tiled {
        let tiles = node.tiles.borrow().clone();
        let version = node.tile_version.get();
        let grid = super::addressed(node, picture);
        for (key, entry) in tiles {
            if entry.version != version {
                continue;
            }
            let Some(tile) = super::tile_of(&grid, key) else {
                continue;
            };
            if tile.texture.intersection(&region).is_none() {
                continue;
            }
            super::draw_tile(
                renderer,
                &entry.cache,
                &grid,
                &tile,
                picture.geometry.content_bounds,
                viewport,
                &composite,
            );
        }
    } else {
        let own = node.own.borrow().clone();
        renderer.draw_cached_in_viewport(
            &own,
            picture.geometry.cache_bounds,
            picture.geometry.content_bounds,
            viewport,
            composite,
        );
    }
    if !keeps {
        super::render_members(
            node,
            renderer,
            Some(carried),
            picture.perspective,
            None,
            viewport,
        );
    }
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

    /// Fail-first for phase 4: the former `depth > 32` guard rejected this
    /// finite chain even though every identity is distinct. D109 permits no
    /// nesting cap; ancestry, not depth, decides whether placement recurses.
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
