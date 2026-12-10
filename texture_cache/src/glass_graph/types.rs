//! Glass-run and backdrop-group data types shared by `glass_graph`, `node`,
//! `context`, `context_gpu`, and `renderer`.

use iced_animate::compositing::BlendMode;
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::record::Composite;
use crate::texture_cache::{TextureCache, TextureCacheId};

/// Supporting plane of a flat `z = 0` element.
pub(crate) const FLAT_SUPPORT: Matrix3d = Matrix3d::IDENTITY;

/// How an element combines with what is behind it where it covers.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(unreachable_pub)] // carried by `TextureRenderer`'s doc-hidden run methods
pub enum RunOp {
    /// Premultiplied source-over: `S ← s + (1 − s_a)·S`.
    Over,
    /// Backdrop glass replacement: `S ← o·C + (1 − o)·S`, or W3C blended
    /// against `S` when `blend` is not [`BlendMode::Normal`].
    Replace {
        /// Group or pane opacity in `0..=1`.
        opacity: f32,
        /// CSS `mix-blend-mode` applied when compositing the group onto the destination.
        blend: BlendMode,
    },
    /// Standalone CSS `mix-blend-mode` compositing against the destination in
    /// gamma-encoded sRGB.
    Blend {
        /// Blend mode evaluated per CSS Compositing and Blending Level 1 (§9–11).
        mode: BlendMode,
    },
}

/// Role of an element within a logical glass group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupRole {
    /// Filtered backdrop reader footprint.
    Reader,
    /// Picture or post-filter output footprint.
    Picture,
}

/// How a glass group's `Reader` and `Picture` roles combine at the final store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupMode {
    /// `Picture` is `P` and `Reader` is `F`; form `P` over `F` before `Replace`.
    BackdropPicture,
    /// `Picture` is the post-filter `G`; `Reader` selects `Replace` rather than `Over`.
    FilteredGroup,
    /// `Picture` is the masked post-filter `G`; `Reader` carries the single-channel
    /// alpha mask `M` so `coverage = M * r + (m - r) * G.a` leaves outside backdrop
    /// untouched with zero clear-color holes (`op == 6`).
    MaskedFilteredGroup,
    /// External named `F` with post-filter `G`: `G` composites `Over` the target.
    NamedFilteredGroup,
    /// External named `F` with `P` and no post-filter: `P` over `F` composites `Over`.
    NamedBackdropPicture,
}

/// Logical glass group membership for a single plane role.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Group {
    pub(crate) identity: usize,
    pub(crate) role: GroupRole,
    pub(crate) mode: GroupMode,
    pub(crate) opacity: f32,
    pub(crate) blend: BlendMode,
}

/// One bounded immutable storage window of a retained filtered backdrop.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GlassPicturePart {
    pub(crate) cache: TextureCache,
    pub(crate) to_device: crate::read::Map64,
    pub(crate) size: Size<u32>,
    pub(crate) storage: [i32; 4],
    pub(crate) owned: [i32; 4],
}

/// One exclusion-keyed filtered backdrop ready to shade a glass plane.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GlassPicture {
    pub(crate) parts: Vec<GlassPicturePart>,
    pub(crate) region: [i32; 4],
    /// Post-C CSS filter outputs retained with this `F`.
    pub(crate) post: Vec<TextureCache>,
}

impl GlassPicture {
    #[cfg(any(feature = "tiny-skia", test))]
    pub(crate) fn one(
        cache: TextureCache,
        to_device: crate::read::Map64,
        size: Size<u32>,
        region: [i32; 4],
        post: Vec<TextureCache>,
    ) -> Self {
        Self {
            parts: vec![GlassPicturePart {
                cache,
                to_device,
                size,
                storage: region,
                owned: region,
            }],
            region,
            post,
        }
    }
}

/// One immutable filtered backdrop publication of a retained glass pane.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PublishedGlass {
    pub(crate) picture: GlassPicture,
    pub(crate) reader_to_device: crate::read::Map64,
    pub(crate) source_epoch: u64,
    pub(crate) placement_epoch: u64,
    pub(crate) semantic_version: u64,
}

/// Node-owned publication slot shared with a deferred backend glass run.
#[derive(Debug, Clone, Default)]
pub(crate) struct GlassPublication(std::sync::Arc<std::sync::Mutex<Option<PublishedGlass>>>);

/// Weak handle to a [`GlassPublication`] so caches never keep panes alive.
#[derive(Debug, Clone)]
pub(crate) struct WeakGlassPublication(std::sync::Weak<std::sync::Mutex<Option<PublishedGlass>>>);

impl WeakGlassPublication {
    pub(crate) fn is_alive(&self) -> bool {
        self.0.strong_count() != 0
    }
}

impl GlassPublication {
    pub(crate) fn downgrade(&self) -> WeakGlassPublication {
        WeakGlassPublication(std::sync::Arc::downgrade(&self.0))
    }

    pub(crate) fn snapshot(&self) -> Option<PublishedGlass> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn publish(&self, publication: PublishedGlass) {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(publication);
    }
}

/// What a glass plane filters before replacing or compositing over the target.
#[derive(Debug, Clone, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "keep per-plane backdrop payloads allocation-free"
)]
pub(crate) enum GlassBackdrop {
    Named(crate::node::NamedGlassSource),
    NamedTransparent,
    Root,
    Prepared(PublishedGlass),
    NamedPrepared(PublishedGlass),
}

/// The semantic inputs and graph result of one glass plane in a run.
#[derive(Debug, Clone)]
pub(crate) struct GlassPlane {
    pub(crate) identity: TextureCacheId,
    pub(crate) root: TextureCacheId,
    pub(crate) backdrop: GlassBackdrop,
    pub(crate) reader: Box<ContextPlane>,
    pub(crate) source: TextureCache,
    pub(crate) picture: Option<TextureCache>,
    pub(crate) post_filter: Option<std::sync::Arc<GroupFilter>>,
    pub(crate) picture_version: u64,
    pub(crate) publication: Option<GlassPublication>,
    pub(crate) frost: crate::Frost,
    pub(crate) mirror: bool,
    pub(crate) filtered: Option<GlassPicture>,
}

/// Backend-independent geometry and filter job for a post-C CSS group.
#[derive(Debug, Clone)]
pub(crate) struct GroupFilter {
    pub(crate) filter: iced_animate::filter::FilterList,
    pub(crate) source_bounds: Rectangle,
    pub(crate) output_bounds: Rectangle,
    pub(crate) output_content: Rectangle,
    pub(crate) local_to_run: Matrix3d,
    pub(crate) local_reader: ContextPlane,
    pub(crate) local_pictures: Vec<ContextPlane>,
    pub(crate) output_planes: Vec<ContextPlane>,
    pub(crate) parts: Vec<GroupFilterPart>,
    /// Bounded, mutually-disjoint alpha mask tiles (`clip-path` and/or `mask`)
    /// retained on the `Reader` role plane for [`GroupMode::MaskedFilteredGroup`].
    /// Empty when no reader mask is active.
    pub(crate) reader_mask: Vec<crate::mask::ReaderMaskPart>,
}

/// One bounded storage window of a post-C filter.
#[derive(Debug, Clone)]
pub(crate) struct GroupFilterPart {
    pub(crate) job: crate::effect::FilterJob,
    pub(crate) source_bounds: Rectangle,
    pub(crate) streamed: bool,
    pub(crate) output: ContextPlane,
}

/// One element of a glass or deferred run.
#[derive(Debug, Clone)]
#[allow(unreachable_pub)] // carried by `TextureRenderer`'s doc-hidden run methods
pub struct RunElement {
    pub(crate) plane: ContextPlane,
    pub(crate) block: u32,
}

/// A run ready to evaluate.
#[derive(Debug, Clone)]
pub(crate) struct Run {
    pub(crate) root: TextureCache,
    pub(crate) elements: Vec<RunElement>,
    pub(crate) clip: Rectangle,
}

/// One software glass run deferred until presentation/capture.
#[cfg(feature = "tiny-skia")]
#[derive(Debug)]
pub(crate) struct DeferredRun {
    pub(crate) run: Run,
    pub(crate) to_device: Affine,
    pub(crate) grid: (i32, i32),
}

/// The part of the software target a deferred glass run can read, captured
/// immediately before the run: the run's shown extent and its readers'
/// boxes, grown by their filter reach, cut to the target.
#[cfg(feature = "tiny-skia")]
#[derive(Debug, Clone)]
pub(crate) struct SoftPrefix {
    /// Packed RGBA8 of the window, row-major.
    pub(crate) rgba: std::sync::Arc<[u8]>,
    /// Size of the window.
    pub(crate) size: Size<u32>,
    /// Device-lattice coordinate of window texel `(0, 0)`.
    pub(crate) grid: (i32, i32),
    /// The whole target on the device lattice: `(origin, size)`.
    pub(crate) target: ((i32, i32), Size<u32>),
}

/// Deferred software glass runs owned by the software renderer while
/// [`crate::tape`] retains only stable ordering tokens.
#[cfg(feature = "tiny-skia")]
#[derive(Default)]
pub(crate) struct SoftSegments {
    next: u64,
    frame: u64,
    runs: std::collections::BTreeMap<u64, DeferredRun>,
    pub(crate) prefix: Option<SoftPrefix>,
    pub(crate) cache: super::RunCache<super::soft::CachedPicture>,
}

#[cfg(feature = "tiny-skia")]
impl SoftSegments {
    pub(crate) fn push(&mut self, run: Run, to_device: Affine, grid: (i32, i32)) -> u64 {
        let token = self.next;
        self.next = self.next.wrapping_add(1);
        let replaced = self.runs.insert(
            token,
            DeferredRun {
                run,
                to_device,
                grid,
            },
        );
        debug_assert!(replaced.is_none(), "a deferred run token is unique");
        token
    }

    pub(crate) fn take(&mut self, token: u64) -> Option<DeferredRun> {
        self.runs.remove(&token)
    }

    pub(crate) fn reset(&mut self) {
        self.next = 0;
        self.runs.clear();
        self.frame = self.frame.wrapping_add(1);
    }

    pub(crate) fn frame(&self) -> u64 {
        self.frame
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }
}

/// Allocates a fresh non-zero identifier for an in-run CSS `isolation: isolate`
/// scope.
pub(crate) fn fresh_isolation_id() -> u32 {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    loop {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

impl Run {
    /// Whether any element in this run carries a backdrop-filter glass payload.
    pub(crate) fn has_glass(&self) -> bool {
        self.elements.iter().any(|e| e.plane.glass.is_some())
    }

    /// Whether this run must execute on the deferred destination-reading path
    /// (contains backdrop-filter glass, any non-normal blend mode, or an
    /// in-run isolation scope).
    pub(crate) fn needs_deferred(&self) -> bool {
        self.has_glass()
            || self.elements.iter().any(|e| {
                !e.plane.isolation.is_empty()
                    || match e.plane.op {
                        RunOp::Over => false,
                        RunOp::Blend { .. } => true,
                        RunOp::Replace { blend, .. } => !blend.is_normal(),
                    }
            })
    }

    /// Its elements as planes in order when none carry glass, isolation scopes,
    /// or destination-reading ops.
    pub(crate) fn planes(&self) -> Option<Vec<ContextPlane>> {
        self.elements
            .iter()
            .map(|e| {
                if !matches!(e.plane.op, RunOp::Over)
                    || e.plane.glass.is_some()
                    || !e.plane.isolation.is_empty()
                {
                    debug_assert!(false, "unresolved glass reached the ordinary evaluator");
                    log::error!(
                        "an unresolved glass element reached the ordinary context evaluator; \
                         the run is not drawn"
                    );
                    return None;
                }
                let mut plane = e.plane.clone();
                plane.block = e.block;
                Some(plane)
            })
            .collect()
    }
}

/// Pending glass run assembled by a renderer for backdrop-filtered panes.
#[derive(Debug, Default)]
pub(crate) struct PendingRun {
    elements: Vec<RunElement>,
    generations: Vec<u64>,
    clip: Option<Rectangle>,
    blocks: u32,
    space: Option<Affine>,
    isolation_stack: Vec<u32>,
}

fn carried(mut plane: ContextPlane, to_root: Affine, into: Affine) -> Option<ContextPlane> {
    if to_root == into {
        return Some(plane);
    }
    let map = into.inverse()? * to_root;
    let matrix = Matrix3d::from(map);
    let carry_geometry = |plane: &mut ContextPlane| -> Option<()> {
        plane.transform = matrix * plane.transform;
        if let Some(grid) = &mut plane.sample_grid {
            grid.carry(matrix);
        }
        for (_, support) in &mut plane.nested_order {
            *support = matrix * *support;
        }
        if let Some(support) = plane.support
            && support != FLAT_SUPPORT
        {
            plane.support = Some(matrix * support);
        }
        plane.clip = match plane.clip.take() {
            Some(clip) => Some(clip.map_affine(map)?),
            None => None,
        };
        Some(())
    };
    if let Some(glass) = plane.glass.as_mut() {
        debug_assert!(glass.reader.glass.is_none());
        carry_geometry(&mut glass.reader)?;
        if let GlassBackdrop::Named(named) = &mut glass.backdrop
            && named.space == crate::node::NamedSourceSpace::Scope
        {
            named.to_target = matrix * named.to_target;
            named.destination_clip = match named.destination_clip.take() {
                Some(clip) => Some(clip.map_affine(map)?),
                None => None,
            };
        }
        if let Some(filter) = glass.post_filter.as_mut() {
            for output in &mut std::sync::Arc::make_mut(filter).output_planes {
                carry_geometry(output)?;
            }
        }
    }
    carry_geometry(&mut plane)?;
    Some(plane)
}

fn glass_picture_reads(picture: &GlassPicture, cache: TextureCacheId) -> bool {
    picture.parts.iter().any(|part| part.cache.id() == cache)
        || picture.post.iter().any(|post| post.id() == cache)
}

fn freeze_glass_picture(picture: &mut GlassPicture, mut visit: impl FnMut(&mut TextureCache)) {
    for part in &mut picture.parts {
        visit(&mut part.cache);
    }
    for post in &mut picture.post {
        visit(post);
    }
}

fn group_filter_reads(filter: &GroupFilter, cache: TextureCacheId) -> bool {
    filter.local_reader.cache.id() == cache
        || filter.local_pictures.iter().any(|p| p.cache.id() == cache)
        || filter.output_planes.iter().any(|p| p.cache.id() == cache)
        || filter.parts.iter().any(|p| p.output.cache.id() == cache)
}

fn plane_reads(plane: &ContextPlane, cache: TextureCacheId) -> bool {
    if plane.cache.id() == cache {
        return true;
    }
    let Some(glass) = plane.glass.as_ref() else {
        return false;
    };
    if glass.source.id() == cache
        || glass.reader.cache.id() == cache
        || glass.picture.as_ref().is_some_and(|p| p.id() == cache)
    {
        return true;
    }
    match &glass.backdrop {
        GlassBackdrop::Named(named) => {
            if named.cache.id() == cache
                || named.mip.as_ref().is_some_and(|m| m.cache.id() == cache)
            {
                return true;
            }
        }
        GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
            if glass_picture_reads(&published.picture, cache) {
                return true;
            }
        }
        GlassBackdrop::NamedTransparent | GlassBackdrop::Root => {}
    }
    if let Some(filtered) = glass.filtered.as_ref()
        && glass_picture_reads(filtered, cache)
    {
        return true;
    }
    if let Some(filter) = glass.post_filter.as_ref()
        && group_filter_reads(filter, cache)
    {
        return true;
    }
    false
}

impl PendingRun {
    fn accept_element(&mut self, mut element: RunElement) {
        if !self.isolation_stack.is_empty() {
            let mut full = self.isolation_stack.clone();
            full.extend_from_slice(&element.plane.isolation);
            element.plane.isolation = full;
        }
        self.elements.push(element);
    }

    pub(crate) fn begin_isolation(&mut self) {
        self.isolation_stack.push(fresh_isolation_id());
    }

    pub(crate) fn end_isolation(&mut self) {
        let _ = self.isolation_stack.pop();
    }

    pub(crate) fn in_isolation(&self) -> bool {
        !self.isolation_stack.is_empty()
    }

    fn retain_warp_source(&mut self, mut element: RunElement, to_root: Affine) {
        if element.plane.warp.is_some() && element.plane.sample_family != 0 {
            element.plane.sample_only = true;
            self.push(element, Rectangle::INFINITE, to_root);
        }
    }

    pub(crate) fn next_block(&mut self) -> u32 {
        let block = self.blocks;
        self.blocks = self.blocks.saturating_add(1);
        block
    }

    pub(crate) fn push(&mut self, mut element: RunElement, clip: Rectangle, to_root: Affine) {
        if element.plane.sample_only {
            let space = *self.space.get_or_insert(to_root);
            let Some(plane) = carried(element.plane, to_root, space) else {
                return;
            };
            element.plane = plane;
            self.generations.push(element.plane.cache.generation());
            self.accept_element(element);
            return;
        }
        let Some(rect) = ClipPolygon::rect(clip) else {
            return;
        };
        let clip_polygon = match element.plane.clip.take() {
            Some(own) => {
                let Some(both) = own.intersect(&rect) else {
                    self.retain_warp_source(element, to_root);
                    return;
                };
                both
            }
            None => rect,
        };
        element.plane.clip = Some(clip_polygon);
        // Include post-filter output planes (e.g. drop-shadow or blur spill
        // beyond the pane's border box) in the drawn extent so `run.clip`
        // never clips visible filter output.
        let mut drawn_extent = None::<Rectangle>;
        let mut add_extent = |plane: &ContextPlane| {
            let extent = match plane.transform.flatten().to_affine() {
                Some(affine) => affine
                    .map_bounds(plane.draw_rect())
                    .map_or(clip, |bounds| bounds.expand(2.0)),
                None => clip,
            };
            drawn_extent = Some(match drawn_extent {
                Some(whole) => whole.union(&extent),
                None => extent,
            });
        };
        add_extent(&element.plane);
        if let Some(filter) = element
            .plane
            .glass
            .as_ref()
            .and_then(|glass| glass.post_filter.as_ref())
        {
            for output in &filter.output_planes {
                add_extent(output);
            }
        }
        let Some(clip) = drawn_extent.and_then(|extent| extent.intersection(&clip)) else {
            self.retain_warp_source(element, to_root);
            return;
        };
        let space = *self.space.get_or_insert(to_root);
        let Some(plane) = carried(element.plane, to_root, space) else {
            return;
        };
        element.plane = plane;
        let clip = match space.inverse() {
            Some(back) if space != to_root => {
                let Some(clip) = (back * to_root).map_bounds(clip) else {
                    return;
                };
                clip
            }
            _ => clip,
        };
        self.clip = Some(match self.clip {
            Some(union) => union.union(&clip),
            None => clip,
        });
        self.generations.push(element.plane.cache.generation());
        self.accept_element(element);
    }

    pub(crate) fn fits_in(&self, bounds: Rectangle, to_root: Affine) -> bool {
        let (Some(clip), Some(space)) = (self.clip, self.space) else {
            return true;
        };
        let Some(back) = to_root.inverse() else {
            return false;
        };
        let clip = if space == to_root {
            clip
        } else {
            let Some(clip) = (back * space).map_bounds(clip) else {
                return false;
            };
            clip
        };
        clip.x >= bounds.x
            && clip.y >= bounds.y
            && clip.x + clip.width <= bounds.x + bounds.width
            && clip.y + clip.height <= bounds.y + bounds.height
    }

    pub(crate) fn reads(&self, cache: TextureCacheId) -> bool {
        self.elements.iter().any(|e| plane_reads(&e.plane, cache))
    }

    pub(crate) fn stale(&self) -> bool {
        self.elements
            .iter()
            .zip(&self.generations)
            .any(|(e, &generation)| e.plane.cache.generation() != generation)
    }

    /// Replaces every queued reference to `target` (and any element whose
    /// cache generation has already drifted) with a frozen private copy so an
    /// open isolation scope can record into `target` without flushing.
    pub(crate) fn freeze_caches(
        &mut self,
        target: TextureCacheId,
        mut freeze: impl FnMut(&TextureCache) -> Option<TextureCache>,
    ) -> bool {
        let mut ok = true;
        let mut frozen_by_id: Vec<(TextureCacheId, TextureCache)> = Vec::new();
        let mut freeze_slot = |slot: &mut TextureCache,
                               match_target: TextureCacheId,
                               match_stale: Option<TextureCacheId>|
         -> bool {
            let id = slot.id();
            if id != match_target && match_stale != Some(id) {
                return false;
            }
            if let Some((_, existing)) = frozen_by_id.iter().find(|(old, _)| *old == id) {
                *slot = existing.clone();
                return true;
            }
            if let Some(frozen) = freeze(slot) {
                frozen_by_id.push((id, frozen.clone()));
                *slot = frozen;
                true
            } else {
                ok = false;
                false
            }
        };
        for (element, generation) in self.elements.iter_mut().zip(&mut self.generations) {
            let stale_id =
                (element.plane.cache.generation() != *generation).then(|| element.plane.cache.id());
            if freeze_slot(&mut element.plane.cache, target, stale_id) {
                *generation = element.plane.cache.generation();
            }
            if let Some(glass) = element.plane.glass.as_mut() {
                freeze_slot(&mut glass.source, target, stale_id);
                freeze_slot(&mut glass.reader.cache, target, stale_id);
                if let Some(pic) = glass.picture.as_mut() {
                    freeze_slot(pic, target, stale_id);
                }
                match &mut glass.backdrop {
                    GlassBackdrop::Named(named) => {
                        freeze_slot(&mut named.cache, target, stale_id);
                        if let Some(mip) = named.mip.as_mut() {
                            freeze_slot(&mut mip.cache, target, stale_id);
                        }
                    }
                    GlassBackdrop::Prepared(published)
                    | GlassBackdrop::NamedPrepared(published) => {
                        freeze_glass_picture(&mut published.picture, |slot| {
                            freeze_slot(slot, target, stale_id);
                        });
                    }
                    GlassBackdrop::NamedTransparent | GlassBackdrop::Root => {}
                }
                if let Some(filtered) = glass.filtered.as_mut() {
                    freeze_glass_picture(filtered, |slot| {
                        freeze_slot(slot, target, stale_id);
                    });
                }
                if let Some(filter) = glass.post_filter.as_mut()
                    && (group_filter_reads(filter, target)
                        || stale_id.is_some_and(|id| group_filter_reads(filter, id)))
                {
                    let filter = std::sync::Arc::make_mut(filter);
                    freeze_slot(&mut filter.local_reader.cache, target, stale_id);
                    for pic in &mut filter.local_pictures {
                        freeze_slot(&mut pic.cache, target, stale_id);
                    }
                    for output in &mut filter.output_planes {
                        freeze_slot(&mut output.cache, target, stale_id);
                    }
                    for part in &mut filter.parts {
                        freeze_slot(&mut part.output.cache, target, stale_id);
                    }
                }
            }
        }
        ok
    }

    pub(crate) fn take(&mut self, to_root: Affine, root: TextureCache) -> Option<Run> {
        let elements = std::mem::take(&mut self.elements);
        self.generations.clear();
        let clip = self.clip.take();
        let space = self.space.take();
        self.blocks = 0;
        let space = space?;
        let elements: Vec<RunElement> = elements
            .into_iter()
            .filter_map(|mut e| {
                e.plane = carried(e.plane, space, to_root)?;
                Some(e)
            })
            .collect();
        let clip = match to_root.inverse() {
            Some(back) if space != to_root => (back * space).map_bounds(clip?)?,
            _ => clip?,
        };
        Some(Run {
            root,
            elements,
            clip,
        })
        .filter(|run| !run.elements.is_empty())
    }
}

/// Converts a `Composite` draw into one or more [`ContextPlane`]s (for multi-rect
/// cuts, snapshot reads, or glass-scoped elements).
pub(crate) fn planes_of(
    cache: &TextureCache,
    bounds: Rectangle,
    content: Rectangle,
    composite: &Composite,
    transform: Matrix3d,
    opacity: f32,
) -> Vec<ContextPlane> {
    let warped = composite.warp.is_live();
    let rounded = !warped && crate::geometry::rounds(composite.corners.radii());
    let mut plane = ContextPlane::new(cache.clone(), bounds, bounds, transform);
    plane.sample_family = if composite.sample_family == 0 {
        crate::sampling::fresh_family()
    } else {
        composite.sample_family
    };
    plane.opacity = opacity;
    if !composite.blend.is_normal() {
        plane.op = RunOp::Blend {
            mode: composite.blend,
        };
    }
    plane.sample_grid = composite.sample_grid;
    plane.snapshot.clone_from(&composite.snapshot);
    plane.corners = if warped {
        iced_animate::Corners::ZERO
    } else {
        composite.corners
    };
    plane.warp = warped.then_some(crate::warp::SampleWarp {
        warp: composite.warp,
        content: composite.warp_frame(content),
        corners: composite.corners,
        reader: None,
    });
    plane.filter = composite.quality;
    plane.clip.clone_from(&composite.clip);
    plane.support = Some(FLAT_SUPPORT);
    if rounded {
        plane.shape = Some(content);
    }
    if let Some((owned, whole, scale)) = composite.owned {
        plane.sample_owned = Some(owned);
        plane.window = Some((whole, scale));
        plane.content = owned_rect(owned, whole);
        if !rounded {
            plane.shape = Some(whole);
        }
    }
    if composite.to_content {
        plane.content = content;
        plane.shape = Some(content);
    }
    let mut pieces: Vec<ContextPlane> = match &composite.cut {
        None => vec![plane],
        Some(cut) => disjoint_with_splits(cut.rects())
            .into_iter()
            .filter_map(|(cell, cell_splits)| {
                let (cell, splits) = match composite.owned {
                    Some(_) => {
                        let clipped = cell.intersection(&plane.content)?;
                        let splits = [
                            (clipped.y == cell.y && cell_splits[0]) || clipped.y > cell.y,
                            (clipped.x + clipped.width == cell.x + cell.width && cell_splits[1])
                                || clipped.x + clipped.width < cell.x + cell.width,
                            (clipped.y + clipped.height == cell.y + cell.height && cell_splits[2])
                                || clipped.y + clipped.height < cell.y + cell.height,
                            (clipped.x == cell.x && cell_splits[3]) || clipped.x > cell.x,
                        ];
                        (clipped, splits)
                    }
                    None => (cell, cell_splits),
                };
                let mut piece = plane.clone();
                piece.content = cell;
                piece.split_edges = splits;
                if !rounded {
                    piece.shape = Some(cell);
                }
                (cell.width > 0.0 && cell.height > 0.0).then_some(piece)
            })
            .collect(),
    };
    if pieces.is_empty() && composite.sample_family != 0 {
        let mut witness = ContextPlane::new(cache.clone(), bounds, bounds, transform);
        witness.sample_family = composite.sample_family;
        witness.sample_grid = composite.sample_grid;
        witness.sample_only = true;
        witness.filter = composite.quality;
        witness.opacity = opacity;
        witness.warp = warped.then_some(crate::warp::SampleWarp {
            warp: composite.warp,
            content: composite.warp_frame(content),
            corners: composite.corners,
            reader: None,
        });
        if let Some((owned, whole, scale)) = composite.owned {
            witness.window = Some((whole, scale));
            witness.sample_owned = Some(owned);
        }
        pieces.push(witness);
    }
    pieces
}

fn owned_rect([left, top, right, bottom]: [f32; 4], whole: Rectangle) -> Rectangle {
    let (left, top) = (left.max(whole.x), top.max(whole.y));
    let right = right.min(whole.x + whole.width);
    let bottom = bottom.min(whole.y + whole.height);
    Rectangle::new(
        Point::new(left, top),
        Size::new((right - left).max(0.0), (bottom - top).max(0.0)),
    )
}

/// Decomposes the union of `rects` into disjoint axis-aligned grid cells with
/// no T-junctions, paired with `[top, right, bottom, left]` flags indicating
/// which edges are internal partition boundaries shared with an adjacent cell.
fn disjoint_with_splits(rects: &[[f64; 4]]) -> Vec<(Rectangle, [bool; 4])> {
    #[allow(clippy::cast_possible_truncation)]
    let edge = |v: f64| f64::from(v as f32);
    let rects: Vec<[f64; 4]> = rects.iter().map(|r| r.map(edge)).collect();
    let mut xs: Vec<f64> = rects.iter().flat_map(|r| [r[0], r[2]]).collect();
    let mut ys: Vec<f64> = rects.iter().flat_map(|r| [r[1], r[3]]).collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    ys.sort_by(f64::total_cmp);
    ys.dedup();
    let covered = |x: f64, y: f64| {
        rects
            .iter()
            .any(|r| r[0] <= x && x < r[2] && r[1] <= y && y < r[3])
    };
    let mut out = Vec::new();
    for (j, row) in ys.windows(2).enumerate() {
        for (i, col) in xs.windows(2).enumerate() {
            if !covered(col[0], row[0]) {
                continue;
            }
            let splits = [
                j > 0 && covered(col[0], ys[j - 1]),
                i + 2 < xs.len() && covered(xs[i + 1], row[0]),
                j + 2 < ys.len() && covered(col[0], ys[j + 1]),
                i > 0 && covered(xs[i - 1], row[0]),
            ];
            out.push((rect(col[0], row[0], col[1], row[1]), splits));
        }
    }
    out
}

#[allow(clippy::cast_possible_truncation)]
fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rectangle {
    Rectangle::new(
        Point::new(x0 as f32, y0 as f32),
        Size::new((x1 - x0) as f32, (y1 - y0) as f32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// I4 unit check: `PendingRun::reads` and `PendingRun::freeze_caches` must
    /// cover `GlassBackdrop::Named(named).cache` and `glass.post_filter`
    /// (`local_reader` + `local_pictures` + `output_planes`), even when
    /// `element.plane.cache` has a different identity from the frozen target.
    #[test]
    fn i4_pending_run_reads_and_freezes_named_backdrop_and_post_filter() {
        let fg = TextureCache::new();
        let named_src = TextureCache::new();
        let post_pic = TextureCache::new();
        let root = TextureCache::new();
        let bounds = Rectangle::with_size(Size::new(32.0, 32.0));

        let mut plane = ContextPlane::new(fg.clone(), bounds, bounds, Matrix3d::IDENTITY);
        let reader = Box::new(ContextPlane::new(
            fg.clone(),
            bounds,
            bounds,
            Matrix3d::IDENTITY,
        ));
        let local_reader = ContextPlane::new(named_src.clone(), bounds, bounds, Matrix3d::IDENTITY);
        let local_pic = ContextPlane::new(post_pic.clone(), bounds, bounds, Matrix3d::IDENTITY);
        let out_plane = ContextPlane::new(fg.clone(), bounds, bounds, Matrix3d::IDENTITY);
        plane.glass = Some(GlassPlane {
            identity: TextureCache::new().id(),
            root: root.id(),
            backdrop: GlassBackdrop::Named(crate::node::NamedGlassSource {
                source: named_src.id(),
                cache: named_src.clone(),
                size: Size::new(32, 32),
                source_scale: 1.0,
                space: crate::node::NamedSourceSpace::Target,
                to_target: Matrix3d::IDENTITY,
                filter: crate::FilterQuality::Bilinear,
                filter_scale: 1.0,
                lattice_shift: (0, 0),
                window: None,
                sample_family: 0,
                sample_owned: None,
                sample_read: None,
                mip: None,
                snapshot: None,
                source_clip: None,
                destination_clip: None,
                epoch: 1,
                placement_epoch: 1,
            }),
            reader,
            source: fg.clone(),
            picture: Some(fg.clone()),
            post_filter: Some(std::sync::Arc::new(GroupFilter {
                filter: iced_animate::filter::FilterList::none(),
                source_bounds: bounds,
                output_bounds: bounds,
                output_content: bounds,
                local_to_run: Matrix3d::IDENTITY,
                local_reader,
                local_pictures: vec![local_pic],
                output_planes: vec![out_plane],
                parts: Vec::new(),
                reader_mask: Vec::new(),
            })),
            picture_version: 1,
            publication: None,
            frost: crate::Frost {
                radius: 2.0,
                corners: iced_animate::Corners::ZERO,
                filter: iced_animate::filter::FilterList::none(),
            },
            mirror: false,
            filtered: None,
        });

        let mut pending = PendingRun::default();
        pending.begin_isolation();
        pending.push(RunElement { plane, block: 0 }, bounds, Affine::IDENTITY);

        assert!(pending.reads(fg.id()));
        assert!(pending.reads(named_src.id()));
        assert!(pending.reads(post_pic.id()));

        // Freeze `named_src` (differs from `plane.cache` = `fg`): must freeze
        // BOTH `GlassBackdrop::Named(named).cache` AND `post_filter.local_reader.cache`
        // with a single freeze call, leaving `fg` and `post_pic` intact.
        let mut freeze_calls = 0usize;
        let frozen_named = TextureCache::new();
        assert!(pending.freeze_caches(named_src.id(), |src| {
            assert_eq!(src.id(), named_src.id());
            freeze_calls += 1;
            Some(frozen_named.clone())
        }));
        assert_eq!(freeze_calls, 1);
        assert!(!pending.reads(named_src.id()));
        assert!(pending.reads(frozen_named.id()));

        // Freeze `post_pic`: must rewrite `post_filter.local_pictures[0].cache`.
        let frozen_post = TextureCache::new();
        assert!(pending.freeze_caches(post_pic.id(), |src| {
            assert_eq!(src.id(), post_pic.id());
            Some(frozen_post.clone())
        }));
        assert!(!pending.reads(post_pic.id()));
        assert!(pending.reads(frozen_post.id()));

        let run = pending.take(Affine::IDENTITY, root).expect("non-empty run");
        let glass = run.elements[0].plane.glass.as_ref().expect("glass");
        let GlassBackdrop::Named(named) = &glass.backdrop else {
            panic!("expected Named backdrop");
        };
        assert_eq!(named.cache.id(), frozen_named.id());
        let filter = glass.post_filter.as_ref().expect("post_filter");
        assert_eq!(filter.local_reader.cache.id(), frozen_named.id());
        assert_eq!(filter.local_pictures[0].cache.id(), frozen_post.id());
        assert_eq!(run.elements[0].plane.cache.id(), fg.id());
    }
}
