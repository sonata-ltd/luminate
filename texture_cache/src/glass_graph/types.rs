//! Glass-run and backdrop-group data types shared by `glass_graph`, `node`,
//! `context`, `context_gpu`, and `renderer`.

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
    /// Backdrop glass replacement: `S ← o·C + (1 − o)·S`.
    Replace {
        /// Group or pane opacity in `0..=1`.
        opacity: f32,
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
    pub(crate) authored_scope: Option<TextureCacheId>,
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
    pub(crate) scale: f32,
    pub(crate) authored_scope: Option<AuthoredRunScope>,
    pub(crate) grid: (i32, i32),
}

/// The software target bytes captured immediately before a deferred glass run.
#[cfg(feature = "tiny-skia")]
#[derive(Debug, Clone)]
pub(crate) struct SoftPrefix {
    pub(crate) rgba: std::sync::Arc<[u8]>,
    pub(crate) authored_scope: Option<TextureCacheId>,
    pub(crate) continued: Option<SoftHistory>,
    pub(crate) size: Size<u32>,
    pub(crate) grid: (i32, i32),
}

#[cfg(feature = "tiny-skia")]
#[derive(Debug, Clone)]
pub(crate) struct SoftHistory {
    pub(crate) scope: TextureCacheId,
    pub(crate) actual: std::sync::Arc<[u8]>,
    pub(crate) outside: std::sync::Arc<[u8]>,
}

#[cfg(feature = "tiny-skia")]
impl SoftPrefix {
    pub(crate) fn exact_version(&self) -> super::RootVersion {
        use super::RootVersion;
        let pixels =
            |rgba: &std::sync::Arc<[u8]>| RootVersion::pixels(self.size, self.grid, rgba.as_ref());
        match &self.continued {
            Some(history) => RootVersion::AuthoredHistory {
                scope: history.scope,
                actual: Box::new(pixels(&history.actual)),
                scoped: Box::new(pixels(&self.rgba)),
                opening: Box::new(pixels(&history.outside)),
            },
            None => pixels(&self.rgba).in_scope(self.authored_scope),
        }
    }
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
    pub(crate) fn push(
        &mut self,
        run: Run,
        to_device: Affine,
        scale: f32,
        grid: (i32, i32),
        authored_scope: Option<AuthoredRunScope>,
    ) -> u64 {
        let token = self.next;
        self.next = self
            .next
            .checked_add(1)
            .expect("a frame cannot contain 2^64 deferred glass runs");
        let replaced = self.runs.insert(
            token,
            DeferredRun {
                run,
                to_device,
                scale,
                authored_scope,
                grid,
            },
        );
        debug_assert!(replaced.is_none(), "a deferred run token is unique");
        token
    }

    pub(crate) fn may_replay_scope_history(&self) -> bool {
        self.runs
            .values()
            .filter(|run| run.authored_scope.is_some())
            .nth(1)
            .is_some()
    }

    pub(crate) fn scope(&self, token: u64) -> Option<(AuthoredRunScope, (i32, i32))> {
        let run = self.runs.get(&token)?;
        Some((run.authored_scope?, run.grid))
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

impl Run {
    /// Its elements as planes in order when none carry glass.
    pub(crate) fn planes(&self) -> Option<Vec<ContextPlane>> {
        self.elements
            .iter()
            .map(|e| {
                if matches!(e.plane.op, RunOp::Replace { .. }) || e.plane.glass.is_some() {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopeOccurrence {
    root: TextureCacheId,
    serial: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopePosition {
    FirstOpen,
    FirstClosed,
    ContinuedOpen,
    ContinuedClosed,
}

impl ScopePosition {
    fn is_closed(self) -> bool {
        matches!(self, Self::FirstClosed | Self::ContinuedClosed)
    }

    fn close(self) -> Self {
        match self {
            Self::FirstOpen | Self::FirstClosed => Self::FirstClosed,
            Self::ContinuedOpen | Self::ContinuedClosed => Self::ContinuedClosed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AuthoredRunScope {
    pub(crate) owner: ScopeOccurrence,
    position: ScopePosition,
}

impl AuthoredRunScope {
    pub(crate) fn root(self) -> TextureCacheId {
        self.owner.root
    }

    pub(crate) fn first(self) -> Option<TextureCacheId> {
        matches!(
            self.position,
            ScopePosition::FirstOpen | ScopePosition::FirstClosed
        )
        .then_some(self.owner.root)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn closes_continuation(self) -> bool {
        self.position == ScopePosition::ContinuedClosed
    }

    pub(crate) fn continues(self, begin: Self) -> bool {
        begin.position == ScopePosition::FirstOpen
            && self.position == ScopePosition::ContinuedClosed
            && self.owner == begin.owner
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum StockScope {
    #[default]
    Empty,
    Scope(ScopeOccurrence),
    Unreplayable,
}

impl StockScope {
    pub(crate) fn note(&mut self, owner: Option<ScopeOccurrence>, replayable: bool) {
        let incoming = owner.filter(|_| replayable).map(Self::Scope);
        *self = match (*self, incoming) {
            (Self::Empty, Some(scope)) => scope,
            (previous, Some(scope)) if previous == scope => previous,
            _ => Self::Unreplayable,
        };
    }
}

fn trace_authored_scope() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("LUMINATE_TRACE_AUTHORED_ROOT").is_some())
}

/// Pending glass run assembled by a renderer for backdrop-filtered panes and
/// passive authored backdrop-root scopes.
#[derive(Debug, Default)]
pub(crate) struct PendingRun {
    authored_scope: Option<AuthoredRunScope>,
    next_scope: u64,
    elements: Vec<RunElement>,
    generations: Vec<u64>,
    clip: Option<Rectangle>,
    blocks: u32,
    space: Option<Affine>,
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

impl PendingRun {
    pub(crate) fn open_scope(&mut self, id: TextureCacheId) -> bool {
        if self.authored_scope.is_some() || !self.elements.is_empty() {
            return false;
        }
        let serial = self.next_scope;
        self.next_scope = self.next_scope.checked_add(1).expect("scope occurrence");
        self.authored_scope = Some(AuthoredRunScope {
            owner: ScopeOccurrence { root: id, serial },
            position: ScopePosition::FirstOpen,
        });
        if trace_authored_scope() {
            eprintln!("authored-root open scope={id:?} serial={serial} pending=0");
        }
        true
    }

    pub(crate) fn stock_owner(&self) -> Option<ScopeOccurrence> {
        self.authored_scope
            .filter(|scope| !scope.position.is_closed())
            .map(|scope| scope.owner)
    }

    pub(crate) fn invalidate_scope(&mut self) {
        self.authored_scope = self
            .authored_scope
            .filter(|scope| !scope.position.is_closed())
            .map(|mut scope| {
                scope.position = ScopePosition::ContinuedOpen;
                scope
            });
    }

    pub(crate) fn close_scope(&mut self) {
        self.authored_scope = self.matching_scope(&self.elements).map(|mut scope| {
            scope.position = scope.position.close();
            scope
        });
    }

    fn matching_scope(&self, elements: &[RunElement]) -> Option<AuthoredRunScope> {
        let scope = self.authored_scope?;
        let mut rooted = false;
        for element in elements {
            match element.plane.glass.as_ref() {
                Some(glass) if matches!(glass.backdrop, GlassBackdrop::Root) => {
                    if glass.authored_scope != Some(scope.owner.root) {
                        return None;
                    }
                    rooted = true;
                }
                Some(glass) if matches!(glass.backdrop, GlassBackdrop::Prepared(_)) => return None,
                None if !matches!(element.plane.op, RunOp::Over) => return None,
                _ => {}
            }
        }
        rooted.then_some(scope)
    }

    pub(crate) fn take_scope(&mut self, run: &Run) -> Option<AuthoredRunScope> {
        let scope = self.matching_scope(&run.elements);
        if let Some(open) = self.authored_scope
            && trace_authored_scope()
        {
            let admitted = scope.and_then(AuthoredRunScope::first);
            eprintln!(
                "authored-root run scope={:?} state={:?} elements={} admitted={admitted:?} owner={scope:?}",
                open.owner.root,
                open.position,
                run.elements.len(),
            );
        }
        self.invalidate_scope();
        scope
    }

    fn accept_element(&mut self, element: RunElement) {
        if self
            .authored_scope
            .is_some_and(|scope| scope.position.is_closed())
        {
            self.authored_scope = None;
        }
        self.elements.push(element);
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
                Some(affine) => affine.bounds_of(plane.draw_rect()).expand(2.0),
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
            Some(back) if space != to_root => (back * to_root).bounds_of(clip),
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
            (back * space).bounds_of(clip)
        };
        clip.x >= bounds.x
            && clip.y >= bounds.y
            && clip.x + clip.width <= bounds.x + bounds.width
            && clip.y + clip.height <= bounds.y + bounds.height
    }

    pub(crate) fn reads(&self, cache: TextureCacheId) -> bool {
        self.elements.iter().any(|e| e.plane.cache.id() == cache)
    }

    pub(crate) fn stale(&self) -> bool {
        self.elements
            .iter()
            .zip(&self.generations)
            .any(|(e, &generation)| e.plane.cache.generation() != generation)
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
            Some(back) if space != to_root => (back * space).bounds_of(clip?),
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
    let rounded = !warped && <[f32; 4]>::from(composite.corners).iter().any(|r| *r > 0.0);
    let mut plane = ContextPlane::new(cache.clone(), bounds, bounds, transform);
    plane.sample_family = if composite.sample_family == 0 {
        crate::sampling::fresh_family()
    } else {
        composite.sample_family
    };
    plane.opacity = opacity;
    plane.sample_grid = composite.sample_grid;
    plane.snapshot.clone_from(&composite.snapshot);
    plane.corners = if warped {
        iced_core::border::Radius::default()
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
        Some(cut) => disjoint(cut.rects())
            .into_iter()
            .filter_map(|cell| {
                let cell = match composite.owned {
                    Some(_) => cell.intersection(&plane.content)?,
                    None => cell,
                };
                let mut piece = plane.clone();
                piece.content = cell;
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

fn disjoint(rects: &[[f64; 4]]) -> Vec<Rectangle> {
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
    for row in ys.windows(2) {
        let mut start: Option<f64> = None;
        for (i, col) in xs.windows(2).enumerate() {
            let inside = covered(col[0], row[0]);
            match (inside, start) {
                (true, None) => start = Some(col[0]),
                (false, Some(from)) => {
                    out.push(rect(from, row[0], col[0], row[1]));
                    start = None;
                }
                _ => {}
            }
            if i + 2 == xs.len()
                && let Some(from) = start.take()
            {
                out.push(rect(from, row[0], col[1], row[1]));
            }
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
