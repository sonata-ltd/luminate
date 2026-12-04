//! D93 composition runs: the luminate planes drawn consecutively into one
//! target, composited by ONE per-pixel visibility evaluation and stored
//! ONCE (design v4 §3).
//!
//! Runs are assembled in the renderer, where every plane reaches a target
//! (`TextureRenderer::draw_cached`, whatever drew it: the scene walk, a
//! recording, a group surface, a display list replayed) and where every
//! iced draw passes one choke point. A run ends exactly at D93's
//! boundaries — an iced draw into the target, a change of target, the end
//! of the frame — and, conservatively, wherever the renderer's layer or
//! transformation structure changes (the run's image is placed in the
//! structure it was assembled in) or another luminate draw that reads or
//! writes targets runs (glass, contexts until they are blocks, filters,
//! reductions, comparisons).
//!
//! A run is evaluated by the evaluator 3D contexts use (`context.rs`): its
//! elements are `ContextPlane`s. A flat composite is a plane whose D110
//! supporting plane is the flat `z = 0` plane (`FLAT_SUPPORT`), so every
//! flat element of a run ties exactly with every other and they are ordered
//! by painting order; a pixel is the area-weighted `over` of its visibility
//! regions, quantised once. Flat and 3D therefore share one operator
//! (§3.3), and abutting siblings meet without a seam (§3.2).

use std::cell::Cell;

use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::record::Composite;
use crate::texture_cache::{TextureCache, TextureCacheId};

thread_local! {
    /// Whether flat composites are assembled into runs on this thread
    /// (`testing::composition_runs`). Explicit test controls can restore the
    /// legacy per-composite path; production uses the shared run evaluator.
    static ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Turns run assembly on or off on this thread (off draws every composite
/// as its own store, by the composite paths).
pub(crate) fn set_enabled(on: bool) {
    ENABLED.with(|e| e.set(on));
}

/// Whether run assembly is on on this thread.
pub(crate) fn enabled() -> bool {
    ENABLED.with(Cell::get)
}

/// The supporting plane every flat element is ordered by: the identity's
/// `z = 0` plane (D110). Equal bits, so one tie class.
pub(crate) const FLAT_SUPPORT: Matrix3d = Matrix3d::IDENTITY;

/// D72 in runs (finish pass RUNSON, for the evaluators): whether `plane`,
/// drawn into a space `to_device` maps to device pixels, is a genuine
/// identity — its texture's texel grid lands one texel per device pixel on
/// whole device pixels (a pure whole-pixel translation), at full opacity.
/// Where such an element alone covers a whole pixel over a transparent
/// destination, the store is the texel's own bytes (no decode, no hold, no
/// requantisation), exactly as `fs_exact`'s identity copy; coverage and
/// clips are the evaluator's (an identity only applies at area 1).
#[cfg(feature = "wgpu")]
pub(crate) fn identity_element(
    plane: &ContextPlane,
    to_device: Affine,
    texture: Size<u32>,
) -> bool {
    if plane.opacity < 1.0
        || plane.window.is_some()
        || plane.piece.is_some()
        || plane.warp.is_some()
    {
        return false;
    }
    if texture.width == 0 || texture.height == 0 {
        return false;
    }
    let Some(map) = plane.transform.flatten().to_affine() else {
        return false;
    };
    let [a, b, c, d, _, _] = (to_device * map).to_array();
    let origin = (to_device * map).map_point(plane.bounds.position());
    #[allow(clippy::cast_precision_loss)] // texture sizes are far below 2^24
    let (per_x, per_y) = (
        plane.bounds.width / texture.width as f32,
        plane.bounds.height / texture.height as f32,
    );
    b == 0.0
        && c == 0.0
        && a * per_x == 1.0
        && d * per_y == 1.0
        && origin.x.fract() == 0.0
        && origin.y.fract() == 0.0
}

/// How an element combines with what is behind it where it covers.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(unreachable_pub)] // carried by `TextureRenderer`'s doc-hidden run methods
pub enum RunOp {
    /// `S ← s + (1 − s_a)·S`.
    Over,
    /// D94/D108 glass: `S_root ← o·C + (1 − o)·S_root` over the
    /// backdrop root named by [`GlassPlane::root`].
    #[allow(dead_code)] // built by GLASS's phase 4 wiring
    Replace { opacity: f32 },
}

/// One bounded immutable storage window of a retained filtered backdrop.
/// `storage` and `owned` are in the picture's common semantic lattice;
/// `to_device` maps this window's texture-local texels into that lattice.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GlassPicturePart {
    pub(crate) cache: TextureCache,
    pub(crate) to_device: crate::read::Map64,
    pub(crate) size: Size<u32>,
    pub(crate) storage: [i32; 4],
    pub(crate) owned: [i32; 4],
}

/// One exclusion-keyed filtered backdrop ready to shade a glass plane.
/// Its reader/device lattice is independent of the pane's own geometry.
/// Parts are bounded storage windows of one logical F: their storage may
/// overlap for reconstruction taps, while `owned` partitions `region`
/// half-open. There is deliberately no primary/first-part texture.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GlassPicture {
    pub(crate) parts: Vec<GlassPicturePart>,
    pub(crate) region: [i32; 4],
    /// The intentional post-C CSS output G retained with this exact F.
    /// Software final folds and nested graph readers consume this immutable
    /// cache directly; a settled node never reruns C or its authored filter.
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
/// Pixels and placement epochs are captured together: a later source move
/// must never pair these bytes with a newer map.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PublishedGlass {
    pub(crate) picture: GlassPicture,
    /// The pane-local reader frame in which this immutable F was rasterized.
    /// Capturing the pane into another target must rebase both ownership and
    /// texture reads from this retained frame into the current reader frame.
    pub(crate) reader_to_device: crate::read::Map64,
    /// Raster/content epoch of the canonical input from which F was made.
    pub(crate) source_epoch: u64,
    /// Epoch of the source-to-reader placement captured with those pixels.
    pub(crate) placement_epoch: u64,
    /// Source, map, filter and reader semantics as one stable version.
    pub(crate) semantic_version: u64,
}

/// Node-owned publication slot shared with a deferred backend run. A
/// successful evaluation swaps a new immutable publication atomically;
/// captures clone the previous token and therefore cannot observe a
/// half-updated pixels/map pair.
#[derive(Debug, Clone, Default)]
pub(crate) struct GlassPublication(std::sync::Arc<std::sync::Mutex<Option<PublishedGlass>>>);

/// A cache does not keep a pane or its publication slot alive. Captures
/// retain immutable [`PublishedGlass`] values independently of this weak owner.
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

/// What a glass plane filters before it replaces the root destination.
/// Named reads are resolved by the canonical D19/D20 source-selection and
/// placement machinery when the plane is enqueued; root reads are resolved
/// from the accumulated destination and preceding run elements.
#[derive(Debug, Clone, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "keep per-plane backdrop payloads allocation-free"
)]
pub(crate) enum GlassBackdrop {
    Named(crate::node::NamedGlassSource),
    /// A named source with no completed publication: B is transparent, but
    /// external-source compositing semantics remain explicit.
    NamedTransparent,
    Root,
    /// The prior immutable F captured with its exact source and placement
    /// epochs. Used while another backdrop capture is in progress; it
    /// bypasses source selection and filtering.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "constructed by retained replay tests")
    )]
    Prepared(PublishedGlass),
    /// A named source captured through a prior immutable publication. The
    /// pixels are prepared, but the external-source provenance remains.
    NamedPrepared(PublishedGlass),
}

/// The semantic inputs and graph result of one glass plane in a run.
///
/// The graph evaluates a distinct filtered backdrop for every D109
/// exclusion context, so `filtered` is an output slot, never a substitute
/// for `source` plus `frost`. `picture` is absent for a standalone
/// [`Frosted`](crate::Frosted), whose colour is the filtered backdrop
/// alone; a layer's backdrop glass supplies its own picture.
#[derive(Debug, Clone)]
pub(crate) struct GlassPlane {
    /// Stable identity of the pane, shared by all its split pieces, tiles,
    /// levels and filter chunks.
    pub(crate) identity: TextureCacheId,
    /// The luminate-owned backdrop-root surface whose contiguous run range
    /// is replaced.
    pub(crate) root: TextureCacheId,
    /// The author root of this Reader, independent of physical target.
    pub(crate) authored_scope: Option<TextureCacheId>,
    /// The selected named source, or the accumulated root behind this pane.
    pub(crate) backdrop: GlassBackdrop,
    /// The pane that reads the backdrop. This is the same geometry as the
    /// output plane for a standalone frosted pane, but can be narrower than
    /// a group's own picture. It never carries glass itself: the enclosing
    /// [`GlassPlane`] is the one logical reader/picture group.
    pub(crate) reader: Box<ContextPlane>,
    /// The named source from which this pane's backdrop is derived.
    pub(crate) source: TextureCache,
    /// The pane's own picture, absent when it is transparent.
    pub(crate) picture: Option<TextureCache>,
    /// An authored CSS filter after the exact P-over-F group. Its local C
    /// roles are stored once at opacity one, then filtered to G; final
    /// Reader/G coverage uses [`GroupMode::FilteredGroup`] for target-owned
    /// backdrops and [`GroupMode::NamedFilteredGroup`] for external named
    /// sources. Shared by every split piece of the logical glass operation.
    pub(crate) post_filter: Option<std::sync::Arc<GroupFilter>>,
    /// Stable semantic version of P. Frozen backend copies intentionally do
    /// not change it or invalidate an otherwise unchanged F graph.
    pub(crate) picture_version: u64,
    /// Where a successful top-level F is published for a later retained or
    /// recursive capture. Standalone Frosted panes do not publish.
    pub(crate) publication: Option<GlassPublication>,
    /// The semantic filter input to every exclusion-keyed graph evaluation.
    pub(crate) frost: crate::Frost,
    /// Whether filter reads outside the ungrown reader box mirror its edge
    /// (`Backdrop::root`'s default) instead of seeing transparent
    /// surroundings (standalone Frosted and `Backdrop::of`).
    pub(crate) mirror: bool,
    /// The graph result selected for the final run; unresolved glass must
    /// never reach the ordinary run evaluator.
    pub(crate) filtered: Option<GlassPicture>,
}

/// Backend-independent geometry and filter job for a post-C CSS group.
#[derive(Debug, Clone)]
pub(crate) struct GroupFilter {
    pub(crate) filter: iced_animate::filter::FilterList,
    pub(crate) source_bounds: Rectangle,
    pub(crate) output_bounds: Rectangle,
    pub(crate) output_content: Rectangle,
    /// Layer-local coordinates to the run space before the renderer's
    /// deferred outer `to_device` map.
    pub(crate) local_to_run: Matrix3d,
    /// Reader and P in the intentional C store's local lattice. The Reader
    /// cache is a placeholder: adapters replace its sample with graph F.
    pub(crate) local_reader: ContextPlane,
    pub(crate) local_pictures: Vec<ContextPlane>,
    /// G's final target-space coverage. The cache is likewise a placeholder
    /// until the deferred filter produces G.
    pub(crate) output_planes: Vec<ContextPlane>,
    /// Bounded windows of the one canonical C→G operation. A fitting filter
    /// has one part; an oversized filter retains several parts whose owned
    /// output rectangles partition G while their gutters overlap. Both
    /// graph backends consume these parts directly; there is no singular
    /// compatibility job or primary output texture.
    pub(crate) parts: Vec<GroupFilterPart>,
}

/// One bounded storage window of a post-C filter. `source_bounds` is the C
/// input window in the group's local lattice; `output` locates this G window
/// in the whole output lattice and carries its half-open D83 ownership.
#[derive(Debug, Clone)]
pub(crate) struct GroupFilterPart {
    pub(crate) job: crate::effect::FilterJob,
    pub(crate) source_bounds: Rectangle,
    pub(crate) streamed: bool,
    pub(crate) output: ContextPlane,
}

/// One element of a run.
#[derive(Debug, Clone)]
#[allow(unreachable_pub)] // carried by `TextureRenderer`'s doc-hidden run methods
pub struct RunElement {
    /// Its geometry and sampling, as a context plane.
    pub(crate) plane: ContextPlane,
    /// Its painting-order block: a flat composite has one of its own, a 3D
    /// context one for all its planes (ordered by depth inside).
    pub(crate) block: u32,
}

/// A run ready to evaluate.
#[derive(Debug, Clone)]
pub(crate) struct Run {
    /// The retained luminate-owned backdrop-root surface of this target.
    pub(crate) root: TextureCache,
    /// Its elements in painting order.
    pub(crate) elements: Vec<RunElement>,
    /// The union of the elements' iced clip rectangles, in the renderer's
    /// current space: where the run's store may write.
    pub(crate) clip: Rectangle,
}

/// One software run whose glass must wait until presentation/capture, when
/// iced's actual initial destination colour is known. `to_device` is the
/// exact map at the run's original ordering point; scene preparation and
/// glass cache versioning happen only after the target prefix is available.
#[cfg(feature = "tiny-skia")]
#[derive(Debug)]
pub(crate) struct DeferredRun {
    pub(crate) run: Run,
    pub(crate) to_device: Affine,
    pub(crate) scale: f32,
    pub(crate) authored_scope: Option<AuthoredRunScope>,
    /// Target texel (0,0) in the canonical device lattice. Kept as integers
    /// so changing a storage window never rounds the sampling transform.
    pub(crate) grid: (i32, i32),
}

/// The actual software target bytes immediately before a deferred run,
/// rendered by stock iced against the target's real initial background.
#[cfg(feature = "tiny-skia")]
#[derive(Debug, Clone)]
pub(crate) struct SoftPrefix {
    /// The native target for low-level Root, or the retained native scope prefix.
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
    pub(crate) fn exact_version(&self) -> crate::glass_graph::RootVersion {
        use crate::glass_graph::RootVersion;
        let pixels = |rgba: &std::sync::Arc<[u8]>| {
            RootVersion::pixels(self.size, self.grid, std::sync::Arc::clone(rgba))
        };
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

/// Payloads owned by the software renderer while [`crate::tape`] retains
/// only stable ordering tokens. Cleared at a frame/recording reset.
#[cfg(feature = "tiny-skia")]
#[derive(Default)]
pub(crate) struct SoftSegments {
    next: u64,
    frame: u64,
    runs: std::collections::BTreeMap<u64, DeferredRun>,
    pub(crate) prefix: Option<SoftPrefix>,
    /// Stable `(root, glass, exclusion identities)` cache, retained across
    /// resets; only the current frame's deferred payloads are reset.
    pub(crate) cache: crate::glass_graph::RunCache<crate::glass_graph::soft::CachedPicture>,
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
            .expect("a frame cannot contain 2^64 deferred composition runs");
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
    /// Its elements as the planes the evaluator takes, in order.
    #[cfg(feature = "wgpu")]
    pub(crate) fn planes(&self) -> Option<Vec<ContextPlane>> {
        // A4 (finish pass CONTEXT): each plane carries its block.
        self.elements
            .iter()
            .map(|e| {
                // The replace operator is GLASS's phase 4 wiring: until the
                // evaluator takes it, it is an explicit error, never drawn
                // as `over` silently.
                if matches!(e.plane.op, RunOp::Replace { .. }) || e.plane.glass.is_some() {
                    debug_assert!(false, "unresolved glass reached the run evaluator");
                    log::error!(
                        "an unresolved glass element reached the ordinary composition-run \
                         evaluator; the run is not drawn"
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
    // Two draws of the same retained node are different native histories.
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

/// The run a renderer is assembling.
#[derive(Debug, Default)]
pub(crate) struct PendingRun {
    /// One passive authored root's first semantic run, until stock paint
    /// or another semantic run has made its scoped prefix unrecoverable.
    authored_scope: Option<AuthoredRunScope>,
    next_scope: u64,
    elements: Vec<RunElement>,
    /// Each element's texture's generation when it was pushed (see
    /// [`PendingRun::stale`]).
    generations: Vec<u64>,
    /// The union of the elements' clips, in the run's space.
    clip: Option<Rectangle>,
    blocks: u32,
    /// The run's space: the renderer's transformation (to its root) when the
    /// first element was pushed. An element pushed under another one is
    /// carried into it, so that a transformation opened or closed between
    /// two elements is no boundary (D93); the run is carried into the
    /// renderer's space when it is stored, only if that differs.
    space: Option<Affine>,
}

/// `plane` (in the space `to_root` maps to the renderer's root) carried into
/// the space `into` maps to the root.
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
    // A grouped operation's reader is independent geometry carried beside
    // its output/P plane. Both were authored in the same renderer space;
    // leaving the boxed reader behind would change coverage whenever the
    // run is stored outside the transform under which it was enqueued.
    if let Some(glass) = plane.glass.as_mut() {
        debug_assert!(glass.reader.glass.is_none());
        carry_geometry(&mut glass.reader)?;
        if let GlassBackdrop::Named(named) = &mut glass.backdrop
            && named.space == crate::node::NamedSourceSpace::Scope
        {
            // Pane anchoring is authored in the same scope as the Reader.
            // Leaving that scope must move its source and destination crop
            // with the Reader, including every immutable source window.
            // Window/live placement is already target-resolved and keeps its
            // existing route; avoid an inverse/forward f32 roundtrip there.
            named.to_target = matrix * named.to_target;
            named.destination_clip = match named.destination_clip.take() {
                Some(clip) => Some(clip.map_affine(map)?),
                None => None,
            };
            // sample_read and snapshot_area, when present, are prepared in
            // device coordinates. They are not renderer-scope transforms.
        }
        if let Some(filter) = glass.post_filter.as_mut() {
            // Only final G coverage lives in the run's target space. C's
            // Reader/P roles stay in the layer-local intentional-store
            // lattice.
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
        // Keep the existing natural ordering boundary. The next accepted
        // outside element may still revoke this entire-run ownership.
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

    /// A warped sample can read an offscreen storage window. Preserve its
    /// frozen source metadata while excluding its footprint from the run.
    fn retain_warp_source(&mut self, mut element: RunElement, to_root: Affine) {
        if element.plane.warp.is_some() && element.plane.sample_family != 0 {
            element.plane.sample_only = true;
            self.push(element, Rectangle::INFINITE, to_root);
        }
    }
    /// A fresh painting-order block of the open run.
    pub(crate) fn next_block(&mut self) -> u32 {
        let block = self.blocks;
        self.blocks = self.blocks.saturating_add(1);
        block
    }

    /// Appends `element`, cut to `clip` (an iced clip rectangle in the
    /// renderer's current space: `draw_cached`'s, within the iced layers
    /// open when it was drawn, so that the run may be stored outside them).
    /// `to_root` is the renderer's current transformation: the run is kept
    /// in the renderer's root space, so that a transformation opened or
    /// closed between two elements is no boundary either (D93).
    pub(crate) fn push(&mut self, mut element: RunElement, clip: Rectangle, to_root: Affine) {
        if element.plane.sample_only {
            // A data witness is frozen with its run but contributes no
            // visible bounds, clip, coverage, depth or painting operation.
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
        // What it can write: its box's bounds under an affine map, within
        // the clip (the clip alone under perspective).
        let clip = match element.plane.transform.flatten().to_affine() {
            Some(affine) => {
                // Grown, so that no rounding of a scissor to whole pixels
                // reaches into a partly covered edge pixel.
                let Some(extent) = affine
                    .bounds_of(element.plane.content)
                    .expand(2.0)
                    .intersection(&clip)
                else {
                    self.retain_warp_source(element, to_root);
                    return;
                };
                extent
            }
            None => clip,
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

    /// Whether the open run may still be stored inside an iced layer of
    /// `bounds` opened now (current space; `to_root` the current
    /// transformation): every pixel it can write lies in it. An iced layer
    /// is no run boundary (D93); a narrower one would cut the run, so the
    /// renderer stores the run before opening it.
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

    /// Whether an element of the open run shows `cache`: recording it
    /// again now would change what the run reads, so the run is stored
    /// first. A record of any other texture is not a boundary of this
    /// target's run (D93: only a change of THIS target's content ends it).
    pub(crate) fn reads(&self, cache: TextureCacheId) -> bool {
        self.elements.iter().any(|e| e.plane.cache.id() == cache)
    }

    /// Whether a texture an element of the open run shows was invalidated
    /// since it was pushed: any record from now on (here or nested in it)
    /// may record it again and change what the run reads, so the renderer
    /// stores the run before recording (finish pass RUNSON: `frame_scale`
    /// `nested_rerecords_keep_their_versions` — a texture recorded again
    /// inside ANOTHER texture's recording is invisible to [`reads`]).
    ///
    /// [`reads`]: Self::reads
    pub(crate) fn stale(&self) -> bool {
        self.elements
            .iter()
            .zip(&self.generations)
            .any(|(e, &generation)| e.plane.cache.generation() != generation)
    }

    /// The run assembled so far, ending it, in the renderer's current space
    /// (`to_root`, its current transformation).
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

/// The planes a composite of `cache` (`bounds`, `content`, `composite`, as
/// `draw_cached` takes them, `transform` the map it is drawn under — on the
/// software backend with the warp's affine stand-in folded in) is as run
/// elements; empty when it covers nothing. A GPU warp is one canonical
/// sample of the original picture; the software caller folds its approved
/// affine fallback into `transform` and clears the sample warp.
///
/// - The quad is `bounds` (its texture), its corners rounded on `content`.
/// - A tile or a prefiltered level (`owned`) is the part it owns of its
///   layer, read as a window of the layer's texel grid, rounded on the
///   layer's content.
/// - A cut (a group surface's painted shape) is the union of its
///   rectangles, as disjoint pieces of one plane.
/// - `to_content` (a pane's backdrop) is cut to `content` with its corners.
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
                // A tile's cut is still only the part the tile owns: tiles
                // of one surface share the cut (overflow_cut regression).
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
        // The centre can lie in this storage window even though an
        // authored cut leaves coverage only in its sibling window.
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

/// The part `[left, top, right, bottom]` owns of `whole`, as a rectangle
/// (an open end cut at the layer's edge: nothing is drawn past it).
fn owned_rect([left, top, right, bottom]: [f32; 4], whole: Rectangle) -> Rectangle {
    let (left, top) = (left.max(whole.x), top.max(whole.y));
    let right = right.min(whole.x + whole.width);
    let bottom = bottom.min(whole.y + whole.height);
    Rectangle::new(
        Point::new(left, top),
        Size::new((right - left).max(0.0), (bottom - top).max(0.0)),
    )
}

/// The union of `rects` (`[x0, y0, x1, y1]`) as disjoint rectangles, on the
/// grid of their edges, each row's cells merged left to right. Edges are
/// rounded to `f32` once, so cells that share an edge share its value.
fn disjoint(rects: &[[f64; 4]]) -> Vec<Rectangle> {
    #[allow(clippy::cast_possible_truncation)] // `f32` geometry, as drawn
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

#[allow(clippy::cast_possible_truncation)] // values already `f32`
fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rectangle {
    Rectangle::new(
        Point::new(x0 as f32, y0 as f32),
        Size::new((x1 - x0) as f32, (y1 - y0) as f32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_root_scope_adopts_only_an_existing_natural_run() {
        let target = TextureCache::new();
        let scope = TextureCache::new().id();
        let cache = TextureCache::new();
        let box_ = Rectangle::with_size(Size::new(2., 2.));
        let mut pane = ContextPlane::new(cache.clone(), box_, box_, Matrix3d::IDENTITY);
        let outside = RunElement {
            plane: pane.clone(),
            block: 1,
        };
        pane.glass = Some(GlassPlane {
            identity: cache.id(),
            root: target.id(),
            authored_scope: Some(scope),
            backdrop: GlassBackdrop::Root,
            reader: Box::new(pane.clone()),
            source: cache,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 0.,
                corners: iced_core::border::Radius::default(),
                filter: iced_animate::filter::FilterList::new([
                    iced_animate::filter::Filter::Invert(1.),
                ]),
            },
            mirror: false,
            filtered: None,
        });
        let rooted = RunElement {
            plane: pane,
            block: 0,
        };
        for (stock_inside, outside_follows, expected) in [
            (false, false, Some(scope)),
            (true, false, None),
            (false, true, None),
        ] {
            let mut pending = PendingRun::default();
            assert!(pending.open_scope(scope));
            if stock_inside {
                pending.invalidate_scope();
            }
            pending.push(rooted.clone(), box_, Affine::IDENTITY);
            pending.close_scope();
            if outside_follows {
                pending.push(outside.clone(), box_, Affine::IDENTITY);
            }
            let run = pending.take(Affine::IDENTITY, target.clone()).unwrap();
            assert_eq!(run.elements.len(), if outside_follows { 2 } else { 1 });
            assert_eq!(
                pending.take_scope(&run).and_then(AuthoredRunScope::first),
                expected
            );
        }

        let mut pending = PendingRun::default();
        pending.push(outside, box_, Affine::IDENTITY);
        assert!(!pending.open_scope(scope));
    }

    #[test]
    fn overlapping_rectangles_become_disjoint_cells_of_the_same_area() {
        let rects = [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 20.0, 12.0]];
        let cells = disjoint(&rects);
        let area: f32 = cells.iter().map(|c| c.width * c.height).sum();
        assert_eq!(area, 100.0 + 15.0 * 7.0 - 25.0);
        for (i, a) in cells.iter().enumerate() {
            for b in &cells[i + 1..] {
                assert!(a.intersection(b).is_none_or(|o| o.width * o.height == 0.0));
            }
        }
    }
}
