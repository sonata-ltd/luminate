//! Retained scene [`Node`] tree: cohesive state sub-structs, lifecycle,
//! membership, versioning, iterative walks, `as_last_drawn` snapshot
//! restoration, and member damage/visibility tracking.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use iced_animate::transform::{Affine, Homography, Matrix3d};
use iced_core::{Point, Rectangle, Size, Vector};

use crate::clip::ClipPolygon;
use crate::record::{Composite, Record, SnapshotRenderer};
use crate::texture_cache::TextureCache;

use super::{
    Area, AreaKey, Attachment, ContextPart, NodeId, Picture, PictureCell, ReadInstance, Reader,
    ReaderDeclaration, ReaderSelection, Strategy, SurfaceEvidence, Tile, TileEntry, TileKey,
    ancestor_placement_stamp, backdrop_source_stamp, backdrop_stamp, hash_attachment,
    hash_opt_picture, is_backdrop_root, matrix_of, placing, prefix_stamp, reads_placed,
    same_content, same_picture, then, tile_generations,
};

/// One chunk of a picture filtered past one texture: the window it read,
/// it filtered, and the stamp both are of.
pub(super) type FilteredChunk = (TextureCache, TextureCache, Option<u64>);

/// Counts every change to what a group surface's evidence holds
/// ([`SurfaceEvidence`]): a node's picture, members, attachment, own
/// texture handle, tiles and versions, and a texture's generation, record
/// count or pending invalidation. While it holds still nothing a surface
/// was built from can have changed, and the surface skips its subtree walk.
static SCENE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The one bump site of [`SCENE_EPOCH`]: every path that changes what the
/// evidence holds calls it (through [`Tracked`]).
pub(crate) fn scene_changed() {
    if super::frame::frame(|frame| frame.quiet.get()) > 0 {
        return;
    }
    let _ = SCENE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// Runs `f`, whose changes to textures no surface's evidence can hold (a
/// private copy made and recorded inside it), without moving the epoch.
/// Only for code that touches nothing else: a node or another texture
/// changed inside would be missed (tests catch it: the evidence is still
/// walked and compared in debug builds).
#[cfg(any(feature = "tiny-skia", feature = "wgpu"))]
pub(crate) fn quietly<R>(f: impl FnOnce() -> R) -> R {
    let quiet = super::frame::frame(|frame| frame.quiet.get());
    super::frame::scoped(|frame| &frame.quiet, quiet + 1, f)
}

/// The current [`SCENE_EPOCH`].
pub(crate) fn scene_epoch() -> u64 {
    SCENE_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

/// A surface's [`SurfaceEvidence`], with the scene epoch it was taken at
/// when that is known. Any other write (`borrow_mut`) forgets the epoch,
/// so only evidence taken through [`Self::set_at`] skips a walk.
#[derive(Debug, Default)]
pub(crate) struct HeldEvidence {
    held: RefCell<Option<SurfaceEvidence>>,
    epoch: Cell<Option<u64>>,
}

impl HeldEvidence {
    pub(crate) fn borrow(&self) -> std::cell::Ref<'_, Option<SurfaceEvidence>> {
        self.held.borrow()
    }

    pub(crate) fn borrow_mut(&self) -> std::cell::RefMut<'_, Option<SurfaceEvidence>> {
        self.epoch.set(None);
        self.held.borrow_mut()
    }

    /// Holds `evidence`, taken when the scene epoch was `epoch`.
    pub(crate) fn set_at(&self, evidence: SurfaceEvidence, epoch: u64) {
        *self.held.borrow_mut() = Some(evidence);
        self.epoch.set(Some(epoch));
    }

    /// Whether the evidence held was taken at scene epoch `epoch`.
    pub(crate) fn taken_at(&self, epoch: u64) -> bool {
        self.epoch.get() == Some(epoch) && self.held.borrow().is_some()
    }

    /// Marks the evidence held, found equal to the scene's at `epoch`, as
    /// taken then.
    pub(crate) fn confirm_at(&self, epoch: u64) {
        self.epoch.set(Some(epoch));
    }
}

/// A node field a surface's evidence holds: written only through
/// [`scene_changed`], so no write is missed.
#[derive(Debug, Default)]
pub(crate) struct Tracked<C>(C);

impl<T: Copy + PartialEq> Tracked<Cell<T>> {
    pub(crate) const fn new(value: T) -> Self {
        Self(Cell::new(value))
    }

    pub(crate) fn get(&self) -> T {
        self.0.get()
    }

    /// Sets it; a change bumps the epoch, the same value does not.
    pub(crate) fn set(&self, value: T) {
        if self.0.replace(value) != value {
            scene_changed();
        }
    }

    /// Sets it, returning the old value; a change bumps the epoch.
    pub(crate) fn replace(&self, value: T) -> T {
        let old = self.0.replace(value);
        if old != value {
            scene_changed();
        }
        old
    }
}

impl<T> Tracked<RefCell<T>> {
    pub(crate) const fn new(value: T) -> Self {
        Self(RefCell::new(value))
    }

    pub(crate) fn borrow(&self) -> std::cell::Ref<'_, T> {
        self.0.borrow()
    }

    /// A mutable borrow: counted as a change whether or not it writes.
    pub(crate) fn borrow_mut(&self) -> std::cell::RefMut<'_, T> {
        scene_changed();
        self.0.borrow_mut()
    }

    /// Replaces it, counted as a change unless `same` says the new value
    /// holds what the old one did.
    pub(crate) fn set_unless(&self, value: T, same: impl FnOnce(&T, &T) -> bool) {
        let mut held = self.0.borrow_mut();
        if !same(&held, &value) {
            scene_changed();
        }
        *held = value;
    }

    /// Unique access (a node being dropped): nothing else can read it.
    pub(crate) fn get_mut(&mut self) -> &mut T {
        self.0.get_mut()
    }
}

impl Tracked<PictureCell> {
    pub(crate) fn get(&self) -> Option<Picture> {
        self.0.get()
    }

    /// Sets it; a change bumps the epoch, the same picture does not.
    pub(crate) fn set(&self, picture: Option<Picture>) {
        if self.0.get() != picture {
            scene_changed();
            self.0.set(picture);
        }
    }
}
/// Group-surface cache state owned by a [`Node`].
#[derive(Debug)]
pub(crate) struct SurfaceState {
    /// Where it and its members are composited as one, when they must be:
    /// read through [`Node::surface`], and let go when a frame passes
    /// without it (see [`Node::release_unused`]).
    pub(super) surface: RefCell<TextureCache>,
    /// The folded versions its surface was last built from: a quick hint
    /// that it is stale. `evidence` decides that it is not.
    pub(crate) built: Cell<u64>,
    pub(super) evidence: HeldEvidence,
    /// The part of the layer its surface holds: all of it, or of a layer
    /// too large for one texture the part that was visible.
    pub(crate) region: Cell<Rectangle>,
    /// The placement its surface was last built under, hashed, when that
    /// placement decides what it holds (`placed_stamp`).
    pub(super) placed: Cell<u64>,
    /// Its group surface in tiles, for a tiled layer drawn as one group: by
    /// key, with the stamp each was recorded from (see [`surface_stamp`]).
    pub(crate) tiles: RefCell<HashMap<TileKey, (TextureCache, u64)>>,
    /// Whether it was last drawn as a group (or a flattened plane) from
    /// surface tiles rather than one surface: glass over it then reads a
    /// flattened picture built for it (`flatten_for_glass`).
    pub(crate) in_tiles: Cell<bool>,
    /// Whether its surface was last built without the members a 3D
    /// context keeps (`build_flat_surface`), as what it holds differs.
    pub(crate) keeps: Cell<Option<bool>>,
    /// Whether the current group surface includes this node's already
    /// filtered backdrop. Composition runs keep a picture-only surface so
    /// the exact reader/picture group folds the backdrop once at its paint
    /// position; a surface made by the old path is never reused for it.
    pub(super) has_backdrop: Cell<bool>,
}

impl Default for SurfaceState {
    fn default() -> Self {
        Self {
            surface: RefCell::new(TextureCache::new()),
            built: Cell::new(u64::MAX),
            evidence: HeldEvidence::default(),
            region: Cell::new(Rectangle::default()),
            placed: Cell::new(0),
            tiles: RefCell::new(HashMap::new()),
            in_tiles: Cell::new(false),
            keeps: Cell::new(None),
            has_backdrop: Cell::new(false),
        }
    }
}

/// Box-shadow and text-shadow cache state owned by a [`Node`].
#[derive(Debug)]
pub(crate) struct ShadowState {
    /// Retained software raster for outer box shadows.
    pub(crate) outer: crate::shadow_paint::ShadowCache,
    /// Retained software raster for inset box shadows.
    pub(crate) inset: crate::shadow_paint::ShadowCache,
    /// Intermediate content surface used when `own + members` must be rounded
    /// or text-shadowed before compositing between outer and inset box shadows.
    pub(crate) content_surface: RefCell<TextureCache>,
    /// Cached text-shadowed content texture used when `text_shadow` combines
    /// with `box_shadow` or `backdrop_filter`.
    pub(crate) text_shadowed: RefCell<TextureCache>,
    /// Stamp of what `text_shadowed` was last filtered from.
    pub(crate) text_shadow_stamp: Cell<Option<u64>>,
}

impl Default for ShadowState {
    fn default() -> Self {
        Self {
            outer: crate::shadow_paint::ShadowCache::default(),
            inset: crate::shadow_paint::ShadowCache::default(),
            content_surface: RefCell::new(TextureCache::new()),
            text_shadowed: RefCell::new(TextureCache::new()),
            text_shadow_stamp: Cell::new(None),
        }
    }
}

impl ShadowState {
    /// Drops any retained software box-shadow rasters and clears cached
    /// text-shadow stamps.
    pub(crate) fn clear(&self) {
        self.outer.clear();
        self.inset.clear();
        self.text_shadow_stamp.set(None);
    }
}

/// CSS filter output & chunk cache state owned by a [`Node`].
#[derive(Debug)]
pub(super) struct FilterCacheState {
    /// Its picture through its CSS filter (`draw_filtered`), and what it was
    /// last filtered from (`stamp`): freed as the surface is.
    pub(super) filtered: RefCell<TextureCache>,
    pub(super) stamp: Cell<Option<u64>>,
    /// The filtered picture reduced for a minified composite (filtered
    /// at full resolution, then reduced): its level, the stamp it was
    /// reduced from, and the texture.
    pub(super) mip: RefCell<Option<(u32, u64, TextureCache)>>,
    /// Past one texture (`draw_filtered_windowed`): per chunk, by its texels
    /// on the picture's grid, the window it read, it filtered, and the stamp
    /// both are of (`None`: re-filter, a tile it read was missing).
    pub(super) chunks: RefCell<HashMap<[i64; 4], FilteredChunk>>,
}

impl Default for FilterCacheState {
    fn default() -> Self {
        Self {
            filtered: RefCell::new(TextureCache::new()),
            stamp: Cell::new(None),
            mip: RefCell::new(None),
            chunks: RefCell::new(HashMap::new()),
        }
    }
}

/// Uploaded single-channel alpha-mask cache state owned by a [`Node`].
///
/// Keyed by `(clip_path, mask, content_bounds, target_rect, scale)` (never by
/// content generation, transform, opacity, filter, or `box_shadow`) so content
/// repaints and filter/transform animations reuse the rasterised mask with zero
/// re-rasterisation or re-upload.
#[derive(Debug)]
pub(crate) struct MaskState {
    /// Handle for the whole-layer alpha mask.
    pub(crate) whole: RefCell<crate::mask::MaskHandle>,
    /// Semantic stamp of the last bytes uploaded to `whole`.
    pub(crate) whole_stamp: Cell<Option<u64>>,
    /// Per-chunk alpha masks for windowed/oversized filtered layers, keyed by
    /// chunk texel bounds `[x0, y0, x1, y1]`.
    pub(crate) chunks: RefCell<HashMap<[i64; 4], (crate::mask::MaskHandle, u64)>>,
}

impl Default for MaskState {
    fn default() -> Self {
        Self {
            whole: RefCell::new(crate::mask::MaskHandle::new()),
            whole_stamp: Cell::new(None),
            chunks: RefCell::new(HashMap::new()),
        }
    }
}

impl MaskState {
    /// Drops all live mask handles and stamps so backend stores prune their
    /// GPU `R8Unorm` textures / CPU buffers at the next `begin_frame()`.
    pub(crate) fn clear(&self) {
        if self.whole_stamp.replace(None).is_some() {
            *self.whole.borrow_mut() = crate::mask::MaskHandle::new();
        }
        self.chunks.borrow_mut().clear();
    }
}

/// Quadtree tile & reduction pyramid state owned by a [`Node`].
#[derive(Debug)]
pub(crate) struct TileState {
    /// Its tiles, by key, with the content version each was recorded from.
    pub(crate) tiles: Tracked<RefCell<HashMap<TileKey, TileEntry>>>,
    /// The reduction pyramid of a tiled layer's content, kept between frames:
    /// see [`Area`].
    pub(crate) areas: RefCell<HashMap<AreaKey, Area>>,
    /// The bytes its pyramid held when last counted: see [`evict_areas`].
    pub(crate) pyramid_bytes: Cell<u64>,
    /// And the textures.
    pub(crate) pyramid_textures: Cell<u64>,
    /// The tiles the latest plan wants, and that plan.
    pub(crate) wanted: RefCell<(u64, Vec<Tile>)>,
    /// Bumped when the content changes: every tile is recorded again.
    pub(crate) version: Tracked<Cell<u64>>,
    /// Whether a wanted tile is missing or stale.
    pub(crate) needs_tiles: Cell<bool>,
    /// The latest plan (`PLAN`) that drew its own plane minified past
    /// [`EXACT_LEVELS`] somewhere (`0`: none): it is then drawn in tiles
    /// whether or not one texture holds it ([`minified_past_exact`]).
    pub(crate) past_exact: Cell<u64>,
    /// Its tiles were let go of (see [`Node::release_unused`]): the next
    /// tiling starts over.
    pub(crate) released: Cell<bool>,
    /// What of a tiled layer longer than one grid was last in view: the
    /// window of its grid it addresses lies around it (see [`addressed`]).
    pub(crate) grid_aim: Cell<Option<Rectangle>>,
}

impl Default for TileState {
    fn default() -> Self {
        Self {
            tiles: Tracked::<RefCell<_>>::new(HashMap::new()),
            areas: RefCell::new(HashMap::new()),
            pyramid_bytes: Cell::new(0),
            pyramid_textures: Cell::new(0),
            wanted: RefCell::new((u64::MAX, Vec::new())),
            version: Tracked::<Cell<u64>>::new(0),
            needs_tiles: Cell::new(false),
            past_exact: Cell::new(0),
            released: Cell::new(false),
            grid_aim: Cell::new(None),
        }
    }
}

/// Backdrop-filter & named-source reader state owned by a [`Node`].
#[derive(Debug, Default)]
pub(crate) struct GlassReaderState {
    /// Last successfully evaluated immutable F for the composition-run
    /// form of this pane. Pixels and source placement are published as one
    /// token for retained/capture reads.
    pub(super) publication: RefCell<Option<crate::glass_graph::GlassPublication>>,
    /// For a backdrop filter over a named source read as its snapshot (feedback or
    /// cross-scene): which snapshot it reads (`Reader`, `Snapshot`).
    pub(super) backdrop_history: RefCell<Option<Reader>>,
    /// Per-reader binding for the shared named-source resolver.
    pub(super) source_read: RefCell<ReadInstance>,
    /// Direct widget readers declared in this node's current layout.
    /// The source ID does not retain pixels or publication interest.
    pub(crate) reader_declarations: RefCell<Vec<ReaderDeclaration>>,
    /// The outermost layer's current renderer space in the window.
    pub(crate) root_to_window: Cell<Option<Homography>>,
    /// The map from this node's parent layout space to the window's logical
    /// pixels, noted on draw so `update`'s snapshot demand stays accurate even
    /// when the node lies inside a scrolled or transformed ancestor.
    pub(super) parent_to_window: Cell<Option<Homography>>,
    /// Where the padded own-plane texture lies for a window-anchored reader.
    pub(super) reader_to_window: Cell<Option<Homography>>,
    /// Source selections and pane paint captured by the retained own plane.
    pub(super) reader_selections: RefCell<Vec<Option<ReaderSelection>>>,
}

/// 3D rendering context & pointer-capture state owned by a [`Node`].
#[derive(Debug, Default)]
pub(crate) struct Context3dState {
    /// For a context's root drawn inside recordings — the surface tiles of a
    /// group around it, each a window on part of the picture — its planes as
    /// drawn into each, this frame: glass reads the one under the pane (see
    /// `flatten_context_for_glass`).
    pub(crate) parts: RefCell<Vec<ContextPart>>,
    /// The planes of the 3D rendering context it establishes, as last drawn,
    /// with the device scale they were ordered at: for hit testing.
    pub(crate) context: RefCell<Option<crate::context::LastContext>>,
    /// Active pointer captures in the context this node establishes.
    pub(crate) captures: RefCell<crate::pointer::Captures>,
}

/// Culled-discovery & viewport-coverage tracking state owned by a [`Node`].
#[derive(Debug, Default)]
pub(crate) struct DiscoveryState {
    /// What the last walk of its content found (`crate::discovery`).
    pub(crate) discovery: RefCell<Option<Rc<crate::discovery::Discovery>>>,
    /// The layer around it it asked to be reached by while it had not
    /// joined (`None` for none): it asks once.
    pub(crate) asked: Cell<Option<NodeId>>,
    /// What of its layout space is in view, and the frame that was found
    /// in (`TextureRenderer::frame`): the union of every place it was drawn
    /// that frame. `None` when not known.
    pub(crate) visible: Cell<Option<(u64, Rectangle)>>,
    /// The culled viewport its members were last found for; `None` when
    /// found by a full traversal (or never).
    pub(crate) joined_under: Cell<Option<Rectangle>>,
    /// Whether its members were ever found.
    pub(crate) joined: Cell<bool>,
    /// The culled viewport its display list was captured for; `None` when
    /// captured in full (or not live).
    pub(crate) covered: Cell<Option<Rectangle>>,
    /// Whether a culled pass of its content was found unsound since its
    /// content last reported something new: it traverses in full until then.
    pub(crate) untrusted: Cell<bool>,
    /// Whether what is in view left what its last culled passes covered: its
    /// content is drawn again (its list captured again) next.
    pub(crate) uncovered: Cell<bool>,
    /// The pass that is finding its members now (`members_drawn_again`),
    /// unique in the process; `0` before its first.
    pub(crate) pass: Cell<u64>,
    /// The pass of the layer around it it last joined in.
    pub(crate) joined_in: Cell<u64>,
}

/// Version & member-damage state owned by a [`Node`].
#[derive(Debug, Default)]
pub(crate) struct DamageState {
    /// Bumped whenever what this node draws changes, so that a surface or a
    /// context built from it knows to be rebuilt.
    pub(crate) version: Cell<u64>,
    /// Bumped as `version` is, except when only where or how its picture is
    /// composited changed (`Picture::composite`): what its own content, and
    /// a filter of it, depend on (`content_version`).
    pub(super) content_version: Tracked<Cell<u64>>,
    /// Per member (by [`NodeId`]), what its group last accounted for it: see
    /// [`MemberState`] and `member_damage`.
    pub(crate) member_states: RefCell<HashMap<NodeId, MemberState>>,
    /// What each member (by [`NodeId`]) told since its group last drew: the
    /// regions of the group's layout space its change reaches, or `None`
    /// for "everything it may cover" (see [`Node::tell`]).
    pub(crate) member_told: RefCell<HashMap<NodeId, Option<Vec<Rectangle>>>>,
    /// Records of its content that no ancestor was told of (made while its
    /// texture's generation was not yet propagated): see `member_damage`.
    pub(crate) untold: Cell<u64>,
}

/// Frame eviction, mipmap, clip reuse, and display-list lifecycle state owned
/// by a [`Node`].
#[derive(Debug, Default)]
pub(crate) struct LifecycleState {
    /// The store of the renderer that last drew or updated this layer
    /// (`SnapshotStore::id`; 0: none yet): the only renderer whose sources
    /// its reads resolve (never another renderer's, whatever the order).
    pub(super) drawn_by: Cell<usize>,
    /// The frame it last let go of what it no longer uses in (see
    /// [`Node::release_unused`]), and whether its prefiltered levels were
    /// used since.
    pub(super) released_in: Cell<Option<u64>>,
    pub(super) mips_used: Cell<bool>,
    /// A pass of its parent no longer found it (see [`release_dropped`]):
    /// its textures, its prefiltered levels and tiles included, are
    /// evictable in the store until it is drawn again.
    pub(super) dropped: Cell<bool>,
    /// Prefiltered levels of its own texture, by level, with the record of
    /// it each was made from: see [`mip`].
    pub(crate) mips: RefCell<HashMap<u32, (TextureCache, u64)>>,
    /// The clips it was last drawn under, kept while unchanged
    /// (`ClipPolygon::reuse`): from the layer around it, and through its
    /// morph's crop.
    pub(crate) clips: [RefCell<Option<ClipPolygon>>; 2],
    /// How its own plane is drawn.
    pub(crate) strategy: Tracked<Cell<Strategy>>,
    /// A translation the widget holding the layer carries it by, retained
    /// here rather than drawn through the renderer: a content stack's slide.
    /// It moves the picture, never the layer's hit testing (the holder maps
    /// the pointer itself).
    pub(crate) carried: Cell<Vector>,
    /// Whether the holder is carrying it somewhere: see `cached::carry`.
    pub(crate) carried_moving: Cell<bool>,
    /// Its content, kept, for the live and tiled strategies.
    pub(crate) list: RefCell<Option<crate::DisplayList>>,
    /// Bumped when the list is captured again: tiles older than it are
    /// recorded again.
    pub(crate) list_version: Tracked<Cell<u64>>,
    /// The list version its texture was last recorded from (`record_list`).
    pub(crate) list_recorded: Cell<Option<u64>>,
}

/// One layer of the scene.
#[derive(Debug)]
pub(crate) struct Node {
    /// Monotonic, never-reused identity of this node (also its 3D context scope).
    pub(crate) id: NodeId,
    /// The texture of its own plane.
    pub(crate) own: Tracked<RefCell<TextureCache>>,
    /// Its picture, as last written.
    pub(crate) picture: Tracked<PictureCell>,
    /// Its picture, version and content version as they stood when a frame
    /// first wrote its picture, with that frame (`set_picture`): the layer
    /// as the frame before left it, its textures' picture, which a feedback
    /// capture at the boundary draws (`as_last_drawn`), as the frame's
    /// own pictures are written (by `update`) before the boundary.
    before: RefCell<Option<Before>>,
    /// Its picture as its widget would draw it now, worked out when it was
    /// last walked (`operate`) since it was last drawn, and only when its
    /// transform is not moving: what the walk of the layer around selects
    /// it by (`crate::discovery`). `None` once it is drawn (the picture
    /// drawn is then as current), or when it could not be said.
    walked: PictureCell,
    /// Where it lies in its parent's content.
    pub(crate) attachment: Tracked<Cell<Attachment>>,
    /// Its members, in paint order, as its content was last drawn.
    pub(crate) members: Tracked<RefCell<Vec<Rc<Node>>>>,
    /// Its members as its content was last drawn, kept when something other
    /// than a draw of its content changed `members` since: a member whose
    /// widget state iced dropped (`State`'s drop: a widget removed, or each
    /// later sibling of a `Stack` whose child was removed, as iced matches
    /// state by position), before the next frame's boundary. That boundary
    /// takes the source as the frame before completed it, members
    /// included (`as_last_drawn`); the next draw of its content clears
    /// it (`Node::members_drawn_again`). `None` while `members` are as drawn.
    members_drawn: RefCell<Option<Vec<Rc<Node>>>>,
    /// The layer whose member it is.
    parent: RefCell<Weak<Node>>,
    /// Whether a member somewhere inside needs its texture recorded: its
    /// content must then be reached.
    pending: Cell<bool>,
    /// Group surface cache state.
    pub(crate) surface_state: SurfaceState,
    /// CSS filter output & chunk cache state.
    pub(super) filter_state: FilterCacheState,
    /// Single-channel alpha-mask (`clip-path` & `mask`) cache state.
    pub(crate) mask_state: MaskState,
    /// Box-shadow and text-shadow cache state.
    pub(crate) shadow_state: ShadowState,
    /// Quadtree tile & reduction pyramid state.
    pub(crate) tile_state: TileState,
    /// Backdrop-filter & named-source reader state.
    pub(crate) glass_state: GlassReaderState,
    /// 3D rendering context & pointer-capture state.
    pub(crate) context_state: Context3dState,
    /// Culled discovery & viewport coverage state.
    pub(crate) discovery_state: DiscoveryState,
    /// Version & member-damage state.
    pub(crate) damage_state: DamageState,
    /// Frame eviction, mipmap, clip reuse, and display-list lifecycle state.
    pub(crate) lifecycle_state: LifecycleState,
}

impl Drop for Node {
    fn drop(&mut self) {
        crate::diagnostics::sub(
            |local| &local.pyramid_bytes,
            self.tile_state.pyramid_bytes.get(),
        );
        crate::diagnostics::sub(
            |local| &local.pyramid_textures,
            self.tile_state.pyramid_textures.get(),
        );
        let mut stack = std::mem::take(self.members.get_mut());
        if let Some(drawn) = self.members_drawn.get_mut().take() {
            stack.extend(drawn);
        }
        while let Some(child) = stack.pop() {
            if let Ok(mut inner) = Rc::try_unwrap(child) {
                stack.extend(std::mem::take(inner.members.get_mut()));
                if let Some(drawn) = inner.members_drawn.get_mut().take() {
                    stack.extend(drawn);
                }
            }
        }
    }
}

impl Node {
    /// Holds `own` as its own texture: a change of the scene only when it
    /// differs from the handle held in what a surface's evidence reads.
    pub(crate) fn set_own(&self, own: &TextureCache) {
        let key = |cache: &TextureCache| {
            (
                cache.id(),
                cache.generation(),
                cache.record_count(),
                cache.is_invalidated(),
            )
        };
        self.own
            .set_unless(own.clone(), |held, new| key(held) == key(new));
    }

    /// The layer whose member it is, while that is alive.
    pub(crate) fn parent(&self) -> Option<Rc<Node>> {
        self.parent.borrow().upgrade()
    }

    /// Makes it a member of `parent`.
    pub(crate) fn set_parent(&self, parent: &Rc<Node>) {
        *self.parent.borrow_mut() = Rc::downgrade(parent);
    }

    /// Whether a member somewhere inside needs its texture recorded.
    pub(crate) fn is_pending(&self) -> bool {
        self.pending.get()
    }

    /// Notes whether a member somewhere inside needs its texture recorded.
    pub(crate) fn set_pending(&self, pending: bool) {
        self.pending.set(pending);
    }

    /// Its picture as last walked (`walked`).
    pub(crate) fn walked(&self) -> Option<Picture> {
        self.walked.get()
    }

    /// Notes its picture as walked now (`walked`).
    pub(crate) fn set_walked(&self, picture: Option<Picture>) {
        self.walked.set(picture);
    }

    /// Whether `frame` changed its picture or version since the frame
    /// before left them (`set_picture`), or it had no picture then.
    pub(super) fn changed_in(&self, frame: u64) -> bool {
        self.before.borrow().as_ref().is_some_and(|before| {
            before.frame == frame
                && (before.picture.is_none() || before.version != self.damage_state.version.get())
        })
    }

    /// Its members as its content was last drawn (`members_drawn`).
    pub(super) fn members_as_drawn(&self) -> Vec<Rc<Node>> {
        self.members_drawn
            .borrow()
            .clone()
            .unwrap_or_else(|| self.members.borrow().clone())
    }

    pub(crate) fn new(own: TextureCache) -> Rc<Self> {
        Rc::new(Self {
            id: NodeId::fresh(),
            own: Tracked::<RefCell<_>>::new(own),
            picture: Tracked::default(),
            before: RefCell::new(None),
            walked: PictureCell::default(),
            attachment: Tracked::<Cell<Attachment>>::new(Attachment::default()),
            members: Tracked::<RefCell<_>>::new(Vec::new()),
            members_drawn: RefCell::new(None),
            parent: RefCell::new(Weak::new()),
            pending: Cell::new(false),
            surface_state: SurfaceState::default(),
            filter_state: FilterCacheState::default(),
            mask_state: MaskState::default(),
            shadow_state: ShadowState::default(),
            tile_state: TileState::default(),
            glass_state: GlassReaderState::default(),
            context_state: Context3dState::default(),
            discovery_state: DiscoveryState::default(),
            damage_state: DamageState::default(),
            lifecycle_state: LifecycleState::default(),
        })
    }

    /// Its map into the layout space of the layer around it, as last drawn:
    /// its attachment, then its composite's map (the perspective there left
    /// out). `None` before it is drawn or under a warp.
    pub(crate) fn place(&self) -> Option<Matrix3d> {
        let picture = self.picture.get()?;
        (!picture.composite.warp.is_live()).then(|| {
            matrix_of(self.attachment.get().relative) * picture.composite.transform.to_matrix()
        })
    }

    /// The map carrying its members into the layout space of the layer around
    /// it when this layer is not grouped (`attachment.relative * picture.children`),
    /// matching drawing. `None` before it is drawn or under a warp.
    pub(crate) fn children_place(&self) -> Option<Matrix3d> {
        let picture = self.picture.get()?;
        (!picture.composite.warp.is_live())
            .then(|| matrix_of(self.attachment.get().relative) * picture.children)
    }

    /// How far, in its layout units, a change of its pixels reaches once a
    /// composite resamples its textures: `3 · 2^L / s`, for `s` texels per
    /// unit at full resolution and `L` the coarsest level any of its
    /// textures is shown at (its tiles, its surface tiles, its prefiltered
    /// levels). One texel of level `L` for the 2×2 reductions (a changed
    /// texel changes the one level-`L` texel over it, which is at most one
    /// level-`L` texel past the change), two for the kernel (Catmull-Rom
    /// reads two texels each side; bilinear one). See the design note.
    pub(crate) fn reach(&self) -> f32 {
        let scale = self
            .picture
            .get()
            .map_or(1.0, |picture| picture.geometry.texture_scale);
        let level = self
            .tile_state
            .tiles
            .borrow()
            .keys()
            .chain(self.surface_state.tiles.borrow().keys())
            .map(|key| key.0)
            .chain(self.lifecycle_state.mips.borrow().keys().copied())
            .max()
            .unwrap_or(0);
        3.0 * (1_u32 << level.min(30)) as f32 / scale
    }

    /// Notes that `member` (a member of this layer) changed: over `regions`
    /// of this layer's layout space, or `None` for everything it may
    /// cover. Accounted for when the layer next draws its surface tiles.
    pub(crate) fn tell(&self, member: &Rc<Node>, regions: Option<Vec<Rectangle>>) {
        let mut told = self.damage_state.member_told.borrow_mut();
        let entry = told.entry(member.id).or_insert_with(|| Some(Vec::new()));
        match (entry.as_mut(), regions) {
            (Some(mine), Some(regions)) if mine.len() + regions.len() <= 64 => mine.extend(regions),
            _ => *entry = None,
        }
        // Only a surface drawn in tiles takes what was told
        // (`member_damage`); for any other the map would hold an entry for
        // every member that ever changed. Members that left are let go of
        // whenever it holds more than twice the members it has (amortised).
        let members = self.members.borrow();
        if told.len() > 2 * members.len() + 8 {
            let kept: std::collections::HashSet<NodeId> = members
                .iter()
                .map(|member| member.id)
                .chain(std::iter::once(member.id))
                .collect();
            told.retain(|id, _| kept.contains(id));
        }
    }

    /// Bumps the version (and the content version).
    pub(crate) fn changed(&self) {
        self.damage_state
            .version
            .set(self.damage_state.version.get().wrapping_add(1));
        self.damage_state
            .content_version
            .set(self.damage_state.content_version.get().wrapping_add(1));
    }

    /// Its surface, to draw into or from.
    pub(crate) fn surface(&self) -> TextureCache {
        self.surface_state.surface.borrow().clone()
    }

    /// Its surface, to name it (which texture a region reaches), not use.
    pub(crate) fn surface_peek(&self) -> TextureCache {
        self.surface_state.surface.borrow().clone()
    }

    /// As it is drawn, once a frame: lets go of the textures its way of
    /// drawing no longer uses, so they go rather than staying for as long
    /// as the layer lives. Its own texture and its surface (and surface
    /// tiles) are freed by the store once a whole frame passes without
    /// anything recording, compositing or reading them, whether or not the
    /// layer is drawn — the handles stay, and record again when next
    /// needed (`TextureRenderer::set_evictable`). Its tiles (when it is
    /// tiled no more), prefiltered levels and glass inputs, which are
    /// reused without recording, are dropped here when unused since the
    /// frame before.
    pub(crate) fn release_unused<R: SnapshotRenderer>(&self, renderer: &mut R) {
        // A planning pass uses nothing: the drawing pass after it decides.
        if super::frame::planning() {
            return;
        }
        // Once a frame: a layer drawn again (into each surface tile its
        // group's members meet, say) keeps what it used this frame.
        let frame = renderer.frame();
        if self.lifecycle_state.released_in.replace(Some(frame)) == Some(frame) {
            return;
        }
        renderer.set_evictable(&self.surface_state.surface.borrow().clone(), true);
        renderer.set_evictable(&self.filter_state.filtered.borrow().clone(), true);
        renderer.set_evictable(&self.shadow_state.content_surface.borrow().clone(), true);
        renderer.set_evictable(&self.shadow_state.text_shadowed.borrow().clone(), true);
        if let Some(picture) = self.picture.get() {
            if !picture.effects.has_outer_box_shadow() {
                self.shadow_state.outer.clear();
            }
            if !picture.effects.has_inset_box_shadow() {
                self.shadow_state.inset.clear();
            }
            if !picture.effects.has_text_shadow() {
                self.shadow_state.text_shadow_stamp.set(None);
            }
            if picture.effects.has_clip_or_mask() {
                if self.mask_state.whole_stamp.get().is_some() {
                    renderer.touch_alpha_mask(&self.mask_state.whole.borrow());
                }
                for (handle, _) in self.mask_state.chunks.borrow().values() {
                    renderer.touch_alpha_mask(handle);
                }
            } else {
                self.mask_state.clear();
            }
        } else {
            self.shadow_state.clear();
            self.mask_state.clear();
        }
        if let Some((_, _, mip)) = self.filter_state.mip.borrow().as_ref() {
            renderer.set_evictable(mip, true);
        }
        for (source, filtered, _) in self.filter_state.chunks.borrow().values() {
            renderer.set_evictable(source, true);
            renderer.set_evictable(filtered, true);
        }
        for (cache, _) in self.surface_state.tiles.borrow().values() {
            renderer.set_evictable(cache, true);
        }
        if !self.lifecycle_state.mips_used.replace(false) {
            self.lifecycle_state.mips.borrow_mut().clear();
        }
        // Mark this layer's own texture and derived mip/tile textures
        // evictable so layers that stop being visited (scrolled off-screen,
        // hidden, or switched to another strategy) release their storage
        // once a full frame passes unused. Active layers reached by the
        // scene pass touch their retained textures each frame to keep them
        // warm; handles remain valid and re-record on demand when visible
        // again.
        let own = self.own.borrow().clone();
        renderer.set_evictable(&own, true);
        self.set_derived_evictable(renderer, true);
        // Its tiles and their areas, when it is drawn in tiles no more: a
        // tiling it enters again starts over (`tiles_released`).
        if self.lifecycle_state.strategy.get() != Strategy::Tiled
            && !self.tile_state.tiles.borrow().is_empty()
        {
            self.tile_state.tiles.borrow_mut().clear();
            self.tile_state.areas.borrow_mut().clear();
            self.tile_state.released.set(true);
        }
    }

    /// Its textures and its members', no longer drawn: every one of them
    /// evictable in the store, which frees each at the first frame
    /// boundary that ends a whole frame without a use of it — usage the
    /// store tracks per texture, which this does not touch: a texture used
    /// earlier in the frame it is dropped in stays for that frame, and one
    /// still read (by glass, say) stays while it is. The handles stay, and
    /// [`Node::forget_evicted`] lets go of those the store freed before
    /// anything reads them. See [`release_dropped`].
    pub(super) fn release_single<R: SnapshotRenderer>(&self, renderer: &mut R) {
        self.lifecycle_state.dropped.set(true);
        self.set_derived_evictable(renderer, true);
        renderer.set_evictable(&self.own.borrow().clone(), true);
        renderer.set_evictable(&self.surface_state.surface.borrow().clone(), true);
        renderer.set_evictable(&self.filter_state.filtered.borrow().clone(), true);
        renderer.set_evictable(&self.shadow_state.content_surface.borrow().clone(), true);
        renderer.set_evictable(&self.shadow_state.text_shadowed.borrow().clone(), true);
        self.shadow_state.clear();
        self.mask_state.clear();
        if let Some((_, _, mip)) = self.filter_state.mip.borrow().as_ref() {
            renderer.set_evictable(mip, true);
        }
        for (source, filtered, _) in self.filter_state.chunks.borrow().values() {
            renderer.set_evictable(source, true);
            renderer.set_evictable(filtered, true);
        }
        for (cache, _) in self.surface_state.tiles.borrow().values() {
            renderer.set_evictable(cache, true);
        }
    }

    pub(super) fn release_all<R: SnapshotRenderer>(&self, renderer: &mut R) {
        self.release_single(renderer);
        let mut stack: Vec<Rc<Node>> = self.members.borrow().iter().rev().cloned().collect();
        while let Some(node) = stack.pop() {
            node.release_single(renderer);
            let members = node.members.borrow();
            stack.extend(members.iter().rev().cloned());
        }
    }

    /// Its prefiltered levels and tiles, (not) evictable.
    pub(super) fn set_derived_evictable<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        evictable: bool,
    ) {
        for (cache, _) in self.lifecycle_state.mips.borrow().values() {
            renderer.set_evictable(cache, evictable);
        }
        for entry in self.tile_state.tiles.borrow().values() {
            renderer.set_evictable(&entry.cache, evictable);
        }
    }

    /// Before anything reads what it keeps: forgets any derived textures
    /// (prefiltered mip levels or tiles) whose backing storage the store
    /// evicted while idle or under byte-budget pressure, so each is rebuilt
    /// before it is read. When `drawn` is `true`, clears `dropped`.
    pub(crate) fn forget_evicted<R: SnapshotRenderer>(&self, renderer: &mut R, drawn: bool) {
        if !self.lifecycle_state.mips.borrow().is_empty() {
            self.lifecycle_state
                .mips
                .borrow_mut()
                .retain(|_, (cache, _)| renderer.holds(cache));
        }
        if !self.tile_state.tiles.borrow().is_empty() {
            let tile_gone = self
                .tile_state
                .tiles
                .borrow()
                .values()
                .any(|entry| !renderer.holds(&entry.cache));
            if tile_gone {
                self.tile_state.tiles.borrow_mut().clear();
                self.tile_state.areas.borrow_mut().clear();
                self.tile_state.released.set(true);
            }
        }
        if drawn && self.lifecycle_state.dropped.get() {
            self.lifecycle_state.dropped.set(false);
        }
    }

    /// Stores `picture`, bumping the version when it differs. The first
    /// store of `frame` (the renderer's, `TextureRenderer::frame`) keeps
    /// the picture and version it replaces (`as_last_drawn`).
    pub(crate) fn set_picture(&self, picture: Option<&Picture>, frame: u64) {
        {
            let mut before = self.before.borrow_mut();
            if before.as_ref().is_none_or(|before| before.frame != frame) {
                *before = Some(Before {
                    frame,
                    picture: self.picture.get(),
                    version: self.damage_state.version.get(),
                    content_version: self.damage_state.content_version.get(),
                    publication: self.glass_state.publication.borrow().clone(),
                });
            }
        }
        let (differs, content_differs) = match (self.picture.get(), picture.cloned()) {
            (Some(a), Some(b)) => (!same_picture(&a, &b), !same_content(&a, &b)),
            (None, None) => (false, false),
            _ => (true, true),
        };
        if content_differs {
            self.changed();
        } else if differs {
            // Only where or how it is composited: a surface or a
            // context built from it is rebuilt, its own content is as it was.
            self.damage_state
                .version
                .set(self.damage_state.version.get().wrapping_add(1));
        }
        // A widget can outlive its backdrop. Deferred runs and this frame's
        // previous picture keep the old slot through their own lifetimes.
        if picture.is_some_and(|picture| picture.effects.backdrop.is_some()) {
            self.glass_state
                .publication
                .borrow_mut()
                .get_or_insert_with(Default::default);
        } else {
            self.glass_state.publication.borrow_mut().take();
        }
        self.picture.set(picture.cloned());
    }

    /// Removes `member` from its members outside a draw of its content (its
    /// widget state dropped), keeping the members as last drawn for the next
    /// boundary (`members_drawn`).
    pub(crate) fn remove_member(&self, member: &Rc<Node>) {
        let mut members = self.members.borrow_mut();
        if !members.iter().any(|kept| Rc::ptr_eq(kept, member)) {
            return;
        }
        let mut drawn = self.members_drawn.borrow_mut();
        if drawn.is_none() {
            *drawn = Some(members.clone());
        }
        members.retain(|kept| !Rc::ptr_eq(kept, member));
    }

    /// Its content is drawn again: its members are found anew, and those as
    /// last drawn before are let go of (`members_drawn`).
    pub(crate) fn members_drawn_again(&self) {
        *self.members_drawn.borrow_mut() = None;
        self.discovery_state.pass.set(super::fresh_generation());
    }
}

/// Runs `f` with `source` and every layer under it as the frame before
/// `frame` left them: each layer whose picture `frame` already wrote
/// (`set_picture`; `update` writes it before the boundary) shows the
/// picture and version it had before, which its textures were recorded
/// for, and gets the current ones back after. Without it a feedback
/// capture at the boundary drew the frame's new geometry over the frame
/// before's textures: after a scale change, a texture recorded at one
/// scale read as one at the other (a quarter of it at 1 → 2). The version
/// goes with the picture, so anything recorded meanwhile is stamped as of
/// the picture it was drawn from. Each layer's members are those it was
/// last drawn with too (`members_drawn`): without them, the boundary
/// after a member's removal from a `Stack` took the source with only the
/// members before it (iced drops the state of every later child).
pub(super) fn as_last_drawn<T>(source: &Rc<Node>, frame: u64, f: impl FnOnce() -> T) -> T {
    /// Each layer swapped, its picture now, and its version and content
    /// version now and as the frame before left them.
    type Swapped = Vec<(Rc<Node>, Before, (u64, u64))>;
    /// Layers whose members were changed since their content was last drawn
    /// (`members_drawn`), with their members now.
    type Listed = Vec<(Rc<Node>, Vec<Rc<Node>>)>;

    struct RestoreLastDrawn {
        swapped: Swapped,
        listed: Listed,
    }

    impl Drop for RestoreLastDrawn {
        fn drop(&mut self) {
            for (node, current, earlier) in self.swapped.drain(..).rev() {
                node.picture.set(current.picture);
                node.glass_state.publication.replace(current.publication);
                // A change made meanwhile is kept. Versions are compared
                // for equality only, so they wrap.
                let meanwhile = node.damage_state.version.get().wrapping_sub(earlier.0);
                node.damage_state
                    .version
                    .set(current.version.wrapping_add(meanwhile));
                let meanwhile = node
                    .damage_state
                    .content_version
                    .get()
                    .wrapping_sub(earlier.1);
                node.damage_state
                    .content_version
                    .set(current.content_version.wrapping_add(meanwhile));
            }
            for (node, now) in self.listed.drain(..).rev() {
                *node.members.borrow_mut() = now;
            }
        }
    }

    let mut guard = RestoreLastDrawn {
        swapped: Vec::new(),
        listed: Vec::new(),
    };
    let mut stack = vec![Rc::clone(source)];
    while let Some(node) = stack.pop() {
        // Its members as last drawn: a member whose widget state was
        // dropped since (by iced's diff, before this boundary) is still one.
        if let Some(drawn) = node.members_drawn.borrow().clone() {
            let now = std::mem::replace(&mut *node.members.borrow_mut(), drawn);
            guard.listed.push((Rc::clone(&node), now));
        }
        let earlier = node
            .before
            .borrow()
            .as_ref()
            .filter(|before| before.frame == frame)
            .cloned();
        if let Some(earlier) = earlier {
            let now = Before {
                frame,
                picture: node.picture.get(),
                publication: node.glass_state.publication.replace(earlier.publication),
                version: node.damage_state.version.replace(earlier.version),
                content_version: node
                    .damage_state
                    .content_version
                    .replace(earlier.content_version),
            };
            node.picture.set(earlier.picture);
            guard.swapped.push((
                Rc::clone(&node),
                now,
                (earlier.version, earlier.content_version),
            ));
        }
        let members = node.members.borrow().clone();
        stack.extend(members.into_iter().rev());
    }
    f()
}

impl Node {
    /// This node's own version plus its direct backdrop source stamp (named
    /// source snapshot / placement or ancestor tiles under reach), without
    /// walking preceding siblings (`prefix_stamp`).
    pub(super) fn own_structural_version(&self) -> u64 {
        match self.picture.get() {
            Some(picture) if picture.effects.backdrop.is_some() => self
                .damage_state
                .version
                .get()
                .wrapping_add(backdrop_source_stamp(self)),
            _ => self.damage_state.version.get(),
        }
    }

    /// Iteratively folds `root_own` with every member in `self`'s subtree in
    /// one linear O(|T|) paint-order pass, without holding any `RefCell`
    /// borrow across child visits or risking call-stack overflow on deep
    /// trees.
    #[allow(clippy::too_many_lines)]
    fn fold_subtree_version(&self, root_own: u64, include_root_backdrop: bool) -> u64 {
        use std::hash::{Hash, Hasher};

        struct Frame {
            acc: u64,
            members: Vec<Rc<Node>>,
            next: usize,
            child_escapes: bool,
        }

        let root_picture = self.picture.get();
        let mut root_prefix: Option<u64> = None;
        let mut root_acc = root_own;
        if include_root_backdrop
            && let Some(picture) = root_picture.as_ref()
            && let Some((_, backdrop)) = &picture.effects.backdrop
        {
            let stamp = if backdrop.source().is_some() {
                backdrop_stamp(self)
            } else {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                let prefix = *root_prefix.get_or_insert_with(|| prefix_stamp(self));
                prefix.hash(&mut hasher);
                backdrop_source_stamp(self).hash(&mut hasher);
                hasher.finish()
            };
            root_acc = root_acc.wrapping_add(stamp);
        }

        let root_members = {
            let members = self.members.borrow();
            if members.is_empty() {
                return root_acc;
            }
            members.clone()
        };

        let root_child_escapes = !root_picture.as_ref().is_some_and(is_backdrop_root);
        let mut prefix_hasher = std::collections::hash_map::DefaultHasher::new();
        {
            let own = self.own.borrow().clone();
            (own.id(), own.record_count()).hash(&mut prefix_hasher);
            (self.lifecycle_state.strategy.get() as u8).hash(&mut prefix_hasher);
        }

        let mut stack = vec![Frame {
            acc: root_acc,
            members: root_members,
            next: 0,
            child_escapes: root_child_escapes,
        }];

        while let Some(top) = stack.last_mut() {
            if top.next < top.members.len() {
                let child = Rc::clone(&top.members[top.next]);
                let child_escapes_parent = top.child_escapes;
                top.next += 1;

                let child_picture = child.picture.get();
                let mut child_version = child.damage_state.version.get();
                let mut child_source = 0_u64;
                if let Some(picture) = child_picture.as_ref()
                    && let Some((_, backdrop)) = &picture.effects.backdrop
                {
                    child_source = backdrop_source_stamp(&child);
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    if backdrop.source().is_some() {
                        ancestor_placement_stamp(&child).hash(&mut hasher);
                    } else {
                        prefix_hasher.finish().hash(&mut hasher);
                        hash_attachment(child.attachment.get(), &mut hasher);
                        if child_escapes_parent {
                            let prefix = *root_prefix.get_or_insert_with(|| prefix_stamp(self));
                            prefix.hash(&mut hasher);
                            self.damage_state.version.get().hash(&mut hasher);
                            hash_opt_picture(root_picture.as_ref(), &mut hasher);
                        }
                    }
                    child_source.hash(&mut hasher);
                    child_version = child_version.wrapping_add(hasher.finish());
                }

                // Advance running paint-order prefix for any later Root glass pane.
                child.id.hash(&mut prefix_hasher);
                child.damage_state.version.get().hash(&mut prefix_hasher);
                child_source.hash(&mut prefix_hasher);
                {
                    let own = child.own.borrow().clone();
                    (own.id(), own.record_count()).hash(&mut prefix_hasher);
                }
                if child.tile_state.tiles.borrow().is_empty() {
                    0_u8.hash(&mut prefix_hasher);
                } else {
                    1_u8.hash(&mut prefix_hasher);
                    tile_generations(&child, None).hash(&mut prefix_hasher);
                }
                hash_attachment(child.attachment.get(), &mut prefix_hasher);
                (child.lifecycle_state.strategy.get() as u8).hash(&mut prefix_hasher);

                // A member replaced by one of equal version folds apart.
                let child_own = child_version ^ child.id.raw().rotate_left(32);
                let next_members = {
                    let members = child.members.borrow();
                    if members.is_empty() {
                        None
                    } else {
                        Some(members.clone())
                    }
                };
                if let Some(child_members) = next_members {
                    let next_escapes = child_escapes_parent
                        && !child_picture.as_ref().is_some_and(is_backdrop_root);
                    stack.push(Frame {
                        acc: child_own,
                        members: child_members,
                        next: 0,
                        child_escapes: next_escapes,
                    });
                } else {
                    top.acc = top.acc.wrapping_add(child_own).wrapping_mul(31);
                }
            } else {
                let done = stack.pop().expect("non-empty stack").acc;
                match stack.last_mut() {
                    Some(parent) => {
                        parent.acc = parent.acc.wrapping_add(done).wrapping_mul(31);
                    }
                    None => return done,
                }
            }
        }
        root_acc
    }

    /// The versions of this node and everything below it, folded with each
    /// member's identity: what a surface or a context built from them
    /// depends on. A hint only: the exact witness is `SurfaceEvidence`.
    pub(crate) fn total_version(&self) -> u64 {
        self.fold_subtree_version(self.damage_state.version.get(), true)
    }

    /// The version of this node's picture and members without the selected
    /// backdrop/root prefix read by this node. Child versions stay whole:
    /// their own visual operations are part of this picture. This is the
    /// stamp of the P-only surface used by grouped composition runs.
    pub(super) fn picture_version(&self) -> u64 {
        self.fold_subtree_version(self.damage_state.content_version.get(), false)
    }

    /// What a filter of its picture (its own texture, or its group surface)
    /// depends on: [`Node::total_version`] less the changes of where
    /// and how it itself is composited — its members' versions whole, as
    /// where each lies in it is its picture. A picture that reads a named
    /// source through its placement (`reads_placed`) depends on where it
    /// is composited: the full version.
    pub(crate) fn filtered_version(&self) -> u64 {
        if reads_placed(self) {
            return self.total_version();
        }
        self.fold_subtree_version(self.damage_state.content_version.get(), true)
    }

    /// A retained list or texture holds the snapshot and paint its pane last
    /// drew. Reach the widget again when either changes, including a
    /// previously transparent read becoming available.
    pub(crate) fn refresh_reader_selections<R: SnapshotRenderer>(self: &Rc<Self>, renderer: &R) {
        let readers = self.glass_state.reader_declarations.borrow();
        let mut previous = self.glass_state.reader_selections.borrow_mut();
        if readers.is_empty() && previous.is_empty() {
            return;
        }
        let mut changed = readers.len() != previous.len();
        previous.resize(readers.len(), None);
        for (reader, slot) in readers.iter().zip(previous.iter_mut()) {
            let selection = reader.selection(renderer);
            if *slot != selection {
                *slot = selection;
                changed = true;
            }
        }
        let placed = previous
            .iter()
            .flatten()
            .any(|read| read.placement.anchor == crate::effect::Anchor::Window)
            .then(|| self.own_plane_to_window())
            .flatten();
        changed |= self.glass_state.reader_to_window.replace(placed) != placed;
        if changed {
            self.own.borrow().invalidate_layer_recording();
            self.damage_state
                .untold
                .set(self.damage_state.untold.get().wrapping_add(1));
            self.mark_pending();
        }
    }

    /// Walk the same member attachments and transforms as the compositor.
    /// A membership pass may reach this node through a scratch recording
    /// or with primitives dropped, so its renderer cannot supply this map.
    pub(super) fn own_plane_to_window(self: &Rc<Self>) -> Option<Homography> {
        let picture = self.picture.get()?;
        let bounds = picture.geometry.cache_bounds;
        let mut map = picture.composite.transform.to_matrix()
            * Matrix3d::with_translation(bounds.x, bounds.y, 0.0);
        let mut node = Rc::clone(self);
        loop {
            let parent = node.parent.borrow().upgrade();
            let Some(parent) = parent else {
                return Some(node.glass_state.root_to_window.get()? * map.flatten());
            };
            let picture = parent.picture.get()?;
            map = picture.children
                * then(
                    picture.perspective,
                    matrix_of(node.attachment.get().relative),
                )
                * map;
            node = parent;
        }
    }

    /// Record the own plane or one of its tiles, offset from its padded corner.
    pub(crate) fn record_own<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        cache: &TextureCache,
        size: Size<u32>,
        scale: f32,
        offset: Vector,
        draw: impl FnOnce(&mut R),
    ) -> Record {
        let placed = self
            .glass_state
            .reader_to_window
            .get()
            .map(|map| map * Homography::from(Affine::with_translation(offset)));
        placing(cache, placed, || renderer.record(cache, size, scale, draw))
    }

    /// Marks this node and every ancestor as having a member to reach.
    pub(crate) fn mark_pending(self: &Rc<Self>) {
        let mut parent = self.parent.borrow().upgrade();
        while let Some(node) = parent {
            node.pending.set(true);
            parent = node.parent.borrow().upgrade();
        }
    }
}

/// `Node::before`: the frame, and the picture, version and content version
/// as that frame found them.
#[derive(Debug, Clone)]
pub(super) struct Before {
    pub(super) frame: u64,
    pub(super) picture: Option<Picture>,
    pub(super) version: u64,
    pub(super) content_version: u64,
    pub(super) publication: Option<crate::glass_graph::GlassPublication>,
}

/// Touches the retained own textures, mip levels, kept tiles, and alpha masks
/// of an active node so they stay warm while the node is actively rendered.
fn touch_node_retained<R: SnapshotRenderer>(node: &Node, renderer: &R) {
    match node.lifecycle_state.strategy.get() {
        Strategy::Texture => {
            renderer.touch_texture(&node.own.borrow());
            for (cache, _) in node.lifecycle_state.mips.borrow().values() {
                renderer.touch_texture(cache);
            }
        }
        Strategy::Tiled => {
            for entry in node.tile_state.tiles.borrow().values() {
                renderer.touch_texture(&entry.cache);
            }
        }
        Strategy::Live => {}
    }
    if node.mask_state.whole_stamp.get().is_some() {
        renderer.touch_alpha_mask(&node.mask_state.whole.borrow());
    }
    for (handle, _) in node.mask_state.chunks.borrow().values() {
        renderer.touch_alpha_mask(handle);
    }
}

/// Keeps the retained textures and alpha masks of `node` and its active member
/// subtree warm when an ancestor reuses a cached group surface or filtered
/// texture without descending into `draw_own` or `render_members`. Off-screen
/// layers whose ancestor is never visited are untouched and evicted
/// automatically.
pub(super) fn touch_active_subtree<R: SnapshotRenderer>(node: &Node, renderer: &R) {
    touch_node_retained(node, renderer);
    let members = node.members.borrow();
    if members.is_empty() {
        return;
    }
    let mut stack: Vec<Rc<Node>> = members.iter().cloned().collect();
    drop(members);
    while let Some(member) = stack.pop() {
        let Some(picture) = member.picture.get() else {
            continue;
        };
        if picture.hidden {
            continue;
        }
        touch_node_retained(&member, renderer);
        let children = member.members.borrow();
        stack.extend(children.iter().cloned());
    }
}

/// ends a whole frame in which nothing used them, as a fresh window would
/// never have recorded them; it records again if found again (drawing it
/// marks its own texture kept). See [`Node::release_all`].
pub(crate) fn release_dropped<R: SnapshotRenderer>(node: &Rc<Node>, renderer: &mut R) {
    node.release_all(renderer);
    node.lifecycle_state.released_in.set(None);
}

/// Notes that `shown` of `node`'s layout space is in view in `frame` (the
/// union of every place it is drawn that frame; `Rectangle::INFINITE` when
/// that cannot be said), and has it draw its content again if its last
/// culled passes no longer serve that.
pub(crate) fn note_visible(node: &Rc<Node>, frame: u64, shown: Rectangle, tell: bool) {
    // Past 1e7 units, `f32` keeps too little of a region for it to be said
    // (an edge's position rounds by more than a pixel): unknown.
    let far = |v: f32| !v.is_finite() || v.abs() > 1e7;
    let shown = if far(shown.x)
        || far(shown.y)
        || far(shown.x + shown.width)
        || far(shown.y + shown.height)
    {
        Rectangle::INFINITE
    } else {
        shown
    };
    let visible = match node.discovery_state.visible.get() {
        Some((at, before)) if at == frame => before.union(&shown),
        _ => shown,
    };
    node.discovery_state.visible.set(Some((frame, visible)));
    if !crate::discovery::still_covers(node, visible)
        && !node.discovery_state.uncovered.replace(true)
    {
        node.pending.set(true);
        // Not while it is drawn inside its parent's pass, which reaches it
        // there and then.
        if tell {
            node.mark_pending();
        }
    }
}

/// What of a layer's layout space `composite` shows within `viewport` and
/// its clip: like [`visible_local`], but not cut to the layer's own extent
/// (its members may show past it), nothing as an empty rectangle and what
/// cannot be said as `Rectangle::INFINITE`.
pub(crate) fn visible_part(
    picture: &Picture,
    composite: &Composite,
    viewport: Rectangle,
) -> Rectangle {
    let content = picture.geometry.cache_bounds;
    let nothing = Rectangle::new(content.position(), Size::ZERO);
    let visible = match &composite.clip {
        Some(clip) => match viewport.intersection(&clip.bounds()) {
            Some(visible) => visible,
            None => return nothing,
        },
        None => viewport,
    };
    if composite.warp.is_live() {
        return Rectangle::INFINITE;
    }
    // Not invertible in fact (edge-on): what shows cannot be said.
    let Some(inverse) = crate::discovery::usable_inverse(composite.transform.flatten(), visible)
    else {
        return Rectangle::INFINITE;
    };
    match crate::clip::ClipPolygon::mapped_rect(inverse, visible)
        .map(|polygon| polygon.bounds())
        .or_else(|| corners_mapped(inverse, visible))
    {
        None => nothing,
        Some(back) => {
            if crate::geometry::is_finite(back) {
                back
            } else {
                Rectangle::INFINITE
            }
        }
    }
}

/// The bounds of `rect`'s corners through `map`, when each has an image:
/// what a rectangle collapsed by `f32` maps to (a view of a layer far from
/// its origin, narrower than `f32`'s spacing there, has corners that round
/// together; it still shows the point they meet at).
pub(super) fn corners_mapped(map: Homography, rect: Rectangle) -> Option<Rectangle> {
    let corners = [
        Point::new(rect.x, rect.y),
        Point::new(rect.x + rect.width, rect.y),
        Point::new(rect.x, rect.y + rect.height),
        Point::new(rect.x + rect.width, rect.y + rect.height),
    ];
    let mut points = corners.into_iter().map(|corner| map.map_point(corner));
    let first = points.next()??;
    let (mut x0, mut y0, mut x1, mut y1) = (first.x, first.y, first.x, first.y);
    for point in points {
        let point = point?;
        (x0, y0) = (x0.min(point.x), y0.min(point.y));
        (x1, y1) = (x1.max(point.x), y1.max(point.y));
    }
    // Out to the next `f32` either way, so that what it meets is met.
    let down = |value: f32| value - spacing(value);
    let up = |value: f32| value + spacing(value);
    let (x0, y0, x1, y1) = (down(x0), down(y0), up(x1), up(y1));
    Some(Rectangle::new(
        Point::new(x0, y0),
        Size::new(x1 - x0, y1 - y0),
    ))
}

/// The spacing of `f32` at `value`: the gap to the next one away from zero.
pub(super) fn spacing(value: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let magnitude = value.abs();
    f32::from_bits(magnitude.to_bits() + 1) - magnitude
}

/// What of a layer's layout space `composite` shows within `viewport` (and
/// its clip): the viewport carried back through the map, cut at the eye's
/// plane, within the layer. A warp moves any of the layer anywhere in it:
/// all of it.
pub(super) fn visible_local(
    picture: &Picture,
    composite: &Composite,
    viewport: Rectangle,
) -> Option<Rectangle> {
    visible_within(composite, viewport, picture.geometry.cache_bounds)
}

/// What of `content` (in the layout space `composite` maps from) shows
/// within `viewport` and the composite's clip: as [`visible_local`], within
/// any rectangle.
pub(super) fn visible_within(
    composite: &Composite,
    viewport: Rectangle,
    content: Rectangle,
) -> Option<Rectangle> {
    let visible = match &composite.clip {
        Some(clip) => viewport.intersection(&clip.bounds())?,
        None => viewport,
    };
    if composite.warp.is_live() {
        return Some(content);
    }
    let inverse = composite.transform.flatten().inverse()?;
    let back = crate::clip::ClipPolygon::mapped_rect(inverse, visible)
        .map(|polygon| polygon.bounds())
        .or_else(|| corners_mapped(inverse, visible))?;
    crate::geometry::is_finite(back)
        .then(|| back.intersection(&content))
        .flatten()
}

/// Output texels of a filtered picture that can contribute to the visible
/// viewport and clip, expressed in the source's local texel grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputDemand {
    /// Any local texel may be sampled (for example, under a live warp or a
    /// non-finite projective back-projection).
    Unbounded,
    /// No local texel can reach the visible viewport and clip.
    Empty,
    /// Only output texels intersecting this rectangle can reach the visible
    /// viewport and clip (padded by one texel on each side when transformed or
    /// off-grid so rotated or scaled edges do not suffer sub-pixel edge
    /// attenuation at the clip).
    Rect(crate::effect::TexelRect),
}

/// Maps `viewport` (intersected with `composite.clip`) back into the local
/// texel lattice anchored at `source_bounds.position()` at `scale`.
pub(super) fn output_demand(
    composite: &Composite,
    viewport: Rectangle,
    source_bounds: Rectangle,
    scale: f32,
) -> OutputDemand {
    use crate::effect::TexelRect;

    let visible = match &composite.clip {
        Some(clip) => match viewport.intersection(&clip.bounds()) {
            Some(visible) => visible,
            None => return OutputDemand::Empty,
        },
        None => viewport,
    };
    if visible.width <= 0.0 || visible.height <= 0.0 {
        return OutputDemand::Empty;
    }
    let Some(inverse) = composite.transform.flatten().inverse() else {
        return OutputDemand::Empty;
    };
    let Some(back) = crate::clip::ClipPolygon::mapped_rect(inverse, visible)
        .map(|polygon| polygon.bounds())
        .or_else(|| corners_mapped(inverse, visible))
    else {
        return OutputDemand::Empty;
    };
    if !crate::geometry::is_finite(back) {
        return OutputDemand::Unbounded;
    }
    let live_warp = composite.warp.is_live();
    let [bx0, by0, bx1, by1] = if live_warp {
        let warp_frame = composite.warp_frame(source_bounds);
        match composite.warp.inverse_demand_bounds(warp_frame, back) {
            crate::warp::InverseDemand::Empty => return OutputDemand::Empty,
            crate::warp::InverseDemand::Unbounded => return OutputDemand::Unbounded,
            crate::warp::InverseDemand::Bounds(bounds) => bounds,
        }
    } else {
        [
            f64::from(back.x),
            f64::from(back.y),
            f64::from(back.x) + f64::from(back.width),
            f64::from(back.y) + f64::from(back.height),
        ]
    };
    let s = f64::from(scale);
    let x0_raw = (bx0 - f64::from(source_bounds.x)) * s;
    let y0_raw = (by0 - f64::from(source_bounds.y)) * s;
    let x1_raw = (bx1 - f64::from(source_bounds.x)) * s;
    let y1_raw = (by1 - f64::from(source_bounds.y)) * s;
    let exact_grid = !live_warp
        && inverse == Homography::IDENTITY
        && x0_raw.fract() == 0.0
        && y0_raw.fract() == 0.0
        && x1_raw.fract() == 0.0
        && y1_raw.fract() == 0.0;
    let pad = if live_warp {
        2.0
    } else if exact_grid {
        0.0
    } else {
        1.0
    };
    let x0 = x0_raw.floor() - pad;
    let y0 = y0_raw.floor() - pad;
    let x1 = x1_raw.ceil() + pad;
    let y1 = y1_raw.ceil() + pad;
    let clamp_i64 = |v: f64| {
        if v <= i64::MIN as f64 {
            i64::MIN
        } else if v >= i64::MAX as f64 {
            i64::MAX
        } else {
            v as i64
        }
    };
    let rect = TexelRect::new(clamp_i64(x0), clamp_i64(y0), clamp_i64(x1), clamp_i64(y1));
    if rect.is_empty() {
        OutputDemand::Empty
    } else {
        OutputDemand::Rect(rect)
    }
}

/// What a group must record again: nothing, some regions of its layout
/// space, or everything.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) enum Damage {
    #[default]
    None,
    Regions(Vec<Rectangle>),
    Whole,
}

impl Damage {
    pub(super) fn add(&mut self, footprint: &Damage) {
        match (&mut *self, footprint) {
            (Damage::Whole, _) | (_, Damage::None) => {}
            (_, Damage::Whole) => *self = Damage::Whole,
            (Damage::None, Damage::Regions(regions)) => *self = Damage::Regions(regions.clone()),
            (Damage::Regions(mine), Damage::Regions(regions)) => mine.extend(regions),
        }
    }

    pub(super) fn meets(&self, rect: Rectangle) -> bool {
        match self {
            Damage::None => false,
            Damage::Whole => true,
            Damage::Regions(regions) => regions
                .iter()
                .any(|region| region.intersection(&rect).is_some()),
        }
    }
}

/// What a group last accounted for one member: the footprint its subtree
/// may cover in the group's layout space, where and how it is placed
/// ([`placement`]), and its subtree's records nobody was told of.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MemberState {
    pub(super) footprint: Damage,
    pub(super) placement: u64,
    pub(super) untold: u64,
}

/// What `node`'s members changed since it last drew, in its layout space.
/// Each member is accounted for on its own before anything is combined:
/// the regions it told; where it changed with nothing told for it (an
/// untold record anywhere in its subtree, or "everything" told), or moved,
/// grew or shrank, its whole old and new footprints; a member that joins
/// or leaves, its footprint.
pub(super) fn member_damage(node: &Node, picture: &Picture) -> Damage {
    let told = std::mem::take(&mut *node.damage_state.member_told.borrow_mut());
    let mut states = node.damage_state.member_states.borrow_mut();
    let members = node.members.borrow();
    let mut damage = Damage::None;
    let mut seen = std::collections::HashSet::new();
    for member in members.iter() {
        let at = member.id;
        let _ = seen.insert(at);
        let to_member = then(
            picture.perspective,
            matrix_of(member.attachment.get().relative),
        );
        let now = MemberState {
            footprint: clipped(
                footprint(member, to_member),
                member.attachment.get().clip,
                Matrix3d::IDENTITY,
            ),
            placement: placement(member),
            untold: untold(member),
        };
        match states.get(&at) {
            None => damage.add(&now.footprint),
            Some(before) => {
                let both = |damage: &mut Damage| {
                    damage.add(&before.footprint);
                    damage.add(&now.footprint);
                };
                if *before != now {
                    both(&mut damage);
                }
                match told.get(&at) {
                    Some(Some(regions)) => damage.add(&Damage::Regions(regions.clone())),
                    Some(None) => both(&mut damage),
                    None => {}
                }
            }
        }
        let _ = states.insert(at, now);
    }
    states.retain(|at, before| {
        let kept = seen.contains(at);
        if !kept {
            damage.add(&before.footprint);
        }
        kept
    });
    damage
}

/// Records of `node`'s subtree no ancestor was told of.
pub(super) fn untold(node: &Node) -> u64 {
    node.members
        .borrow()
        .iter()
        .fold(node.damage_state.untold.get(), |sum, member| {
            sum.wrapping_add(untold(member))
        })
}

/// What `node`'s subtree may cover where `to_current` carries its layout
/// space (as `render` draws it): each texture's extent grown by its reach
/// ([`Node::reach`]) and carried, its members' likewise, as bounds cut at
/// the eye's plane. Everything when a map is not finite, under a warp, or
/// in a 3D rendering context.
pub(super) fn footprint(node: &Node, to_current: Matrix3d) -> Damage {
    covered(node, to_current, true, false)
}

/// What `node`'s subtree draws where `to_current` carries its layout space:
/// [`footprint`] without the reach a change spreads by (`grow` off).
///
/// `bound`: the bounds of what it draws, even in a 3D rendering context or
/// under a warp, where a change counts as everything. A context's planes
/// are each drawn under its own map, the one carried here, and only
/// ordered and cut against each other — never moved; a warp never leaves
/// its rectangle (`warp.rs`, `the_map_never_leaves_the_source_rectangle`).
/// So the union of those maps' bounds holds all of it.
pub(super) fn covered(node: &Node, to_current: Matrix3d, grow: bool, bound: bool) -> Damage {
    let Some(picture) = node.picture.get() else {
        return Damage::None;
    };
    if picture.hidden {
        return Damage::None;
    }
    if !bound && (picture.preserves || picture.composite.warp.is_live()) {
        return Damage::Whole;
    }
    let mut covered = Damage::None;
    let map = to_current * picture.composite.transform.to_matrix();
    let finite = |values: &[f32]| values.iter().all(|value| value.is_finite());
    if !finite(&map.to_array()) {
        return Damage::Whole;
    }
    if !picture.effects.filter.is_identity() || picture.effects.has_text_shadow() {
        return filtered_covered(node, &picture, map, grow, bound);
    }
    let base = picture.effects.painted_bounds(
        picture.geometry.content_bounds,
        picture.geometry.cache_bounds,
    );
    let extent = if grow {
        base.expand(node.reach())
    } else {
        base
    };
    if let Some(shown) = ClipPolygon::mapped_rect(map.flatten(), extent) {
        let bounds = shown.bounds();
        if !finite(&[bounds.x, bounds.y, bounds.width, bounds.height]) {
            return Damage::Whole;
        }
        covered.add(&Damage::Regions(vec![bounds]));
    }
    let carried = to_current * picture.children;
    for member in node.members.borrow().iter() {
        let attachment = member.attachment.get();
        let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
        covered.add(&clipped(
            self::covered(member, to_member, grow, bound),
            attachment.clip,
            carried,
        ));
        if covered == Damage::Whole {
            break;
        }
    }
    covered
}

/// [`covered`] for a layer drawn through a CSS filter: what it and its
/// members cover in its own layout space (as its picture holds them),
/// grown by the filter's extent — every blur's and shadow's reach — and
/// carried by `map`, its composite's map into the current space.
pub(super) fn filtered_covered(
    node: &Node,
    picture: &Picture,
    map: Matrix3d,
    grow: bool,
    bound: bool,
) -> Damage {
    let base = picture.effects.pre_filter_painted_bounds(
        picture.geometry.content_bounds,
        picture.geometry.cache_bounds,
    );
    let extent = if grow {
        base.expand(node.reach())
    } else {
        base
    };
    let mut local = Damage::Regions(vec![extent]);
    for member in node.members.borrow().iter() {
        let attachment = member.attachment.get();
        let to_member = then(picture.perspective, matrix_of(attachment.relative));
        local.add(&clipped(
            covered(member, to_member, grow, bound),
            attachment.clip,
            Matrix3d::IDENTITY,
        ));
    }
    let Damage::Regions(regions) = local else {
        return local;
    };
    let scale = picture.geometry.texture_scale;
    let mut out = Damage::None;
    for region in regions {
        let grown = crate::effect::extent_with_text_shadows(
            &picture.effects.text_shadow,
            &picture.effects.filter,
            region,
            scale,
        );
        if let Some(shown) = ClipPolygon::mapped_rect(map.flatten(), grown) {
            let bounds = shown.bounds();
            if ![bounds.x, bounds.y, bounds.width, bounds.height]
                .iter()
                .all(|v| v.is_finite())
            {
                return Damage::Whole;
            }
            out.add(&Damage::Regions(vec![bounds]));
        }
    }
    out
}

/// `covered` cut to an explicit clip of a member (its attachment's, in the
/// parent's layout space) carried by `carried`, as `render_members` cuts it.
pub(super) fn clipped(covered: Damage, clip: Option<Rectangle>, carried: Matrix3d) -> Damage {
    let Some(clip) = clip else {
        return covered;
    };
    let Some(clip) = ClipPolygon::mapped_rect(carried.flatten(), clip).map(|clip| clip.bounds())
    else {
        return Damage::None;
    };
    match covered {
        Damage::None => Damage::None,
        Damage::Whole => Damage::Regions(vec![clip]),
        Damage::Regions(regions) => {
            let cut: Vec<Rectangle> = regions
                .iter()
                .filter_map(|region| region.intersection(&clip))
                .collect();
            if cut.is_empty() {
                Damage::None
            } else {
                Damage::Regions(cut)
            }
        }
    }
}

/// Where and how `node` and its members, recursively, are placed and drawn
/// — everything of their pictures but what their textures hold, which
/// reaches a surface as damage (see `surface_tiles`).
pub(super) fn placement(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let picture = node.picture.get();
    hash_opt_picture(picture.as_ref(), &mut hasher);
    hash_attachment(node.attachment.get(), &mut hasher);
    (node.lifecycle_state.strategy.get() as u8).hash(&mut hasher);
    let mut stack: Vec<Rc<Node>> = node.members.borrow().iter().rev().cloned().collect();
    while let Some(member) = stack.pop() {
        member.id.hash(&mut hasher);
        let picture = member.picture.get();
        hash_opt_picture(picture.as_ref(), &mut hasher);
        hash_attachment(member.attachment.get(), &mut hasher);
        (member.lifecycle_state.strategy.get() as u8).hash(&mut hasher);
        let members = member.members.borrow();
        stack.extend(members.iter().rev().cloned());
    }
    hasher.finish()
}

#[cfg(test)]
mod scene_graph_invariants_tests {
    use super::*;
    use crate::filter::FilterQuality;
    use crate::geometry::CompositeGeometry;
    use crate::node::frame::{capturing, frame};
    use crate::node::snapshot::with_capturing;
    use crate::node::{
        ContextSource, SnapshotStore, TiledSource, VisualEffects, closing_sources,
        glass_registrations, with_plan_scale, with_store_runtime_mut,
    };
    use iced_animate::transform::scene::BackfaceVisibility;

    #[test]
    fn panic_inside_as_last_drawn_restores_picture_version_and_members() {
        let parent = Node::new(TextureCache::new());
        let kept_member = Node::new(TextureCache::new());
        let removed_member = Node::new(TextureCache::new());

        let old_pic = Picture {
            layout_origin: Point::new(1.0, 2.0),
            geometry: CompositeGeometry {
                physical: Size::new(10, 10),
                texture_scale: 1.0,
                cache_bounds: Rectangle::with_size(Size::new(10.0, 10.0)),
                content_bounds: Rectangle::with_size(Size::new(10.0, 10.0)),
                inset_x: 0.0,
                inset_y: 0.0,
            },
            content: Rectangle::with_size(Size::new(10.0, 10.0)),
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped: false,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects: VisualEffects::default(),
        };
        let mut new_pic = old_pic.clone();
        new_pic.layout_origin = Point::new(99.0, 88.0);

        parent.set_picture(Some(&old_pic), 1);
        *parent.members.borrow_mut() = vec![Rc::clone(&kept_member), Rc::clone(&removed_member)];
        parent.remove_member(&removed_member);
        parent.set_picture(Some(&new_pic), 2);
        let version_before = parent.damage_state.version.get();
        let content_version_before = parent.damage_state.content_version.get();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            as_last_drawn(&parent, 2, || {
                assert_eq!(
                    parent.picture.get().unwrap().layout_origin,
                    Point::new(1.0, 2.0)
                );
                assert_eq!(parent.members.borrow().len(), 2);
                panic!("unwind during as_last_drawn");
            });
        }));
        assert!(result.is_err());

        assert_eq!(
            parent.picture.get().unwrap().layout_origin,
            Point::new(99.0, 88.0),
            "picture must be restored on unwind"
        );
        assert_eq!(parent.damage_state.version.get(), version_before);
        assert_eq!(
            parent.damage_state.content_version.get(),
            content_version_before
        );
        assert_eq!(
            parent.members.borrow().len(),
            1,
            "members must be restored on unwind"
        );
        assert_eq!(parent.members.borrow()[0].id, kept_member.id);
    }

    #[test]
    fn panic_inside_capturing_and_plan_scale_restores_tls() {
        assert_eq!(capturing(), 0);
        let res = std::panic::catch_unwind(|| {
            with_capturing(|| {
                assert_eq!(capturing(), 1);
                panic!("unwind during capturing");
            });
        });
        assert!(res.is_err());
        assert_eq!(capturing(), 0);

        assert_eq!(frame(|frame| frame.plan_scale.get()), None);
        let res = std::panic::catch_unwind(|| {
            with_plan_scale(2.5, || {
                assert_eq!(frame(|frame| frame.plan_scale.get()), Some(2.5));
                with_plan_scale(4.0, || {
                    assert_eq!(frame(|frame| frame.plan_scale.get()), Some(4.0));
                    panic!("unwind during nested plan_scale");
                });
            });
        });
        assert!(res.is_err());
        assert_eq!(frame(|frame| frame.plan_scale.get()), None);
    }

    #[test]
    fn deep_node_tree_version_walks_are_iterative_and_safe() {
        let root = Node::new(TextureCache::new());
        let mut cursor = Rc::clone(&root);
        for _ in 0..4_000 {
            let child = Node::new(TextureCache::new());
            child.changed();
            cursor.members.borrow_mut().push(Rc::clone(&child));
            cursor = child;
        }
        let v1 = root.total_version();
        let p1 = root.picture_version();
        let f1 = root.filtered_version();
        cursor.changed();
        assert_ne!(root.total_version(), v1);
        assert_ne!(root.picture_version(), p1);
        assert_ne!(root.filtered_version(), f1);
    }

    fn note(store: &SnapshotStore, cache: &TextureCache, node: &Rc<Node>) {
        with_store_runtime_mut(store, |runtime| {
            let _ = runtime.layers.insert(
                cache.id(),
                TiledSource {
                    node: Rc::downgrade(node),
                    node_id: node.id,
                    to_device: Homography::IDENTITY,
                    space: None,
                    frame: 1,
                    device_scale: 1.0,
                },
            );
        });
    }

    /// A layer that leaves the tree is forgotten at its store's next
    /// boundary (kept until then: a reader that first appears in the same
    /// rebuild takes it as last drawn): a list whose rows come and go keeps
    /// no noting per row ever drawn.
    #[test]
    fn a_layer_leaving_the_tree_is_forgotten() {
        let store = SnapshotStore::new();
        let caches: Vec<TextureCache> = (0..16).map(|_| TextureCache::new()).collect();
        for cache in &caches {
            let node = Node::new(cache.clone());
            note(&store, cache, &node);
            crate::node::runtime::left_tree(&node);
        }
        // Exact: the boundary lets every one of them go.
        crate::node::runtime::release_closing(store.id());
        assert_eq!(glass_registrations(store.id()), 0);
    }

    /// A layer not drawn in surface tiles never takes what its members
    /// told; members that came, changed and went leave no entry behind
    /// past a small multiple of the members it has.
    #[test]
    fn what_departed_members_told_is_let_go() {
        let parent = Node::new(TextureCache::new());
        let kept = Node::new(TextureCache::new());
        parent.members.borrow_mut().push(Rc::clone(&kept));
        for _ in 0..1000 {
            let passing = Node::new(TextureCache::new());
            parent.tell(
                &passing,
                Some(vec![Rectangle::new(Point::ORIGIN, Size::UNIT)]),
            );
            parent.tell(&kept, None);
        }
        let told = parent.damage_state.member_told.borrow();
        assert!(told.len() <= 2 + 8 + 1, "{} entries", told.len());
        assert!(told.contains_key(&kept.id));
    }

    /// A noting whose node was dropped without leaving through `left_tree`
    /// goes at the next boundary.
    #[test]
    fn a_dead_noting_goes_at_the_boundary() {
        let store = SnapshotStore::new();
        let cache = TextureCache::new();
        let node = Node::new(cache.clone());
        note(&store, &cache, &node);
        drop(node);
        assert_eq!(glass_registrations(store.id()), 1);
        crate::node::runtime::release_closing(store.id());
        assert_eq!(glass_registrations(store.id()), 0);
    }

    #[test]
    fn dropping_snapshot_store_immediately_frees_runtime_registries() {
        let store = SnapshotStore::new();
        let store_id = store.id();
        let cache = TextureCache::new();
        let node = Node::new(cache.clone());
        let ctx_cache = TextureCache::new();
        let ctx_node = Node::new(ctx_cache.clone());

        with_store_runtime_mut(&store, |runtime| {
            let _ = runtime.layers.insert(
                cache.id(),
                TiledSource {
                    node: Rc::downgrade(&node),
                    node_id: node.id,
                    to_device: Homography::IDENTITY,
                    space: None,
                    frame: 1,
                    device_scale: 1.0,
                },
            );
            let _ = runtime.contexts.insert(
                ctx_cache.id(),
                ContextSource {
                    node: Rc::downgrade(&ctx_node),
                    node_id: ctx_node.id,
                },
            );
            let _ = runtime.closing.insert(cache.id(), Rc::clone(&node));
        });
        assert!(store.note_foreign_seen(cache.id()));
        assert!(!store.note_foreign_seen(cache.id()));
        assert_eq!(glass_registrations(store_id), 2);
        assert_eq!(closing_sources(store_id), 1);
        assert_eq!(Rc::strong_count(&node), 2);

        drop(store);

        assert_eq!(glass_registrations(store_id), 0);
        assert_eq!(closing_sources(store_id), 0);
        assert_eq!(
            Rc::strong_count(&node),
            1,
            "dropping SnapshotStore must release strong closing Rc<Node> immediately"
        );
    }

    #[test]
    fn s10_ink_overflow_is_not_double_counted_in_overflowing_and_covered() {
        use crate::geometry::composite_geometry_with_overflow;
        use crate::node::picture::{InkOutset, Picture, VisualEffects};
        use crate::record::Composite;
        use iced_animate::transform::scene::BackfaceVisibility;
        use iced_core::{Padding, Point, Size};

        let node = Node::new(TextureCache::new());
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let overflow = Padding::new(100.0);
        let geometry = composite_geometry_with_overflow(2, overflow, bounds, 1.0, 1.0, None);
        let pic = Picture {
            layout_origin: bounds.position(),
            geometry,
            content: geometry.content_bounds,
            crop: None,
            composite: Composite::new(crate::filter::FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped: false,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects: VisualEffects {
                ink_overflow: InkOutset::from_padding(overflow),
                ..VisualEffects::default()
            },
        };
        node.picture.set(Some(pic.clone()));

        let ov = crate::node::render::overflowing(&node, &pic);
        assert!(
            ov.width <= 410.0 && ov.height <= 410.0,
            "overflowing double-counted ink_overflow: got {ov:?} (expected ~404x404)"
        );

        let Damage::Regions(regions) = covered(&node, Matrix3d::IDENTITY, false, true) else {
            panic!("expected finite covered regions");
        };
        assert_eq!(regions.len(), 1);
        assert!(
            regions[0].width <= 410.0 && regions[0].height <= 410.0,
            "covered double-counted ink_overflow: got {:?} (expected ~404x404)",
            regions[0]
        );

        // S11: `elements_of` expands `plane_rect` for source shadows without
        // double-counting `ink_overflow`.
        let shadow_pic = Picture {
            effects: VisualEffects {
                ink_overflow: InkOutset::from_padding(overflow),
                box_shadow: iced_animate::shadow::BoxShadowList::from(
                    iced_animate::shadow::BoxShadow::new(
                        iced_core::Vector::new(150.0, 0.0),
                        iced_core::Color::BLACK,
                    ),
                ),
                text_shadow: iced_animate::shadow::TextShadowList::from(
                    iced_animate::shadow::TextShadow::new(
                        iced_core::Vector::new(0.0, 40.0),
                        iced_core::Color::BLACK,
                    ),
                ),
                ..VisualEffects::default()
            },
            ..pic
        };
        node.picture.set(Some(shadow_pic.clone()));
        let elems = crate::node::snapshot::elements_of(&node, &shadow_pic, Matrix3d::IDENTITY);
        // Box shadow at +150 reaches x = 200 + 150 + 1 = 351 (beyond cache_bounds right ~302).
        assert!(
            elems.plane_rect.x + elems.plane_rect.width >= 350.0,
            "elements_of plane_rect must cover outer box_shadow: {:?}",
            elems.plane_rect
        );
        // Text shadow at +40 extends cache_bounds bottom (~302) to ~343.
        assert!(
            elems.plane_rect.y + elems.plane_rect.height >= 340.0,
            "elements_of plane_rect must cover text_shadow: {:?}",
            elems.plane_rect
        );
        // Left edge has no shadow reaching past ink_overflow (~-102 - reach), so not double-counted (~-202).
        assert!(
            elems.plane_rect.x > -120.0,
            "elements_of plane_rect must not double-count ink_overflow on left: {:?}",
            elems.plane_rect
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn s12_shadow_cache_releases_software_rasters_on_eviction_and_removal() {
        use crate::geometry::composite_geometry;
        use crate::node::picture::{Picture, VisualEffects};
        use crate::record::{Composite, TextureRenderer as _};
        use crate::shadow_paint::{ShadowMode, ShadowPaint};
        use iced_animate::shadow::{BoxShadow, BoxShadowList};
        use iced_animate::transform::scene::BackfaceVisibility;
        use iced_core::{Color, Point, Size, Vector};

        let mut renderer = crate::testing::headless_tiny_skia();
        let target = crate::FrameTarget::new(Size::new(64, 64), 1.0).expect("target");
        let node = Node::new(TextureCache::new());
        let rect = Rectangle::new(Point::new(10.0, 10.0), Size::new(40.0, 40.0));
        let outer_shadow =
            BoxShadow::new(Vector::new(4.0, 4.0), Color::BLACK).with_blur_radius(4.0);
        let inset_shadow = BoxShadow::new(Vector::new(2.0, 2.0), Color::BLACK)
            .with_blur_radius(4.0)
            .inset();
        let outer_paint =
            ShadowPaint::new(BoxShadowList::from(outer_shadow), rect, ShadowMode::Outer);
        let inset_paint =
            ShadowPaint::new(BoxShadowList::from(inset_shadow), rect, ShadowMode::Inset);

        let populate = || {
            let od = outer_paint.device(1.0, [0.0, 0.0]).expect("outer device");
            let id = inset_paint.device(1.0, [0.0, 0.0]).expect("inset device");
            let _ = node
                .shadow_state
                .outer
                .strips(&outer_paint, od, [0, 0, 64, 64]);
            let _ = node
                .shadow_state
                .inset
                .strips(&inset_paint, id, [0, 0, 64, 64]);
            assert!(node.shadow_state.outer.raster.borrow().is_some());
            assert!(node.shadow_state.inset.raster.borrow().is_some());
        };

        // 1. Node eviction / drop (`release_single`) clears both outer and inset rasters.
        populate();
        node.release_single(&mut renderer);
        assert!(
            node.shadow_state.outer.is_empty(),
            "release_single must clear outer ShadowCache software raster"
        );
        assert!(
            node.shadow_state.inset.is_empty(),
            "release_single must clear inset ShadowCache software raster"
        );

        // 2. Dropping shadows on a live node (`release_unused`) clears only unused slots.
        let make_pic = |shadows: BoxShadowList| {
            let geometry = composite_geometry(2, rect, 1.0, 1.0, None);
            Picture {
                layout_origin: rect.position(),
                geometry,
                content: geometry.content_bounds,
                crop: None,
                composite: Composite::new(crate::filter::FilterQuality::Bilinear),
                children: Matrix3d::IDENTITY,
                perspective: None,
                preserves: false,
                grouped: false,
                backface: BackfaceVisibility::Visible,
                hidden: false,
                grown_from: None,
                effects: VisualEffects {
                    box_shadow: shadows,
                    ..VisualEffects::default()
                },
            }
        };

        populate();
        // Keep only outer shadow: release_unused should keep outer and clear inset.
        node.picture
            .set(Some(make_pic(BoxShadowList::from(outer_shadow))));
        renderer.begin_frame(target).expect("begin_frame");
        let _ = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("advance frame 1");
        node.release_unused(&mut renderer);
        assert!(
            !node.shadow_state.outer.is_empty(),
            "release_unused must retain active outer ShadowCache"
        );
        assert!(
            node.shadow_state.inset.is_empty(),
            "release_unused must clear unused inset ShadowCache"
        );

        // Now drop all shadows: release_unused must clear outer too.
        node.picture.set(Some(make_pic(BoxShadowList::none())));
        renderer.begin_frame(target).expect("begin_frame");
        let _ = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("advance frame 2");
        node.release_unused(&mut renderer);
        assert!(
            node.shadow_state.outer.is_empty(),
            "release_unused must clear outer ShadowCache when shadows are removed"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn mask_state_evicted_on_release_single_and_release_unused() {
        use crate::Renderer;
        use crate::geometry::composite_geometry;
        use crate::mask::MaskHandle;
        use crate::node::picture::{Picture, VisualEffects};
        use crate::record::{Composite, InternalRenderer as _, TextureRenderer as _};
        use iced_animate::compositing::clip_path::{ClipPath, ShapeRadius};
        use iced_animate::transform::scene::BackfaceVisibility;
        use iced_core::{Color, Point, Size};

        let mut renderer = crate::testing::headless_tiny_skia();
        let target = crate::FrameTarget::new(Size::new(64, 64), 1.0).expect("target");
        let rect = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
        let node = Node::new(TextureCache::new());

        let populate = |renderer: &mut Renderer| -> (MaskHandle, MaskHandle) {
            let whole = MaskHandle::new();
            let chunk = MaskHandle::new();
            renderer.upload_alpha_mask(&whole, Size::new(8, 8), vec![255_u8; 64]);
            renderer.upload_alpha_mask(&chunk, Size::new(4, 4), vec![64_u8; 16]);
            *node.mask_state.whole.borrow_mut() = whole.clone();
            node.mask_state.whole_stamp.set(Some(1));
            node.mask_state
                .chunks
                .borrow_mut()
                .insert([0, 0, 4, 4], (chunk.clone(), 3));
            (whole, chunk)
        };

        // 1. `release_single` drops handles so the backend prunes them on the
        //    next `begin_frame`.
        let (whole, chunk) = populate(&mut renderer);
        assert!(renderer.holds_alpha_mask(&whole));
        assert!(renderer.holds_alpha_mask(&chunk));

        let whole_id = whole.id();
        let chunk_id = chunk.id();
        drop((whole, chunk));

        node.release_single(&mut renderer);
        assert!(node.mask_state.whole_stamp.get().is_none());
        assert!(node.mask_state.chunks.borrow().is_empty());
        assert_ne!(node.mask_state.whole.borrow().id(), whole_id);
        let _ = chunk_id;

        // 2. `release_unused` retains mask_state while clip_path is active,
        //    and clears it once clip_path & mask are both removed.
        let make_pic = |clip_path: ClipPath| {
            let geometry = composite_geometry(3, rect, 1.0, 1.0, None);
            Picture {
                layout_origin: rect.position(),
                geometry,
                content: geometry.content_bounds,
                crop: None,
                composite: Composite::new(crate::filter::FilterQuality::Bilinear),
                children: Matrix3d::IDENTITY,
                perspective: None,
                preserves: false,
                grouped: false,
                backface: BackfaceVisibility::Visible,
                hidden: false,
                grown_from: None,
                effects: VisualEffects {
                    clip_path,
                    ..VisualEffects::default()
                },
            }
        };

        let (whole, chunk) = populate(&mut renderer);
        let active_clip = ClipPath::circle(
            ShapeRadius::px(20.0),
            iced_animate::compositing::Position::center(),
        );
        node.picture.set(Some(make_pic(active_clip)));
        renderer.begin_frame(target).expect("begin_frame");
        let _ = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("advance frame 1");
        node.release_unused(&mut renderer);
        assert_eq!(node.mask_state.whole_stamp.get(), Some(1));
        assert_eq!(node.mask_state.chunks.borrow().len(), 1);
        assert!(renderer.holds_alpha_mask(&whole));
        assert!(renderer.holds_alpha_mask(&chunk));

        // Now remove clip_path: `release_unused` must clear `mask_state`, and
        // after dropping our test clones, `begin_frame` prunes them in the store.
        let whole_old = whole.id();
        drop((whole, chunk));

        node.picture.set(Some(make_pic(ClipPath::none())));
        renderer.begin_frame(target).expect("begin_frame");
        let _ = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("advance frame 2");
        node.release_unused(&mut renderer);
        assert!(node.mask_state.whole_stamp.get().is_none());
        assert!(node.mask_state.chunks.borrow().is_empty());
        assert_ne!(node.mask_state.whole.borrow().id(), whole_old);
    }
}

#[cfg(test)]
mod stamp_version_linearity_tests {
    use super::*;
    use crate::effect::Backdrop;
    use crate::filter::FilterQuality;
    use crate::geometry::CompositeGeometry;
    use crate::node::render::surface_stamp;
    use crate::node::snapshot::{Held, Snapshot, SnapshotContent, snapshot_inputs};
    use crate::node::{
        DemandRegion, SnapshotStore, TiledSource, VisualEffects, lock, with_store_runtime_mut,
    };
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::transform::scene::BackfaceVisibility;
    use iced_animate::values::Length;

    fn make_picture(bounds: Rectangle, effects: VisualEffects, grouped: bool) -> Picture {
        Picture {
            layout_origin: bounds.position(),
            geometry: CompositeGeometry {
                physical: Size::new(bounds.width.max(1.0) as u32, bounds.height.max(1.0) as u32),
                texture_scale: 1.0,
                cache_bounds: bounds,
                content_bounds: bounds,
                inset_x: 0.0,
                inset_y: 0.0,
            },
            content: bounds,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects,
        }
    }

    fn root_glass_picture(bounds: Rectangle) -> Picture {
        let effects = VisualEffects {
            backdrop: Some((
                FilterList::from(Filter::Blur(Length::px(6.0))),
                Backdrop::root().into(),
            )),
            ..VisualEffects::default()
        };
        make_picture(bounds, effects, true)
    }

    fn named_glass_picture(bounds: Rectangle, source: &TextureCache) -> Picture {
        let effects = VisualEffects {
            backdrop: Some((
                FilterList::from(Filter::Blur(Length::px(6.0))),
                Backdrop::of(source.clone()).into(),
            )),
            ..VisualEffects::default()
        };
        make_picture(bounds, effects, true)
    }

    fn attach_child(parent: &Rc<Node>, child: &Rc<Node>) {
        *child.parent.borrow_mut() = Rc::downgrade(parent);
        parent.members.borrow_mut().push(Rc::clone(child));
    }

    fn register_layer(store: &SnapshotStore, cache: &TextureCache, node: &Rc<Node>) {
        with_store_runtime_mut(store, |runtime| {
            let _ = runtime.layers.insert(
                cache.id(),
                TiledSource {
                    node: Rc::downgrade(node),
                    node_id: node.id,
                    to_device: Homography::IDENTITY,
                    space: None,
                    device_scale: 1.0,
                    frame: 1,
                },
            );
        });
    }

    #[test]
    fn thirty_sibling_root_glass_panes_are_linear_under_backdrop_root_and_non_root_groups() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        for is_backdrop_root_group in [true, false] {
            let store = SnapshotStore::new();

            // Outer ancestor with an earlier sibling so non-backdrop-root
            // groups genuinely exercise `prefix_stamp(parent)`.
            let outer = Node::new(TextureCache::new());
            outer.set_picture(
                Some(&make_picture(bounds, VisualEffects::default(), false)),
                1,
            );
            let outer_sibling = Node::new(TextureCache::new());
            outer_sibling.set_picture(
                Some(&make_picture(bounds, VisualEffects::default(), false)),
                1,
            );
            attach_child(&outer, &outer_sibling);

            let parent_cache = TextureCache::new();
            let parent = Node::new(parent_cache.clone());
            let mut parent_effects = VisualEffects::default();
            if is_backdrop_root_group {
                parent_effects.opacity = 0.95;
            }
            let parent_pic = make_picture(bounds, parent_effects, is_backdrop_root_group);
            parent.set_picture(Some(&parent_pic), 1);
            attach_child(&outer, &parent);
            register_layer(&store, &parent_cache, &parent);

            let mut panes = Vec::with_capacity(30);
            for _ in 0..30 {
                let pane = Node::new(TextureCache::new());
                pane.set_picture(Some(&root_glass_picture(bounds)), 1);
                attach_child(&parent, &pane);
                panes.push(pane);
            }

            // Before the O(2^N) -> O(N) fix, 30 sibling `Backdrop::root()` panes
            // triggered ~2^30 recursive calls; now every stamp and version runs
            // in linear time.
            let started = std::time::Instant::now();
            let total = parent.total_version();
            let filtered = parent.filtered_version();
            let picture = parent.picture_version();
            let last_prefix = prefix_stamp(panes.last().expect("30 panes"));
            let surface = surface_stamp(&parent, &parent_pic, bounds, bounds, &|_| 0);
            let inputs = snapshot_inputs(&parent_cache, store.id);
            let elapsed = started.elapsed();

            assert!(inputs.is_some());
            assert_ne!(total, 0);
            assert_ne!(filtered, 0);
            assert_ne!(picture, 0);
            assert_ne!(last_prefix, 0);
            assert_ne!(surface, 0);
            assert!(
                elapsed < std::time::Duration::from_secs(2),
                "30 sibling root glass panes (backdrop_root={is_backdrop_root_group}) took {elapsed:?}"
            );
        }
    }

    #[test]
    fn preceding_sibling_content_version_and_region_invalidation_invalidate_later_root_glass() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let group = Node::new(TextureCache::new());
        let group_effects = VisualEffects {
            opacity: 0.95,
            ..VisualEffects::default()
        };
        let group_pic = make_picture(bounds, group_effects, true);
        group.set_picture(Some(&group_pic), 1);

        let first = Node::new(TextureCache::new());
        first.set_picture(
            Some(&make_picture(bounds, VisualEffects::default(), false)),
            1,
        );
        let glass = Node::new(TextureCache::new());
        glass.set_picture(Some(&root_glass_picture(bounds)), 1);
        let trailing = Node::new(TextureCache::new());
        trailing.set_picture(
            Some(&make_picture(bounds, VisualEffects::default(), false)),
            1,
        );

        attach_child(&group, &first);
        attach_child(&group, &glass);
        attach_child(&group, &trailing);

        // (a) Preceding sibling content version edit invalidates later glass pane
        // `prefix_stamp`, group `filtered_version`, and `surface_stamp`.
        let prefix_before = prefix_stamp(&glass);
        let filtered_before = group.filtered_version();
        let total_before = group.total_version();
        let picture_before = group.picture_version();
        let surface_before = surface_stamp(&group, &group_pic, bounds, bounds, &|_| 0);

        first.changed();

        assert_ne!(prefix_stamp(&glass), prefix_before);
        assert_ne!(group.filtered_version(), filtered_before);
        assert_ne!(group.total_version(), total_before);
        assert_ne!(group.picture_version(), picture_before);
        assert_ne!(
            surface_stamp(&group, &group_pic, bounds, bounds, &|_| 0),
            surface_before
        );

        // (b) Preceding sibling region invalidation (`own.record_count()` bump
        // without bumping `damage_state.version`) invalidates later glass pane
        // `prefix_stamp`, group `filtered_version`, and `surface_stamp`.
        let version_before = first.damage_state.version.get();
        let prefix_before = prefix_stamp(&glass);
        let filtered_before = group.filtered_version();
        let total_before = group.total_version();
        let picture_before = group.picture_version();
        let surface_before = surface_stamp(&group, &group_pic, bounds, bounds, &|_| 0);

        first.own.borrow().note_record();
        assert_eq!(first.damage_state.version.get(), version_before);

        assert_ne!(prefix_stamp(&glass), prefix_before);
        assert_ne!(group.filtered_version(), filtered_before);
        assert_ne!(group.total_version(), total_before);
        assert_ne!(group.picture_version(), picture_before);
        assert_ne!(
            surface_stamp(&group, &group_pic, bounds, bounds, &|_| 0),
            surface_before
        );

        // (d) Trailing sibling edit does NOT change earlier glass pane's `prefix_stamp`.
        let prefix_before = prefix_stamp(&glass);
        trailing.changed();
        trailing.own.borrow().note_record();
        assert_eq!(prefix_stamp(&glass), prefix_before);
    }

    #[test]
    fn preceding_named_backdrop_snapshot_change_propagates_to_later_root_glass() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let store = SnapshotStore::new();
        let named_source = TextureCache::new();
        let published_tex = TextureCache::new();

        {
            let mut registry = lock(&store.registry);
            let mut snap = Snapshot::new(&named_source, 1);
            snap.published = vec![published_tex.clone()];
            snap.holds = Some(Held {
                extent: bounds,
                layout_origin: Point::ORIGIN,
                scale: 1.0,
                window_scale: 1.0,
                parts: Vec::new(),
                to_root: Homography::IDENTITY,
                stamp: 1,
                content: SnapshotContent::Texture {
                    id: named_source.id(),
                    generation: 1,
                    records: 1,
                    size: Size::new(100, 100),
                },
                placed: true,
                source_frame: 1,
                incomplete_tiles: false,
            });
            let _ = registry.snapshots.insert(named_source.id(), snap);
        }

        let group = Node::new(TextureCache::new());
        let group_effects = VisualEffects {
            opacity: 0.95,
            ..VisualEffects::default()
        };
        let group_pic = make_picture(bounds, group_effects, true);
        group.set_picture(Some(&group_pic), 1);

        let named_glass = Node::new(TextureCache::new());
        named_glass.set_picture(Some(&named_glass_picture(bounds, &named_source)), 1);
        *named_glass.glass_state.backdrop_history.borrow_mut() = Some(Reader {
            store: std::sync::Arc::downgrade(&store.registry),
            source: named_source.id(),
            feedback: false,
            last_demand: DemandRegion::Whole,
        });

        let root_glass = Node::new(TextureCache::new());
        root_glass.set_picture(Some(&root_glass_picture(bounds)), 1);

        attach_child(&group, &named_glass);
        attach_child(&group, &root_glass);

        let root_prefix_before = prefix_stamp(&root_glass);
        let filtered_before = group.filtered_version();
        let surface_before = surface_stamp(&group, &group_pic, bounds, bounds, &|_| 0);

        // Bump the published snapshot texture record count without touching
        // `named_glass.damage_state.version`: the change must propagate to the
        // later `Root` glass pane.
        published_tex.note_record();

        assert_ne!(prefix_stamp(&root_glass), root_prefix_before);
        assert_ne!(group.filtered_version(), filtered_before);
        assert_ne!(
            surface_stamp(&group, &group_pic, bounds, bounds, &|_| 0),
            surface_before
        );
    }

    #[test]
    fn named_glass_backdrop_stamp_ignores_unrelated_sibling_changes() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let named_source = TextureCache::new();

        let group = Node::new(TextureCache::new());
        group.set_picture(
            Some(&make_picture(bounds, VisualEffects::default(), false)),
            1,
        );

        let leading = Node::new(TextureCache::new());
        leading.set_picture(
            Some(&make_picture(bounds, VisualEffects::default(), false)),
            1,
        );
        let named_glass = Node::new(TextureCache::new());
        named_glass.set_picture(Some(&named_glass_picture(bounds, &named_source)), 1);
        let trailing = Node::new(TextureCache::new());
        trailing.set_picture(
            Some(&make_picture(bounds, VisualEffects::default(), false)),
            1,
        );

        attach_child(&group, &leading);
        attach_child(&group, &named_glass);
        attach_child(&group, &trailing);

        let stamp_before = backdrop_stamp(&named_glass);

        // Editing unrelated leading or trailing siblings must NOT spuriously
        // invalidate a `Named` glass pane's `backdrop_stamp`.
        leading.changed();
        leading.own.borrow().note_record();
        trailing.changed();
        trailing.own.borrow().note_record();
        assert_eq!(backdrop_stamp(&named_glass), stamp_before);

        // Changing the `Named` glass pane's own attachment placement MUST
        // change `backdrop_stamp` via `ancestor_placement_stamp`.
        named_glass.attachment.set(Attachment {
            relative: iced_core::Transformation::translate(12.0, 0.0),
            clip: None,
        });
        assert_ne!(backdrop_stamp(&named_glass), stamp_before);
    }

    #[test]
    fn surface_stamp_tracks_non_landing_preceding_sibling_before_landing_root_glass() {
        let full_bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let left_bounds = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));
        let right_bounds = Rectangle::new(Point::new(50.0, 0.0), Size::new(40.0, 40.0));
        let query_region = Rectangle::new(Point::new(45.0, 0.0), Size::new(50.0, 50.0));

        let group = Node::new(TextureCache::new());
        let group_effects = VisualEffects {
            opacity: 0.95,
            ..VisualEffects::default()
        };
        let group_pic = make_picture(full_bounds, group_effects, true);
        group.set_picture(Some(&group_pic), 1);

        let off_region_sibling = Node::new(TextureCache::new());
        off_region_sibling.set_picture(
            Some(&make_picture(left_bounds, VisualEffects::default(), false)),
            1,
        );
        let landing_root_glass = Node::new(TextureCache::new());
        landing_root_glass.set_picture(Some(&root_glass_picture(right_bounds)), 1);

        attach_child(&group, &off_region_sibling);
        attach_child(&group, &landing_root_glass);

        let stamp_before = surface_stamp(&group, &group_pic, query_region, query_region, &|_| 0);
        off_region_sibling.changed();
        let stamp_after_version =
            surface_stamp(&group, &group_pic, query_region, query_region, &|_| 0);
        assert_ne!(stamp_after_version, stamp_before);

        off_region_sibling.own.borrow().note_record();
        let stamp_after_record =
            surface_stamp(&group, &group_pic, query_region, query_region, &|_| 0);
        assert_ne!(stamp_after_record, stamp_after_version);
    }
}
