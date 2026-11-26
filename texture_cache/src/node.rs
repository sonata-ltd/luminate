//! The retained compositing scene: one [`Node`] per [`Layer`], kept in its
//! tree state, holding what the layer is drawn as and which layers are its
//! members.
//!
//! Membership, the clip and translation between a layer and each member,
//! and every member's picture are stored and updated only when something
//! changes: a layer writes its [`Picture`] when it is updated or drawn, and
//! its members and their [`Attachment`]s when its own content is drawn —
//! which happens when that content changes, or when a member inside needs
//! recording. Drawing the scene reads the nodes: no widget is visited to
//! rediscover what to draw.
//!
//! [`Layer`]: crate::Layer

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use iced_animate::transform::scene::{BackfaceVisibility, Plane};
use iced_animate::transform::{Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size, Transformation, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::geometry::{CompositeGeometry, Cut};
use crate::record::{Composite, Record, TextureRenderer};
use crate::texture_cache::{TextureCache, TextureCacheId};

/// A node's [`Picture`], read and written whole as a `Cell` would be (it
/// is `Clone`, not `Copy`: its composite may carry a shared clip).
#[derive(Debug, Default)]
pub(crate) struct PictureCell(std::cell::RefCell<Option<Picture>>);

impl PictureCell {
    /// A copy of the picture.
    pub(crate) fn get(&self) -> Option<Picture> {
        self.0.borrow().clone()
    }

    /// Replaces the picture.
    pub(crate) fn set(&self, picture: Option<Picture>) {
        *self.0.borrow_mut() = picture;
    }
}

/// What a layer draws, in its parent's layout space: written by the layer
/// whenever it is updated or drawn.
#[derive(Debug, Clone)]
pub(crate) struct Picture {
    /// Where and how large its texture is.
    pub(crate) geometry: CompositeGeometry,
    /// What of the texture is shown: the content, or a morph's crop.
    pub(crate) content: Rectangle,
    /// A morph's crop, which the composite is cut to: its frame on screen.
    pub(crate) crop: Option<Rectangle>,
    /// How the texture is composited: its map (snapped, morph included),
    /// opacity, corners, warp and kernel. The map is from the layer's own
    /// layout space to its parent's.
    pub(crate) composite: Composite,
    /// The map its members are carried by: the layer's own placement,
    /// snapped as drawn, without a morph.
    pub(crate) children: Matrix3d,
    /// The perspective its members are seen through, in its layout space.
    pub(crate) perspective: Option<Matrix3d>,
    /// Whether it keeps its members in 3D.
    pub(crate) preserves: bool,
    /// Whether a grouping property makes it and its members one picture.
    pub(crate) grouped: bool,
    pub(crate) backface: BackfaceVisibility,
    /// Nothing to draw: fully transparent, or a morph with nothing showing.
    pub(crate) hidden: bool,
    /// For a group surface's grid (see `surface_picture`): the layer's own
    /// extent it was grown from to hold its members' overflow. Its corner
    /// is where the texels of every level of the surface's tiles are
    /// anchored (`anchored`), and the surface's quadtree has every level
    /// (`visible_tiles`), so that how far the members reach — to the left
    /// or the top, or anywhere — never moves a level's texels or caps the
    /// level a view gets. `None`: a layer's own grid, anchored at its
    /// corner, its levels its extent's.
    pub(crate) grown_from: Option<Rectangle>,
}

/// Where a member lies in its parent's content: the translations and the
/// clip layers of the content between the two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Attachment {
    /// From the parent's layout space to the member's.
    pub(crate) relative: Transformation,
    /// The clips between, as one rectangle in the parent's layout space.
    pub(crate) clip: Option<Rectangle>,
}

impl Default for Attachment {
    fn default() -> Self {
        Self {
            relative: Transformation::IDENTITY,
            clip: None,
        }
    }
}

/// How a node's own plane is drawn, chosen from the layer's settings and
/// size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Strategy {
    /// One recorded texture.
    #[default]
    Texture,
    /// The content drawn directly, from its display list, at the layer's
    /// place (`live_at_rest`).
    Live,
    /// Content too large for one texture: recorded, through its own
    /// drawing, into the tiles of a quadtree over what is visible, coarser
    /// where it is minified.
    Tiled,
}

/// The side of a tile, in texels: tiles of one layer sit on one texel grid,
/// so their samples agree where they meet.
pub(crate) const TILE_TEXELS: f32 = 1024.0;

/// The coarsest level a texture is halved to: a full-resolution area of
/// [`TILE_TEXELS`] (`2^10`) reduces to one texel there.
pub(crate) const MAX_LEVEL: u32 = 10;

/// The coarsest level of a tile: one tile of it covers a grid of
/// [`MAX_GRID_TEXELS`](crate::geometry::MAX_GRID_TEXELS) (`2^24`) texels a
/// side, the largest grid a layer's tiles are addressed on (`2^14` tiles a
/// side at full resolution; a longer layer addresses a window of its grid:
/// [`addressed`]), so the quadtree has one root whatever the layer's
/// extent.
pub(crate) const MAX_TILE_LEVEL: u32 = 14;

/// The levels of detail assembled from areas drawn at full resolution:
/// every texel the exact area average, in linear light, of the content's
/// full-resolution texels under it.
pub(crate) const EXACT_LEVELS: u32 = 4;

/// How many levels finer than a coarser tile (past [`EXACT_LEVELS`]) the
/// areas it is assembled from are drawn at: each of its texels the area
/// average of `4^2` texels of the content drawn there.
pub(crate) const SUPERSAMPLED_LEVELS: u32 = 2;

/// The level the areas a tile of `level` is assembled from are drawn at:
/// full resolution up to [`EXACT_LEVELS`], else [`SUPERSAMPLED_LEVELS`]
/// finer than the tile. So a coarse tile is assembled from at most
/// `(2^EXACT_LEVELS + 2)^2` areas (its gutter reaching into its
/// neighbours'), whatever its level: the work of a tile is bounded.
pub(crate) fn area_level(level: u32) -> u32 {
    if level <= EXACT_LEVELS {
        0
    } else {
        level - SUPERSAMPLED_LEVELS
    }
}

/// The texels of content recorded around each tile beyond the part it
/// draws: what a kernel reaching past a tile's edge (Catmull-Rom's two
/// texels, with margin) samples, so tiles meet without a seam.
pub(crate) const GUTTER_TEXELS: f32 = 4.0;

/// The most tiles a layer keeps at once, of its own and as many of its
/// group surface: what is visible and a tile's margin around it, at
/// whatever levels of detail fit. 64 tiles of 1024² texels at 4 bytes each:
/// 256 MiB at most.
const MAX_TILES: usize = 64;

/// A tile's place: its level of detail (0 full resolution, each level half
/// the one before) and its cell in that level's grid.
pub(crate) type TileKey = (u32, i32, i32);

/// An area's place: the level it is drawn at (see [`area_level`]) and its
/// cell of [`TILE_TEXELS`] texels of that level, from the layer's corner.
pub(crate) type AreaKey = (u32, i32, i32);

/// A tile's texture and what it was recorded from.
#[derive(Debug, Clone)]
pub(crate) struct TileEntry {
    pub(crate) cache: TextureCache,
    /// The content version it is valid for: `Node::tile_version`, or
    /// `u64::MAX` when a region of it was invalidated.
    pub(crate) version: u64,
    /// Bumped whenever its texels change: what a group surface's stamp
    /// sees of it.
    pub(crate) generation: u64,
    /// For a coarser level: the hashes of the full-resolution areas it was
    /// assembled from, combined; it is assembled again only when they
    /// change.
    pub(crate) areas: u64,
}

impl TileEntry {
    pub(crate) fn new() -> Self {
        Self {
            cache: TextureCache::new(),
            version: u64::MAX,
            generation: 0,
            areas: u64::MAX,
        }
    }
}

/// One area of a tiled layer's content: `TILE_TEXELS` square at the level
/// it is drawn at (full resolution, or for the coarsest tiles a level
/// finer than theirs: [`area_level`]), on a grid from its texture's
/// corner. Coarser tiles are assembled
/// from areas' reductions, which are kept between frames, so a far region
/// shown again, or a coarse tile next to one already built, draws nothing;
/// and a change re-draws only the areas it touches (`invalidate_region`) or
/// re-draws every area it needs but reduces only those whose bytes changed
/// (`invalidate`).
#[derive(Debug, Default)]
pub(crate) struct Area {
    /// Where its content's hash is kept and compared: see
    /// `TextureRenderer::hash_area`.
    pub(crate) slot: TextureCache,
    /// Bumped whenever its content may have changed (on wgpu, whenever it is
    /// drawn again: the GPU decides whether its reductions change); what a
    /// coarse tile assembled from it remembers.
    pub(crate) content: u64,
    /// The content version it was last drawn or verified at; `u64::MAX`
    /// once a region over it was invalidated.
    pub(crate) checked: u64,
    /// Its reductions, by level (`1` is half resolution).
    pub(crate) levels: std::collections::BTreeMap<u32, TextureCache>,
    /// The frame it was last used in, for eviction.
    pub(crate) used: u64,
}

impl Area {
    /// The bytes its reductions hold.
    pub(crate) fn bytes(&self) -> u64 {
        self.levels.keys().map(|level| level_bytes(*level)).sum()
    }
}

/// The bytes of one area's reduction at `level`.
pub(crate) fn level_bytes(level: u32) -> u64 {
    let side = u64::from(TILE_TEXELS as u32 >> level.min(MAX_LEVEL)).max(1);
    side * side * 4
}

/// The most bytes a layer's reduction pyramid keeps: 64 MiB (sixty-four
/// areas at half resolution, a thousand at an eighth). Past it, the areas
/// least recently used lose their finest reductions first.
pub(crate) const PYRAMID_BUDGET: u64 = 64 << 20;

// The counters of tiling's work (areas drawn and reduced, cells looked at,
// tiles recorded, the bytes every pyramid holds) are kept per drawing
// thread: see `diagnostics::Local`.

/// A stamp for "now", increasing: when an area was last used.
pub(crate) fn next_frame(_node: &Node) -> u64 {
    static NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Keeps `node`'s reduction pyramid within [`PYRAMID_BUDGET`]: the areas
/// least recently used lose their finest reductions first, and an area with
/// none left is forgotten.
pub(crate) fn evict_areas(node: &Node) {
    let mut areas = node.areas.borrow_mut();
    let mut bytes: u64 = areas.values().map(Area::bytes).sum();
    if bytes > PYRAMID_BUDGET {
        let mut order: Vec<(AreaKey, u32, u64)> = areas
            .iter()
            .flat_map(|(at, area)| {
                area.levels
                    .keys()
                    .map(move |level| (*at, *level, area.used))
            })
            .collect();
        order.sort_by_key(|(_, level, used)| (*used, *level));
        for (at, level, _) in order {
            if bytes <= PYRAMID_BUDGET {
                break;
            }
            if let Some(area) = areas.get_mut(&at)
                && area.levels.remove(&level).is_some()
            {
                bytes -= level_bytes(level);
            }
        }
        areas.retain(|_, area| !area.levels.is_empty() || area.checked != u64::MAX);
    }
    let before = node.pyramid_bytes.replace(bytes);
    crate::diagnostics::add(|local| &local.pyramid_bytes, bytes);
    crate::diagnostics::sub(|local| &local.pyramid_bytes, before);
    let textures: u64 = areas.values().map(|area| area.levels.len() as u64).sum();
    let before = node.pyramid_textures.replace(textures);
    crate::diagnostics::add(|local| &local.pyramid_textures, textures);
    crate::diagnostics::sub(|local| &local.pyramid_textures, before);
}

/// One tile of a tiled layer, in its layout space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tile {
    /// Its level and cell.
    pub(crate) key: TileKey,
    /// Its texels per unit: the layer's, halved per level.
    pub(crate) scale: f32,
    /// What it records: its part and the gutter around.
    pub(crate) texture: Rectangle,
    /// The part it draws, half-open; open-ended where it meets the
    /// content's own edge, so the content's anti-aliasing is kept.
    pub(crate) owned: Rectangle,
    /// The same part by its edges `[left, top, right, bottom]`, each the
    /// very number the neighbour across it has: what the partition tests.
    pub(crate) edges: [f32; 4],
}

thread_local! {
    /// Set while the scene is planned rather than drawn: see [`plan`].
    static PLANNING: Cell<bool> = const { Cell::new(false) };
    /// Which planning pass this is, so each node's wanted tiles are those of
    /// the latest.
    static PLAN: Cell<u64> = const { Cell::new(0) };
}

/// Plans what drawing `node` needs this frame without drawing it: every
/// tiled layer works out the tiles it will show — the visible part of it,
/// under every map and clip around — and, if any is missing or stale, asks
/// to be reached so that its own `draw` records them. Called with the same
/// arguments as [`render`], just before it.
pub(crate) fn plan<R: TextureRenderer>(node: &Rc<Node>, renderer: &mut R, viewport: Rectangle) {
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            PLANNING.with(|planning| planning.set(false));
        }
    }
    PLAN.with(|plan| plan.set(plan.get().wrapping_add(1)));
    PLANNING.with(|planning| planning.set(true));
    let _done = Done;
    renderer.with_primitives(false, |r| render(node, r, None, None, None, viewport));
}

/// A 3D rendering context as last drawn: the device scale it was ordered
/// at, its planes, and the texture of each plane's layer's own plane.
pub(crate) type LastContext = (f32, Vec<ContextPlane>, Vec<TextureCacheId>);

/// One layer of the scene.
#[derive(Debug)]
pub(crate) struct Node {
    /// The texture of its own plane.
    pub(crate) own: RefCell<TextureCache>,
    /// Where it and its members are composited as one, when they must be:
    /// read through [`Node::surface`], and let go when a frame passes
    /// without it (see [`Node::release_unused`]).
    surface: RefCell<TextureCache>,
    /// The frame it last let go of what it no longer uses in (see
    /// [`Node::release_unused`]), and whether its prefiltered levels and its
    /// glass inputs were used since.
    released_in: Cell<Option<u64>>,
    mips_used: Cell<bool>,
    glass_used: Cell<bool>,
    /// A pass of its parent no longer found it (see [`release_dropped`]):
    /// its textures, its prefiltered levels, glass inputs and tiles
    /// included, are evictable in the store until it is drawn again.
    dropped: Cell<bool>,
    /// Its tiles were let go of (see [`Node::release_unused`]): the next
    /// tiling starts over.
    pub(crate) tiles_released: Cell<bool>,
    /// What of a tiled layer longer than one grid was last in view: the
    /// window of its grid it addresses lies around it (see [`addressed`]).
    pub(crate) grid_aim: Cell<Option<Rectangle>>,
    /// Whether it was last drawn as a group (or a flattened plane) from
    /// surface tiles rather than one surface: glass over it then reads a
    /// flattened picture built for it (`flatten_for_glass`).
    pub(crate) surface_in_tiles: Cell<bool>,
    /// Its picture, as last written.
    pub(crate) picture: PictureCell,
    /// Its picture as its widget would draw it now, worked out when it was
    /// last walked (`operate`) since it was last drawn, and only when its
    /// transform is not moving: what the walk of the layer around selects
    /// it by (`crate::discovery`). `None` once it is drawn (the picture
    /// drawn is then as current), or when it could not be said.
    pub(crate) walked: PictureCell,
    /// Where it lies in its parent's content.
    pub(crate) attachment: Cell<Attachment>,
    /// Its members, in paint order, as its content was last drawn.
    pub(crate) members: RefCell<Vec<Rc<Node>>>,
    /// The layer whose member it is.
    pub(crate) parent: RefCell<Weak<Node>>,
    /// Bumped whenever what this node draws changes, so that a surface or a
    /// context built from it knows to be rebuilt.
    pub(crate) version: Cell<u64>,
    /// The sum of versions its surface was last built from.
    pub(crate) surface_built: Cell<u64>,
    /// The part of the layer its surface holds: all of it, or of a layer
    /// too large for one texture the part that was visible.
    pub(crate) surface_region: Cell<Rectangle>,
    /// Whether a member somewhere inside needs its texture recorded: its
    /// content must then be reached.
    pub(crate) pending: Cell<bool>,
    /// Prefiltered levels of its own texture, by level, with the record of
    /// it each was made from: see [`mip`].
    pub(crate) mips: RefCell<std::collections::HashMap<u32, (TextureCache, u64)>>,
    /// The blur inputs of panes of glass over it, reused frame to frame.
    pub(crate) glass_inputs: RefCell<std::collections::HashMap<GlassKey, GlassInput>>,
    /// Glass draws over this node so far: when a glass input was last used.
    pub(crate) glass_calls: Cell<u64>,
    /// Per member (by address), what its group last accounted for it: see
    /// [`MemberState`] and `member_damage`.
    pub(crate) member_states: RefCell<std::collections::HashMap<usize, MemberState>>,
    /// What each member (by address) told since its group last drew: the
    /// regions of the group's layout space its change reaches, or `None`
    /// for "everything it may cover" (see [`Node::tell`]).
    pub(crate) member_told: RefCell<std::collections::HashMap<usize, Option<Vec<Rectangle>>>>,
    /// Records of its content that no ancestor was told of (made while its
    /// texture's generation was not yet propagated): see `member_damage`.
    pub(crate) untold: Cell<u64>,
    /// Its group surface in tiles, for a tiled layer drawn as one group: by
    /// key, with the stamp each was recorded from (see [`surface_stamp`]).
    pub(crate) surface_tiles: RefCell<std::collections::HashMap<TileKey, (TextureCache, u64)>>,
    /// The clips it was last drawn under, kept while unchanged
    /// (`ClipPolygon::reuse`): from the layer around it, and through its
    /// morph's crop.
    pub(crate) clips: [RefCell<Option<ClipPolygon>>; 2],
    /// For a context's root drawn inside recordings — the surface tiles of a
    /// group around it, each a window on part of the picture — its planes as
    /// drawn into each, this frame: glass reads the one under the pane (see
    /// `flatten_context_for_glass`).
    pub(crate) context_parts: RefCell<Vec<ContextPart>>,
    /// The planes of the 3D rendering context it establishes, as last drawn,
    /// with the device scale they were ordered at: for hit testing.
    pub(crate) context: RefCell<Option<LastContext>>,
    /// How its own plane is drawn.
    pub(crate) strategy: Cell<Strategy>,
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
    pub(crate) list_version: Cell<u64>,
    /// Whether its surface was last built without the members a 3D
    /// context keeps (`build_flat_surface`), as what it holds differs.
    pub(crate) surface_keeps: Cell<Option<bool>>,
    /// The list version its texture was last recorded from (`record_list`).
    pub(crate) list_recorded: Cell<Option<u64>>,
    /// Its tiles, by key, with the content version each was recorded from.
    pub(crate) tiles: RefCell<std::collections::HashMap<TileKey, TileEntry>>,
    /// The reduction pyramid of a tiled layer's content, kept between frames:
    /// see [`Area`].
    pub(crate) areas: RefCell<std::collections::HashMap<AreaKey, Area>>,
    /// The bytes its pyramid held when last counted: see [`evict_areas`].
    pub(crate) pyramid_bytes: Cell<u64>,
    /// And the textures.
    pub(crate) pyramid_textures: Cell<u64>,
    /// The tiles the latest plan wants, and that plan.
    pub(crate) wanted: RefCell<(u64, Vec<Tile>)>,
    /// Bumped when the content changes: every tile is recorded again.
    pub(crate) tile_version: Cell<u64>,
    /// Whether a wanted tile is missing or stale.
    pub(crate) needs_tiles: Cell<bool>,
    /// The layer around it it asked to be reached by while it had not
    /// joined (as a pointer; 0 for none): it asks once.
    pub(crate) asked: Cell<usize>,
    /// The surface glass reads over this 3D context (all of its parts, in
    /// the space the pane is drawn in) and the stamp it was recorded under.
    pub(crate) glass_context: RefCell<(TextureCache, Option<(u64, u64)>)>,
    /// What the last walk of its content found (`crate::discovery`).
    pub(crate) discovery: RefCell<Option<Rc<crate::discovery::Discovery>>>,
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
}

impl Drop for Node {
    fn drop(&mut self) {
        crate::diagnostics::sub(|local| &local.pyramid_bytes, self.pyramid_bytes.get());
        crate::diagnostics::sub(|local| &local.pyramid_textures, self.pyramid_textures.get());
    }
}

impl Node {
    pub(crate) fn new(own: TextureCache) -> Rc<Self> {
        Rc::new(Self {
            own: RefCell::new(own),
            surface: RefCell::new(TextureCache::new()),
            released_in: Cell::new(None),
            mips_used: Cell::new(false),
            glass_used: Cell::new(false),
            dropped: Cell::new(false),
            tiles_released: Cell::new(false),
            grid_aim: Cell::new(None),
            surface_in_tiles: Cell::new(false),
            picture: PictureCell::default(),
            walked: PictureCell::default(),
            attachment: Cell::new(Attachment::default()),
            members: RefCell::new(Vec::new()),
            parent: RefCell::new(Weak::new()),
            version: Cell::new(0),
            surface_built: Cell::new(u64::MAX),
            surface_region: Cell::new(Rectangle::default()),
            pending: Cell::new(false),
            surface_tiles: RefCell::new(std::collections::HashMap::new()),
            clips: [RefCell::new(None), RefCell::new(None)],
            context_parts: RefCell::new(Vec::new()),
            mips: RefCell::new(std::collections::HashMap::new()),
            glass_inputs: RefCell::new(std::collections::HashMap::new()),
            glass_calls: Cell::new(0),
            member_states: RefCell::new(std::collections::HashMap::new()),
            member_told: RefCell::new(std::collections::HashMap::new()),
            untold: Cell::new(0),
            context: RefCell::new(None),
            strategy: Cell::new(Strategy::Texture),
            carried: Cell::new(Vector::ZERO),
            carried_moving: Cell::new(false),
            list: RefCell::new(None),
            list_version: Cell::new(0),
            list_recorded: Cell::new(None),
            surface_keeps: Cell::new(None),
            tiles: RefCell::new(std::collections::HashMap::new()),
            areas: RefCell::new(std::collections::HashMap::new()),
            pyramid_bytes: Cell::new(0),
            pyramid_textures: Cell::new(0),
            wanted: RefCell::new((u64::MAX, Vec::new())),
            tile_version: Cell::new(0),
            needs_tiles: Cell::new(false),
            discovery: RefCell::new(None),
            glass_context: RefCell::new((TextureCache::new(), None)),
            asked: Cell::new(0),
            visible: Cell::new(None),
            joined_under: Cell::new(None),
            joined: Cell::new(false),
            covered: Cell::new(None),
            untrusted: Cell::new(false),
            uncovered: Cell::new(false),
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
            .tiles
            .borrow()
            .keys()
            .chain(self.surface_tiles.borrow().keys())
            .map(|key| key.0)
            .chain(self.mips.borrow().keys().copied())
            .max()
            .unwrap_or(0);
        3.0 * (1_u32 << level.min(30)) as f32 / scale
    }

    /// Notes that `member` (a member of this layer) changed: over `regions`
    /// of this layer's layout space, or `None` for everything it may
    /// cover. Accounted for when the layer next draws its surface tiles.
    pub(crate) fn tell(&self, member: &Rc<Node>, regions: Option<Vec<Rectangle>>) {
        let mut told = self.member_told.borrow_mut();
        let entry = told
            .entry(Rc::as_ptr(member) as usize)
            .or_insert_with(|| Some(Vec::new()));
        match (entry.as_mut(), regions) {
            (Some(mine), Some(regions)) if mine.len() + regions.len() <= 64 => mine.extend(regions),
            _ => *entry = None,
        }
    }

    /// Bumps the version.
    pub(crate) fn changed(&self) {
        self.version.set(self.version.get().wrapping_add(1));
    }

    /// Its surface, to draw into or from.
    pub(crate) fn surface(&self) -> TextureCache {
        self.surface.borrow().clone()
    }

    /// Its surface, to name it (which texture a region reaches), not use.
    pub(crate) fn surface_peek(&self) -> TextureCache {
        self.surface.borrow().clone()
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
    pub(crate) fn release_unused<R: TextureRenderer>(&self, renderer: &mut R) {
        // A planning pass uses nothing: the drawing pass after it decides.
        if PLANNING.with(Cell::get) {
            return;
        }
        // Once a frame: a layer drawn again (into each surface tile its
        // group's members meet, say) keeps what it used this frame.
        let frame = renderer.frame();
        if self.released_in.replace(Some(frame)) == Some(frame) {
            return;
        }
        renderer.set_evictable(&self.surface.borrow().clone(), true);
        for (cache, _) in self.surface_tiles.borrow().values() {
            renderer.set_evictable(cache, true);
        }
        if !self.mips_used.replace(false) {
            self.mips.borrow_mut().clear();
        }
        if !self.glass_used.replace(false) {
            self.glass_inputs.borrow_mut().clear();
        }
        // Its own texture, when its way of drawing does not keep it —
        // drawn live, or in tiles — is freed in the store once a frame
        // passes without anything using it (glass, a flattened plane, a
        // slide), drawn or not; the handle (the application's own, perhaps)
        // records again when next needed.
        let own = self.own.borrow().clone();
        renderer.set_evictable(&own, self.strategy.get() != Strategy::Texture);
        // Its tiles and their areas, when it is drawn in tiles no more: a
        // tiling it enters again starts over (`tiles_released`).
        if self.strategy.get() != Strategy::Tiled && !self.tiles.borrow().is_empty() {
            self.tiles.borrow_mut().clear();
            self.areas.borrow_mut().clear();
            self.tiles_released.set(true);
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
    fn release_all<R: TextureRenderer>(&self, renderer: &mut R) {
        self.dropped.set(true);
        self.set_derived_evictable(renderer, true);
        renderer.set_evictable(&self.own.borrow().clone(), true);
        renderer.set_evictable(&self.surface.borrow().clone(), true);
        for (cache, _) in self.surface_tiles.borrow().values() {
            renderer.set_evictable(cache, true);
        }
        for member in self.members.borrow().iter() {
            member.release_all(renderer);
        }
    }

    /// Its prefiltered levels, glass inputs and tiles, (not) evictable.
    fn set_derived_evictable<R: TextureRenderer>(&self, renderer: &mut R, evictable: bool) {
        for (cache, _) in self.mips.borrow().values() {
            renderer.set_evictable(cache, evictable);
        }
        for input in self.glass_inputs.borrow().values() {
            renderer.set_evictable(&input.cache, evictable);
        }
        for entry in self.tiles.borrow().values() {
            renderer.set_evictable(&entry.cache, evictable);
        }
    }

    /// Before anything reads what it keeps: a dropped layer lets go of the
    /// handles whose textures the store freed (a tiling with a tile gone
    /// starts over), so that each is recorded again before it is read; and
    /// drawn again (`drawn`), it is dropped no more.
    pub(crate) fn forget_evicted<R: TextureRenderer>(&self, renderer: &mut R, drawn: bool) {
        if !self.dropped.get() {
            return;
        }
        self.mips
            .borrow_mut()
            .retain(|_, (cache, _)| renderer.holds(cache));
        self.glass_inputs
            .borrow_mut()
            .retain(|_, input| renderer.holds(&input.cache));
        let tile_gone = self
            .tiles
            .borrow()
            .values()
            .any(|entry| !renderer.holds(&entry.cache));
        if tile_gone {
            self.tiles.borrow_mut().clear();
            self.areas.borrow_mut().clear();
            self.tiles_released.set(true);
        }
        if drawn {
            self.dropped.set(false);
            self.set_derived_evictable(renderer, false);
        }
    }

    /// Stores `picture`, bumping the version when it differs.
    pub(crate) fn set_picture(&self, picture: Option<&Picture>) {
        let differs = match (self.picture.get(), picture.cloned()) {
            (Some(a), Some(b)) => !same_picture(&a, &b),
            (None, None) => false,
            _ => true,
        };
        if differs {
            self.changed();
        }
        self.picture.set(picture.cloned());
    }

    /// The versions of this node and everything below it, summed: what a
    /// surface or a context built from them depends on.
    pub(crate) fn total_version(&self) -> u64 {
        self.members
            .borrow()
            .iter()
            .fold(self.version.get(), |sum, member| {
                sum.wrapping_add(member.total_version()).wrapping_mul(31)
            })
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

fn same_picture(a: &Picture, b: &Picture) -> bool {
    a.geometry == b.geometry
        && a.content == b.content
        && a.crop == b.crop
        && a.composite == b.composite
        && a.children == b.children
        && a.perspective == b.perspective
        && a.preserves == b.preserves
        && a.grouped == b.grouped
        && a.backface == b.backface
        && a.hidden == b.hidden
}

/// The 4×4 form of an iced transformation (a translation and a scale).
pub(crate) fn matrix_of(transformation: Transformation) -> Matrix3d {
    let scale = transformation.scale_factor();
    let t = transformation.translation();
    Matrix3d::with_translation(t.x, t.y, 0.0) * Matrix3d::with_scale(scale, scale, 1.0)
}

/// `a · b`, either side being the identity when `None`.
fn then(a: Option<Matrix3d>, b: Matrix3d) -> Matrix3d {
    a.map_or(b, |a| a * b)
}

/// Draws `node` and its members into `renderer`.
///
/// `map` is from the node's parent's layout space to the renderer's current
/// space (`None` for the identity), `perspective` the parent's, `clip` the
/// clips of every ancestor in the current space, and `viewport` the
/// renderer's own clip rectangle there.
#[allow(clippy::too_many_lines)] // one node, read top to bottom
pub(crate) fn render<R: TextureRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    map: Option<Matrix3d>,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    node.forget_evicted(renderer, true);
    node.release_unused(renderer);
    let Some(picture) = node.picture.get() else {
        forget_context(node);
        return;
    };
    if picture.hidden {
        forget_context(node);
        return;
    }
    // From the node's layout space's parent to the current space.
    let to_current = match (map, perspective) {
        (None, None) => None,
        (map, Some(perspective)) => Some(then(map, perspective)),
        (Some(map), None) => Some(map),
    };
    if picture.preserves {
        render_context(node, renderer, to_current, clip, viewport);
        return;
    }
    let members = node.members.borrow().clone();
    let own = node.own.borrow().clone();
    forget_context(node);
    // What glass reads of it is noted afresh: its group surface below, or
    // its flattened picture built when a pane asks (`flatten_for_glass`).
    // How it draws never depends on whether glass reads it.
    let _ = renderer.note_flattened(&own, None);
    let composite = |composite: Composite| {
        let map = then(to_current, composite.transform.to_matrix());
        // A morph shows only its frame: the crop, carried as drawn.
        // `None` is "no clip"; nothing to show must discard the composite:
        // a frame wholly behind the eye, or one its clip does not meet.
        let clip = match picture.crop {
            None => clip.cloned(),
            Some(crop) => {
                let frame = ClipPolygon::mapped_rect(map.flatten(), crop)?;
                let fresh = Some(match clip {
                    Some(clip) => clip.intersect(&frame)?,
                    None => frame,
                });
                ClipPolygon::reuse(fresh, &node.clips[1])
            }
        };
        Some(composite.transform(Transform::from(map)).clip(clip))
    };

    // What of it is in view, for its culled passes (`crate::discovery`).
    let shown = match composite(picture.composite.clone()) {
        Some(drawn) => visible_part(&picture, &drawn, viewport),
        None => Rectangle::new(picture.geometry.cache_bounds.position(), Size::ZERO),
    };
    note_visible(node, renderer.frame(), shown, true);

    // A pane of glass reads a tiled layer through its tiles, in the frame it
    // is drawn: the layer is noted here, with the map to device pixels it is
    // drawn under (see `draw_frosted_tiled`).
    if let Some(drawn) = composite(picture.composite.clone()) {
        note_for_glass(
            node,
            &picture,
            renderer,
            drawn.transform.to_matrix(),
            &own,
            &members,
            false,
        );
    } else {
        forget_for_glass(&own);
    }

    if !members.is_empty() && picture.grouped {
        let drawn = composite(picture.composite.clone());
        if node.strategy.get() == Strategy::Tiled {
            let Some(drawn) = drawn else {
                return;
            };
            // Not a group: drawn as any tiled layer is, below.
            if picture.grouped {
                draw_surface_tiles(node, &picture, renderer, &drawn, viewport);
                return;
            }
        } else {
            // Minified anywhere it shows: in surface tiles, each prefiltered
            // to the level its part needs, as a group too large for one
            // texture is drawn — never one texture read at full resolution,
            // which aliases. Whether one texture holds the group depends on
            // how far its members overflow it, which must not change how it
            // is minified (`tests/overflow_cut.rs`).
            if let Some(drawn) = &drawn
                && surface_minified(node, &picture, renderer, drawn, viewport, false)
            {
                draw_surface_tiles(node, &picture, renderer, drawn, viewport);
                return;
            }
            if let Some(region) = drawn
                .as_ref()
                .and_then(|drawn| build_surface(node, &picture, renderer, drawn, viewport))
            {
                let _ = renderer.note_flattened(&own, Some(&node.surface()));
                // What the surface shows: the content, and what of the
                // members overflows it; a morph's crop as it is.
                let shown =
                    if picture.crop.is_none() && !contains(picture.geometry.cache_bounds, region) {
                        picture.content.union(&region)
                    } else {
                        picture.content
                    };
                if let Some(composite) = drawn {
                    let shape = painted_shape(node, &picture);
                    let composite = composite.cut(cut_for(shape.as_ref(), region));
                    renderer.draw_cached(&node.surface(), region, shown, viewport, composite);
                }
                return;
            }
            // Past one texture with its overflow: in surface tiles, a group
            // still.
            if let Some(drawn) = drawn {
                if picture.grouped {
                    draw_surface_tiles(node, &picture, renderer, &drawn, viewport);
                    return;
                }
            } else {
                return;
            }
        }
    }

    match node.strategy.get() {
        Strategy::Texture => {
            if let Some(composite) = composite(picture.composite.clone()) {
                // Minified — on screen, or into a coarse tile of a group
                // surface — prefiltered, from the level its own footprint
                // there calls for, as its tiles would be were it too large
                // for one texture: never one texture read at full
                // resolution, which aliases.
                let mip = mip(node, &picture, renderer, &composite, viewport);
                match mip {
                    Some((texture, scale)) => renderer.draw_cached(
                        &texture,
                        picture.geometry.cache_bounds,
                        picture.content,
                        viewport,
                        composite.owned(Some((
                            everything(picture.geometry.cache_bounds),
                            picture.geometry.cache_bounds,
                            scale,
                        ))),
                    ),
                    None => renderer.draw_cached(
                        &own,
                        picture.geometry.cache_bounds,
                        picture.content,
                        viewport,
                        composite,
                    ),
                }
            }
        }
        Strategy::Live => {
            let drawn = composite(picture.composite.clone());
            // Live, members or not: its list keeps its place among the
            // composites (no empty layer reaches the backend: see
            // `renderer::Opening`).
            if !draw_live(node, &picture, renderer, drawn.as_ref(), viewport) {
                // Not expressible by iced here (turned, or clipped by a
                // polygon): the list recorded into the texture instead.
                if record_list(node, &picture, renderer)
                    && let Some(composite) = drawn
                {
                    {
                        renderer.draw_cached(
                            &own,
                            picture.geometry.cache_bounds,
                            picture.content,
                            viewport,
                            composite,
                        );
                    }
                }
            }
        }
        Strategy::Tiled => {
            if let Some(composite) = composite(picture.composite.clone()) {
                let shown = tiles(node, &picture, renderer, &composite, viewport);
                let grid = addressed(node, &picture);
                for (texture, tile) in shown {
                    draw_tile(
                        renderer,
                        &texture,
                        &grid,
                        &tile,
                        picture.content,
                        viewport,
                        &composite,
                    );
                }
            }
        }
    }
    render_members(
        node,
        renderer,
        Some(then(to_current, picture.children)),
        picture.perspective,
        clip,
        viewport,
    );
}

/// Draws `node`'s members: `carried` is from the node's own layout space to
/// the current space (`None` for the identity), `perspective` the node's,
/// `clip` the clips around the node in the current space.
pub(crate) fn render_members<R: TextureRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    carried: Option<Matrix3d>,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    let members = node.members.borrow().clone();
    let carried = carried.unwrap_or(Matrix3d::IDENTITY);
    for member in &members {
        let attachment = member.attachment.get();
        let member_clip = attachment
            .clip
            .and_then(|rect| ClipPolygon::mapped_rect(carried.flatten(), rect));
        let member_clip = match (clip.cloned(), member_clip, attachment.clip) {
            (_, None, Some(_)) => continue,
            (Some(a), Some(b), _) => match a.intersect(&b) {
                Some(both) => ClipPolygon::reuse(Some(both), &member.clips[0]),
                None => continue,
            },
            (a, b, _) => ClipPolygon::reuse(a.or(b), &member.clips[0]),
        };
        // The perspective applies in this layer's layout space, to the
        // member as the content places it.
        let to_member = match perspective {
            Some(perspective) => carried * perspective * matrix_of(attachment.relative),
            None => carried * matrix_of(attachment.relative),
        };
        render(
            member,
            renderer,
            Some(to_member),
            None,
            member_clip.as_ref(),
            viewport,
        );
    }
}

/// Draws a live node's list at its place, when iced can express the map it
/// is drawn under and its clip is a rectangle there. Returns whether it did.
fn draw_live<R: TextureRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    composite: Option<&Composite>,
    viewport: Rectangle,
) -> bool {
    let Some(composite) = composite else {
        return true;
    };
    let Some(list) = node.list.borrow().clone() else {
        return false;
    };
    let Some(map) = composite.transform.to_affine() else {
        return false;
    };
    let scale = renderer.scale_factor();
    let Some(transformation) =
        crate::geometry::expressible(map, picture.geometry.content_bounds, scale)
    else {
        return false;
    };
    // The clip, axis-aligned in the current space, or no live drawing.
    let mut clip = viewport;
    if let Some(polygon) = &composite.clip {
        let bounds = polygon.bounds();
        let Some(rect) = ClipPolygon::rect(bounds) else {
            return true;
        };
        let axis_aligned = polygon.points().iter().all(|p| {
            rect.points()
                .iter()
                .any(|q| (p.x - q.x).abs() < 1e-3 && (p.y - q.y).abs() < 1e-3)
        });
        if !axis_aligned {
            return false;
        }
        clip = match clip.intersection(&bounds) {
            Some(clip) => clip,
            None => return true,
        };
    }
    renderer.with_layer(clip, |r| {
        r.with_transformation(transformation, |r| {
            let _ = r.replay(&list);
        });
    });
    true
}

/// Records a node's list into its own texture, if it is stale. Returns
/// whether there is a texture to show.
fn record_list<R: TextureRenderer>(node: &Node, picture: &Picture, renderer: &mut R) -> bool {
    let Some(list) = node.list.borrow().clone() else {
        return false;
    };
    let own = node.own.borrow().clone();
    let geometry = picture.geometry;
    // The list is newer than what the texture holds (its invalidation was
    // consumed when the list was kept): recorded again.
    let version = node.list_version.get();
    if node.list_recorded.get() != Some(version) {
        own.invalidate();
    }
    let origin = Vector::new(-geometry.cache_bounds.x, -geometry.cache_bounds.y);
    let record = renderer.record(&own, geometry.physical, geometry.texture_scale, |r| {
        r.with_translation(origin, |r| {
            let _ = r.replay(&list);
        });
    });
    if !matches!(record, Record::Uncacheable) {
        node.list_recorded.set(Some(version));
    }
    !matches!(record, Record::Uncacheable)
}

/// A member a pass of its parent did not find (culled out of view): its
/// textures, and its members', are freed at the first frame boundary that
/// ends a whole frame in which nothing used them, as a fresh window would
/// never have recorded them; it records again if found again (drawing it
/// marks its own texture kept). See [`Node::release_all`].
pub(crate) fn release_dropped<R: TextureRenderer>(node: &Rc<Node>, renderer: &mut R) {
    node.release_all(renderer);
    node.released_in.set(None);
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
    let visible = match node.visible.get() {
        Some((at, before)) if at == frame => before.union(&shown),
        _ => shown,
    };
    node.visible.set(Some((frame, visible)));
    if !crate::discovery::still_covers(node, visible) && !node.uncovered.replace(true) {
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
fn corners_mapped(map: Homography, rect: Rectangle) -> Option<Rectangle> {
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
fn spacing(value: f32) -> f32 {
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
fn visible_local(
    picture: &Picture,
    composite: &Composite,
    viewport: Rectangle,
) -> Option<Rectangle> {
    let content = picture.geometry.cache_bounds;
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

thread_local! {
    /// While a surface tile's members are planned: the device pixels per
    /// unit they will be recorded at (the tile's texels per unit), which the
    /// renderer, not recording, does not say.
    static PLAN_SCALE: Cell<Option<f32>> = const { Cell::new(None) };
}

/// Device pixels per unit of the renderer's current space: what a texel of
/// a layer has to match to show every detail.
fn device_scale<R: TextureRenderer>(renderer: &R) -> f32 {
    PLAN_SCALE
        .with(Cell::get)
        .unwrap_or_else(|| renderer.scale_factor() * renderer.transformation().scale_factor())
}

/// The largest stretch of `map` at `point`, in units of its target per
/// unit of its source: how many device pixels (times the device scale) a
/// unit there spans, along the direction it spans most. `None` behind the
/// eye.
fn stretch_at(map: iced_animate::transform::Homography, point: Point) -> Option<f32> {
    if map.w_at(point) <= 0.0 {
        return None;
    }
    let [a, b, c, d] = map.jacobian_at(point);
    let sum = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    let root = (sum * sum - 4.0 * det * det).max(0.0).sqrt();
    let largest = (0.5 * sum + 0.5 * root).sqrt();
    largest.is_finite().then_some(largest)
}

/// The coarsest level of detail any point of `visible` (local units of a
/// layer at `scale` texels per unit) needs under `map` at `device_scale`
/// device pixels per unit: where it is most minified, its corners and
/// centre measured (the least stretch of a homography over a rectangle is
/// at a corner). At most [`MAX_TILE_LEVEL`]; `0` where nothing can be
/// measured.
fn coarsest_needed(map: Homography, visible: Rectangle, scale: f32, device_scale: f32) -> u32 {
    let points = [
        Point::new(visible.x, visible.y),
        Point::new(visible.x + visible.width, visible.y),
        Point::new(visible.x, visible.y + visible.height),
        Point::new(visible.x + visible.width, visible.y + visible.height),
        visible.center(),
    ];
    let least = points
        .into_iter()
        .filter_map(|point| stretch_at(map, point))
        .fold(f32::INFINITY, f32::min)
        * device_scale;
    if !(least.is_finite() && least > 0.0) {
        return 0;
    }
    let level = (scale / least).log2().floor();
    if level.is_finite() {
        level.clamp(0.0, MAX_TILE_LEVEL as f32) as u32
    } else {
        0
    }
}

/// A leaf of [`visible_tiles`]'s quadtree, with what it needs and its
/// visible children worked out once.
struct Leaf {
    tile: Tile,
    needs: u32,
    children: Option<Vec<Tile>>,
}

/// The tiles of a tiled node that `composite` shows within `viewport`: a
/// quadtree over its texel grid. Each level halves the one before; a tile
/// is split while its texels are coarser than the device pixels it is
/// drawn over (the map's largest stretch, measured at the visible part's
/// corners and centre) and the layer stays within [`MAX_TILES`] — the
/// coarsest first, so far or heavily minified parts (perspective, a genie,
/// a morph) take coarser levels and the whole visible region always fits.
/// The leaves partition the layer: every point is owned by one tile, at
/// whatever level.
#[allow(clippy::too_many_lines)] // one quadtree, read top to bottom
pub(crate) fn visible_tiles(
    picture: &Picture,
    composite: &Composite,
    viewport: Rectangle,
    device_scale: f32,
) -> Vec<Tile> {
    let geometry = picture.geometry;
    let content = geometry.cache_bounds;
    let scale = geometry.texture_scale.max(f32::MIN_POSITIVE);
    let side = TILE_TEXELS / scale;
    let Some(visible) = visible_local(picture, composite, viewport)
        .and_then(|local| local.expand(side).intersection(&content))
    else {
        return Vec::new();
    };
    let (columns, rows) = grid(picture);
    let map = composite.transform.flatten();
    // The coarsest level: one tile over all of it (a grid has at most
    // `2^MAX_TILE_LEVEL` cells a side). A group surface's is
    // `MAX_TILE_LEVEL` whatever its grid (`Picture::grown_from`), so how
    // far its members reach never caps the level a view of it gets: past
    // its grid's own coarsest level, its one tile there (round 7). A
    // layer's own starts at its grid's coarsest level, or coarser where
    // what is in view needs it — the coarsest level any visible point
    // needs — so a layer too large for one texture is minified as one in a
    // texture is (`mip`), not left at its grid's coarsest level, which
    // aliases (round 8), while a view at full resolution splits no more
    // levels than its grid has (`tests/extremes.rs`' per-frame budget).
    let mut top = 0;
    while (1_i32 << top) < columns.max(rows) && top < MAX_TILE_LEVEL {
        top += 1;
    }
    if picture.grown_from.is_some() {
        top = MAX_TILE_LEVEL;
    } else {
        top = top.max(coarsest_needed(map, visible, scale, device_scale));
    }
    let tile = |key: TileKey| -> Option<Tile> {
        let tile = tile_of(picture, key)?;
        tile.texture.intersection(&visible)?;
        Some(tile)
    };
    // The finest level the visible part of `tile` needs.
    let needs = |tile: &Tile| -> u32 {
        let Some(part) = tile.texture.intersection(&visible) else {
            return tile.key.0;
        };
        let points = [
            Point::new(part.x, part.y),
            Point::new(part.x + part.width, part.y),
            Point::new(part.x, part.y + part.height),
            Point::new(part.x + part.width, part.y + part.height),
            part.center(),
        ];
        let stretch = points
            .into_iter()
            .filter_map(|point| stretch_at(map, point))
            .fold(0.0_f32, f32::max)
            * device_scale;
        if stretch.is_nan() || stretch <= 0.0 {
            return tile.key.0;
        }
        // Texels per unit at level L: scale / 2^L, at least the stretch.
        let level = (scale / stretch).log2().floor();
        if level.is_finite() {
            level.clamp(0.0, top as f32) as u32
        } else {
            0
        }
    };
    // The top cells the visible part meets — only those, never every cell
    // of the grid.
    let span = f64::from(side) * f64::from(1_u32 << top);
    let cells = |start: f32, length: f32, origin: f32, count: i32| {
        let count = (i64::from(count) + (1_i64 << top) - 1) >> top;
        let index = |value: f32| (f64::from(value) - f64::from(origin)) / span;
        let first = index(start).floor().clamp(0.0, count as f64) as i64;
        let last = index(start + length).ceil().clamp(0.0, count as f64) as i64;
        (first..last.max(first + 1).min(count)).map(|i| i as i32)
    };
    let rows_seen = cells(visible.y, visible.height, content.y, rows);
    let columns_seen: Vec<i32> = cells(visible.x, visible.width, content.x, columns).collect();
    let leaf = |tile: Tile| Leaf {
        needs: needs(&tile),
        tile,
        children: None,
    };
    let mut leaves: Vec<Leaf> = rows_seen
        .flat_map(|y| columns_seen.iter().map(move |x| (top, *x, y)))
        .filter_map(tile)
        .map(leaf)
        .collect();
    if leaves.is_empty() {
        return Vec::new();
    }
    loop {
        // The leaf furthest from the detail it needs, if any can be split
        // within the budget (the last of the furthest, coarsest first).
        let mut split: Option<(usize, (u32, u32))> = None;
        let count = leaves.len();
        for (index, leaf) in leaves.iter_mut().enumerate() {
            let level = leaf.tile.key.0;
            if level <= leaf.needs {
                continue;
            }
            let rank = (level - leaf.needs, level);
            if split.is_some_and(|(_, best)| best > rank) {
                continue;
            }
            let children = leaf.children.get_or_insert_with(|| {
                children(leaf.tile.key)
                    .into_iter()
                    .filter_map(tile)
                    .collect()
            });
            if count - 1 + children.len() <= MAX_TILES {
                split = Some((index, rank));
            }
        }
        let Some((index, _)) = split else {
            break;
        };
        let parent = leaves.swap_remove(index);
        leaves.extend(parent.children.unwrap_or_default().into_iter().map(leaf));
    }
    let mut leaves: Vec<Tile> = leaves.into_iter().map(|leaf| leaf.tile).collect();
    leaves.sort_by_key(|tile| tile.key);
    leaves
}

/// A tiled layer as a pane of glass reads it: see [`draw_frosted_tiled`].
#[derive(Debug, Clone)]
pub(crate) struct TiledSource {
    node: Weak<Node>,
    picture: Picture,
    /// From its layout space to the pixels it was last drawn into: the
    /// device's, or those of the texture `space` names when it was drawn
    /// inside a recording (a group's surface) — see [`resolve`].
    to_device: Homography,
    space: Option<(TextureCacheId, Size<u32>)>,
    /// Drawn as a plane of a 3D context keeping its members in 3D: its
    /// flattened picture leaves them out.
    keeps: bool,
    /// In tiles of its own; else one texture, its flattened picture too
    /// large for one with its members' overflow.
    tiled: bool,
    /// The frame it was noted in (`TextureRenderer::frame`).
    frame: u64,
}

thread_local! {
    /// The tiled layers drawn lately, by their own texture: what panes of
    /// glass over them read.
    static TILED: RefCell<std::collections::HashMap<TextureCacheId, TiledSource>> =
        RefCell::new(std::collections::HashMap::new());
}

thread_local! {
    /// The layers with members drawn lately, by their own texture: glass
    /// over one reads its flattened picture.
    static FLAT: RefCell<std::collections::HashMap<TextureCacheId, TiledSource>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Notes `node`, drawn under `map` (from its layout space to the current
/// space) now, as what glass over it reads: a tiled layer through its tiles
/// (`draw_frosted_tiled`), one with members through its flattened picture
/// (`flatten_for_glass`); and forgets what no longer holds.
fn note_for_glass<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    map: Matrix3d,
    own: &TextureCache,
    members: &[Rc<Node>],
    keeps: bool,
) {
    let scale = renderer.scale_factor();
    let to_device = Homography::from(
        iced_animate::transform::Affine::with_scale(scale, scale)
            * iced_animate::transform::Affine::from(renderer.transformation()),
    ) * map.flatten();
    let space = renderer.recording();
    let tiled = node.strategy.get() == Strategy::Tiled;
    let frame = renderer.frame();
    let source = || TiledSource {
        node: Rc::downgrade(node),
        picture: picture.clone(),
        to_device,
        space,
        keeps,
        tiled,
        frame,
    };
    // Drawn straight to the device and, the same frame, inside a recording
    // too (into a surface around it, say): the device's noting stands. Its
    // map is the same placement reached two ways, which round differently,
    // and a pane's inputs are stamped with it: whichever came last would
    // otherwise decide, and a frame that recorded the surface again would
    // record the pane's inputs again (seed 79).
    let insert = |registry: &mut std::collections::HashMap<TextureCacheId, TiledSource>| {
        let direct = registry
            .get(&own.id())
            .is_some_and(|noted| noted.frame == frame && noted.space.is_none());
        if !(direct && space.is_some()) {
            let _ = registry.insert(own.id(), source());
        }
    };
    // Read part by part as a tiled layer is when its flattened picture is
    // too large for one texture: glass then sees its members' overflow.
    let in_parts = tiled
        || (!members.is_empty() && !keeps && !flat_surface_fits(node, picture, renderer, keeps));
    TILED.with(|registry| {
        let mut registry = registry.borrow_mut();
        if in_parts {
            insert(&mut registry);
        } else {
            let _ = registry.remove(&own.id());
        }
    });
    FLAT.with(|registry| {
        let mut registry = registry.borrow_mut();
        if in_parts || members.is_empty() {
            let _ = registry.remove(&own.id());
        } else {
            insert(&mut registry);
        }
    });
}

/// Forgets `own` as a source of glass: drawn nowhere this frame.
fn forget_for_glass(own: &TextureCache) {
    TILED.with(|registry| {
        let _ = registry.borrow_mut().remove(&own.id());
    });
    FLAT.with(|registry| {
        let _ = registry.borrow_mut().remove(&own.id());
    });
}

/// Forgets the context `node` established, if it did: drawn now as
/// anything but a context's root (flat, a plane of another context, not at
/// all), its old planes are no longer what glass over it reads or what the
/// pointer hits.
fn forget_context(node: &Node) {
    node.context_parts.borrow_mut().clear();
    if node.context.borrow_mut().take().is_some() {
        let own = node.own.borrow().id();
        CONTEXTS.with(|contexts| {
            let _ = contexts.borrow_mut().remove(&own);
        });
    }
}

/// A context's root as glass reads it: where its planes were last drawn
/// (the planes themselves are the root's, `Node::context`, and go with it:
/// nothing here holds a texture), and that space's map to device pixels.
#[derive(Debug, Clone)]
struct ContextSource {
    node: Weak<Node>,
}

/// A context's root drawn into one recording (or straight to the device):
/// its planes there, the viewport they were drawn for, where that space
/// lies, and the surface glass reads that part from.
#[derive(Debug)]
pub(crate) struct ContextPart {
    frame: u64,
    planes: Vec<ContextPlane>,
    viewport: Rectangle,
    to_device: Homography,
    space: Option<(TextureCacheId, Size<u32>)>,
    surface: TextureCache,
    stamp: Option<(u64, u64)>,
}

thread_local! {
    /// The contexts drawn lately, by their root's own texture.
    static CONTEXTS: RefCell<std::collections::HashMap<TextureCacheId, ContextSource>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Glass over a context's root: its whole picture, the planes drawn into
/// its surface over the device pixels they cover, one texel per pixel, and
/// noted placed there. `false` if `source` is no context root.
#[allow(clippy::too_many_lines)] // one read, top to bottom
fn flatten_context_for_glass<R: TextureRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    pane: Rectangle,
    frost: crate::record::Frost,
) -> bool {
    let Some(context) = CONTEXTS.with(|contexts| {
        let mut contexts = contexts.borrow_mut();
        contexts.retain(|_, context| context.node.strong_count() > 0);
        contexts.get(&source.id()).cloned()
    }) else {
        return false;
    };
    let Some(node) = context.node.upgrade() else {
        return false;
    };
    let device_scale = renderer.scale_factor();
    let current = iced_animate::transform::Affine::with_scale(device_scale, device_scale)
        * iced_animate::transform::Affine::from(renderer.transformation());
    let Some(back) = current.inverse() else {
        return true;
    };
    // Every part of the context (a group surface in tiles shows it in
    // several), each carried from its own space into the space the pane is
    // drawn in and cut to the region it shows there (parts are disjoint),
    // drawn into one surface: a pane over several parts reads them all.
    let pieces = context_pieces(&node, renderer, back);
    let Some(extent) = pieces
        .iter()
        .map(|(_, shown)| shown.bounds())
        .reduce(|a, b| a.union(&b))
    else {
        return true;
    };
    let scale = renderer.scale_factor();
    let physical_of = |extent: Rectangle| {
        Size::new(
            (extent.width * scale).ceil().max(1.0) as u32,
            (extent.height * scale).ceil().max(1.0) as u32,
        )
    };
    // Too large for one texture (the parts are tiles of something larger
    // than a texture): only what the pane reads, the pane and as far
    // around it as the blur reads.
    let extent = if renderer.fits(physical_of(extent)) {
        extent
    } else {
        let gutter = crate::blur::Blur::resolve(frost.radius, scale, frost.downscale)
            .map_or(0.0, |blur| blur.gutter() as f32 / scale);
        let Some(read) = pane.expand(gutter).intersection(&extent) else {
            return true;
        };
        read
    };
    let physical = physical_of(extent);
    let shift = Matrix3d::with_translation(-extent.x, -extent.y, 0.0);
    let to_texture =
        iced_animate::transform::Affine::with_translation(Vector::new(-extent.x, -extent.y));
    let drawn: Vec<Vec<ContextPlane>> = pieces
        .iter()
        .map(|(planes, shown)| {
            planes
                .iter()
                .filter_map(|plane| {
                    let clip = match &plane.clip {
                        Some(clip) => clip.intersect(shown)?,
                        None => shown.clone(),
                    };
                    let mut plane = plane.clone();
                    plane.transform = shift * plane.transform;
                    plane.clip = Some(clip.map_affine(to_texture)?);
                    Some(plane)
                })
                .collect()
        })
        .collect();
    // Recorded again only when what it shows changed: the planes (their
    // maps, clips, shapes, and their textures' contents), the extent and
    // the scale — or when something else recorded the surface since. Every
    // pane over the context, this frame and later, reads that one record.
    let stamp = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (
            physical,
            extent.x.to_bits(),
            extent.y.to_bits(),
            scale.to_bits(),
        )
            .hash(&mut hasher);
        for planes in &drawn {
            planes.len().hash(&mut hasher);
            for plane in planes {
                format!("{plane:?}").hash(&mut hasher);
                (
                    plane.cache.id(),
                    plane.cache.record_count(),
                    plane.cache.generation(),
                )
                    .hash(&mut hasher);
            }
        }
        hasher.finish()
    };
    let (surface, stamp_held) = node.glass_context.borrow().clone();
    if stamp_held != Some((stamp, surface.record_count())) {
        surface.invalidate();
    }
    renderer.set_evictable(&surface, true);
    let record = renderer.record(&surface, physical, scale, |r| {
        for planes in &drawn {
            r.draw_context(planes, Rectangle::new(Point::ORIGIN, extent.size()));
        }
    });
    let held = (!matches!(record, Record::Uncacheable)).then(|| (stamp, surface.record_count()));
    node.glass_context.borrow_mut().1 = held;
    if held.is_none() {
        return true;
    }
    let _ = renderer.note_flattened(source, Some(&surface));
    renderer.note_placed(&surface, extent, Transform::from(Matrix3d::IDENTITY));
    true
}

/// The parts of a context as drawn last, in the space a pane is drawn in
/// (`back` takes device pixels there): each part's planes carried from its
/// own space, and the region the part shows there, as a polygon.
fn context_pieces<R: TextureRenderer>(
    node: &Node,
    renderer: &R,
    back: iced_animate::transform::Affine,
) -> Vec<(Vec<ContextPlane>, ClipPolygon)> {
    let parts = node.context_parts.borrow();
    let mut pieces = Vec::new();
    for part in parts.iter() {
        let Some(extent) = context_extent(&part.planes, part.viewport) else {
            continue;
        };
        let Some(to_device) = resolve(renderer, part.to_device, part.space) else {
            continue;
        };
        let to_current = Homography::from(back) * to_device;
        let Some(shown) = ClipPolygon::mapped_rect(to_current, extent) else {
            continue;
        };
        let map = matrix_of_homography(to_current);
        let planes = part
            .planes
            .iter()
            .filter_map(|plane| {
                let mut plane = plane.clone();
                plane.transform = map * plane.transform;
                plane.clip = match &plane.clip {
                    Some(clip) => Some(clip.map_homography(to_current)?),
                    None => None,
                };
                Some(plane)
            })
            .collect();
        pieces.push((planes, shown));
    }
    pieces
}

/// A map noted while drawing (`to_pixels`, into the pixels of `space`'s
/// texture when it was drawn inside a recording, else the device's) carried
/// to device pixels: through where that texture was placed, its texels
/// first normalised. Noting it in a recording's own pixels and resolving it
/// at the read keeps glass right however the source is nested — a group's
/// surface composited later, or elsewhere. `None` if the texture was never
/// placed.
fn resolve<R: TextureRenderer>(
    renderer: &R,
    to_pixels: Homography,
    space: Option<(TextureCacheId, Size<u32>)>,
) -> Option<Homography> {
    let Some((texture, size)) = space else {
        return Some(to_pixels);
    };
    let placement = renderer.placement_of(texture)?;
    let normalise = Homography::from(iced_animate::transform::Affine::with_scale(
        1.0 / size.width.max(1) as f32,
        1.0 / size.height.max(1) as f32,
    ));
    Some(placement * normalise * to_pixels)
}

/// Before a pane of glass reads `source`: if it is a layer with members
/// whose flattened picture no glass asked for before, the picture is built
/// now and noted, placed as the layer is — so the pane reads the members
/// on its first frame, not on the frame after its first read registered
/// the demand (which, in an idle interface, may never come).
pub(crate) fn flatten_for_glass<R: TextureRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    viewport: Rectangle,
    frost: crate::record::Frost,
) {
    if flatten_context_for_glass(renderer, source, viewport, frost) {
        return;
    }
    let Some(flat) = FLAT.with(|flat| {
        let mut flat = flat.borrow_mut();
        flat.retain(|_, entry| entry.node.strong_count() > 0);
        flat.get(&source.id()).cloned()
    }) else {
        return;
    };
    let Some(node) = flat.node.upgrade() else {
        return;
    };
    node.forget_evicted(renderer, false);
    // A group's surface is its flattened picture, noted where it is drawn
    // — unless it is drawn in surface tiles, which no pane reads whole.
    // (A surface freed while unused — `Node::release_unused` — holds no
    // texture: built here for the pane, as a flattened picture is.)
    if node.members.borrow().is_empty()
        || (flat.picture.grouped
            && !node.surface_in_tiles.get()
            && renderer.placement_of(node.surface().id()).is_some())
    {
        return;
    }
    let device_scale = renderer.scale_factor();
    let current = iced_animate::transform::Affine::with_scale(device_scale, device_scale)
        * iced_animate::transform::Affine::from(renderer.transformation());
    let Some(back) = current.inverse() else {
        return;
    };
    let placed = Transform::from(matrix_of_homography(
        Homography::from(back) * {
            let Some(to_device) = resolve(renderer, flat.to_device, flat.space) else {
                return;
            };
            to_device
        },
    ));
    // Built as the layer's flattened plane is (in a 3D context, without the
    // members it keeps there; its overflowing members included).
    let _ = viewport;
    let Some(region) = build_flat_surface(&node, &flat.picture, renderer, flat.keeps, true) else {
        return;
    };
    let _ = renderer.note_flattened(source, Some(&node.surface()));
    renderer.note_placed(&node.surface(), region, placed);
}

/// The tiled layer whose own texture is `id`, if one was drawn and lives.
/// The derived textures (prefiltered levels, glass inputs, tiles) of the
/// tiled layer drawing into `id` the node keeps handles to, and how many of
/// those the renderer's store holds a texture for. Diagnostics only.
pub(crate) fn derived_held<R: TextureRenderer>(renderer: &R, id: TextureCacheId) -> (usize, usize) {
    let Some(node) = TILED.with(|tiled| tiled.borrow().get(&id).and_then(|s| s.node.upgrade()))
    else {
        return (0, 0);
    };
    let mut caches: Vec<TextureCache> = node
        .mips
        .borrow()
        .values()
        .map(|(c, _)| c.clone())
        .collect();
    caches.extend(
        node.glass_inputs
            .borrow()
            .values()
            .map(|input| input.cache.clone()),
    );
    caches.extend(
        node.tiles
            .borrow()
            .values()
            .map(|entry| entry.cache.clone()),
    );
    let held = caches.iter().filter(|cache| renderer.holds(cache)).count();
    (caches.len(), held)
}

pub(crate) fn tiled_source(id: TextureCacheId) -> Option<TiledSource> {
    TILED.with(|tiled| {
        let mut tiled = tiled.borrow_mut();
        // A layer that died, or that is no longer in tiles (it left them for
        // one texture: its texture is what glass reads now), is no source.
        tiled.retain(|_, source| {
            source
                .node
                .upgrade()
                .is_some_and(|node| !source.tiled || node.strategy.get() == Strategy::Tiled)
        });
        tiled.get(&id).cloned()
    })
}

/// The most texels a side of one blur input has: a pane over more is drawn
/// in parts.
const GLASS_INPUT: f32 = 1024.0;

/// The smallest cell side, in texels, glass over a tiled layer is cut at
/// (see `GlassPlan`).
const GLASS_SMALLEST: f32 = 64.0;

/// How far a cell's input reaches past the cell on each side, as a
/// fraction of its side: room for the parts of a pane cut along a cell edge
/// the layer's map turns.
const GLASS_SLACK: f32 = 0.125;

/// Glass draws a glass input is kept for unused.
const GLASS_KEEP: u64 = 16;

/// The most cells under a pane a level of glass is judged by (see
/// `draw_frosted_tiled`): the work of choosing a level stays bounded
/// however minified the layer under the pane is.
const GLASS_JUDGED_CELLS: usize = 4096;

/// Which glass input: its level (the cell side in texels, bits), its cell
/// on that level's grid from the layer's corner, and the blur's reach and
/// block (bits), which decide its footprint. Kept on the source layer's
/// node, so panes that read the same cells the same way share them.
pub(crate) type GlassKey = (u32, (i64, i64), u32, u32);

/// A part's flattened input, kept while what it shows is unchanged.
#[derive(Debug, Clone)]
pub(crate) struct GlassInput {
    cache: TextureCache,
    /// What it was recorded from: the footprint, the layer's map, and the
    /// content stamps of the tiles and members over the footprint.
    stamp: u64,
    used: u64,
}

// Glass inputs recorded, their texels and the last glass draw's plan are
// counted per drawing thread, and the settings that force a level or the
// uncached picture are the drawing thread's: see `diagnostics`.

/// A pane of glass over a tiled layer, drawn in the frame it is drawn in.
/// The pane is cut into parts of device pixels (whole pixels, so every pixel
/// belongs to one part); each part's blur input is the layer's flattened
/// picture — its tiles copied texel for texel, its members composited over —
/// over the part's footprint in the layer and a gutter around it as wide as
/// the blur reads (`Blur::gutter`), on the layer's texel grid; it is blurred
/// and composited like any source, clipped to its part. No texture holds more
/// than a part, and inside each part the blur equals the blur of the whole.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn draw_frosted_tiled<R: TextureRenderer>(
    renderer: &mut R,
    source: &TiledSource,
    bounds: Rectangle,
    clip: Rectangle,
    transform: Transform,
    opacity: f32,
    frost: crate::record::Frost,
) {
    let Some(node) = source.node.upgrade() else {
        return;
    };
    node.forget_evicted(renderer, false);
    let device_scale = renderer.scale_factor();
    let current = iced_animate::transform::Affine::with_scale(device_scale, device_scale)
        * iced_animate::transform::Affine::from(renderer.transformation());
    // The pane, and the clip, in device pixels.
    let pane_map = Homography::from(current) * transform.flatten();
    let Some(pane) = ClipPolygon::mapped_rect(pane_map, bounds).map(|pane| pane.bounds()) else {
        return;
    };
    let Some(pane) = pane.intersection(&current.bounds_of(clip)) else {
        return;
    };
    // From the layer to device pixels: through the texture it was drawn
    // into, if it was drawn inside a recording.
    let Some(to_device) = resolve(renderer, source.to_device, source.space) else {
        return;
    };
    let Some(to_layer) = to_device.inverse() else {
        return;
    };
    // From the pane's current space to the layer's device placement: how a
    // part's input is placed, for the composite of it.
    let Some(back) = current.inverse() else {
        return;
    };
    let placed = Homography::from(back) * to_device;
    let placed = Transform::from(matrix_of_homography(placed));
    // The pane in whole device pixels, and what of the layer it shows.
    let whole = Rectangle::new(
        Point::new(pane.x.floor(), pane.y.floor()),
        Size::new(
            (pane.x + pane.width).ceil() - pane.x.floor(),
            (pane.y + pane.height).ceil() - pane.y.floor(),
        ),
    );
    let Some(seen) = ClipPolygon::mapped_rect(to_layer, whole).map(|seen| seen.bounds()) else {
        return;
    };
    // Read over its flattened picture's grid: the layer's, grown to hold
    // what its members overflow it by (unless they are planes of a context
    // it keeps them in), around what the pane sees.
    let layer = source.picture.clone();
    let picture = if !source.keeps {
        surface_picture(&node, &layer, seen)
    } else if fits_grid(layer.geometry.cache_bounds, layer.geometry.texture_scale) {
        layer.clone()
    } else {
        // Longer than one grid: the window of it around what the pane sees,
        // at its own resolution.
        let extent = layer.geometry.cache_bounds;
        let (region, fitted) = window_around(
            Edges::of(extent),
            Some(seen),
            extent,
            layer.geometry.texture_scale,
        );
        regrid(&layer, region, fitted)
    };
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
    let Some(blur) = crate::blur::Blur::resolve(frost.radius, scale, frost.downscale) else {
        return;
    };
    let gutter = blur.gutter() as f32 / scale;
    // The part of the layer `local` (layout space) reads, with the gutter,
    // on the layer's grid (from its corner, in whole downscale blocks).
    let block = blur.downscale as f32 / scale;
    let input_of = |local: Rectangle| -> Option<Rectangle> {
        let local = local.expand(gutter).intersection(&extent)?;
        let snap = |value: f32, origin: f32, up: bool| {
            let blocks = (value - origin) / block;
            origin + if up { blocks.ceil() } else { blocks.floor() } * block
        };
        let x0 = snap(local.x, extent.x, false);
        let y0 = snap(local.y, extent.y, false);
        let x1 = snap(local.x + local.width, extent.x, true).min(extent.x + extent.width);
        let y1 = snap(local.y + local.height, extent.y, true).min(extent.y + extent.height);
        Some(Rectangle::new(
            Point::new(x0, y0),
            Size::new(x1 - x0, y1 - y0),
        ))
    };
    // The level: cells of a power of two texels, anchored at the layer's
    // corner, chosen by the pane's footprint (gutter included) and by what
    // is kept already.
    let plan = GlassPlan::new(seen, scale, gutter * scale, blur.downscale);
    let call = node.glass_calls.get() + 1;
    node.glass_calls.set(call);
    let map = to_device.to_array();
    let fresh_input = |side: f32,
                       cell: (i64, i64)|
     -> Option<(GlassKey, Rectangle, Size<u32>, u64)> {
        let units = side / scale;
        let rect = Rectangle::new(
            Point::new(
                extent.x + cell.0 as f32 * units,
                extent.y + cell.1 as f32 * units,
            ),
            Size::new(units, units),
        );
        // The slack, and one downscale block for the bilinear read of the
        // blurred derivative around a point (the gutter is the blur's own
        // reach).
        let region = input_of(rect.expand(units * GLASS_SLACK + block))?;
        let physical = Size::new(
            (region.width * scale).round().max(1.0) as u32,
            (region.height * scale).round().max(1.0) as u32,
        );
        let key: GlassKey = (side.to_bits(), cell, gutter.to_bits(), blur.downscale);
        // Its members drawn into it or not (kept in 3D) is part of it.
        let stamp = glass_stamp(&node, &layer, region, physical, &map) ^ u64::from(source.keeps);
        Some((key, region, physical, stamp))
    };
    // Of the levels it may take, the one that records least now; among
    // those, the one whose cells were used last; else the ideal one. That is
    // the hysteresis: a pane resized back and forth across a boundary stays
    // on the level whose cells it has, and panes reading the same cells the
    // same way agree.
    let side = {
        let inputs = node.glass_inputs.borrow();
        let judge = |side: f32| -> (f32, u64) {
            let mut cost = 0.0;
            let mut recent = 0;
            // A level with more cells under the pane than any pane reads at
            // a sensible size (heavily minified) is not judged cell by cell:
            // it costs everything, and the ideal level is taken.
            if cells_over(seen, extent, side / scale)
                .nth(GLASS_JUDGED_CELLS)
                .is_some()
            {
                return (f32::INFINITY, 0);
            }
            for (key, _, physical, stamp) in
                cells_over(seen, extent, side / scale).filter_map(|cell| fresh_input(side, cell))
            {
                match inputs.get(&key) {
                    Some(kept) if kept.stamp == stamp => recent = recent.max(kept.used),
                    _ => cost += physical.width as f32 * physical.height as f32,
                }
            }
            (cost, recent)
        };
        let mut best = (plan.ideal, judge(plan.ideal));
        for side in plan.neighbours() {
            let judged = judge(side);
            if judged.0 < best.1.0 || (judged.0 == best.1.0 && judged.1 > best.1.1) {
                best = (side, judged);
            }
        }
        best.0
    };
    let side = crate::diagnostics::settings().glass_level.unwrap_or(side);
    let units = side / scale;
    let slack = units * GLASS_SLACK;
    // The pane cut, in whole device pixels, into parts whose pixel centres'
    // preimages lie in one cell grown by the slack: drawn from that cell. A
    // pane reads its backdrop at pixel centres only (a bilinear read of the
    // blurred derivative), so what a part needs is the preimage of its
    // centres, grown by the bilinear read and the blur's reach — which the
    // input holds past the slack. A one-pixel part is one point, in one
    // cell: the cut always ends, under any minification.
    let cell_of = |point: Point| {
        (
            ((point.x - extent.x) / units).floor() as i64,
            ((point.y - extent.y) / units).floor() as i64,
        )
    };
    let mut parts = vec![whole];
    let mut ready: Vec<(Rectangle, (i64, i64))> = Vec::new();
    while let Some(part) = parts.pop() {
        let centres = Rectangle::new(
            Point::new(part.x + 0.5, part.y + 0.5),
            Size::new(part.width - 1.0, part.height - 1.0),
        );
        let preimage = if centres.width <= 0.0 && centres.height <= 0.0 {
            to_layer
                .map_point(centres.position())
                .map(|point| Rectangle::new(point, Size::ZERO))
        } else {
            ClipPolygon::mapped_rect(to_layer, centres.expand(1e-3)).map(|p| p.bounds())
        };
        let Some(preimage) = preimage else {
            continue;
        };
        let cell = cell_of(preimage.center());
        let grown = Rectangle::new(
            Point::new(
                extent.x + cell.0 as f32 * units - slack,
                extent.y + cell.1 as f32 * units - slack,
            ),
            Size::new(units + 2.0 * slack, units + 2.0 * slack),
        );
        let inside = grown.x <= preimage.x
            && grown.y <= preimage.y
            && grown.x + grown.width >= preimage.x + preimage.width
            && grown.y + grown.height >= preimage.y + preimage.height;
        if inside || (part.width <= 1.0 && part.height <= 1.0) {
            // (A one-pixel part's preimage is its centre: always inside.)
            ready.push((part, cell));
            continue;
        }
        let (half_w, half_h) = ((part.width / 2.0).floor(), (part.height / 2.0).floor());
        let xs = if half_w >= 1.0 {
            vec![(part.x, half_w), (part.x + half_w, part.width - half_w)]
        } else {
            vec![(part.x, part.width)]
        };
        let ys = if half_h >= 1.0 {
            vec![(part.y, half_h), (part.y + half_h, part.height - half_h)]
        } else {
            vec![(part.y, part.height)]
        };
        for (x, w) in &xs {
            for (y, h) in &ys {
                parts.push(Rectangle::new(Point::new(*x, *y), Size::new(*w, *h)));
            }
        }
    }
    let mut cells_used = std::collections::HashSet::new();
    let uncached = crate::diagnostics::settings().glass_uncached;
    for (part, cell) in ready {
        let Some((key, region, physical, stamp)) = fresh_input(side, cell) else {
            continue;
        };
        let first = cells_used.insert(cell);
        let (input, record) = {
            node.glass_used.set(true);
            let mut inputs = node.glass_inputs.borrow_mut();
            let entry = inputs.entry(key).or_insert_with(|| GlassInput {
                cache: TextureCache::new(),
                stamp: stamp.wrapping_add(1),
                used: call,
            });
            entry.used = call;
            let record = first && (uncached || entry.stamp != stamp);
            entry.stamp = stamp;
            (entry.cache.clone(), record)
        };
        if record {
            input.invalidate();
            crate::diagnostics::add(|local| &local.glass_records, 1);
            crate::diagnostics::add(
                |local| &local.glass_texels,
                u64::from(physical.width) * u64::from(physical.height),
            );
            let origin = Vector::new(-region.x, -region.y);
            let _ = renderer.record(&input, physical, scale, |r| {
                r.with_translation(origin, |r| {
                    draw_flattened(&node, &layer, r, region, source.keeps);
                });
            });
        }
        if first {
            // Placed as the layer is, and read as a window of the layer's
            // texel grid: every cell, at every level, and the layer in one
            // texture compute the same weights for the same point.
            let offset = |value: f32, origin: f32| ((value - origin) * scale).round();
            renderer.note_window(
                &input,
                Some([
                    offset(region.x, extent.x),
                    offset(region.y, extent.y),
                    picture.geometry.physical.width as f32,
                    picture.geometry.physical.height as f32,
                ]),
            );
            renderer.note_placed(&input, extent, placed);
        }
        let Some(part_clip) = back.bounds_of(part).intersection(&clip) else {
            continue;
        };
        renderer.with_layer(part_clip, |r| {
            r.draw_frosted(&input, bounds, part_clip, transform, opacity, frost);
        });
    }
    crate::diagnostics::local(|local| {
        local
            .glass_plan
            .set((side, plan.footprint, gutter * scale, cells_used.len()));
    });
    node.glass_inputs
        .borrow_mut()
        .retain(|_, input| input.used + GLASS_KEEP > call);
}

/// The cells, of `units` a side from `extent`'s corner, that `seen` meets
/// within `extent` (past it there is nothing to read): never more than
/// the extent's, however far or large `seen` is; none for a `seen` that is
/// not finite.
fn cells_over(seen: Rectangle, extent: Rectangle, units: f32) -> impl Iterator<Item = (i64, i64)> {
    let units = f64::from(units);
    let range = |start: f32, length: f32, origin: f32, size: f32| {
        let cells = (f64::from(size) / units).ceil();
        let first = ((f64::from(start) - f64::from(origin)) / units).floor();
        let last = ((f64::from(start) + f64::from(length) - f64::from(origin)) / units)
            .ceil()
            .max(first + 1.0);
        // A NaN is no cell (before `max` and `min`, which drop it).
        if first.is_nan() || last.is_nan() || units.is_nan() || units <= 0.0 {
            return 0..0;
        }
        let (first, last) = (first.max(0.0), last.min(cells));
        if first >= last {
            return 0..0;
        }
        first as i64..last as i64
    };
    let columns = range(seen.x, seen.width, extent.x, extent.width);
    range(seen.y, seen.height, extent.y, extent.height)
        .flat_map(move |y| columns.clone().map(move |x| (x, y)))
}

/// The levels a pane's glass may be cut at, and the one its footprint asks
/// for. A level is a cell side `S` of a power of two texels, from 64 to the
/// largest whose input — the cell grown by the slack (`S / 8` each side),
/// one downscale block `d` and the gutter `g` — fits:
/// `1.25 S + 2(g + d) ≤ 1024`. The ideal level is the smallest `S` at least
/// the footprint `F` (the pane's preimage, gutter included, in texels), so
/// that the pane meets at most two cells along each axis — four in all, a
/// corner crossed or not; a larger `F` than the largest level takes more
/// cells. Any level is correct under any minification: the pane reads at
/// pixel centres, so a one-pixel part needs only the input around one
/// point.
#[derive(Debug, Clone, Copy)]
struct GlassPlan {
    ideal: f32,
    smallest: f32,
    largest: f32,
    footprint: f32,
}

impl GlassPlan {
    fn new(seen: Rectangle, scale: f32, gutter: f32, downscale: u32) -> Self {
        let footprint = seen.width.max(seen.height) * scale + 2.0 * gutter;
        let margin = 2.0 * (gutter + downscale as f32);
        let mut largest = GLASS_SMALLEST;
        while (largest * 2.0) * (1.0 + 2.0 * GLASS_SLACK) + margin <= GLASS_INPUT {
            largest *= 2.0;
        }
        let smallest = GLASS_SMALLEST;
        let mut ideal = smallest;
        while ideal < largest && ideal < footprint {
            ideal *= 2.0;
        }
        Self {
            ideal,
            smallest,
            largest,
            footprint,
        }
    }

    /// The levels beside the ideal one, that it may keep instead.
    fn neighbours(self) -> impl Iterator<Item = f32> {
        [self.ideal / 2.0, self.ideal * 2.0]
            .into_iter()
            .filter(move |side| *side >= self.smallest && *side <= self.largest)
    }
}

/// What a glass input over `region` shows: the footprint and its size, the
/// layer's map to the device, its picture, and the content stamps of its
/// own tiles and of the members over the footprint, with where each member
/// is placed.
fn glass_stamp(
    node: &Node,
    picture: &Picture,
    region: Rectangle,
    physical: Size<u32>,
    map: &[f32; 9],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let geometry = picture.geometry;
    for value in [
        region.x,
        region.y,
        region.width,
        region.height,
        geometry.texture_scale,
        geometry.content_bounds.x,
        geometry.content_bounds.y,
        geometry.content_bounds.width,
        geometry.content_bounds.height,
        geometry.cache_bounds.x,
        geometry.cache_bounds.y,
        geometry.cache_bounds.width,
        geometry.cache_bounds.height,
    ]
    .iter()
    .chain(map)
    {
        value.to_bits().hash(&mut hasher);
    }
    (physical.width, physical.height).hash(&mut hasher);
    node.tile_version.get().hash(&mut hasher);
    // In one texture (a flattened picture too large for one, read in
    // parts): what that texture holds.
    if node.strategy.get() != Strategy::Tiled {
        let own = node.own.borrow();
        (own.id(), own.record_count(), own.generation()).hash(&mut hasher);
    }
    surface_stamp(node, picture, region, region, &|member| {
        member.total_version()
    })
    .hash(&mut hasher);
    // Where each member over the footprint lands, and how.
    for member in node.members.borrow().iter() {
        let Some(shown) = member.picture.get() else {
            continue;
        };
        let to_node = then(
            Some(
                picture.perspective.unwrap_or(Matrix3d::IDENTITY)
                    * matrix_of(member.attachment.get().relative),
            ),
            shown.composite.transform.to_matrix(),
        );
        let lands = ClipPolygon::mapped_rect(to_node.flatten(), shown.geometry.cache_bounds)
            .is_some_and(|drawn| drawn.bounds().intersection(&region).is_some());
        if !lands {
            continue;
        }
        (Rc::as_ptr(member) as usize).hash(&mut hasher);
        for value in to_node.to_array() {
            value.to_bits().hash(&mut hasher);
        }
        shown.composite.opacity.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

/// A layer's flattened picture over `region` of its layout space, in its
/// own space: its own tiles copied texel for texel and its members
/// composited over, as a group surface holds it.
fn draw_flattened<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    region: Rectangle,
    keeps: bool,
) {
    // Not in tiles (a flattened layer too large for one texture with its
    // overflow): its own texture, whole.
    if node.strategy.get() != Strategy::Tiled {
        let own = node.own.borrow().clone();
        renderer.draw_cached(
            &own,
            picture.geometry.cache_bounds,
            picture.geometry.content_bounds,
            region,
            Composite::new(FilterQuality::Bilinear),
        );
        if !keeps {
            render_members(node, renderer, None, picture.perspective, None, region);
        }
        return;
    }
    let tiles = node.tiles.borrow().clone();
    let version = node.tile_version.get();
    let grid = addressed(node, picture);
    for (key, entry) in tiles {
        if entry.version != version {
            continue;
        }
        let Some(tile) = tile_of(&grid, key) else {
            continue;
        };
        if tile.texture.intersection(&region).is_none() {
            continue;
        }
        draw_tile(
            renderer,
            &entry.cache,
            &grid,
            &tile,
            picture.geometry.content_bounds,
            region,
            &Composite::new(FilterQuality::Bilinear),
        );
    }
    if !keeps {
        render_members(node, renderer, None, picture.perspective, None, region);
    }
}

/// The 3×3 map as a 4×4 one, its depth untouched.
fn matrix_of_homography(map: Homography) -> Matrix3d {
    let h = map.to_array();
    Matrix3d::new([
        h[0], h[3], 0.0, h[6], //
        h[1], h[4], 0.0, h[7], //
        0.0, 0.0, 1.0, 0.0, //
        h[2], h[5], 0.0, h[8],
    ])
}

/// The edges of a part of `extent` that owns everything: see
/// `Composite::owned`.
fn everything(extent: Rectangle) -> [f32; 4] {
    [
        open_edge(extent, extent.x, -1.0),
        open_edge(extent, extent.y, -1.0),
        open_edge(extent, extent.x + extent.width, 1.0),
        open_edge(extent, extent.y + extent.height, 1.0),
    ]
}

/// An edge past `edge` of `extent` (outwards: `direction` `-1` or `1`)
/// that nothing drawn of it reaches: an open end of the part a tile owns.
/// Relative to the extent, so it holds wherever the layer lies and however
/// large it is — sixty-four times its longer side past it — and finite (at
/// most `f32::MAX`), so the composite's arithmetic stays finite.
fn open_edge(extent: Rectangle, edge: f32, direction: f64) -> f32 {
    let reach = 64.0 * f64::from(extent.width.max(extent.height)).max(1.0);
    (f64::from(edge) + direction * reach).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
}

/// The rectangle of [`everything`].
fn everything_rect(extent: Rectangle) -> Rectangle {
    owned_rect(everything(extent), extent.expand(1.0))
}

/// The part edges `[left, top, right, bottom]` own, as a rectangle: an open
/// end cut at `bounds` (what is drawn and a margin, past which it owns
/// nothing anyone draws), so it stays a rectangle `f32` can hold.
fn owned_rect([left, top, right, bottom]: [f32; 4], bounds: Rectangle) -> Rectangle {
    let (left, top) = (left.max(bounds.x), top.max(bounds.y));
    let right = right.min(bounds.x + bounds.width);
    let bottom = bottom.min(bounds.y + bounds.height);
    let length = |from: f32, to: f32| {
        (f64::from(to) - f64::from(from)).clamp(0.0, f64::from(f32::MAX)) as f32
    };
    Rectangle::new(
        Point::new(left, top),
        Size::new(length(left, right), length(top, bottom)),
    )
}

/// A node's own texture prefiltered for `composite`: halved, by area
/// averages in linear light (`reduce.rs`), as many times as its texels are
/// finer than the device pixels its visible part covers (the map's largest
/// stretch at that part's corners and centre), with the texels per unit
/// of that level. `None` when it is not minified by two or more, nothing
/// of it is in view, or what is in view reaches the eye's plane. The levels
/// are kept per node and made again when its texture is recorded again.
fn mip<R: TextureRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    composite: &Composite,
    viewport: Rectangle,
) -> Option<(TextureCache, f32)> {
    let geometry = picture.geometry;
    // What of it is in view: its finest detail there decides. One level
    // serves the whole texture, so the level is the finest any visible
    // point needs — never coarser than a pixel shows anywhere it is drawn.
    let visible = visible_local(picture, composite, viewport)?;
    let map = composite.transform.flatten();
    let points = [
        Point::new(visible.x, visible.y),
        Point::new(visible.x + visible.width, visible.y),
        Point::new(visible.x, visible.y + visible.height),
        Point::new(visible.x + visible.width, visible.y + visible.height),
        visible.center(),
    ];
    // Under perspective the stretch is largest at a corner (where `w` is
    // least). A visible corner at or behind the eye's plane has none to
    // measure: the view runs up to the plane, magnified without bound
    // there, so it needs full resolution (round 8: dropping such a corner
    // picked a coarse level for a layer magnified where it was hit).
    let mut stretch = 0.0_f32;
    for point in points {
        stretch = stretch.max(stretch_at(map, point)?);
    }
    let stretch = stretch * device_scale(renderer);
    if stretch.is_nan() || stretch <= 0.0 {
        return None;
    }
    let level = (geometry.texture_scale / stretch).log2().floor();
    if level.is_nan() || level < 1.0 {
        return None;
    }
    let level = (level as u32).min(MAX_LEVEL);
    let scale = geometry.texture_scale / (1_u32 << level) as f32;
    let size = Size::new(
        geometry.physical.width.div_ceil(1 << level),
        geometry.physical.height.div_ceil(1 << level),
    );
    let version = node.own.borrow().record_count();
    node.forget_evicted(renderer, false);
    let texture = {
        node.mips_used.set(true);
        let mut mips = node.mips.borrow_mut();
        mips.retain(|_, (_, at)| *at == version);
        mips.get(&level).map(|(texture, _)| texture.clone())
    };
    let texture = if let Some(texture) = texture {
        texture
    } else {
        let texture = TextureCache::new();
        let own = node.own.borrow().clone();
        if !renderer.reduce(&own, &texture, level, (0, 0), size, scale, None) {
            return None;
        }
        let _ = node
            .mips
            .borrow_mut()
            .insert(level, (texture.clone(), version));
        texture
    };
    Some((texture, scale))
}

/// A tiled layer's level-0 grid: its columns and rows of tiles. The grid
/// tiles are addressed on has at most [`MAX_GRID_TEXELS`] texels a side
/// ([`addressed`], `surface_picture`), `2^MAX_TILE_LEVEL` tiles; a longer
/// one would be cut there rather than overflow.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
fn grid(picture: &Picture) -> (i32, i32) {
    let content = picture.geometry.cache_bounds;
    let side = TILE_TEXELS / picture.geometry.texture_scale.max(f32::MIN_POSITIVE);
    let cells = |length: f32| {
        // A saturating cast: a NaN is no cell, infinity the most.
        ((length / side).ceil() as i64).clamp(1, 1 << MAX_TILE_LEVEL) as i32
    };
    (cells(content.width), cells(content.height))
}

/// The tile of a layer at `key`, if its cell is in the layer.
pub(crate) fn tile_of(picture: &Picture, (level, x, y): TileKey) -> Option<Tile> {
    crate::diagnostics::add(|local| &local.tile_visits, 1);
    let geometry = picture.geometry;
    let content = geometry.cache_bounds;
    let scale = geometry.texture_scale.max(f32::MIN_POSITIVE);
    if level > MAX_TILE_LEVEL || x < 0 || y < 0 {
        return None;
    }
    let side = f64::from(TILE_TEXELS) / f64::from(scale);
    let (columns, rows) = grid(picture);
    let (columns, rows) = (i64::from(columns), i64::from(rows));
    // Each edge computed once, from its level-0 index, exactly and rounded
    // once: tiles either side of it, at whatever levels, test against the
    // same number, the grid line nearest the true one.
    let edge_x = |i: i64| (f64::from(content.x) + i as f64 * side) as f32;
    let edge_y = |i: i64| (f64::from(content.y) + i as f64 * side) as f32;
    let span = 1_i64 << level;
    let (x0, y0) = (i64::from(x) * span, i64::from(y) * span);
    if x0 >= columns || y0 >= rows {
        return None;
    }
    let (x1, y1) = ((x0 + span).min(columns), (y0 + span).min(rows));
    let rect = Rectangle::new(
        Point::new(edge_x(x0), edge_y(y0)),
        Size::new(edge_x(x1) - edge_x(x0), edge_y(y1) - edge_y(y0)),
    )
    .intersection(&content)?;
    // Open-ended along the content's own edges: past them by far more than
    // anything drawn of the layer reaches, wherever it lies.
    let edges = [
        if x0 == 0 {
            open_edge(content, content.x, -1.0)
        } else {
            edge_x(x0)
        },
        if y0 == 0 {
            open_edge(content, content.y, -1.0)
        } else {
            edge_y(y0)
        },
        if x1 >= columns {
            open_edge(content, content.x + content.width, 1.0)
        } else {
            edge_x(x1)
        },
        if y1 >= rows {
            open_edge(content, content.y + content.height, 1.0)
        } else {
            edge_y(y1)
        },
    ];
    let tile_scale = scale / span as f32;
    Some(Tile {
        key: (level, x, y),
        scale: tile_scale,
        texture: anchored(
            rect.expand(GUTTER_TEXELS / tile_scale),
            picture.grown_from.map(|extent| extent.position()),
            tile_scale,
        ),
        owned: owned_rect(edges, content.expand(side as f32)),
        edges,
    })
}

/// A tile's `texture` (what it records) with its near edges moved out to
/// the texel grid of its level from `anchor` (`None`: left as it is), its
/// far edges kept, in whole texels of `scale` per unit: so a tile's texels
/// sit on its level's grid from the layer's corner wherever the grid it is
/// addressed on starts. Less than one texel of the level is added: what the
/// tile owns, its gutter and its partition are unchanged.
fn anchored(texture: Rectangle, anchor: Option<Point>, scale: f32) -> Rectangle {
    let Some(anchor) = anchor else {
        return texture;
    };
    let unit = 1.0 / f64::from(scale);
    // In `f64`: exact on the grid however far the anchor lies.
    let span = |start: f32, length: f32, anchor: f32| {
        let (start, anchor) = (f64::from(start), f64::from(anchor));
        let from = anchor + ((start - anchor) / unit).floor() * unit;
        let to = start + f64::from(length);
        let texels = ((to - from) / unit).ceil().max(1.0);
        (from, texels * unit)
    };
    let (x, width) = span(texture.x, texture.width, anchor.x);
    let (y, height) = span(texture.y, texture.height, anchor.y);
    let narrow = |value: f64| value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
    Rectangle::new(
        Point::new(narrow(x), narrow(y)),
        Size::new(narrow(width), narrow(height)),
    )
}

/// What a group surface tile over `region` (in the node's layout space)
/// shows, as a number: its own tiles over `owned` (the part it draws) with
/// their generations, the perspective its
/// members are seen through, and of each member that lands in the region,
/// its identity and — drawn from one texture — its subtree's versions, or —
/// tiled — its picture, content version and which of its recorded tiles
/// land in the region (and their members'). A tile is recorded again when
/// this changes: when a member tile over it is recorded, not when one
/// elsewhere is.
/// What a surface tile (or a glass input) over `region` shows: its own
/// tiles over `owned`, its perspective, and each member landing in it —
/// where and how it is placed, recursively, and `content(member)` for what
/// it holds.
fn surface_stamp(
    node: &Node,
    picture: &Picture,
    region: Rectangle,
    owned: Rectangle,
    content: &dyn Fn(&Rc<Node>) -> u64,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    // Its own tiles over the part it owns, as last recorded: its gutter
    // holds the same texels from its own tile's gutter, whatever its
    // neighbours' state.
    let grid = addressed(node, picture);
    let mut own: Vec<(TileKey, u64)> = node
        .tiles
        .borrow()
        .iter()
        .filter(|(key, _)| {
            tile_of(&grid, **key).is_some_and(|tile| tile.owned.intersection(&owned).is_some())
        })
        .map(|(key, entry)| (*key, entry.generation))
        .collect();
    own.sort_unstable();
    own.hash(&mut hasher);
    if let Some(perspective) = picture.perspective {
        for value in perspective.to_array() {
            value.to_bits().hash(&mut hasher);
        }
    }
    let lands = |map: Matrix3d, rect: Rectangle| {
        ClipPolygon::mapped_rect(map.flatten(), rect)
            .is_some_and(|drawn| drawn.bounds().intersection(&region).is_some())
    };
    for member in node.members.borrow().iter() {
        let Some(shown) = member.picture.get() else {
            continue;
        };
        let to_node = then(
            Some(
                picture.perspective.unwrap_or(Matrix3d::IDENTITY)
                    * matrix_of(member.attachment.get().relative),
            ),
            shown.composite.transform.to_matrix(),
        );
        if !lands(to_node, shown.geometry.cache_bounds) {
            continue;
        }
        (Rc::as_ptr(member) as usize).hash(&mut hasher);
        content(member).hash(&mut hasher);
        if member.strategy.get() == Strategy::Tiled {
            member.tile_version.get().hash(&mut hasher);
            let shown = addressed(member, &shown);
            let mut landing: Vec<(TileKey, u64)> = member
                .tiles
                .borrow()
                .iter()
                .filter(|(key, _)| {
                    tile_of(&shown, **key).is_some_and(|tile| lands(to_node, tile.texture))
                })
                .map(|(key, entry)| (*key, entry.generation))
                .collect();
            landing.sort_unstable();
            landing.hash(&mut hasher);
        }
    }
    hasher.finish()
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
    fn add(&mut self, footprint: &Damage) {
        match (&mut *self, footprint) {
            (Damage::Whole, _) | (_, Damage::None) => {}
            (_, Damage::Whole) => *self = Damage::Whole,
            (Damage::None, Damage::Regions(regions)) => *self = Damage::Regions(regions.clone()),
            (Damage::Regions(mine), Damage::Regions(regions)) => mine.extend(regions),
        }
    }

    fn meets(&self, rect: Rectangle) -> bool {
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
    footprint: Damage,
    placement: u64,
    untold: u64,
}

/// What `node`'s members changed since it last drew, in its layout space.
/// Each member is accounted for on its own before anything is combined:
/// the regions it told; where it changed with nothing told for it (an
/// untold record anywhere in its subtree, or "everything" told), or moved,
/// grew or shrank, its whole old and new footprints; a member that joins
/// or leaves, its footprint.
fn member_damage(node: &Node, picture: &Picture) -> Damage {
    let told = std::mem::take(&mut *node.member_told.borrow_mut());
    let mut states = node.member_states.borrow_mut();
    let members = node.members.borrow();
    let mut damage = Damage::None;
    let mut seen = std::collections::HashSet::new();
    for member in members.iter() {
        let at = Rc::as_ptr(member) as usize;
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
fn untold(node: &Node) -> u64 {
    node.members
        .borrow()
        .iter()
        .fold(node.untold.get(), |sum, member| {
            sum.wrapping_add(untold(member))
        })
}

/// What `node`'s subtree may cover where `to_current` carries its layout
/// space (as `render` draws it): each texture's extent grown by its reach
/// ([`Node::reach`]) and carried, its members' likewise, as bounds cut at
/// the eye's plane. Everything when a map is not finite, under a warp, or
/// in a 3D rendering context.
fn footprint(node: &Node, to_current: Matrix3d) -> Damage {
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
fn covered(node: &Node, to_current: Matrix3d, grow: bool, bound: bool) -> Damage {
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
    let extent = if grow {
        picture.geometry.cache_bounds.expand(node.reach())
    } else {
        picture.geometry.cache_bounds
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

/// `covered` cut to an explicit clip of a member (its attachment's, in the
/// parent's layout space) carried by `carried`, as `render_members` cuts it.
fn clipped(covered: Damage, clip: Option<Rectangle>, carried: Matrix3d) -> Damage {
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
fn placement(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    format!("{:?}{:?}", node.picture.get(), node.attachment.get()).hash(&mut hasher);
    (node.strategy.get() as u8).hash(&mut hasher);
    for member in node.members.borrow().iter() {
        (Rc::as_ptr(member) as usize).hash(&mut hasher);
        placement(member).hash(&mut hasher);
    }
    hasher.finish()
}

/// The four cells a tile splits into, a level finer.
fn children((level, x, y): TileKey) -> [TileKey; 4] {
    let level = level - 1;
    [
        (level, 2 * x, 2 * y),
        (level, 2 * x + 1, 2 * y),
        (level, 2 * x, 2 * y + 1),
        (level, 2 * x + 1, 2 * y + 1),
    ]
}

/// The tiles of a tiled node shown within `viewport`, each recorded texture
/// with its tile. Planning, it notes them as wanted instead, and asks for
/// the node to be reached if any is missing or stale.
fn tiles<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    composite: &Composite,
    viewport: Rectangle,
) -> Vec<(TextureCache, Tile)> {
    aim(node, picture, visible_local(picture, composite, viewport));
    let picture = &addressed(node, picture);
    let visible = visible_tiles(picture, composite, viewport, device_scale(renderer));
    want(node, &visible);
    if PLANNING.with(Cell::get) {
        return Vec::new();
    }
    recorded(node, visible)
}

/// Notes `tiles` as wanted by the plan under way, if one is, and asks for
/// the node to be reached if any is missing or stale.
fn want(node: &Rc<Node>, tiles: &[Tile]) {
    if !PLANNING.with(Cell::get) {
        return;
    }
    let plan = PLAN.with(Cell::get);
    let version = node.tile_version.get();
    let mut wanted = node.wanted.borrow_mut();
    if wanted.0 != plan {
        *wanted = (plan, Vec::new());
    }
    let recorded = node.tiles.borrow();
    for tile in tiles {
        if !wanted.1.iter().any(|t| t.key == tile.key) {
            if recorded
                .get(&tile.key)
                .is_none_or(|entry| entry.version != version)
            {
                node.needs_tiles.set(true);
            }
            wanted.1.push(*tile);
        }
    }
    if node.needs_tiles.get() {
        node.mark_pending();
    }
}

/// Those of `tiles` recorded from the current content, with their textures.
fn recorded(node: &Node, tiles: Vec<Tile>) -> Vec<(TextureCache, Tile)> {
    let version = node.tile_version.get();
    let recorded = node.tiles.borrow();
    tiles
        .into_iter()
        .filter_map(|tile| {
            let entry = recorded.get(&tile.key)?;
            (entry.version == version).then(|| (entry.cache.clone(), tile))
        })
        .collect()
}

/// How far from its layout origin, in texels of a tile's level, a layer's
/// tiles are composited from an origin of their own (see [`draw_tile`]):
/// `2^16`, where `f32` still resolves a texel to `1/256`.
const REBASE_TEXELS: f32 = 65_536.0;

/// Draws one tile of `picture` from `texture`, as [`tile_composite`]
/// composites it, its content `content`.
///
/// Every number the composite works with — the map's translation, the
/// tile's and the layer's rectangles, the part it owns — is measured from
/// the layer's grid, so on both backends `f32` resolves a texel only to
/// `|x|·scale·2^-24` of one at `x` units from the origin: past `2^16`
/// texels the backends' arithmetic (a homography from the fragment's
/// position on the GPU, an affine map on the CPU) rounds apart, by up to
/// a whole texel at the far end of a `2^24`-texel grid. There, under a 2D
/// map without a warp, the tile is composited from its own corner instead:
/// the map composed with the move to it in `f64`, every rectangle measured
/// from it in `f64`, and the layer's rectangle cut to two tiles around it
/// (its real edges kept where they are that near, so they ramp as before;
/// the cut ones lie past what the tile owns, farther than any edge ramp
/// reaches). Every number is then small: the backends agree as they do
/// near the origin. Near the origin, under perspective or a warp (whose
/// cut at the eye's plane and whose quad are the whole layer's), the
/// layer's own arithmetic is kept, bit for bit.
#[allow(clippy::too_many_arguments)]
fn draw_tile<R: TextureRenderer>(
    renderer: &mut R,
    texture: &TextureCache,
    picture: &Picture,
    tile: &Tile,
    content: Rectangle,
    viewport: Rectangle,
    composite: &Composite,
) {
    let whole = grid_rect(picture, tile.scale);
    // A group's painted shape, unless it is just the grid rectangle the
    // quad ramps on (see `cut_for`).
    let cut = cut_for(composite.cut.as_ref(), whole);
    let reach = [
        whole.x,
        whole.y,
        whole.x + whole.width,
        whole.y + whole.height,
    ]
    .into_iter()
    .fold(0.0_f32, |far, value| far.max(value.abs()))
        * tile.scale;
    let affine = composite.transform.to_affine();
    let Some(affine) = affine.filter(|_| reach > REBASE_TEXELS && !composite.warp.is_live()) else {
        renderer.draw_cached(
            texture,
            tile.texture,
            content,
            viewport,
            tile_composite(composite, picture, tile).cut(cut),
        );
        return;
    };
    let origin = (f64::from(tile.texture.x), f64::from(tile.texture.y));
    let narrow = |value: f64| value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
    let from = |x: f32, y: f32| {
        Point::new(
            narrow(f64::from(x) - origin.0),
            narrow(f64::from(y) - origin.1),
        )
    };
    // The map from the tile's corner: the layer's after the move to it.
    let map = affine.to_array().map(f64::from);
    let moved = iced_animate::transform::Affine::new(
        map[0] as f32,
        map[1] as f32,
        map[2] as f32,
        map[3] as f32,
        narrow(map[0] * origin.0 + map[2] * origin.1 + map[4]),
        narrow(map[1] * origin.0 + map[3] * origin.1 + map[5]),
    );
    // The layer's rectangle within two tiles of this one, on its grid.
    let margin = 2.0 * f64::from(TILE_TEXELS) / f64::from(tile.scale);
    let (width, height) = (
        f64::from(tile.texture.width),
        f64::from(tile.texture.height),
    );
    let x0 = (f64::from(whole.x) - origin.0).max(-margin);
    let y0 = (f64::from(whole.y) - origin.1).max(-margin);
    let x1 = (f64::from(whole.x) + f64::from(whole.width) - origin.0).min(width + margin);
    let y1 = (f64::from(whole.y) + f64::from(whole.height) - origin.1).min(height + margin);
    let near = Rectangle::new(
        Point::new(narrow(x0), narrow(y0)),
        Size::new(narrow(x1 - x0), narrow(y1 - y0)),
    );
    let [left, top, right, bottom] = tile.edges;
    let (left_top, right_bottom) = (from(left, top), from(right, bottom));
    let edges = [left_top.x, left_top.y, right_bottom.x, right_bottom.y];
    let content = Rectangle::new(from(content.x, content.y), content.size());
    // The cut moved to the tile's corner as `near` is: in `f64`, each edge
    // held within `margin` of the tile so every number stays small.
    let cut = cut.and_then(|cut| cut.moved(origin, [0.0, 0.0, width, height], margin));
    let mut composite = composite
        .clone()
        .owned(Some((edges, near, tile.scale)))
        .cut(cut);
    composite.transform = Transform::from(moved);
    renderer.draw_cached(
        texture,
        Rectangle::new(Point::ORIGIN, tile.texture.size()),
        content,
        viewport,
        composite,
    );
}

/// The composite of one tile: the layer's, reading the tile's texture as
/// its part of the layer's grid.
fn tile_composite(composite: &Composite, picture: &Picture, tile: &Tile) -> Composite {
    composite.clone().owned(Some((
        tile.edges,
        grid_rect(picture, tile.scale),
        tile.scale,
    )))
}

/// The layer's rectangle a tile of `picture` at `scale` texels per unit is
/// composited through: where the compositor finds the texel grid the tile
/// lies on (`geometry::tile_window`), and the edges it ramps on. A grid
/// anchored elsewhere ([`Picture::grown_from`]) has its near edges moved out to
/// that grid at the tile's level — by less than one of its texels, over
/// what is transparent (the grid holds all there is) — its far edges kept.
fn grid_rect(picture: &Picture, scale: f32) -> Rectangle {
    let whole = picture.geometry.cache_bounds;
    let Some(extent) = picture.grown_from else {
        return whole;
    };
    let moved = anchored(whole, Some(extent.position()), scale);
    let narrow = |value: f64| value.clamp(0.0, f64::from(f32::MAX)) as f32;
    let right = f64::from(whole.x) + f64::from(whole.width);
    let bottom = f64::from(whole.y) + f64::from(whole.height);
    Rectangle::new(
        moved.position(),
        Size::new(
            narrow(right - f64::from(moved.x)),
            narrow(bottom - f64::from(moved.y)),
        ),
    )
}

/// The group surface of a tiled node, in tiles of the same quadtree as its
/// own: each its own tile copied texel for texel (or, warped, every own tile
/// that lands in it) with its members composited over, in its own space.
/// Only tiles newly shown or made stale by a change are recorded; tiles out
/// of sight are dropped. `keeps`: its members are planes of a 3D context
/// of their own, not part of it. Planning, it plans what the tiles will
/// show instead.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)] // one surface, read top to bottom
fn surface_tiles<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    keeps: bool,
    warp: crate::warp::Warp,
) -> (Vec<(TextureCache, Tile)>, Picture) {
    // The surface's own grid: the layer's extent grown to hold what its
    // members overflow it by (overflow is visible), on the layer's texel
    // grid. Its own tiles keep the layer's grid; they are drawn into every
    // surface tile they meet.
    let tiled = node.strategy.get() == Strategy::Tiled;
    if tiled {
        aim(node, picture, visible_local(picture, drawn, viewport));
    }
    // Its own tiles' grid: the window of the layer's around what is in view.
    let grid = addressed(node, picture);
    let surface = if keeps {
        grid.clone()
    } else {
        surface_picture(node, picture, visible_part(picture, drawn, viewport))
    };
    let scale = device_scale(renderer);
    let visible = visible_tiles(&surface, drawn, viewport, scale);
    let own_visible = if tiled {
        visible_tiles(&grid, drawn, viewport, scale)
    } else {
        Vec::new()
    };
    want(node, &own_visible);
    let own_texture = node.own.borrow().clone();
    let draw = |r: &mut R, tile: &Tile, own: &[(TextureCache, Tile)]| {
        let flat = Composite::new(FilterQuality::Bilinear).warp(warp);
        if tiled {
            for (texture, part) in own {
                if !warp.is_live() && part.texture.intersection(&tile.texture).is_none() {
                    continue;
                }
                draw_tile(
                    r,
                    texture,
                    &grid,
                    part,
                    picture.geometry.content_bounds,
                    tile.texture,
                    &flat,
                );
            }
        } else {
            // A group too large for one surface, in one texture itself.
            r.draw_cached(
                &own_texture,
                picture.geometry.cache_bounds,
                picture.geometry.content_bounds,
                tile.texture,
                flat,
            );
        }
        if !keeps {
            render_members(node, r, None, picture.perspective, None, tile.texture);
        }
    };
    if PLANNING.with(Cell::get) {
        for tile in &visible {
            PLAN_SCALE.with(|scale| scale.set(Some(tile.scale)));
            draw(renderer, tile, &[]);
            PLAN_SCALE.with(|scale| scale.set(None));
        }
        return (Vec::new(), surface);
    }
    if !tiled && node.strategy.get() == Strategy::Live && !record_list(node, picture, renderer) {
        return (Vec::new(), surface);
    }
    node.surface_in_tiles.set(!keeps);
    let own = recorded(node, own_visible);
    node.surface_tiles
        .borrow_mut()
        .retain(|key, _| visible.iter().any(|tile| tile.key == *key));
    // What its members' changes damaged, in its layout space, each member
    // accounted for on its own: the surface tiles there record again.
    let damage = member_damage(node, picture);
    let mut out = Vec::new();
    for tile in visible {
        // Under a warp every own tile can land anywhere in it.
        let owned = if warp.is_live() {
            everything_rect(picture.geometry.cache_bounds)
        } else {
            tile.owned
        };
        let stamp = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            surface_stamp(node, picture, tile.texture, owned, &|_| 0).hash(&mut hasher);
            // Where it lies: a surface's grid moves with a window over a far
            // overflow (`surface_picture`), and a key then names another
            // rectangle.
            for value in [
                tile.texture.x,
                tile.texture.y,
                tile.texture.width,
                tile.texture.height,
                tile.scale,
            ] {
                value.to_bits().hash(&mut hasher);
            }
            // In one texture: what it holds.
            if !tiled {
                (
                    own_texture.id(),
                    own_texture.record_count(),
                    own_texture.generation(),
                )
                    .hash(&mut hasher);
            }
            hasher.finish()
        };
        let damaged = damage.meets(tile.texture);
        let cache = {
            let mut tiles = node.surface_tiles.borrow_mut();
            let entry = tiles
                .entry(tile.key)
                .or_insert_with(|| (TextureCache::new(), u64::MAX));
            if entry.1 != stamp || damaged {
                entry.0.invalidate();
            }
            entry.0.clone()
        };
        let physical = Size::new(
            (tile.texture.width * tile.scale).round().max(1.0) as u32,
            (tile.texture.height * tile.scale).round().max(1.0) as u32,
        );
        let origin = Vector::new(-tile.texture.x, -tile.texture.y);
        let record = renderer.record(&cache, physical, tile.scale, |r| {
            crate::diagnostics::add(|local| &local.surface_tile_records, 1);
            r.with_translation(origin, |r| draw(r, &tile, &own));
        });
        if matches!(record, Record::Uncacheable) {
            continue;
        }
        if let Some(entry) = node.surface_tiles.borrow_mut().get_mut(&tile.key) {
            entry.1 = stamp;
        }
        out.push((cache, tile));
    }
    (out, surface)
}

/// A group drawn from its surface in tiles (`surface_tiles`), each recorded
/// once and composited with the group's opacity, which the tiles' partition
/// applies once to every pixel; showing its content and its members'
/// overflow.
fn draw_surface_tiles<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    let (shown, surface) = surface_tiles(
        node,
        picture,
        renderer,
        drawn,
        viewport,
        false,
        crate::warp::Warp::None,
    );
    let content = if picture.crop.is_none()
        && !contains(picture.geometry.cache_bounds, surface.geometry.cache_bounds)
    {
        picture.content.union(&surface.geometry.cache_bounds)
    } else {
        picture.content
    };
    // What the group paints, the same for every tile and whatever the
    // tiles are: each tile's composite is cut to it (`draw_tile`).
    let shape = painted_shape(node, picture);
    for (texture, tile) in shown {
        draw_tile(
            renderer,
            &texture,
            &surface,
            &tile,
            content,
            viewport,
            &drawn.clone().cut(shape.clone()),
        );
    }
}

/// Whether the group surface of `node`, drawn as `drawn` within `viewport`,
/// would be drawn in tiles coarser than full resolution anywhere: the
/// tiles [`surface_tiles`] would show, chosen as it chooses them. Then the
/// group is drawn in those tiles whether or not one texture would hold it,
/// so that a group in one texture is only ever one drawn at full
/// resolution, where it and its tiles show the same pixels. `keeps`: its
/// members are planes of a 3D context of their own, and its surface is its
/// own extent (as [`surface_tiles`] takes it).
fn surface_minified<R: TextureRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    drawn: &Composite,
    viewport: Rectangle,
    keeps: bool,
) -> bool {
    let surface = if keeps {
        addressed(node, picture)
    } else {
        surface_picture(node, picture, visible_part(picture, drawn, viewport))
    };
    visible_tiles(&surface, drawn, viewport, device_scale(renderer))
        .iter()
        .any(|tile| tile.key.0 > 0)
}

/// `picture` with its extent grown to hold its members' overflow (see
/// [`overflowing`]): the grid its group surface is tiled on.
///
/// A grid has at most [`MAX_GRID_TEXELS`] texels a side. Past that — a
/// member placed far away, or the layer itself that long — the grid is the
/// part of the grown extent around `shown` (what is in view, in the node's
/// layout space): see [`window_around`]. Nothing in view is left out, and
/// the layer keeps its resolution wherever `f32` can address it.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
fn surface_picture(node: &Node, picture: &Picture, shown: Rectangle) -> Picture {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let grown = aligned(overflow_edges(node, picture), extent, scale);
    let mut surface = if grown.fits(scale) {
        let grown = grown.rect();
        if grown == extent {
            picture.clone()
        } else {
            regrid(picture, grown, scale)
        }
    } else {
        let (region, fitted) = window_around(grown, Some(shown), extent, scale);
        regrid(picture, region, fitted)
    };
    // Every level's texels on its grid from the layer's corner, wherever
    // the surface starts (`anchored`); every level a view may need, however
    // far it reaches (`visible_tiles`).
    surface.grown_from = Some(extent);
    surface
}

/// `grown` (an extent grown to hold its members' overflow, on the layer's
/// texel grid from `extent`'s corner) with its near edges moved out to the
/// texel grid of level [`EXACT_LEVELS`] (16 texels): so the levels
/// assembled at full resolution of the surface's tiles have their texels
/// where the layer's own tiles of those levels have theirs. Where a member
/// overflows on the left or the top — however far, and off screen — the
/// surface's coarse texels then still pair the same units of what is in
/// view, and a minified view shows the same pixels with or without it.
/// Not the grid of the coarsest level (`2^14` texels): that moved the
/// surface's tile boundaries by up to a whole tile, and an ordinary group
/// overflowing a little recorded 15 surface tiles for the 9 it needs
/// (`tests/propagation.rs`); 16 texels move them by less than a sixtieth
/// of a tile. Every level, past [`EXACT_LEVELS`] too, has its texels
/// anchored to the layer's corner by the tiles themselves
/// ([`Picture::grown_from`], [`anchored`], [`grid_rect`]).
fn aligned(grown: Edges, extent: Rectangle, scale: f32) -> Edges {
    let block = f64::from(1_u32 << EXACT_LEVELS) / f64::from(scale);
    let down = |value: f64, origin: f32| {
        if value >= f64::from(origin) {
            return value;
        }
        let blocks = ((value - f64::from(origin)) / block).floor();
        (f64::from(origin) + blocks * block).max(-f64::from(f32::MAX))
    };
    Edges {
        x0: down(grown.x0, extent.x),
        y0: down(grown.y0, extent.y),
        ..grown
    }
}

/// A rectangle by its edges, in `f64`: each edge exact however far the
/// opposite one lies (a `Rectangle` reaching `1e23` units to the left
/// keeps its right edge only to `f32`'s spacing there, billions of units).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Edges {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl Edges {
    fn of(rect: Rectangle) -> Self {
        Self {
            x0: f64::from(rect.x),
            y0: f64::from(rect.y),
            x1: f64::from(rect.x) + f64::from(rect.width),
            y1: f64::from(rect.y) + f64::from(rect.height),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    fn width(self) -> f64 {
        self.x1 - self.x0
    }

    fn height(self) -> f64 {
        self.y1 - self.y0
    }

    /// As a `Rectangle`: finite, its far edges to `f32`'s spacing.
    fn rect(self) -> Rectangle {
        let narrow = |value: f64| value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
        let (x0, y0) = (narrow(self.x0), narrow(self.y0));
        let length = |from: f64, to: f64| narrow(to - from).max(0.0) as f32;
        Rectangle::new(
            Point::new(x0 as f32, y0 as f32),
            Size::new(length(x0, self.x1), length(y0, self.y1)),
        )
    }

    /// Whether a grid over it at `scale` texels per unit is at most
    /// [`MAX_GRID_TEXELS`](crate::geometry::MAX_GRID_TEXELS) a side.
    fn fits(self, scale: f32) -> bool {
        self.width().max(self.height()) * f64::from(scale)
            <= f64::from(crate::geometry::MAX_GRID_TEXELS)
    }
}

/// Whether a grid over `extent` at `scale` texels per unit is at most
/// [`MAX_GRID_TEXELS`] a side.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
fn fits_grid(extent: Rectangle, scale: f32) -> bool {
    f64::from(extent.width.max(extent.height)) * f64::from(scale)
        <= f64::from(crate::geometry::MAX_GRID_TEXELS)
}

/// `picture` with its grid over `region` (on the layer's texel grid) at
/// `scale` texels per unit: the layer's, or one coarser
/// ([`window_around`]).
fn regrid(picture: &Picture, region: Rectangle, scale: f32) -> Picture {
    let mut regridded = picture.clone();
    let cover = scale != picture.geometry.texture_scale;
    let physical = crate::geometry::grid_size(region.size(), scale, cover);
    let length =
        |texels: u32| (f64::from(texels) / f64::from(scale)).min(f64::from(f32::MAX)) as f32;
    regridded.geometry.texture_scale = scale;
    regridded.geometry.physical = physical;
    regridded.geometry.cache_bounds = Rectangle::new(
        region.position(),
        Size::new(length(physical.width), length(physical.height)),
    );
    regridded
}

/// The part of `grown` a grid past [`MAX_GRID_TEXELS`] addresses around
/// `shown` (what is in view; `None`: the corner of `extent`; not finite:
/// all of `grown`), and its
/// texels per unit: whole blocks of [`SURFACE_WINDOW_TEXELS`] on the
/// layer's texel grid (so it moves only when the view crosses a block), at
/// the layer's own resolution `scale`.
///
/// What lies far from `shown`, however far, has no say. Coarser only where
/// what is shown has no finer detail to give: halved, level by level, while
/// `f32` cannot place the window's texels there (its spacing at the
/// window's farthest coordinate wider than a texel: layout itself is no
/// finer) — or all of `grown` fitted to one grid, when that is at most one
/// level coarser still; and fitted to one
/// grid ([`addressable_scale`]) when what is shown is itself longer than a
/// grid (seen from so far that its texels are far finer than the device's
/// pixels).
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
/// [`addressable_scale`]: crate::geometry::addressable_scale
fn window_around(
    grown: Edges,
    shown: Option<Rectangle>,
    extent: Rectangle,
    scale: f32,
) -> (Rectangle, f32) {
    let corner = Rectangle::new(extent.position(), Size::ZERO);
    let mut level = scale;
    loop {
        // What is shown cannot be said (not finite): all of it.
        let region =
            surface_window(grown, shown.unwrap_or(corner), extent, level).unwrap_or(grown.rect());
        let fitted = crate::geometry::addressable_scale(region.size(), level);
        let far = [
            region.x,
            region.y,
            region.x + region.width,
            region.y + region.height,
        ]
        .into_iter()
        .fold(0.0_f32, |far, value| far.max(value.abs()));
        let placed = f64::from(spacing(far)) * f64::from(fitted) <= 1.0;
        // Placed, or all of it addressed already (or nothing left to
        // halve): no coarser level addresses more.
        let whole = |of: f32, by: f64| f64::from(of) >= by * (1.0 - 1e-6);
        let all = whole(region.width, grown.width()) && whole(region.height, grown.height());
        if placed || all || level <= f32::MIN_POSITIVE * 2.0 {
            // Halved for `f32`'s sake: all of `grown` fitted to one grid
            // instead when that is at most one level coarser — the same
            // detail, on one grid for every view of that part.
            if level < scale && !all {
                let whole = crate::geometry::addressable_scale(grown.rect().size(), scale);
                if f64::from(whole) * 2.0 >= f64::from(fitted) {
                    return (grown.rect(), whole);
                }
            }
            return (region, fitted);
        }
        level /= 2.0;
    }
}

/// The grid a tiled layer's own tiles are addressed on: its picture's, or —
/// longer than [`MAX_GRID_TEXELS`] a side at its resolution — the window of
/// it around what was last in view ([`aim`], [`window_around`]), at its own
/// resolution. So content far from what is in view, however far, never
/// lowers the resolution of what is: the cap applies to what is addressed,
/// not to what is shown. Before anything was in view, the window is at the
/// layer's corner.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
pub(crate) fn addressed(node: &Node, picture: &Picture) -> Picture {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    if fits_grid(extent, scale) {
        return picture.clone();
    }
    let (region, fitted) = window_around(Edges::of(extent), node.grid_aim.get(), extent, scale);
    regrid(picture, region, fitted)
}

/// Aims the window a tiled layer longer than one grid addresses
/// ([`addressed`]) at `needed` — what of its layout space is in view —
/// when the window it has does not hold it, or holds it coarser than one
/// aimed at it would. A new window starts the tiling over: its keys name
/// other cells. Nothing in view (`None`) leaves the window where it is.
fn aim(node: &Node, picture: &Picture, needed: Option<Rectangle>) {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let Some(needed) = needed.filter(|needed| crate::geometry::is_finite(*needed)) else {
        return;
    };
    if fits_grid(extent, scale) {
        return;
    }
    let current = window_around(Edges::of(extent), node.grid_aim.get(), extent, scale);
    let aimed = window_around(Edges::of(extent), Some(needed), extent, scale);
    let held = needed
        .intersection(&extent)
        .is_none_or(|needed| contains(current.0, needed));
    if held && current.1 >= aimed.1 {
        return;
    }
    node.grid_aim.set(Some(needed));
    if aimed != current {
        node.tiles.borrow_mut().clear();
        node.areas.borrow_mut().clear();
        node.surface_tiles.borrow_mut().clear();
        node.tiles_released.set(true);
    }
}

/// The blocks a group surface's grid past [`MAX_GRID_TEXELS`] is windowed
/// in, in texels: `2^20`, so the window moves only when the view crosses
/// one, and what is in view and a block around it fit.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
const SURFACE_WINDOW_TEXELS: f64 = 1_048_576.0;

/// The part of `grown` within a block of `shown`, in whole blocks of
/// [`SURFACE_WINDOW_TEXELS`] from `extent`'s corner (so on the layer's
/// texel grid), or `None` when what is shown cannot be said (not finite).
fn surface_window(
    grown: Edges,
    shown: Rectangle,
    extent: Rectangle,
    scale: f32,
) -> Option<Rectangle> {
    if !crate::geometry::is_finite(shown) {
        return None;
    }
    let block = SURFACE_WINDOW_TEXELS / f64::from(scale);
    let snap = |value: f32, origin: f32, up: bool| {
        let blocks = (f64::from(value) - f64::from(origin)) / block;
        let blocks = if up {
            blocks.ceil() + 1.0
        } else {
            blocks.floor() - 1.0
        };
        (f64::from(origin) + blocks * block).clamp(-f64::from(f32::MAX), f64::from(f32::MAX))
    };
    let x0 = snap(shown.x, extent.x, false).max(grown.x0);
    let y0 = snap(shown.y, extent.y, false).max(grown.y0);
    let x1 = snap(shown.x + shown.width, extent.x, true).min(grown.x1);
    let y1 = snap(shown.y + shown.height, extent.y, true).min(grown.y1);
    // Nothing of it shown: a block of it at the layer, which draws nothing
    // there either.
    if x0.is_nan() || y0.is_nan() || x0 >= x1 || y0 >= y1 {
        return Some(Rectangle::new(
            extent.position(),
            Size::new(
                extent.width.min(block as f32),
                extent.height.min(block as f32),
            ),
        ));
    }
    Some(Rectangle::new(
        Point::new(x0 as f32, y0 as f32),
        Size::new((x1 - x0) as f32, (y1 - y0) as f32),
    ))
}

/// Records the node's surface, if what it shows changed: its own plane
/// copied texel for texel and its members composited over it, in the
/// texture's own space. Returns whether there is a surface to show.
fn build_surface<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
) -> Option<Rectangle> {
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
    // The whole layer and whatever of its members overflows it (overflow is
    // visible), on its texel grid; past one texture, `None`: the caller
    // draws the group in surface tiles instead.
    let _ = (drawn, viewport, extent);
    let region = overflowing(node, picture);
    let physical = Size::new(
        (region.width * scale).round().max(1.0) as u32,
        (region.height * scale).round().max(1.0) as u32,
    );
    if !renderer.fits(physical) {
        return None;
    }
    let tiled = node.strategy.get() == Strategy::Tiled;
    let draw_own = |r: &mut R| {
        if tiled {
            let flat = Composite::new(FilterQuality::Bilinear);
            let shown = tiles(node, picture, r, &flat, region);
            let grid = addressed(node, picture);
            for (texture, tile) in shown {
                draw_tile(r, &texture, &grid, &tile, tile.texture, region, &flat);
            }
        } else {
            let own = node.own.borrow().clone();
            r.draw_cached(
                &own,
                extent,
                extent,
                region,
                Composite::new(FilterQuality::Bilinear),
            );
        }
    };
    if PLANNING.with(Cell::get) {
        // What the surface will show, as it will draw it.
        draw_own(renderer);
        render_members(node, renderer, None, picture.perspective, None, region);
        return Some(region);
    }
    let version = node.total_version();
    if node.surface_built.get() != version
        || node.surface_region.get() != region
        || node.surface_keeps.get() != Some(false)
    {
        node.surface().invalidate();
    }
    node.surface_keeps.set(Some(false));
    let origin = Vector::new(-region.x, -region.y);
    // A live layer may hold its content only as a display list: into its
    // texture first, which the surface copies — only when the surface is
    // recorded, so that an unchanged surface leaves that texture unused
    // (and freed) rather than recording it again (`kept`).
    let mut kept = true;
    let record = renderer.record(&node.surface(), physical, scale, |r| {
        if node.strategy.get() == Strategy::Live && !record_list(node, picture, r) {
            kept = false;
            return;
        }
        r.with_translation(origin, |r| {
            draw_own(r);
            // The layer's own map is applied to the surface as a whole.
            render_members(node, r, None, picture.perspective, None, region);
        });
    });
    if !kept {
        node.surface().invalidate();
        return None;
    }
    node.surface_built.set(version);
    node.surface_in_tiles.set(false);
    node.surface_region.set(region);
    (!matches!(record, Record::Uncacheable)).then_some(region)
}

/// Whether `outer` holds all of `inner`.
fn contains(outer: Rectangle, inner: Rectangle) -> bool {
    outer.x <= inner.x
        && outer.y <= inner.y
        && outer.x + outer.width >= inner.x + inner.width
        && outer.y + outer.height >= inner.y + inner.height
}

/// `node`'s extent grown to hold what its members may cover in its layout
/// space (their footprints: overflow is visible), on its texel grid from
/// the extent's corner. The extent alone where a member's footprint is
/// unbounded (a warp, a 3D context).
fn overflowing(node: &Node, picture: &Picture) -> Rectangle {
    overflow_edges(node, picture).rect()
}

/// The shape a group paints, in its layout space: its own extent and each
/// member's footprint cut by the member's explicit clip, gathered as
/// [`overflow_edges`] gathers them. It depends on what is painted alone —
/// never on how far a texture reaches or where its tiles meet — so a
/// surface composited through it shows the same pixels however it is
/// allocated (`tests/overflow_cut.rs`, `far_edges`). See [`cut_for`] for
/// when a composite takes it.
fn painted_shape(node: &Node, picture: &Picture) -> Option<Cut> {
    let mut rects = vec![Cut::edges_of(picture.geometry.cache_bounds)];
    for member in node.members.borrow().iter() {
        let attachment = member.attachment.get();
        let to_member = then(picture.perspective, matrix_of(attachment.relative));
        if let Damage::Regions(regions) = clipped(
            covered(member, to_member, false, true),
            attachment.clip,
            Matrix3d::IDENTITY,
        ) {
            rects.extend(regions.into_iter().map(Cut::edges_of));
        }
    }
    Cut::new(rects)
}

/// The cut a composite through `layer` (the rectangle its quad ramps on)
/// takes: `shape`, unless it is just `layer`, whose quad already ramps
/// there and whose texture then stays clamped to the grid, as before.
fn cut_for(shape: Option<&Cut>, layer: Rectangle) -> Option<Cut> {
    shape.filter(|cut| !cut.is_just(layer)).cloned()
}

/// [`overflowing`] by its edges, each exact however far the opposite one
/// lies: a member far to the left does not round away the right edge.
fn overflow_edges(node: &Node, picture: &Picture) -> Edges {
    let geometry = picture.geometry;
    let extent = Edges::of(geometry.cache_bounds);
    let mut grown = extent;
    for member in node.members.borrow().iter() {
        let attachment = member.attachment.get();
        let to_member = then(picture.perspective, matrix_of(attachment.relative));
        match clipped(
            // Bounds, never "everything": what a member may change is
            // not what it draws.
            covered(member, to_member, false, true),
            attachment.clip,
            Matrix3d::IDENTITY,
        ) {
            Damage::Regions(regions) => {
                for region in regions {
                    grown = grown.union(Edges::of(region));
                }
            }
            // Bounds are "everything" only under a map that is not finite,
            // which draws nothing.
            Damage::Whole | Damage::None => {}
        }
    }
    if grown == extent {
        return extent;
    }
    let scale = f64::from(geometry.texture_scale.max(f32::MIN_POSITIVE));
    // Finite: an extent past `f32` (members at both ends of its range) is
    // held to the largest it has.
    let snap = |value: f64, origin: f64, up: bool| {
        let texels = (value - origin) * scale;
        let texels = if up { texels.ceil() } else { texels.floor() };
        (origin + texels / scale).clamp(-f64::from(f32::MAX), f64::from(f32::MAX))
    };
    Edges {
        x0: snap(grown.x0, extent.x0, false),
        y0: snap(grown.y0, extent.y0, false),
        x1: snap(grown.x1, extent.x0, true),
        y1: snap(grown.y1, extent.y0, true),
    }
}

/// Collects the planes of the 3D rendering context `node` establishes, in
/// the current space, and draws them.
fn render_context<R: TextureRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    let mut planes = Vec::new();
    let mut ids = Vec::new();
    collect(
        node,
        renderer,
        to_current,
        clip,
        true,
        viewport,
        &mut planes,
        &mut ids,
    );
    // A planning pass collects planes without their tiles' pieces: what is
    // noted for hit testing and glass is the drawing pass's.
    if PLANNING.with(Cell::get) {
        renderer.draw_context(&planes, viewport);
        return;
    }
    let frame = renderer.frame();
    let space = renderer.recording();
    let device_scale = renderer.scale_factor();
    let to_device = Homography::from(
        iced_animate::transform::Affine::with_scale(device_scale, device_scale)
            * iced_animate::transform::Affine::from(renderer.transformation()),
    );
    // Drawn into several textures in one frame (the surface tiles of a
    // group around it), each a window on part of the picture: each part is
    // noted, and glass reads the one under the pane. Hit testing reads the
    // planes drawn straight to the device, else the first part's.
    {
        let mut parts = node.context_parts.borrow_mut();
        // The same space's part of an earlier frame lends its surface and
        // stamp (an unchanged part is not recorded again); parts of earlier
        // frames not drawn again go.
        let surface = parts
            .iter()
            .position(|part| part.space.map(|(id, _)| id) == space.map(|(id, _)| id))
            .map(|at| parts.remove(at));
        let (surface, stamp) = surface.map_or_else(
            || (TextureCache::new(), None),
            |part| (part.surface, part.stamp),
        );
        parts.retain(|part| part.frame == frame);
        let first = parts.is_empty();
        parts.push(ContextPart {
            frame,
            planes: planes.clone(),
            viewport,
            to_device,
            space,
            surface,
            stamp,
        });
        if first || space.is_none() {
            let scale = renderer.scale_factor() * renderer.transformation().scale_factor();
            *node.context.borrow_mut() = Some((scale, planes.clone(), ids));
        }
    }
    // What a pane of glass over it reads is its whole picture, drawn into its
    // surface when a pane asks (`flatten_for_glass`); how it draws never
    // depends on that.
    let own = node.own.borrow().clone();
    let _ = renderer.note_flattened(&own, None);
    CONTEXTS.with(|contexts| {
        let mut contexts = contexts.borrow_mut();
        contexts.retain(|_, context| context.node.strong_count() > 0);
        let _ = contexts.insert(
            own.id(),
            ContextSource {
                node: Rc::downgrade(node),
            },
        );
    });
    renderer.draw_context(&planes, viewport);
}

/// The rectangle of the current space a context's planes cover, within
/// `viewport`, on whole logical pixels.
fn context_extent(planes: &[ContextPlane], viewport: Rectangle) -> Option<Rectangle> {
    let mut covered: Option<Rectangle> = None;
    for plane in planes {
        let bounds = plane.transform.flatten().bounds_of(plane.content);
        if !crate::geometry::is_finite(bounds) {
            continue;
        }
        covered = Some(covered.map_or(bounds, |c| c.union(&bounds)));
    }
    let extent = covered?.intersection(&viewport)?;
    let (left, top) = (extent.x.floor(), extent.y.floor());
    let (right, bottom) = (
        (extent.x + extent.width).ceil(),
        (extent.y + extent.height).ceil(),
    );
    Some(Rectangle::new(
        Point::new(left, top),
        Size::new(right - left, bottom - top),
    ))
}

/// Adds `node`'s plane, and its members' when it keeps them in 3D, to a
/// context; `to_current` is from the node's parent's layout space to the
/// current space, its perspective included.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn collect<R: TextureRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    root: bool,
    viewport: Rectangle,
    planes: &mut Vec<ContextPlane>,
    ids: &mut Vec<TextureCacheId>,
) {
    // The root was let go of in `render` already, this frame; anything else
    // is a plane, establishing no context of its own.
    if !root {
        node.forget_evicted(renderer, true);
        node.release_unused(renderer);
        forget_context(node);
    }
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    let own = node.own.borrow().clone();
    let members = node.members.borrow().clone();
    // The establishing layer keeps its members in 3D by definition; a member
    // does when it preserves too. One that does not shows them flattened
    // into its plane, through its surface, as does a warped one, whose
    // texture a plane cannot warp.
    let keeps = root || picture.preserves;
    let warped = picture.composite.warp.is_live();
    let to_plane = then(to_current, picture.composite.transform.to_matrix());
    let flattens = (!keeps && !members.is_empty()) || warped;
    let tiled = node.strategy.get() == Strategy::Tiled;
    // Glass over a plane of a context reads it as over any layer: noted with
    // the map to device pixels it is drawn under (see `render`).
    // (A context's root is read whole: see `render_context`.)
    if root {
        // Read as a context: its tiles or flattened picture of a frame it
        // was drawn flat are no longer what glass over it reads.
        forget_for_glass(&own);
    } else {
        note_for_glass(node, &picture, renderer, to_plane, &own, &members, keeps);
    }
    let placed = Composite::new(picture.composite.filter)
        .transform(Transform::from(to_plane))
        .clip(clip.cloned());
    // Flattened past one texture (its overflow with it): in surface tiles,
    // as a tiled layer's is, rather than cut to its own extent. Minified
    // anywhere it shows, too, as a group drawn flat is (see `render`): one
    // texture is read at full resolution only, so whether its overflow
    // fits one never changes how it is minified.
    let oversized = flattens
        && !tiled
        && (!flat_surface_fits(node, &picture, renderer, keeps)
            || surface_minified(
                node,
                &picture,
                renderer,
                &placed.clone().warp(picture.composite.warp),
                viewport,
                keeps,
            ));
    let in_tiles = tiled || oversized;
    let flat = if flattens && !in_tiles {
        build_flat_surface(node, &picture, renderer, keeps, false)
    } else {
        None
    };
    let (shown, bounds, content) = match flat {
        Some(region) => {
            // What of the members overflows it shows too; a morph's crop
            // as it is.
            let content =
                if picture.crop.is_none() && !contains(picture.geometry.cache_bounds, region) {
                    picture.content.union(&region)
                } else {
                    picture.content
                };
            (node.surface(), region, content)
        }
        None => (own.clone(), picture.geometry.cache_bounds, picture.content),
    };
    let shows_own = shown.id() == own.id();
    // A context's planes are composited by `draw_context`, which notes no
    // placement: what glass over this layer reads, and where it lies, are
    // noted here (else a placement from an earlier, 2D frame would stand).
    if !tiled && !PLANNING.with(Cell::get) {
        if !shows_own {
            let _ = renderer.note_flattened(&own, Some(&shown));
        }
        renderer.note_placed(&shown, bounds, Transform::from(to_plane));
    }
    let mut plane = ContextPlane::new(shown, bounds, content, to_plane);
    plane.backface = picture.backface;
    plane.opacity = picture.composite.opacity.clamp(0.0, 1.0);
    plane.corners = picture.composite.corners;
    plane.filter = picture.composite.filter;
    // A morph shows only its frame. `None` is "no clip": a frame wholly
    // behind the eye, or one its clip does not meet, shows nothing of the
    // plane (its members, kept in 3D, are still collected below).
    let shows = match picture.crop {
        None => {
            plane.clip = clip.cloned();
            true
        }
        Some(crop) => {
            let frame = ClipPolygon::mapped_rect(plane.transform.flatten(), crop);
            let cut = match (clip.cloned(), frame) {
                (_, None) => None,
                (Some(a), Some(b)) => a.intersect(&b),
                (None, Some(b)) => Some(b),
            };
            let cut = ClipPolygon::reuse(cut, &node.clips[1]);
            plane.clip.clone_from(&cut);
            cut.is_some()
        }
    };
    // A plane per tile, coplanar, in the plane's own order: the tiles of its
    // flattened surface, or of its own plane.
    let pieces = match (in_tiles, flattens) {
        (true, true) => Some(surface_tiles(
            node,
            &picture,
            renderer,
            &placed.warp(picture.composite.warp),
            viewport,
            keeps,
            picture.composite.warp,
        )),
        (true, false) => {
            let composite = Composite::new(plane.filter)
                .transform(Transform::from(plane.transform))
                .clip(plane.clip.clone());
            let shown = tiles(node, &picture, renderer, &composite, viewport);
            Some((shown, addressed(node, &picture)))
        }
        (false, _) => None,
    };
    if shows {
        match node.strategy.get() {
            _ if in_tiles => {
                let (pieces, grid) = pieces.unwrap_or_else(|| (Vec::new(), picture.clone()));
                // A flattened group's overflow shows too.
                let shown = if picture.crop.is_none()
                    && !contains(picture.geometry.cache_bounds, grid.geometry.cache_bounds)
                {
                    plane.content.union(&grid.geometry.cache_bounds)
                } else {
                    plane.content
                };
                for (texture, tile) in pieces {
                    // The part the tile owns is its plane: the pieces of a layer
                    // tile it exactly, and its gutter is only sampled.
                    let Some(content) = tile.owned.intersection(&shown) else {
                        continue;
                    };
                    let mut piece = plane.clone();
                    piece.cache = texture;
                    piece.bounds = tile.texture;
                    piece.shape = Some(shown);
                    piece.window = Some((grid.geometry.cache_bounds, tile.scale));
                    piece.content = content;
                    planes.push(piece);
                    ids.push(own.id());
                }
            }
            Strategy::Live if shows_own => {
                if record_list(node, &picture, renderer) {
                    planes.push(plane);
                    ids.push(own.id());
                }
            }
            _ => {
                planes.push(plane);
                ids.push(own.id());
            }
        }
    }
    if !keeps {
        return;
    }
    let carried = then(to_current, picture.children);
    for member in &members {
        let attachment = member.attachment.get();
        let member_clip = attachment
            .clip
            .and_then(|rect| ClipPolygon::mapped_rect(carried.flatten(), rect));
        let member_clip = match (clip.cloned(), member_clip, attachment.clip) {
            (_, None, Some(_)) => continue,
            (Some(a), Some(b), _) => match a.intersect(&b) {
                Some(both) => ClipPolygon::reuse(Some(both), &member.clips[0]),
                None => continue,
            },
            (a, b, _) => ClipPolygon::reuse(a.or(b), &member.clips[0]),
        };
        let to_member = carried
            * picture.perspective.unwrap_or(Matrix3d::IDENTITY)
            * matrix_of(attachment.relative);
        collect(
            member,
            renderer,
            Some(to_member),
            member_clip.as_ref(),
            false,
            viewport,
            planes,
            ids,
        );
    }
}

/// Whether `build_flat_surface` fits its surface — the layer's extent and,
/// unless it keeps its members in 3D, what of them overflows it — in one
/// texture.
fn flat_surface_fits<R: TextureRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    keeps: bool,
) -> bool {
    let grown = if keeps {
        picture.geometry.cache_bounds
    } else {
        overflowing(node, picture)
    };
    let scale = picture.geometry.texture_scale;
    renderer.fits(Size::new(
        (grown.width * scale).round().max(1.0) as u32,
        (grown.height * scale).round().max(1.0) as u32,
    ))
}

/// The surface of a flat plane inside a context: its own texture, warped as
/// composited, with its members composited flat over it, in its layout
/// space. Returns whether there is one. (A tiled layer's is in tiles: see
/// [`surface_tiles`].)
fn build_flat_surface<R: TextureRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    keeps: bool,
    for_glass: bool,
) -> Option<Rectangle> {
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
    let warp = picture.composite.warp;
    // Its extent and what of its members overflows it (overflow is
    // visible); members kept in 3D are planes of their own, not part of it.
    let grown = if keeps {
        extent
    } else {
        overflowing(node, picture)
    };
    let grown_physical = Size::new(
        (grown.width * scale).round().max(1.0) as u32,
        (grown.height * scale).round().max(1.0) as u32,
    );
    // Past one texture: for a plane, none (it is drawn in surface tiles);
    // for glass, which reads one texture, its own extent.
    let (region, physical) = if renderer.fits(grown_physical) {
        (grown, grown_physical)
    } else if for_glass {
        (extent, geometry.physical)
    } else {
        return None;
    };
    let draw = |r: &mut R| {
        let own = node.own.borrow().clone();
        let flat = Composite::new(FilterQuality::Bilinear).warp(warp);
        r.draw_cached(&own, extent, geometry.content_bounds, region, flat);
        if !keeps {
            render_members(node, r, None, picture.perspective, None, region);
        }
    };
    if PLANNING.with(Cell::get) {
        draw(renderer);
        return renderer.fits(physical).then_some(region);
    }
    let version = node.total_version();
    if node.surface_built.get() != version
        || node.surface_region.get() != region
        || node.surface_keeps.get() != Some(keeps)
    {
        node.surface().invalidate();
    }
    let origin = Vector::new(-region.x, -region.y);
    // A live layer may hold its content only as a display list: into its
    // texture first, which the surface copies — only when the surface is
    // recorded, so that an unchanged surface leaves that texture unused
    // (and freed) rather than recording it again (`kept`).
    let mut kept = true;
    let record = renderer.record(&node.surface(), physical, scale, |r| {
        if node.strategy.get() == Strategy::Live && !record_list(node, picture, r) {
            kept = false;
            return;
        }
        r.with_translation(origin, |r| draw(r));
    });
    if !kept {
        node.surface().invalidate();
        return None;
    }
    node.surface_built.set(version);
    node.surface_in_tiles.set(false);
    node.surface_region.set(region);
    node.surface_keeps.set(Some(keeps));
    (!matches!(record, Record::Uncacheable)).then_some(region)
}

/// The plane of a context drawn under `point` (in the current space it was
/// drawn in), and the point of that plane's box there: the last piece drawn
/// over the point, inside its plane's clip.
pub(crate) fn context_hit(node: &Node, point: Point) -> Option<(TextureCacheId, Point)> {
    let context = node.context.borrow();
    let (scale, planes, ids) = context.as_ref()?;
    let scene: Vec<Plane> = planes.iter().map(ContextPlane::as_scene_plane).collect();
    let fragments = iced_animate::transform::scene::order(&scene, *scale);
    for fragment in fragments.iter().rev() {
        if !fragment.contains(point) {
            continue;
        }
        let plane = &planes[fragment.plane];
        if plane
            .clip
            .as_ref()
            .is_some_and(|clip| !clip.contains(point))
        {
            continue;
        }
        let inverse = plane.transform.flatten().inverse()?;
        if let Some(local) = inverse.map_point(point) {
            return Some((ids[fragment.plane], local));
        }
    }
    None
}

#[cfg(test)]
mod extent_tests;
