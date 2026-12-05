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

use iced_animate::transform::scene::BackfaceVisibility;
use iced_animate::transform::{Affine, Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size, Transformation, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::geometry::{CompositeGeometry, Cut};
use crate::record::{Composite, Record, SnapshotRenderer};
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
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Picture {
    /// The authored layout box's origin in this picture's layout space.
    /// This remains distinct from `geometry.cache_bounds`: overflow may
    /// extend before the layout box and must not redefine source-local S.
    pub(crate) layout_origin: Point,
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
    /// The CSS filter the layer and its members are drawn through, as one
    /// picture, before it is composited (`draw_filtered`). A nonempty
    /// identity list still bounds descendants' backdrop reads.
    pub(crate) filter: iced_animate::filter::FilterList,
    /// Its CSS backdrop filter, if any: the list and how it reads
    /// (`prepare_backdrop`).
    pub(crate) backdrop: Option<(iced_animate::filter::FilterList, crate::effect::Backdrop)>,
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

/// The side of `picture`'s tiles, in texels: [`TILE_TEXELS`], but for a
/// group surface's (`Picture::grown_from`) under
/// `testing::force_surface_tiles`.
fn tile_side(picture: &Picture) -> f32 {
    let settings = crate::diagnostics::settings();
    let side = match settings.surface_tiles {
        #[allow(clippy::cast_precision_loss)] // a test's tile side
        Some(side) if picture.grown_from.is_some() => side as f32,
        _ => TILE_TEXELS,
    };
    // The simulated limit models the backend's allocation limit, not only
    // the decision to tile. A tile records its owned side plus four texels
    // of sampling gutter at each edge; keeping the historical 1,024-texel
    // side under a smaller simulated limit makes every requested own tile
    // permanently uncacheable. That in turn either leaves a streamed
    // filter's finite C windows transparent or hands a deferred run a
    // source which can never exist. Real WebGPU limits are above this
    // crate's fixed side; the diagnostic limit must nevertheless constrain
    // the complete allocation exactly as a smaller backend would.
    settings.max_texture_size.map_or(side, |limit| {
        bounded_tile_side(side, limit).unwrap_or_else(|| {
            panic!(
                "invalid simulated texture limit {limit}: one tile texel plus its exact \
                 {TILE_GUTTER_TEXELS}-texel allocation gutter does not fit"
            )
        })
    })
}

/// The owned side whose allocation, including the sampling gutter at both
/// edges, is at most `limit`. `None` is an invalid test-only simulated
/// device: even one owned texel cannot fit. It is not allowed to flow into
/// the runtime's uncacheable/unfiltered fallback.
const TILE_GUTTER_TEXELS: u32 = 2 * GUTTER_TEXELS as u32;

fn bounded_tile_side(side: f32, limit: u32) -> Option<f32> {
    let owned = limit.checked_sub(TILE_GUTTER_TEXELS)?;
    if owned == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)] // a backend texture side
    Some(side.min(owned as f32))
}

/// Whether every group surface is drawn in tiles (`testing::force_surface_tiles`).
fn surface_tiles_forced() -> bool {
    crate::diagnostics::settings().surface_tiles.is_some()
}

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

/// The default tile budget, of a layer's own tiles and as many of its
/// group surface. Smaller physical allocations keep the same storage
/// budget, including each allocation's sampling gutter.
const MAX_TILES: usize = 64;

/// The number of this picture's complete allocations that fit in the
/// ordinary tile budget. A backend's smaller allocation limit changes
/// physical partitioning, not the detail a visible source needs.
fn tile_budget(picture: &Picture) -> usize {
    let ordinary = f64::from(TILE_TEXELS + 2.0 * GUTTER_TEXELS);
    let actual = f64::from(tile_side(picture) + 2.0 * GUTTER_TEXELS);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    // Positive integral sides; even a one-texel core gives fewer than
    // 2^20 allocations, exactly representable on every supported target.
    let count = (MAX_TILES as f64 * ordinary * ordinary / (actual * actual)).floor() as usize;
    count.max(1)
}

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
    /// A new [`fresh_generation`] whenever its texels change: what a group
    /// surface's and a backdrop's stamps see of it. Unique across tiles and
    /// their lifetimes (a tile no longer wanted is dropped and made again
    /// later): a count restarting with the entry could name an earlier
    /// texture's content.
    pub(crate) generation: u64,
    /// For a coarser level: the hashes of the full-resolution areas it was
    /// assembled from, combined; it is assembled again only when they
    /// change.
    pub(crate) areas: u64,
}

/// A tile generation (`TileEntry::generation`) no tile has had before.
pub(crate) fn fresh_generation() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn fresh_context_scope() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    next_context_scope(&NEXT)
}

fn next_context_scope(next: &std::sync::atomic::AtomicU64) -> u64 {
    next.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |next| next.checked_add(1),
    )
    .expect("3D context identity space exhausted")
}

#[cfg(test)]
mod context_scope_tests {
    use super::*;

    #[test]
    fn shared_cache_nodes_have_distinct_scopes_and_exhaustion_never_wraps() {
        let cache = TextureCache::new();
        let first = Node::new(cache.clone());
        let scope = first.context_scope;
        drop(first);
        let second = Node::new(cache);
        assert_ne!(scope, second.context_scope);
        let next = std::sync::atomic::AtomicU64::new(u64::MAX - 1);
        assert_eq!(next_context_scope(&next), u64::MAX - 1);
        assert!(std::panic::catch_unwind(|| next_context_scope(&next)).is_err());
        assert_eq!(next.load(std::sync::atomic::Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn simulated_limit_bounds_the_complete_tile_allocation() {
        for (limit, expected_owned) in [(16, 8.0), (1_120, 1_024.0)] {
            let owned = bounded_tile_side(TILE_TEXELS, limit).unwrap();
            assert_eq!(owned, expected_owned);
            assert!(owned + TILE_GUTTER_TEXELS as f32 <= limit as f32);
        }
        assert_eq!(bounded_tile_side(TILE_TEXELS, 9), Some(1.0));
        assert_eq!(bounded_tile_side(TILE_TEXELS, 8), None);
        assert_eq!(bounded_tile_side(TILE_TEXELS, 0), None);
    }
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

/// One chunk of a picture filtered past one texture: the window it read,
/// it filtered, and the stamp both are of.
type FilteredChunk = (TextureCache, TextureCache, Option<u64>);

/// A 3D plane's backdrop for one prefix of its context: see
/// `Node::backdrops_3d`.
#[derive(Debug, Clone)]
struct Backdrop3d {
    /// What `source` and `filtered` were made from (a prefix's backdrop).
    stamp: Option<u64>,
    source: TextureCache,
    filtered: TextureCache,
    /// A filtered plane's group, backdrop and picture, before its filter.
    group: TextureCache,
    /// The plane's texture, and what it was composed from.
    surface: TextureCache,
    composed: Option<u64>,
    used: bool,
}

impl Backdrop3d {
    fn new() -> Self {
        Self {
            stamp: None,
            source: TextureCache::new(),
            filtered: TextureCache::new(),
            group: TextureCache::new(),
            surface: TextureCache::new(),
            composed: None,
            used: true,
        }
    }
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
pub(crate) fn plan<R: SnapshotRenderer>(node: &Rc<Node>, renderer: &mut R, viewport: Rectangle) {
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

/// One layer of the scene.
#[derive(Debug)]
pub(crate) struct Node {
    /// The texture of its own plane.
    pub(crate) own: RefCell<TextureCache>,
    /// Where it and its members are composited as one, when they must be:
    /// read through [`Node::surface`], and let go when a frame passes
    /// without it (see [`Node::release_unused`]).
    surface: RefCell<TextureCache>,
    /// Its picture through its CSS filter (`draw_filtered`), and what it was
    /// last filtered from (`filter_stamp`): freed as the surface is.
    filtered: RefCell<TextureCache>,
    filtered_stamp: Cell<Option<u64>>,
    /// Its last draw went through its filter (`draw_filtered`), which
    /// noted the filtered picture as what glass over it reads: nothing for
    /// `flatten_for_glass` to build.
    flattened_filtered: Cell<bool>,
    /// The filtered picture reduced for a minified composite (Q6: filtered
    /// at full resolution, then reduced): its level, the stamp it was
    /// reduced from, and the texture.
    filtered_mip: RefCell<Option<(u32, u64, TextureCache)>>,
    /// How its filtered picture was last made (`draw_filtered`), to make it
    /// again for a pane of glass that reads it while only its reduced level
    /// is drawn and the full-resolution texture was let go (D88).
    filter_recipe: RefCell<Option<FilterRecipe>>,
    /// Its last draw composited only its filtered picture's reduced level
    /// and noted no placement of the picture itself, which glass reads.
    filtered_unplaced: Cell<bool>,
    /// Past one texture (`draw_filtered_windowed`): per chunk, by its texels
    /// on the picture's grid, the window it read, it filtered, and the stamp
    /// both are of (`None`: re-filter, a tile it read was missing).
    filtered_chunks: RefCell<std::collections::HashMap<[i64; 4], FilteredChunk>>,
    /// For a backdrop filter (`prepare_backdrop`): what lies behind it,
    /// flattened in its own grid; that filtered; the stamp both were made
    /// from (`prefix_stamp` and the filter); and what this frame draws under
    /// its content, with where.
    backdrop_source: RefCell<TextureCache>,
    backdrop_filtered: RefCell<TextureCache>,
    backdrop_stamp: Cell<Option<u64>>,
    backdrop_drawn: RefCell<Option<(TextureCache, Rectangle)>>,
    /// The filtered backdrop reduced for a minified composite, as
    /// `filtered_mip` is the filtered picture.
    backdrop_mip: RefCell<Option<(u32, u64, TextureCache)>>,
    /// Whether a named backdrop's unexpected re-entry was logged.
    backdrop_logged: Cell<bool>,
    /// Canonical unfiltered named input captured synchronously from the
    /// retained scene/snapshot for a deferred composition run.
    glass_input: RefCell<TextureCache>,
    /// Last successfully evaluated immutable F for the composition-run
    /// form of this pane. Pixels and source placement are published as one
    /// token for retained/capture reads.
    glass_publication: RefCell<Option<crate::runs::GlassPublication>>,
    /// For a backdrop filter over a named source read as its snapshot (D8,
    /// D11): which snapshot it reads (`Reader`, `Snapshot`, D19).
    backdrop_history: RefCell<Option<Reader>>,
    /// Per-reader binding for the shared D19/D20 named-source resolver.
    source_read: RefCell<ReadInstance>,
    /// The store of the renderer that last drew or updated this layer
    /// (`SnapshotStore::id`; 0: none yet): the only renderer whose sources
    /// its reads resolve (D21 review Q10, Q7: never another's by order).
    drawn_by: Cell<usize>,
    /// As a plane of a 3D context with a backdrop filter
    /// (`context_with_backdrops`): per prefix (how many pieces of the
    /// context it reads), the stamp it was made from, what lies behind,
    /// that filtered, and the plane's texture with it under its own.
    backdrops_3d: RefCell<std::collections::HashMap<usize, Backdrop3d>>,
    /// As a filtered plane of a 3D context with a backdrop filter
    /// (`collect`): its picture before the filter — the texture, the region
    /// it covers and what of it shows — which `compose_plane` puts over the
    /// backdrop before filtering both as one group, as a layer drawn flat
    /// is filtered (review r1 finding 7).
    plane_group: RefCell<Option<(TextureCache, Rectangle, Rectangle)>>,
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
    /// Its picture, version and content version as they stood when a frame
    /// first wrote its picture, with that frame (`set_picture`): the layer
    /// as the frame before left it, its textures' picture, which a feedback
    /// capture at the boundary draws (`as_last_drawn`, D8), as the frame's
    /// own pictures are written (by `update`) before the boundary.
    before: RefCell<Option<Before>>,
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
    /// Its members as its content was last drawn, kept when something other
    /// than a draw of its content changed `members` since: a member whose
    /// widget state iced dropped (`State`'s drop: a widget removed, or each
    /// later sibling of a `Stack` whose child was removed, as iced matches
    /// state by position), before the next frame's boundary. That boundary
    /// takes the source as the frame before completed it (D19), members
    /// included (`as_last_drawn`, D26); the next draw of its content clears
    /// it (`Node::members_drawn_again`). `None` while `members` are as drawn.
    members_drawn: RefCell<Option<Vec<Rc<Node>>>>,
    /// The layer whose member it is.
    pub(crate) parent: RefCell<Weak<Node>>,
    /// Bumped whenever what this node draws changes, so that a surface or a
    /// context built from it knows to be rebuilt.
    pub(crate) version: Cell<u64>,
    /// Bumped as `version` is, except when only where or how its picture is
    /// composited changed (`Picture::composite`): what its own content, and
    /// a filter of it, depend on (D102, [`Node::content_version`]).
    content_version: Cell<u64>,
    /// The sum of versions its surface was last built from.
    pub(crate) surface_built: Cell<u64>,
    surface_evidence: RefCell<Option<SurfaceEvidence>>,
    /// The part of the layer its surface holds: all of it, or of a layer
    /// too large for one texture the part that was visible.
    pub(crate) surface_region: Cell<Rectangle>,
    /// The placement its surface was last built under, hashed, when that
    /// placement decides what it holds (`placed_stamp`, D44 P2).
    surface_placed: Cell<u64>,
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
    pub(crate) context: RefCell<Option<crate::context::LastContext>>,
    /// Active pointer captures in the context this node establishes.
    pub(crate) captures: RefCell<crate::pointer::Captures>,
    /// Stable semantic identity of this node's nested 3D context scope.
    /// Independent of cache handles, writers, windows and allocation reuse.
    pub(crate) context_scope: u64,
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
    /// Direct widget readers declared in this node's current layout.
    /// The source ID does not retain pixels or publication interest.
    pub(crate) reader_declarations: RefCell<Vec<ReaderDeclaration>>,
    /// The outermost layer's current renderer space in the window.
    pub(crate) root_to_window: Cell<Option<Homography>>,
    /// Where the padded own-plane texture lies for a window-anchored reader.
    reader_to_window: Cell<Option<Homography>>,
    /// Source selections and pane paint captured by the retained own plane.
    reader_selections: RefCell<Vec<Option<ReaderSelection>>>,
    /// Bumped when the list is captured again: tiles older than it are
    /// recorded again.
    pub(crate) list_version: Cell<u64>,
    /// Whether its surface was last built without the members a 3D
    /// context keeps (`build_flat_surface`), as what it holds differs.
    pub(crate) surface_keeps: Cell<Option<bool>>,
    /// Whether the current group surface includes this node's already
    /// filtered backdrop. Composition runs keep a picture-only surface so
    /// the exact reader/picture group folds the backdrop once at its paint
    /// position; a surface made by the old path is never reused for it.
    surface_has_backdrop: Cell<bool>,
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
    /// The latest plan (`PLAN`) that drew its own plane minified past
    /// [`EXACT_LEVELS`] somewhere (`0`: none): it is then drawn in tiles
    /// whether or not one texture holds it ([`minified_past_exact`]).
    pub(crate) past_exact: Cell<u64>,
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
            filtered: RefCell::new(TextureCache::new()),
            filtered_stamp: Cell::new(None),
            flattened_filtered: Cell::new(false),
            filtered_mip: RefCell::new(None),
            filter_recipe: RefCell::new(None),
            filtered_unplaced: Cell::new(false),
            filtered_chunks: RefCell::new(std::collections::HashMap::new()),
            backdrop_source: RefCell::new(TextureCache::new()),
            backdrop_filtered: RefCell::new(TextureCache::new()),
            backdrop_stamp: Cell::new(None),
            backdrop_drawn: RefCell::new(None),
            backdrop_mip: RefCell::new(None),
            backdrop_logged: Cell::new(false),
            glass_input: RefCell::new(TextureCache::new()),
            glass_publication: RefCell::default(),
            backdrop_history: RefCell::new(None),
            source_read: RefCell::new(ReadInstance::default()),
            drawn_by: Cell::new(0),
            backdrops_3d: RefCell::new(std::collections::HashMap::new()),
            plane_group: RefCell::new(None),
            released_in: Cell::new(None),
            mips_used: Cell::new(false),
            glass_used: Cell::new(false),
            dropped: Cell::new(false),
            tiles_released: Cell::new(false),
            grid_aim: Cell::new(None),
            surface_in_tiles: Cell::new(false),
            picture: PictureCell::default(),
            before: RefCell::new(None),
            walked: PictureCell::default(),
            attachment: Cell::new(Attachment::default()),
            members: RefCell::new(Vec::new()),
            members_drawn: RefCell::new(None),
            parent: RefCell::new(Weak::new()),
            version: Cell::new(0),
            content_version: Cell::new(0),
            surface_built: Cell::new(u64::MAX),
            surface_evidence: RefCell::new(None),
            surface_region: Cell::new(Rectangle::default()),
            surface_placed: Cell::new(0),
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
            captures: RefCell::default(),
            context_scope: fresh_context_scope(),
            strategy: Cell::new(Strategy::Texture),
            carried: Cell::new(Vector::ZERO),
            carried_moving: Cell::new(false),
            list: RefCell::new(None),
            reader_declarations: RefCell::new(Vec::new()),
            root_to_window: Cell::new(None),
            reader_to_window: Cell::new(None),
            reader_selections: RefCell::new(Vec::new()),
            list_version: Cell::new(0),
            list_recorded: Cell::new(None),
            surface_keeps: Cell::new(None),
            surface_has_backdrop: Cell::new(false),
            tiles: RefCell::new(std::collections::HashMap::new()),
            areas: RefCell::new(std::collections::HashMap::new()),
            pyramid_bytes: Cell::new(0),
            pyramid_textures: Cell::new(0),
            wanted: RefCell::new((u64::MAX, Vec::new())),
            tile_version: Cell::new(0),
            needs_tiles: Cell::new(false),
            past_exact: Cell::new(0),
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

    /// Bumps the version (and the content version).
    pub(crate) fn changed(&self) {
        self.version.set(
            self.version
                .get()
                .checked_add(1)
                .unwrap_or_else(|| panic!("node version space exhausted")),
        );
        self.content_version.set(
            self.content_version
                .get()
                .checked_add(1)
                .unwrap_or_else(|| panic!("node content version space exhausted")),
        );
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
    pub(crate) fn release_unused<R: SnapshotRenderer>(&self, renderer: &mut R) {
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
        renderer.set_evictable(&self.filtered.borrow().clone(), true);
        if let Some((_, _, mip)) = self.filtered_mip.borrow().as_ref() {
            renderer.set_evictable(mip, true);
        }
        for (source, filtered, _) in self.filtered_chunks.borrow().values() {
            renderer.set_evictable(source, true);
            renderer.set_evictable(filtered, true);
        }
        renderer.set_evictable(&self.backdrop_source.borrow().clone(), true);
        renderer.set_evictable(&self.backdrop_filtered.borrow().clone(), true);
        renderer.set_evictable(&self.glass_input.borrow().clone(), true);
        for kept in self.backdrops_3d.borrow().values() {
            renderer.set_evictable(&kept.source, true);
            renderer.set_evictable(&kept.filtered, true);
            renderer.set_evictable(&kept.group, true);
            renderer.set_evictable(&kept.surface, true);
        }
        if let Some((_, _, mip)) = self.backdrop_mip.borrow().as_ref() {
            renderer.set_evictable(mip, true);
        }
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
    fn release_all<R: SnapshotRenderer>(&self, renderer: &mut R) {
        self.dropped.set(true);
        self.set_derived_evictable(renderer, true);
        renderer.set_evictable(&self.own.borrow().clone(), true);
        renderer.set_evictable(&self.surface.borrow().clone(), true);
        renderer.set_evictable(&self.filtered.borrow().clone(), true);
        if let Some((_, _, mip)) = self.filtered_mip.borrow().as_ref() {
            renderer.set_evictable(mip, true);
        }
        for (source, filtered, _) in self.filtered_chunks.borrow().values() {
            renderer.set_evictable(source, true);
            renderer.set_evictable(filtered, true);
        }
        renderer.set_evictable(&self.backdrop_source.borrow().clone(), true);
        renderer.set_evictable(&self.backdrop_filtered.borrow().clone(), true);
        renderer.set_evictable(&self.glass_input.borrow().clone(), true);
        for kept in self.backdrops_3d.borrow().values() {
            renderer.set_evictable(&kept.source, true);
            renderer.set_evictable(&kept.filtered, true);
            renderer.set_evictable(&kept.group, true);
            renderer.set_evictable(&kept.surface, true);
        }
        if let Some((_, _, mip)) = self.backdrop_mip.borrow().as_ref() {
            renderer.set_evictable(mip, true);
        }
        for (cache, _) in self.surface_tiles.borrow().values() {
            renderer.set_evictable(cache, true);
        }
        for member in self.members.borrow().iter() {
            member.release_all(renderer);
        }
    }

    /// Its prefiltered levels, glass inputs and tiles, (not) evictable.
    fn set_derived_evictable<R: SnapshotRenderer>(&self, renderer: &mut R, evictable: bool) {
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
    pub(crate) fn forget_evicted<R: SnapshotRenderer>(&self, renderer: &mut R, drawn: bool) {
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
                    version: self.version.get(),
                    content_version: self.content_version.get(),
                    publication: self.glass_publication.borrow().clone(),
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
            // Only where or how it is composited (D102): a surface or a
            // context built from it is rebuilt, its own content is as it was.
            self.version.set(
                self.version
                    .get()
                    .checked_add(1)
                    .unwrap_or_else(|| panic!("node version space exhausted")),
            );
        }
        // A widget can outlive its backdrop. Deferred runs and this frame's
        // previous picture keep the old slot through their own lifetimes.
        if picture.is_some_and(|picture| picture.backdrop.is_some()) {
            self.glass_publication
                .borrow_mut()
                .get_or_insert_with(Default::default);
        } else {
            self.glass_publication.borrow_mut().take();
        }
        self.picture.set(picture.cloned());
    }

    /// Removes `member` from its members outside a draw of its content (its
    /// widget state dropped), keeping the members as last drawn for the next
    /// boundary (`members_drawn`, D26).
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
    }
}

/// Runs `f` with `source` and every layer under it as the frame before
/// `frame` left them (D8): each layer whose picture `frame` already wrote
/// (`set_picture`; `update` writes it before the boundary) shows the
/// picture and version it had before, which its textures were recorded
/// for, and gets the current ones back after. Without it a feedback
/// capture at the boundary drew the frame's new geometry over the frame
/// before's textures: after a scale change, a texture recorded at one
/// scale read as one at the other (a quarter of it at 1 → 2). The version
/// goes with the picture, so anything recorded meanwhile is stamped as of
/// the picture it was drawn from. Each layer's members are those it was
/// last drawn with too (`members_drawn`, D26): without them, the boundary
/// after a member's removal from a `Stack` took the source with only the
/// members before it (iced drops the state of every later child).
fn as_last_drawn<T>(source: &Rc<Node>, frame: u64, f: impl FnOnce() -> T) -> T {
    /// Each layer swapped, its picture now, and its version and content
    /// version now and as the frame before left them.
    type Swapped = Vec<(Rc<Node>, Before, (u64, u64))>;
    /// Layers whose members were changed since their content was last drawn
    /// (`members_drawn`), with their members now.
    type Listed = Vec<(Rc<Node>, Vec<Rc<Node>>)>;
    fn swap(node: &Rc<Node>, frame: u64, swapped: &mut Swapped, listed: &mut Listed) {
        // Its members as last drawn (D26): a member whose widget state was
        // dropped since (by iced's diff, before this boundary) is still one.
        if let Some(drawn) = node.members_drawn.borrow().clone() {
            let now = std::mem::replace(&mut *node.members.borrow_mut(), drawn);
            listed.push((Rc::clone(node), now));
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
                publication: node.glass_publication.replace(earlier.publication),
                version: node.version.replace(earlier.version),
                content_version: node.content_version.replace(earlier.content_version),
            };
            node.picture.set(earlier.picture);
            swapped.push((
                Rc::clone(node),
                now,
                (earlier.version, earlier.content_version),
            ));
        }
        let members = node.members.borrow().clone();
        for member in &members {
            swap(member, frame, swapped, listed);
        }
    }
    let mut swapped = Vec::new();
    let mut listed = Vec::new();
    swap(source, frame, &mut swapped, &mut listed);
    let out = f();
    for (node, current, earlier) in swapped.into_iter().rev() {
        node.picture.set(current.picture);
        node.glass_publication.replace(current.publication);
        // A change made meanwhile is kept.
        let meanwhile = node
            .version
            .get()
            .checked_sub(earlier.0)
            .expect("a temporarily restored node version decreased");
        node.version.set(
            current
                .version
                .checked_add(meanwhile)
                .unwrap_or_else(|| panic!("node version space exhausted")),
        );
        let meanwhile = node
            .content_version
            .get()
            .checked_sub(earlier.1)
            .expect("a temporarily restored node content version decreased");
        node.content_version.set(
            current
                .content_version
                .checked_add(meanwhile)
                .unwrap_or_else(|| panic!("node content version space exhausted")),
        );
    }
    for (node, now) in listed.into_iter().rev() {
        *node.members.borrow_mut() = now;
    }
    out
}

impl Node {
    /// The versions of this node and everything below it, summed: what a
    /// surface or a context built from them depends on.
    pub(crate) fn total_version(&self) -> u64 {
        // A backdrop filter's pane draws what lies behind it: a surface
        // holding it is as stale as that is (`prefix_stamp`).
        let own = match self.picture.get() {
            Some(picture) if picture.backdrop.is_some() => {
                self.version.get().wrapping_add(backdrop_stamp(self))
            }
            _ => self.version.get(),
        };
        self.members.borrow().iter().fold(own, |sum, member| {
            sum.wrapping_add(member.total_version()).wrapping_mul(31)
        })
    }

    /// The version of this node's picture and members without the selected
    /// backdrop/root prefix read by this node. Child versions stay whole:
    /// their own visual operations are part of this picture. This is the
    /// stamp of the P-only surface used by grouped composition runs.
    fn picture_version(&self) -> u64 {
        self.members
            .borrow()
            .iter()
            .fold(self.content_version.get(), |sum, member| {
                sum.wrapping_add(member.total_version()).wrapping_mul(31)
            })
    }

    /// What a filter of its picture (its own texture, or its group surface)
    /// depends on (D102): [`Node::total_version`] less the changes of where
    /// and how it itself is composited — its members' versions whole, as
    /// where each lies in it is its picture. A picture that reads a named
    /// source through its placement (`reads_placed`) depends on where it
    /// is composited: the full version.
    pub(crate) fn filtered_version(&self) -> u64 {
        if reads_placed(self) {
            return self.total_version();
        }
        let own = match self.picture.get() {
            Some(picture) if picture.backdrop.is_some() => self
                .content_version
                .get()
                .wrapping_add(backdrop_stamp(self)),
            _ => self.content_version.get(),
        };
        self.members.borrow().iter().fold(own, |sum, member| {
            sum.wrapping_add(member.total_version()).wrapping_mul(31)
        })
    }

    /// A retained list or texture holds the snapshot and paint its pane last
    /// drew. Reach the widget again when either changes, including a
    /// previously transparent read becoming available.
    pub(crate) fn refresh_reader_selections<R: SnapshotRenderer>(self: &Rc<Self>, renderer: &R) {
        let readers = self.reader_declarations.borrow();
        let mut previous = self.reader_selections.borrow_mut();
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
        changed |= self.reader_to_window.replace(placed) != placed;
        if changed {
            self.own.borrow().invalidate_layer_recording();
            self.untold.set(self.untold.get().wrapping_add(1));
            self.mark_pending();
        }
    }

    /// Walk the same member attachments and transforms as the compositor.
    /// A membership pass may reach this node through a scratch recording
    /// or with primitives dropped, so its renderer cannot supply this map.
    fn own_plane_to_window(self: &Rc<Self>) -> Option<Homography> {
        let picture = self.picture.get()?;
        let bounds = picture.geometry.cache_bounds;
        let mut map = picture.composite.transform.to_matrix()
            * Matrix3d::with_translation(bounds.x, bounds.y, 0.0);
        let mut node = Rc::clone(self);
        loop {
            let parent = node.parent.borrow().upgrade();
            let Some(parent) = parent else {
                return Some(node.root_to_window.get()? * map.flatten());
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
struct Before {
    frame: u64,
    picture: Option<Picture>,
    version: u64,
    content_version: u64,
    publication: Option<crate::runs::GlassPublication>,
}

fn same_picture(a: &Picture, b: &Picture) -> bool {
    a.composite == b.composite && a.children == b.children && same_content(a, b)
}

/// [`same_picture`] but for where and how the picture is composited
/// (`Picture::composite`: its transform, opacity, clip, warp, quality; and
/// `children`, the same placement its members are carried by in its
/// parent's space): what its own content and a filter of it depend on
/// (D102). The texture's geometry (scale, extent, grid) stays: the content
/// is recorded on it; and a group surface holds its members in the layer's
/// own layout space, which neither placement moves.
fn same_content(a: &Picture, b: &Picture) -> bool {
    a.geometry == b.geometry
        && a.content == b.content
        && a.crop == b.crop
        && a.perspective == b.perspective
        && a.preserves == b.preserves
        && a.grouped == b.grouped
        && a.backface == b.backface
        && a.hidden == b.hidden
        // What a layer's filter and backdrop filter draw is its picture
        // too: a change reaches every surface built from its version.
        && a.filter == b.filter
        && a.backdrop == b.backdrop
}

/// The 4×4 form of an iced transformation (a translation and a scale).
pub(crate) fn matrix_of(transformation: Transformation) -> Matrix3d {
    let scale = transformation.scale_factor();
    let t = transformation.translation();
    Matrix3d::with_translation(t.x, t.y, 0.0) * Matrix3d::with_scale(scale, scale, 1.0)
}

/// `map`, from a flat layer's layout space (`transform-style: flat`), as
/// what is drawn in that layer is carried by it: CSS flattens it into the
/// layer's plane first (CSS Transforms 2, `transform-style`), so a member's
/// depth there moves nothing (D29). That is `map · Z`, `Z` being
/// [`Matrix3d::flattened`] of the identity: composed with a member's map
/// `B`, `map · B.flattened()`. Exact: the column of input depth is set to
/// zero, nothing is computed. A map whose rows x, y and w already ignore
/// depth — every 2D map — is returned as it is: composed with anything,
/// it draws what `map · Z` draws, and a 3D context drawn in it keeps the
/// depth it orders by (see [`own_depth`]).
pub(crate) fn flattening(map: Matrix3d) -> Matrix3d {
    let mut m = map.to_array();
    if m[8] == 0.0 && m[9] == 0.0 && m[11] == 0.0 {
        return map;
    }
    m[8..12].fill(0.0);
    Matrix3d::new(m)
}

/// `to_current`, the map a 3D context's root is drawn under (from its
/// parent's layout space, its parent's perspective applied), with row z
/// set to `(0, 0, 1, 0)`: the planes keep the depth they have in the
/// context's own space, which is what CSS orders a context by before
/// flattening it into its parent's plane (a root's parent is flat). A
/// parent turned in 3D ([`flattening`]) leaves row z without the planes'
/// depth, which would order them all as coplanar. Rows x, y and w — what is
/// drawn — are untouched; they read depth only through the parent's
/// perspective, which row z here is taken after, so points of one view ray
/// order as their depths in the context do. Exact: entries are set, not
/// computed; a 2D map, the parent's perspective after it included, is
/// returned as it is.
fn own_depth(to_current: Option<Matrix3d>) -> Option<Matrix3d> {
    to_current.map(|map| {
        let mut m = map.to_array();
        m[2] = 0.0;
        m[6] = 0.0;
        m[10] = 1.0;
        m[14] = 0.0;
        Matrix3d::new(m)
    })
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
pub(crate) fn render<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    map: Option<Matrix3d>,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    node.drawn_by.set(renderer.frames_of());
    node.forget_evicted(renderer, true);
    node.release_unused(renderer);
    let Some(picture) = node.picture.get() else {
        forget_context(node, renderer.frames_of());
        return;
    };
    if picture.hidden {
        forget_context(node, renderer.frames_of());
        return;
    }
    if PLANNING.with(Cell::get) {
        node.refresh_reader_selections(renderer);
    }
    // From the node's layout space's parent to the current space.
    let to_current = match (map, perspective) {
        (None, None) => None,
        (map, Some(perspective)) => Some(then(map, perspective)),
        (Some(map), None) => Some(map),
    };
    if picture.preserves {
        // A context's root: it orders its planes in its own space, flattened
        // into a flat parent's plane (D29). A root drawn inside a context
        // around it (a path through a preserving parent) keeps that one's
        // depth.
        let in_flat = node
            .parent
            .borrow()
            .upgrade()
            .and_then(|parent| parent.picture.get())
            .is_none_or(|parent| !parent.preserves);
        let to_current = if in_flat {
            own_depth(to_current)
        } else {
            to_current
        };
        // Its own backdrop filter, prepared as any layer's (review r1
        // finding 9), in its grid: `context_with_backdrops` composites it
        // under its own plane. (A context root has no crop: a morph groups.)
        // Since D16 a layer with a backdrop filter other than `none` does
        // not preserve, so there is nothing to prepare here; the call is
        // kept so that a switch to `none` clears what was prepared.
        let map = then(to_current, picture.composite.transform.to_matrix());
        let drawn = picture
            .composite
            .clone()
            .transform(Transform::from(map))
            .clip(clip.cloned());
        prepare_backdrop(node, &picture, renderer, Some(&drawn), true);
        render_context(node, renderer, to_current, clip, viewport);
        return;
    }
    let members = node.members.borrow().clone();
    let own = node.own.borrow().clone();
    forget_context(node, renderer.frames_of());
    // What glass reads of it is noted afresh: its group surface below, or
    // its flattened picture built when a pane asks (`flatten_for_glass`).
    // How it draws never depends on whether glass reads it. A planning
    // pass notes nothing: the drawing pass after it may not reach this
    // layer (a group surface around it reused), and what was noted when it
    // was last drawn — its filtered picture, say — still stands.
    if !PLANNING.with(Cell::get) {
        let _ = renderer.note_flattened(&own, None);
        node.flattened_filtered.set(false);
        node.filtered_unplaced.set(false);
    }
    let sample_family = crate::sampling::fresh_family();
    let composite = |mut composite: Composite| {
        composite.sample_family = sample_family;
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
            false,
        );
    } else {
        forget_for_glass(&own, renderer.frames_of());
    }

    // Every backdrop in a composition run supplies P (the layer and its
    // members) alone. Its independent reader and picture footprints are
    // folded once at the operation's paint position by the deferred
    // evaluator. This deliberately includes a backdrop-only layer: backdrop
    // filtering is not itself a CSS grouping property, but leaving that case
    // in `prepare_backdrop` would retain its historical one-texture B
    // allocation and produce different semantics past the device limit.
    let run_group_requested = crate::runs::enabled() && picture.backdrop.is_some();
    let run_group = run_group_requested;
    let drawn_here = composite(picture.composite.clone());
    let mut grouped_read = run_group
        .then(|| prepare_grouped_glass_read(node, &picture, renderer, drawn_here.as_ref()));
    if run_group {
        *node.backdrop_drawn.borrow_mut() = None;
    } else {
        prepare_backdrop(node, &picture, renderer, drawn_here.as_ref(), false);
    }
    let has_backdrop = run_group || node.backdrop_drawn.borrow().is_some();
    // A named source's backdrop (`Backdrop::of`) the pane's grid does not
    // need: read as glass is, under everything the layer draws.
    if !run_group_requested
        && let Some(drawn) = &drawn_here
        && !named_in_pane(node, &picture, drawn, renderer)
    {
        draw_named_backdrop(node, &picture, renderer, drawn, viewport);
    }

    // Through its CSS filter: one picture of it and its members, filtered,
    // then composited (`draw_filtered`).
    if !run_group && !picture.filter.is_identity() {
        let Some(drawn) = composite(picture.composite.clone()) else {
            return;
        };
        if draw_filtered(node, &picture, renderer, &drawn, viewport, &members) {
            return;
        }
    }

    let grouped = picture.grouped || (!run_group && isolates_backdrop_reads(node, &picture));
    if (!members.is_empty() || has_backdrop) && (grouped || run_group) {
        let drawn = composite(picture.composite.clone());
        if node.strategy.get() == Strategy::Tiled {
            let Some(drawn) = drawn else {
                return;
            };
            if run_group {
                draw_grouped_surface_tiles(
                    node,
                    grouped_read
                        .take()
                        .expect("a grouped run prepared its backdrop read"),
                    &picture,
                    renderer,
                    &drawn,
                    viewport,
                );
                return;
            }
            if grouped {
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
                && (surface_tiles_forced()
                    || surface_minified(node, &picture, renderer, drawn, viewport, false))
            {
                if run_group {
                    draw_grouped_surface_tiles(
                        node,
                        grouped_read
                            .take()
                            .expect("a grouped run prepared its backdrop read"),
                        &picture,
                        renderer,
                        drawn,
                        viewport,
                    );
                    return;
                }
                draw_surface_tiles(node, &picture, renderer, drawn, viewport);
                return;
            }
            let prepared = drawn.as_ref().and_then(|drawn| {
                // A backdrop-only leaf already has its complete P on the
                // layer's own grid. Copying it would only duplicate the
                // texture that the graph is about to read.
                if run_group && !picture.grouped && members.is_empty() {
                    let ready = PLANNING.with(Cell::get)
                        || node.strategy.get() != Strategy::Live
                        || record_list(node, &picture, renderer);
                    return ready.then(|| (own.clone(), picture.geometry.cache_bounds));
                }
                let region = build_surface(node, &picture, renderer, drawn, viewport, !run_group)?;
                let surface = node.surface();
                let _ = renderer.note_flattened(&own, Some(&surface));
                Some((surface, region))
            });
            if let Some((surface, region)) = prepared {
                // What the surface shows: the content, and what of the
                // members overflows it; a morph's crop as it is.
                let (shown, reader_is_outer_content) =
                    if picture.crop.is_none() && !contains(picture.geometry.cache_bounds, region) {
                        (picture.content.union(&region), false)
                    } else {
                        (picture.content, true)
                    };
                if let Some(composite) = drawn {
                    let shape = painted_shape(node, &picture);
                    let mut composite = composite.cut(cut_for(shape.as_ref(), region));
                    composite.sample_grid = Some(recorded_grid(
                        picture.geometry.cache_bounds.position(),
                        region.position(),
                        picture.geometry.texture_scale,
                    ));
                    if run_group {
                        let post_filter = if picture.filter.is_identity() {
                            None
                        } else {
                            match bounded_group_filter(&picture, renderer, region, shown) {
                                Ok(planned) => Some(crate::record::GroupedGlassFilter {
                                    filter: picture.filter.clone(),
                                    source_bounds: planned.source_bounds,
                                    output_bounds: planned.output_bounds,
                                    output_content: planned.output_content,
                                    parts: planned
                                        .parts
                                        .into_iter()
                                        .map(|part| crate::record::GroupedGlassFilterPart {
                                            job: part.job,
                                            source_bounds: part.source_bounds,
                                            streamed: part.streamed,
                                            output_bounds: Rectangle {
                                                x: region.x
                                                    + part.output.x0 as f32
                                                        / picture.geometry.texture_scale,
                                                y: region.y
                                                    + part.output.y0 as f32
                                                        / picture.geometry.texture_scale,
                                                width: (part.output.x1 - part.output.x0) as f32
                                                    / picture.geometry.texture_scale,
                                                height: (part.output.y1 - part.output.y0) as f32
                                                    / picture.geometry.texture_scale,
                                            },
                                            owned: Rectangle {
                                                x: region.x
                                                    + part.owned.x0 as f32
                                                        / picture.geometry.texture_scale,
                                                y: region.y
                                                    + part.owned.y0 as f32
                                                        / picture.geometry.texture_scale,
                                                width: (part.owned.x1 - part.owned.x0) as f32
                                                    / picture.geometry.texture_scale,
                                                height: (part.owned.y1 - part.owned.y0) as f32
                                                    / picture.geometry.texture_scale,
                                            },
                                        })
                                        .collect(),
                                }),
                                // A valid alpha-zero/no-ink filter still
                                // performs transparent Replace wherever the
                                // original Reader consumed the backdrop.
                                Err(Filtered::Nothing) => Some(crate::record::GroupedGlassFilter {
                                    filter: picture.filter.clone(),
                                    source_bounds: region,
                                    output_bounds: Rectangle::new(region.position(), Size::ZERO),
                                    output_content: shown,
                                    parts: Vec::new(),
                                }),
                                Err(Filtered::PastOneTexture) => {
                                    panic!(
                                        "the device limit cannot hold one post-group output texel \
                                         plus its exact reconstruction gutter"
                                    )
                                }
                                Err(Filtered::Unprepared) => {
                                    panic!("a post-group CSS filter needs a prepared P surface")
                                }
                                Err(Filtered::Refused(why)) => panic!("{why}"),
                                Err(Filtered::Failed | Filtered::Done { .. }) => {
                                    unreachable!("filter_job does not run the filter")
                                }
                            }
                        };
                        draw_grouped_backdrop(
                            node,
                            grouped_read
                                .take()
                                .expect("a grouped run prepared its backdrop read"),
                            &picture,
                            renderer,
                            &surface,
                            region,
                            shown,
                            viewport,
                            &composite,
                            post_filter.as_ref(),
                            reader_is_outer_content,
                        );
                    } else {
                        renderer
                            .draw_cached_in_viewport(&surface, region, shown, viewport, composite);
                    }
                }
                return;
            }
            // Past one texture with its overflow: in surface tiles, a group
            // still.
            if let Some(drawn) = drawn {
                if grouped || run_group {
                    if run_group {
                        draw_grouped_surface_tiles(
                            node,
                            grouped_read
                                .take()
                                .expect("a grouped run prepared its backdrop read"),
                            &picture,
                            renderer,
                            &drawn,
                            viewport,
                        );
                        return;
                    }
                    draw_surface_tiles(node, &picture, renderer, &drawn, viewport);
                    return;
                }
            } else {
                return;
            }
        }
    }

    if let Some(drawn) = composite(picture.composite.clone()) {
        draw_backdrop(node, &picture, renderer, &drawn, viewport);
    }
    draw_own_plane(
        node,
        &picture,
        renderer,
        composite(picture.composite.clone()),
        viewport,
    );
    render_members(
        node,
        renderer,
        Some(then(to_current, picture.children)),
        picture.perspective,
        clip,
        viewport,
    );
}

/// Whether a layer is a backdrop root (Filter Effects 2 §3): an opacity
/// below one, a filter, a backdrop filter; and, with no CSS counterpart, a
/// warp or a morph, which cannot be read through member by member (F13).
/// Corners are not one, as in CSS (Q2).
fn is_backdrop_root(picture: &Picture) -> bool {
    !picture.filter.is_none() || is_effect_backdrop_root(picture)
}

/// Whether the root has a compositing effect of its own. An outermost
/// identity content filter can use the ordinary passive composition scope.
fn is_effect_backdrop_root(picture: &Picture) -> bool {
    picture.composite.opacity < 1.0
        || !picture.filter.is_identity()
        || picture.backdrop.is_some()
        || picture.composite.warp.is_live()
        || picture.crop.is_some()
}

/// A deferred root reader samples the destination prefix. If its root is
/// nested and has no group surface of its own, start the prefix on a
/// transparent surface only when a descendant actually reads that root.
pub(crate) fn isolates_backdrop_reads(node: &Node, picture: &Picture) -> bool {
    fn reads_parent(node: &Node) -> bool {
        node.members.borrow().iter().any(|child| {
            child.picture.get().is_some_and(|picture| {
                !picture.hidden
                    && (picture
                        .backdrop
                        .as_ref()
                        .is_some_and(|(_, b)| b.source().is_none())
                        || (!is_backdrop_root(&picture) && reads_parent(child)))
            })
        })
    }
    crate::runs::enabled()
        && (!picture.filter.is_none() || picture.backdrop.is_some())
        && node.parent.borrow().upgrade().is_some()
        && reads_parent(node)
}

/// The layers from `node`'s nearest backdrop root (or, without one, its
/// outermost ancestor) down to `node`; `None` when it has no ancestor —
/// nothing lies behind it within luminate.
fn backdrop_path(node: &Rc<Node>) -> Option<Vec<Rc<Node>>> {
    let mut path = vec![Rc::clone(node)];
    let mut current = node.parent.borrow().upgrade();
    while let Some(parent) = current {
        path.push(Rc::clone(&parent));
        if parent
            .picture
            .get()
            .is_some_and(|picture| is_backdrop_root(&picture))
        {
            break;
        }
        current = parent.parent.borrow().upgrade();
    }
    (path.len() >= 2).then(|| {
        path.reverse();
        path
    })
}

/// The passive outer root's stable retained identity, used only to name
/// its composition range. Its surface need not be recorded.
pub(crate) fn passive_outer_scope(node: &Node, picture: &Picture) -> Option<TextureCacheId> {
    (crate::runs::enabled()
        && !PLANNING.with(Cell::get)
        && !picture.hidden
        && !is_effect_backdrop_root(picture)
        && node.parent.borrow().upgrade().is_none()
        && !node.members.borrow().is_empty())
    .then(|| node.surface_peek().id())
}

fn authored_scope(
    node: &Rc<Node>,
    backdrop: &crate::runs::GlassBackdrop,
) -> Option<TextureCacheId> {
    if !matches!(backdrop, crate::runs::GlassBackdrop::Root) {
        return None;
    }
    backdrop_path(node).and_then(|path| path.first().map(|root| root.surface_peek().id()))
}

/// The map from the root's parent's layout space to the pane's own layout
/// space, along `path` (root first): the inverse of how `render` and
/// `render_members` place the pane under the root — of the pane's plane
/// as drawn, its projection: each point of what lies behind goes to the
/// point of the pane drawn over it. (The 4×4 inverse, depth dropped, is a
/// different map once the pane is turned in 3D.)
fn pane_from_root(path: &[Rc<Node>]) -> Option<Matrix3d> {
    let pane = path.last()?.picture.get()?;
    let mut map = pane.composite.transform.to_matrix();
    for pair in path.windows(2).rev() {
        let (parent, child) = (&pair[0], &pair[1]);
        let picture = parent.picture.get()?;
        map = picture.children
            * then(
                picture.perspective,
                matrix_of(child.attachment.get().relative),
            )
            * map;
    }
    map.flatten().inverse().map(matrix_of_homography)
}

/// A member's frame in its parent's drawing, as `render_members` gives it:
/// its map and clip in the current space; `None` when its clip shows
/// nothing.
fn member_frame(
    member: &Rc<Node>,
    carried: Matrix3d,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
) -> Option<(Matrix3d, Option<ClipPolygon>)> {
    let attachment = member.attachment.get();
    let member_clip = attachment
        .clip
        .and_then(|rect| ClipPolygon::mapped_rect(carried.flatten(), rect));
    let member_clip = match (clip.cloned(), member_clip, attachment.clip) {
        (_, None, Some(_)) => return None,
        (Some(a), Some(b), _) => ClipPolygon::reuse(Some(a.intersect(&b)?), &member.clips[0]),
        (a, b, _) => ClipPolygon::reuse(a.or(b), &member.clips[0]),
    };
    let to_member = match perspective {
        Some(perspective) => carried * perspective * matrix_of(attachment.relative),
        None => carried * matrix_of(attachment.relative),
    };
    Some((to_member, member_clip))
}

/// Draws what lies behind `path`'s last layer (the pane), in paint order:
/// `path[depth]`'s own plane — the root's without its own effects, which
/// apply to what it shows, not to what lies behind its members — then its
/// members up to the pane's branch, recursively, stopping at the pane.
fn render_prefix<R: SnapshotRenderer>(
    path: &[Rc<Node>],
    depth: usize,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    let node = &path[depth];
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    let mut own = picture.composite.clone();
    if depth == 0 {
        own = own.opacity(1.0);
    }
    let map = then(to_current, own.transform.to_matrix());
    let drawn = own.transform(Transform::from(map)).clip(clip.cloned());
    draw_own_plane(node, &picture, renderer, Some(drawn), viewport);
    let next = &path[depth + 1];
    let carried = then(to_current, picture.children);
    let members = node.members.borrow().clone();
    for member in &members {
        let frame = member_frame(member, carried, picture.perspective, clip);
        if Rc::ptr_eq(member, next) {
            if depth + 2 < path.len()
                && let Some((map, member_clip)) = frame
            {
                render_prefix(
                    path,
                    depth + 1,
                    renderer,
                    Some(map),
                    member_clip.as_ref(),
                    viewport,
                );
            }
            return;
        }
        if let Some((map, member_clip)) = frame {
            render(
                member,
                renderer,
                Some(map),
                None,
                member_clip.as_ref(),
                viewport,
            );
        }
    }
}

/// What a pane's backdrop depends on: along its path from the root, each
/// layer's own drawing and place, and every member painted before the
/// pane's branch, whole. What is painted after it does not count.
fn prefix_stamp(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut child: *const Node = node;
    let mut current = node.parent.borrow().upgrade();
    format!("{:?}", node.attachment.get()).hash(&mut hasher);
    while let Some(parent) = current {
        parent.version.get().hash(&mut hasher);
        // Its own plane as recorded: a region invalidation re-records it
        // without a new version. By its texture's identity too: a layer
        // given another cache restarts the count.
        let own = parent.own.borrow().clone();
        (own.id(), own.record_count()).hash(&mut hasher);
        format!("{:?}{:?}", parent.picture.get(), parent.attachment.get()).hash(&mut hasher);
        for member in parent.members.borrow().iter() {
            if std::ptr::eq(Rc::as_ptr(member), child) {
                break;
            }
            member.total_version().hash(&mut hasher);
            total_records(member).hash(&mut hasher);
            placement(member).hash(&mut hasher);
        }
        if parent
            .picture
            .get()
            .is_some_and(|picture| is_backdrop_root(&picture))
        {
            break;
        }
        child = Rc::as_ptr(&parent);
        current = parent.parent.borrow().upgrade();
    }
    hasher.finish()
}

/// What the textures of `node` and every layer under it hold, as recorded:
/// what a backdrop drawn from them depends on beyond their versions (a
/// region invalidation re-records without a new version, and a tile not
/// recorded yet is not drawn). Its own texture by identity and record
/// count, its tiles by key, generation and whether each is current.
fn total_records(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let own = node.own.borrow().clone();
    (own.id(), own.record_count()).hash(&mut hasher);
    tile_generations(node, None).hash(&mut hasher);
    for member in node.members.borrow().iter() {
        total_records(member).hash(&mut hasher);
    }
    hasher.finish()
}

/// A tiled layer's tiles that meet `reach` (in its layout space; every
/// tile without one), at every level: each by key, generation, and whether
/// it is recorded from the current content (`recorded` draws only those).
fn tile_generations(
    node: &Node,
    reach: Option<(&Picture, Rectangle)>,
) -> Vec<(TileKey, u64, bool)> {
    let version = node.tile_version.get();
    let mut tiles: Vec<(TileKey, u64, bool)> = node
        .tiles
        .borrow()
        .iter()
        .filter(|(key, _)| {
            reach.is_none_or(|(grid, reach)| {
                tile_of(grid, **key).is_some_and(|tile| tile.texture.intersection(&reach).is_some())
            })
        })
        .map(|(key, entry)| (*key, entry.generation, entry.version == version))
        .collect();
    tiles.sort_unstable();
    tiles
}

/// The [`backdrop_stamp`]s of the panes in `node`'s subtree, `node`
/// included: what a surface drawing it holds of their backdrops.
fn backdrops_within(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    if node
        .picture
        .get()
        .is_some_and(|picture| picture.backdrop.is_some())
    {
        backdrop_stamp(node).hash(&mut hasher);
    }
    for member in node.members.borrow().iter() {
        backdrops_within(member).hash(&mut hasher);
    }
    hasher.finish()
}

/// What a pane's backdrop (`prepare_backdrop`) is made from: what
/// `prefix_stamp` covers, and the tiles it reads of the tiled layers on its
/// path — those under its backdrop rectangle, mapped into each layer's
/// layout space and grown by a tile side, as `visible_tiles` grows what it
/// shows — by their generations. A tile recorded after the backdrop was
/// made (one not yet recorded then, as under a crop that hid it) or again
/// changes it, and with it, through `Node::total_version`, the stamp of
/// every surface holding the pane. A named source's backdrop is read as
/// glass is, from that source's texture: its prefix alone.
fn backdrop_stamp(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    prefix_stamp(node).hash(&mut hasher);
    let Some(pane) = node.picture.get() else {
        return hasher.finish();
    };
    let Some((list, backdrop)) = &pane.backdrop else {
        return hasher.finish();
    };
    if let Some(named) = backdrop.source() {
        // A retained group bakes the selected desktop placement into its
        // surface. The local snapshot registry below covers only local sources.
        if matches!(backdrop.mapping(), crate::effect::SourceMapping::Desktop(_))
            && let Some(binding) = node.source_read.borrow().binding.as_ref()
        {
            binding.key.version.hash(&mut hasher);
        }
        // Drawn in the pane's grid (`capture_named`): the source as
        // recorded and where it was drawn; where the pane's scene was drawn
        // (its outermost layer, noted before any surface in it is built);
        // and, read through feedback, the picture published.
        let noted = |id: TextureCacheId| {
            reader_layer(node.drawn_by.get(), id).map(|entry| {
                (
                    format!("{:?}{:?}", entry.to_device.to_array(), entry.space),
                    entry.node.upgrade(),
                )
            })
        };
        // D20/D21: every named read is boundary-selected; same-scene is no
        // longer a live special case.
        let delayed = true;
        // A snapshot read (D19): the published snapshot (below) stands for
        // the source — through feedback the source holds this pane.
        if !delayed {
            if let Some((placed, source)) = noted(named.id()) {
                placed.hash(&mut hasher);
                if let Some(source) = source {
                    source.total_version().hash(&mut hasher);
                    total_records(&source).hash(&mut hasher);
                }
            }
            (named.id(), named.record_count()).hash(&mut hasher);
        }
        let mut top = node.parent.borrow().upgrade();
        let mut outermost = None;
        while let Some(layer) = top {
            top = layer.parent.borrow().upgrade();
            outermost = Some(layer);
        }
        let outermost =
            outermost.map_or_else(|| node.own.borrow().id(), |layer| layer.own.borrow().id());
        noted(outermost).map(|(placed, _)| placed).hash(&mut hasher);
        if delayed {
            // The published snapshot by its textures' records: one found
            // the same as the one before keeps them.
            match published_snapshot(node) {
                Some((textures, held)) => {
                    for texture in &textures {
                        (texture.id(), texture.record_count()).hash(&mut hasher);
                    }
                    format!("{held:?}").hash(&mut hasher);
                }
                None => 0_u8.hash(&mut hasher),
            }
        }
        return hasher.finish();
    }
    let (rect, _) = backdrop_rect(&pane, list, backdrop);
    // From the pane's layout space to each layer's on its path, as
    // `pane_from_root` composes it.
    let mut map = pane.composite.transform.to_matrix();
    let mut relative = node.attachment.get().relative;
    let mut current = node.parent.borrow().upgrade();
    while let Some(parent) = current {
        let Some(picture) = parent.picture.get() else {
            break;
        };
        map = picture.children * then(picture.perspective, matrix_of(relative)) * map;
        if parent.strategy.get() == Strategy::Tiled {
            let grid = addressed(&parent, &picture);
            let side = TILE_TEXELS / grid.geometry.texture_scale.max(f32::MIN_POSITIVE);
            // Past the eye's plane: every tile.
            let reach = ClipPolygon::mapped_rect(map.flatten(), rect)
                .map(|drawn| drawn.bounds().expand(side));
            tile_generations(&parent, reach.map(|reach| (&grid, reach))).hash(&mut hasher);
        }
        if is_backdrop_root(&picture) {
            break;
        }
        relative = parent.attachment.get().relative;
        current = parent.parent.borrow().upgrade();
    }
    hasher.finish()
}

/// For a layer with a backdrop filter: what lies behind it
/// (`render_prefix`), flattened in its own grid over its border box (and,
/// for [`BackdropEdge::Surrounding`](crate::effect::BackdropEdge), as far
/// past it as the filter reaches), filtered (mirrored at the box by
/// default), kept in `backdrop_drawn` for `draw_backdrop` or its group
/// surface. Re-made only when the backdrop or the filter changes.
///
/// `grid`: a named source is read in the pane's grid whatever
/// `named_in_pane` says — for a plane of a 3D context, whose backdrop is
/// composited under its own texture (`context_with_backdrops`), never drawn
/// on its own as glass is.
#[allow(clippy::too_many_lines)] // one backdrop, read top to bottom
fn prepare_backdrop<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<&Composite>,
    grid: bool,
) {
    use iced_animate::filter::chain::TexelRect;

    let Some((list, backdrop)) = &picture.backdrop else {
        *node.backdrop_drawn.borrow_mut() = None;
        *node.backdrop_history.borrow_mut() = None;
        return;
    };
    if backdrop.source().is_none() {
        // Its root's backdrop: no snapshot is kept for it.
        *node.backdrop_history.borrow_mut() = None;
    }
    // A pane over a named source drawn inside a capture (another pane's
    // backdrop, or the previous frame's picture being published): drawn
    // with the backdrop it was last drawn with, as it was seen.
    if backdrop.source().is_some() && CAPTURING.with(Cell::get) > 0 {
        return;
    }
    *node.backdrop_drawn.borrow_mut() = None;
    let behind = match backdrop.source() {
        None => {
            let Some(path) = backdrop_path(node) else {
                return;
            };
            let Some(to_pane) = pane_from_root(&path) else {
                return;
            };
            Behind::Prefix(path, to_pane)
        }
        // A named source the pane's grid does not need is read as glass is
        // (`draw_named_backdrop`).
        Some(named) => {
            // D19/D20: every named read uses the same immutable boundary
            // selection, including a source in this retained scene. The
            // old `capture_named` live branch made draw order observable.
            note_reader(node, named, renderer);
            let Some(drawn) =
                drawn.filter(|drawn| grid || named_in_pane(node, picture, drawn, &*renderer))
            else {
                return;
            };
            // Nothing published yet (D19's first read): a transparent
            // backdrop; the content still draws.
            let read =
                SourceRead::configured(named.clone(), backdrop.publisher(), backdrop.mapping());
            let Some(snapshot) = read.resolve(renderer, &mut node.source_read.borrow_mut()) else {
                return;
            };
            // A collapsed map: nothing to read.
            let Some(back) = pane_back(renderer, drawn) else {
                return;
            };
            let version = snapshot.version();
            let SourceSnapshot {
                pixels,
                held,
                placement,
                ..
            } = snapshot;
            let source_to_window = match backdrop.mapping() {
                crate::effect::SourceMapping::Desktop(_) => placement.source_to_anchor,
                _ => held.to_root,
            };
            let map = matrix_of_homography(back * source_to_window);
            Behind::Snapshot(
                pixels,
                held,
                (map, drawn.quality),
                version,
                placement.source_clip,
            )
        }
    };
    let scale = picture.geometry.texture_scale;
    let content = picture.content;
    let mirror = backdrop.edge() == crate::effect::BackdropEdge::Mirror;
    let (rect, size) = backdrop_rect(picture, list, backdrop);
    if !renderer.fits(size) {
        refuse(
            node,
            "a backdrop filter's backdrop is past one texture (D4)",
        );
        return;
    }
    if PLANNING.with(Cell::get) {
        // What the backdrop will hold, planned as it will be drawn: the
        // root's (or the named source's) tiles behind the pane are wanted.
        PLAN_SCALE.with(|plan| plan.set(Some(scale)));
        behind.draw(renderer, rect);
        PLAN_SCALE.with(|plan| plan.set(None));
        return;
    }
    // The border box, in the backdrop texture's texels: every texel it
    // covers a part of (the box is cut from them exactly, `draw_backdrop`,
    // D28), within the texture.
    let (low, high) = (
        |v: f32| (v * scale).floor() as i64,
        |v: f32| (v * scale).ceil() as i64,
    );
    let (x0, y0) = (
        low(content.x - rect.x).max(0),
        low(content.y - rect.y).max(0),
    );
    let box_texels = TexelRect::new(
        x0,
        y0,
        high(content.x + content.width - rect.x)
            .min(i64::from(size.width))
            .max(x0 + 1),
        high(content.y + content.height - rect.y)
            .min(i64::from(size.height))
            .max(y0 + 1),
    );
    let stamp = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        // A layer in tiles on the path draws only the tiles recorded: the
        // backdrop is made again as they arrive or change.
        backdrop_stamp(node).hash(&mut hasher);
        behind.stamp().hash(&mut hasher);
        format!("{content:?}{list:?}{backdrop:?}{rect:?}").hash(&mut hasher);
        scale.to_bits().hash(&mut hasher);
        hasher.finish()
    };
    let source = node.backdrop_source.borrow().clone();
    let filtered = node.backdrop_filtered.borrow().clone();
    let bounds = Rectangle {
        x: rect.x + box_texels.x0 as f32 / scale,
        y: rect.y + box_texels.y0 as f32 / scale,
        width: (box_texels.x1 - box_texels.x0) as f32 / scale,
        height: (box_texels.y1 - box_texels.y0) as f32 / scale,
    };
    // D103 (as D88 for a filtered layer): drawn minified from a reduced
    // level kept for this very backdrop (its stamp), the full-resolution
    // picture is read by nothing (`draw_backdrop` takes the level; an
    // ungrouped pane with no members has no surface that would draw it), so
    // the store letting it go is no reason to record and filter it again.
    let level_kept = node.backdrop_stamp.get() == Some(stamp)
        && !grid
        && !picture.grouped
        && node.members.borrow().is_empty()
        && node.strategy.get() == Strategy::Texture
        && drawn.is_some_and(|drawn| {
            let size = Size::new(
                (bounds.width * scale).round().max(1.0) as u32,
                (bounds.height * scale).round().max(1.0) as u32,
            );
            mip_level(&*renderer, drawn, bounds, scale, size).is_some_and(|(level, _, _)| {
                kept_mip(&node.backdrop_mip, &*renderer, level, stamp).is_some()
            })
        });
    if !level_kept && (node.backdrop_stamp.get() != Some(stamp) || !renderer.holds(&filtered)) {
        // Made again: recorded whatever the texture last held.
        source.invalidate();
        // A window of the pane's own texel grid, from its layout space's
        // origin, where `input_for` rounded it to whole texels (D44 R1');
        // `Mirror`'s is the pane's box itself, recorded from its own corner
        // as before (D47).
        let record = if mirror {
            let origin = Vector::new(-rect.x, -rect.y);
            renderer.record(&source, size, scale, |r| {
                r.with_translation(origin, |r| behind.draw(r, rect));
            })
        } else {
            record_at(
                renderer,
                &source,
                size,
                scale,
                Point::ORIGIN,
                rect.position(),
                None,
                |r| behind.draw(r, rect),
            )
        };
        if matches!(record, Record::Uncacheable) {
            return;
        }
        let plan = std::sync::Arc::new(list.plan(scale));
        let target = Size::new(
            u32::try_from(box_texels.x1 - box_texels.x0).unwrap_or(1),
            u32::try_from(box_texels.y1 - box_texels.y0).unwrap_or(1),
        );
        let mut job = crate::effect::FilterJob::new(
            plan,
            (box_texels.x0, box_texels.y0),
            target,
            scale,
            None,
        );
        if mirror {
            job = job.with_mirror(box_texels);
        } else {
            // Its reductions anchored at the pane's lattice's origin, not at
            // the recorded texture's corner, as glass's are at the device
            // lattice's (D44 point 3, D57.0: glass and this grid reduced a
            // halved blur over texel pairs one apart, 1 step at whole
            // positions). `rect` lies on whole texels of that lattice.
            #[allow(clippy::cast_possible_truncation)] // whole texels
            let anchor = (
                (f64::from(rect.x) * f64::from(scale)).round() as i64,
                (f64::from(rect.y) * f64::from(scale)).round() as i64,
            );
            job = job.with_anchor(anchor);
        }
        if !renderer.filter_texture(&source, &filtered, &job) {
            return;
        }
        crate::diagnostics::add(|local| &local.backdrop_filter_runs, 1);
        node.backdrop_stamp.set(Some(stamp));
    }
    // D88: while the pane lives, its full-resolution picture is kept (not
    // evictable until its next `release_unused`, which this renews, or
    // `release_all` when it is dropped). A grouped pane whose surface is
    // reused draws nothing from it, so the store saw it unused and let it
    // go every frame, and the unchanged stamp was remade (recorded and
    // filtered) every frame for no reader (`tests/backdrop_rest.rs`, a
    // rounded pane: the overview's Filters page at rest, 5 filter passes a
    // frame). The surface may be recorded again at any frame, and it reads
    // this picture, so the dependency lasts as long as the pane. Same
    // bytes: only remakes of a stamp the held picture already answers are
    // skipped. A reduced level kept for this stamp (D103's `level_kept`)
    // still lets it go: then nothing reads the full resolution.
    if !level_kept {
        renderer.set_evictable(&filtered, false);
    }
    *node.backdrop_drawn.borrow_mut() = Some((filtered, bounds));
}

/// What a pane's backdrop texture is drawn from (`prepare_backdrop`), in
/// the pane's own layout space.
enum Behind {
    /// The backdrop root's paint-order prefix (`render_prefix`): the path,
    /// root first, and the map from the root's parent's space to the pane.
    Prefix(Vec<Rc<Node>>, Matrix3d),
    /// A named source read as its snapshot (D19, `Snapshot`): the published
    /// parts, what they hold, and the map from the source's layout space
    /// (where the snapshot lies) to the pane's, through device pixels as the
    /// snapshot's frame drew the source and as the pane is drawn now; then
    /// the quality the pane samples it with, its own (D43).
    Snapshot(
        std::sync::Arc<crate::snapshot_mip::Pixels>,
        SourceHeld,
        (Matrix3d, FilterQuality),
        SnapshotVersion,
        Option<Rectangle>,
    ),
}

/// Draws a snapshot's parts (`Behind::Snapshot`) under `map`, cut to
/// `viewport`, sampled with `quality`, the reader's own (D43): a snapshot
/// in parts through each part's own share, so they meet without a seam.
/// Placing nothing: a reader's sampling is no new placement of the
/// snapshot, which glass finds where its source was drawn.
fn draw_snapshot<R: SnapshotRenderer>(
    renderer: &mut R,
    pixels: &std::sync::Arc<crate::snapshot_mip::Pixels>,
    held: &SourceHeld,
    (map, quality): (Matrix3d, FilterQuality),
    viewport: Rectangle,
    source_clip: Option<Rectangle>,
) {
    // One read of a snapshot, whatever path reads it and however it is
    // partitioned (D42, D43): the SOURCE sampling into the filter's input,
    // with the reader's own quality as its composite resolved it — never
    // the adapter's tier in its place (which read a `Bilinear` reader
    // through Catmull-Rom on AMD, up to 26 steps from glass at 1.25) — and
    // through the explicit sampler, texel by texel in the snapshot's one
    // grid, a snapshot in one texture as its parts are (`owned`): through
    // the hardware's filtering it rounded 1 step from its parts. The
    // explicit sampler has every kernel (`reconstruct_at` on the GPU,
    // `resample.rs` on the CPU): bilinear, Catmull-Rom and, for an explicit
    // `Snap` reader, the nearest texel (D54; the quality is resolved before
    // it gets here, and is part of `Behind::stamp`).
    // Every retained storage window is one semantic source read. The centre
    // owner of a filter tap may be in another part (or retained only as a
    // D83 sampling witness), so all windows must share one family instead of
    // each `planes_of` call allocating an unrelated family.
    let sample_family = crate::sampling::fresh_family();
    let source_clip = source_clip.map(|clip| {
        [
            (clip.x - held.extent.x) * held.scale,
            (clip.y - held.extent.y) * held.scale,
            (clip.x + clip.width - held.extent.x) * held.scale,
            (clip.y + clip.height - held.extent.y) * held.scale,
        ]
    });
    crate::record::without_placing(|| {
        for (texture, part) in pixels.level0.iter().zip(&held.parts) {
            let own = part.own.unwrap_or_else(|| everything(held.extent));
            let mut composite = Composite::new(quality)
                .transform(Transform::from(map))
                .owned(Some((own, held.extent, held.scale)))
                .snapshot(crate::snapshot_mip::Sampling {
                    filtered: false,
                    pixels: std::sync::Arc::clone(pixels),
                    source_clip,
                });
            composite.sample_family = sample_family;
            // `bounds` is this storage window, while `content` remains the
            // one semantic source frame. Passing the window as content
            // makes the immediate composite mask every multipart window by
            // its gutter/allocation box; a Whole snapshot has no such mask
            // and the two layouts then diverge at the first policy switch.
            renderer.draw_cached_in_viewport(texture, part.rect, held.extent, viewport, composite);
        }
    });
}

impl Behind {
    fn draw<R: SnapshotRenderer>(&self, renderer: &mut R, viewport: Rectangle) {
        CAPTURING.with(|depth| depth.set(depth.get() + 1));
        match self {
            Self::Prefix(path, to_pane) => {
                render_prefix(path, 0, renderer, Some(*to_pane), None, viewport);
            }
            Self::Snapshot(pixels, held, map, _, source_clip) => {
                draw_snapshot(renderer, pixels, held, *map, viewport, *source_clip);
            }
        }
        CAPTURING.with(|depth| depth.set(depth.get() - 1));
    }

    fn stamp(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        match self {
            Self::Prefix(_, to_pane) => format!("{:?}", to_pane.to_array()).hash(&mut hasher),
            Self::Snapshot(_, _, map, version, source_clip) => {
                version.hash(&mut hasher);
                format!("{:?}{:?}{source_clip:?}", map.0.to_array(), map.1).hash(&mut hasher);
            }
        }
        hasher.finish()
    }
}

thread_local! {
    /// How many backdrop captures are being drawn (`Behind::draw`): a pane
    /// over a named source drawn inside one keeps its backdrop as it was
    /// last drawn (`prepare_backdrop`).
    static CAPTURING: Cell<u32> = const { Cell::new(0) };
}

/// Whether a backdrop filter over a named source is drawn in the pane's own
/// grid, as a backdrop root's is — under its content in its group surface,
/// filtered with its edges, cut by its clip — rather than read as glass is
/// (`draw_named_backdrop`): with [`BackdropEdge::Mirror`] (D5), on a group
/// or a filtered layer, whose backdrop and content are one picture (D6),
/// under a clip that is no rectangle, and for a snapshot read (D8, D11)
/// whose snapshot is intentionally read in the pane's grid. What remains,
/// `Surrounding` on a plain layer under a rectangle, is the glass read,
/// shared and cached, identical to `frosted` — of the source's snapshot for
/// a snapshot read (D19).
///
/// [`BackdropEdge::Mirror`]: crate::effect::BackdropEdge::Mirror
///
/// A pane drawn into a recording its owner placed this frame (a group's
/// surface or its tiles, [`PLACEMENTS`]) reads in its grid (D44 Q-R1 (i)):
/// glass there would place the pane in the recording's texels and the
/// source by the store's placement, two frames' worth
/// (`tests/partition_lattice.rs` `reader_drawn_into_a_recording`).
fn named_in_pane<R: SnapshotRenderer>(
    _node: &Node,
    picture: &Picture,
    drawn: &Composite,
    renderer: &R,
) -> bool {
    let Some((_, backdrop)) = &picture.backdrop else {
        return false;
    };
    let Some(_named) = backdrop.source() else {
        return false;
    };
    crate::diagnostics::settings().grid_reads
        || backdrop.edge() == crate::effect::BackdropEdge::Mirror
        || picture.grouped
        || !picture.filter.is_identity()
        || drawn.clip.as_ref().is_some_and(|clip| !is_rectangle(clip))
        || in_placed_recording(renderer)
    // D91's interim routing (`glass_order_differs`, which read a pane in
    // its grid wherever glass's order differed from it) is gone: glass
    // takes the canonical order itself (D56, `glass::draw_canonical_glass`).
}

/// Whether the renderer records into a texture an owner placed this frame
/// ([`PLACEMENTS`]).
fn in_placed_recording<R: SnapshotRenderer>(renderer: &R) -> bool {
    renderer.recording().is_some_and(|(space, _)| {
        PLACEMENTS.with(|placements| placements.borrow().iter().any(|(id, _)| *id == space))
    })
}

/// Whether a clip is its own bounding rectangle.
fn is_rectangle(clip: &ClipPolygon) -> bool {
    let bounds = clip.bounds();
    let (x0, y0) = (bounds.x, bounds.y);
    let (x1, y1) = (bounds.x + bounds.width, bounds.y + bounds.height);
    clip.points().len() == 4
        && clip
            .points()
            .iter()
            .all(|point| (point.x == x0 || point.x == x1) && (point.y == y0 || point.y == y1))
}

/// The reader's side of a snapshot read (D19): the map from the window's
/// logical pixels to the layout space of the pane drawn under `drawn` now,
/// through the recording it is drawn into (whose placement the store keeps
/// in logical pixels), or straight from the device. A snapshot is placed in
/// logical pixels as its source was drawn, so the reader samples it through
/// its own current transform, whatever the scale factor did since. `None`
/// when the map collapses.
fn pane_back<R: SnapshotRenderer>(renderer: &R, drawn: &Composite) -> Option<Homography> {
    to_window(renderer, drawn.transform.flatten())?.inverse()
}

thread_local! {
    /// The placement of every recording being drawn this frame by an owner
    /// that knows where it will composite it (D44 P2, the revision's
    /// Q-R2 (i)): the texture recorded, and the map from its logical
    /// target's grid (the drawing's coordinates inside `record_window`, in
    /// logical pixels) to the window's logical pixels, through this frame's
    /// owner composite. Innermost last. The same for every window of one
    /// target, so a reader inside is placed alike whatever tile it is in,
    /// and this frame, not where the tile was last composited.
    static PLACEMENTS: RefCell<Vec<(TextureCacheId, Homography)>> =
        const { RefCell::new(Vec::new()) };
}

/// From `map`'s domain (a space whose map into the renderer's current one
/// is `map`) to the window's logical pixels, this frame: through the
/// current transformation, then, inside a recording, through its owner's
/// placement ([`PLACEMENTS`]); a recording no owner placed (or placed by
/// earlier code) through where its texture was last composited
/// ([`resolve`]). `None` when a map collapses or nothing placed it.
pub(crate) fn to_window<R: SnapshotRenderer>(renderer: &R, map: Homography) -> Option<Homography> {
    use iced_animate::transform::Affine;
    let here = Homography::from(Affine::from(renderer.transformation())) * map;
    let Some(space) = renderer.recording() else {
        return Some(here);
    };
    let placed = PLACEMENTS.with(|placements| {
        placements
            .borrow()
            .iter()
            .rev()
            .find(|(id, _)| *id == space.0)
            .map(|(_, placed)| *placed)
    });
    if let Some(placed) = placed {
        return Some(placed * here);
    }
    let scale = renderer.scale_factor();
    let in_texels = in_own_pixels(
        renderer,
        Homography::from(Affine::with_scale(scale, scale)) * here,
    );
    resolve(renderer, in_texels, Some(space))
}

/// Runs `f` with `cache`'s recording placed at `placed` (see
/// [`PLACEMENTS`]); `None` places nothing.
fn placing<T>(cache: &TextureCache, placed: Option<Homography>, f: impl FnOnce() -> T) -> T {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            PLACEMENTS.with(|placements| {
                let _ = placements.borrow_mut().pop();
            });
        }
    }
    let Some(placed) = placed else {
        return f();
    };
    PLACEMENTS.with(|placements| placements.borrow_mut().push((cache.id(), placed)));
    let _pop = Pop;
    f()
}

/// Where a recording an owner composites under `drawn` (from the owner's
/// layout space into its current one) lies this frame: the map from the
/// drawing's space inside it to the window's logical pixels, for
/// [`record_window`]'s `placed`. Its bits, hashed, are what a recording
/// holding a snapshot reader is kept by (`reads_placed`): moved, it is
/// recorded again (Q-R2 (i)).
fn owner_placement<R: SnapshotRenderer>(renderer: &R, drawn: &Composite) -> Option<Homography> {
    to_window(renderer, drawn.transform.flatten())
}

/// Whether anything `node` draws reads a named source through its
/// placement (a `Backdrop::of` reader, itself or a member's, at any
/// depth): a recording holding it depends on where it is composited.
fn reads_placed(node: &Node) -> bool {
    node.picture.get().is_some_and(|picture| {
        picture
            .backdrop
            .as_ref()
            .is_some_and(|(_, b)| b.source().is_some())
    }) || node
        .members
        .borrow()
        .iter()
        .any(|member| reads_placed(member))
}

/// The bits of `placed`, hashed, when `node`'s recording depends on them.
fn placed_stamp(node: &Node, placed: Option<Homography>) -> u64 {
    use std::hash::{Hash, Hasher};
    if !reads_placed(node) {
        return 0;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    placed
        .map(|placed| placed.to_array().map(f32::to_bits))
        .hash(&mut hasher);
    hasher.finish()
}

/// `to_grid`, a map into the device grid the renderer's drawing computes
/// in, carried into the pixels of the texture it records into: less the
/// texture's whole-pixel place in that grid (`record_in_grid`), so that a
/// map noted inside a window of a logical target is in that window's own
/// pixels, as [`resolve`] reads it.
fn in_own_pixels<R: SnapshotRenderer>(renderer: &R, to_grid: Homography) -> Homography {
    let (x, y) = renderer.recording_grid();
    if (x, y) == (0, 0) {
        return to_grid;
    }
    #[allow(clippy::cast_precision_loss)] // whole texels within `2^24`
    let shift = Homography::from(iced_animate::transform::Affine::with_translation(
        Vector::new(-(x as f32), -(y as f32)),
    ));
    shift * to_grid
}

/// Draws a named source's layer as a backdrop root is drawn behind its
/// panes (`render_prefix`'s root): its own plane without its own effects,
/// then all its members, in its parent's layout space carried by `map`.
fn render_source<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    map: Matrix3d,
    viewport: Rectangle,
    elements: Option<&Elements>,
) {
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    let mut own = picture.composite.clone().opacity(1.0);
    // A snapshot part reads the source's own tiles as one picture.
    own.sample_family = crate::sampling::fresh_family();
    let to_own = map * own.transform.to_matrix();
    let drawn = own.transform(Transform::from(to_own)).clip(None);
    draw_own_plane(node, &picture, renderer, Some(drawn), viewport);
    let carried = map * picture.children;
    let members = node.members.borrow().clone();
    // A snapshot part used to visit every retained member, even when only
    // one small member damaged one part. That made each dirty COW tile cost
    // almost a whole-source replay (D24). Cull only when the entire source
    // is independently drawn and affine, and this member's exact retained
    // footprint misses the part. Requiring the whole source prevents an
    // earlier ordinary sibling being removed when a later Root/backdrop
    // sibling reads it. Context sample witnesses, backdrop/root reads,
    // filters and projective subtrees deliberately keep the conservative
    // full traversal.
    let spatial = map.flatten().to_affine().is_some()
        && independently_spatial(node)
        && elements.is_some_and(|elements| {
            elements.members.len() == members.len()
                && elements
                    .members
                    .iter()
                    .zip(&members)
                    .all(|((identity, _, _), member)| *identity == member.context_scope)
        });
    for (index, member) in members.iter().enumerate() {
        if spatial
            && elements
                .is_some_and(|elements| !damage_reaches(&elements.members[index].1, viewport))
        {
            continue;
        }
        crate::diagnostics::add(|local| &local.snapshot_member_draws, 1);
        if let Some((to_member, member_clip)) =
            member_frame(member, carried, picture.perspective, None)
        {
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
}

/// Whether a retained subtree can affect only its conservative painted
/// footprint. This is intentionally narrower than what the geometry engine
/// can sometimes prove: D24's optimisation must not discard a backdrop
/// dependency, a D83 sampling-only witness, filter support, or projective
/// content merely because it paints outside the part being recorded.
fn independently_spatial(node: &Node) -> bool {
    let Some(picture) = node.picture.get() else {
        return false;
    };
    if picture.preserves
        || picture.perspective.is_some()
        || picture.backdrop.is_some()
        || !picture.filter.is_identity()
        || !matches!(picture.composite.warp, crate::warp::Warp::None)
        || picture
            .composite
            .transform
            .to_matrix()
            .flatten()
            .to_affine()
            .is_none()
        || picture.children.flatten().to_affine().is_none()
    {
        return false;
    }
    node.members
        .borrow()
        .iter()
        .all(|member| independently_spatial(member))
}

/// Whether a conservative retained footprint can contribute to `viewport`.
/// Half-open rectangles agree with snapshot part ownership; gutters are
/// already part of the viewport handed to `render_source`.
fn damage_reaches(damage: &Damage, viewport: Rectangle) -> bool {
    match damage {
        Damage::Whole => true,
        Damage::None => false,
        Damage::Regions(regions) => regions.iter().any(|region| {
            region.x < viewport.x + viewport.width
                && viewport.x < region.x + region.width
                && region.y < viewport.y + viewport.height
                && viewport.y < region.y + region.height
        }),
    }
}

/// Whether `pane`'s read of the named source `source` is feedback: the
/// source's picture holds the pane — it is the pane's own texture or an
/// ancestor's — or holds a pane over a named source whose picture does, at
/// any remove (A reads B while B reads A). Decided from the scene, not
/// from the order it is drawn in, so every read of one frame decides alike.
fn is_feedback(pane: &Node, source: TextureCacheId) -> bool {
    let mut holders = std::collections::HashSet::new();
    let _ = holders.insert(pane.own.borrow().id());
    let mut ancestor = pane.parent.borrow().upgrade();
    let mut outermost = None;
    while let Some(layer) = ancestor {
        let _ = holders.insert(layer.own.borrow().id());
        ancestor = layer.parent.borrow().upgrade();
        outermost = Some(layer);
    }
    // A layer of the pane's own scene is found in it, drawn yet or not;
    // one of another scene where it was drawn.
    let lookup = |id: TextureCacheId| {
        let in_scene = match &outermost {
            Some(top) => find_layer(top, id),
            None => pane
                .members
                .borrow()
                .iter()
                .find_map(|member| find_layer(member, id)),
        };
        in_scene.or_else(|| {
            reader_layer(pane.drawn_by.get(), id).and_then(|entry| entry.node.upgrade())
        })
    };
    let mut seen = std::collections::HashSet::new();
    let mut sources = vec![source];
    while let Some(id) = sources.pop() {
        if holders.contains(&id) {
            return true;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = lookup(id) else {
            continue;
        };
        let mut layers = vec![node];
        while let Some(layer) = layers.pop() {
            if let Some(picture) = layer.picture.get()
                && let Some((_, backdrop)) = &picture.backdrop
                && let Some(named) = backdrop.source()
            {
                sources.push(named.id());
            }
            layers.extend(layer.members.borrow().iter().cloned());
        }
    }
    false
}

/// A source-owned frame-boundary snapshot (D19): the source as a completed
/// frame left it, immutable until the next boundary, shared by every reader
/// of the source on one renderer — snapshot reads of `Backdrop::of` (D8
/// feedback and D11 cross-scene reads alike) and panes of glass over it.
///
/// It covers the source's drawable extent in the source's own coordinates:
/// a layer's own plane without its own effects and its members, over its
/// extent grown by their overflow (`overflowing`), at the layer's texture
/// scale; a texture no layer draws, its texels as last recorded. It is
/// placed in device pixels where that frame drew the source, and each
/// reader samples it through its own current transform (`pane_back`): a
/// reader that moves samples elsewhere in the same snapshot, never what an
/// earlier position of its own happened to cover.
///
/// **First read.** A snapshot is taken at a boundary for a source some
/// reader asked for (`demand_snapshot`) in the frame before or in this
/// frame's update, from the source as the frame before completed it. So a
/// reader added to an interface whose source was drawn in an earlier frame
/// reads it from its first frame; a source drawn for the first time in a
/// frame (the first frame of a window, a source just added) has no
/// snapshot in that frame: its readers read a transparent backdrop (their
/// own content still draws) and the frame after asks for the next.
///
/// **Frame consistency.** Every read on one renderer between two boundaries
/// sees the same snapshot: the source as the latest frame completed before
/// the boundary left it — its pictures as they stood when that frame drew
/// them (`as_last_drawn`), its textures, its placement — whatever order the
/// frame then draws scenes, readers and the source in. Snapshots are kept
/// in the renderer's texture store (`Registry`, D22), freed with it, and
/// taken only from what that renderer drew: a source drawn by another
/// window's renderer is not read (that transport is D15's, and its
/// placement D21's).
struct Snapshot {
    /// The source, by its texture: what its readers name.
    source: TextureCache,
    /// The published version's textures (one per part or tile), immutable:
    /// read until a boundary publishes another, and shared, tile by tile,
    /// with the versions after it that a change did not damage there (D23).
    published: Vec<TextureCache>,
    /// Level zero and native-storage mip levels of the immutable published
    /// content version. Placement-only changes retain this exact object.
    pixels: Option<std::sync::Arc<crate::snapshot_mip::Pixels>>,
    /// Textures no published version holds, which the next boundary records
    /// into before it allocates any; what it leaves is let go of.
    spares: Vec<TextureCache>,
    /// What the published version was taken from, element by element: what
    /// the next one's damage is found against (`Elements`).
    elements: Option<Elements>,
    /// D24's measured whole/COW choice and switching hysteresis. Placement
    /// changes and unchanged content do not advance it.
    policy: crate::snapshot_policy::Policy,
    /// Whether a source too large to take was logged.
    refused: bool,
    /// What the published texture holds; `None` before anything was taken
    /// and once the source is closed (a transparent backdrop).
    holds: Option<Held>,
    /// The latest frame a reader asked for it in (`demand_snapshot`): taken
    /// at a boundary only while read.
    wanted: u64,
    /// The boundary that last attempted this source, including unavailable sources.
    attempted_frame: Option<u64>,
    /// Whether a layer drew the source when it was last taken: gone, it is a
    /// closed source, which reads nothing, not the texture it left (D11).
    was_layer: bool,
    /// The comparisons decided (D12), by the boundary frame whose snapshot
    /// was compared with the one published before it: whether anything of
    /// it changed (`TextureRenderer::compare_textures`, exact). A result is
    /// a fact about that boundary's snapshot only.
    results: Vec<(u64, bool)>,
    /// The source's inputs (`snapshot_inputs`) at the last boundary, and the
    /// earliest boundary since which they have stayed the same.
    inputs: Option<u64>,
    steady_since: u64,
    /// The immutable projected pixel publication. Incremented only when its
    /// exact pixels or source-space content metadata change (D21 Q5).
    content_version: u64,
    /// The placement record accompanying `content_version`. A placement-only
    /// move increments this without recording or comparing pixels.
    placement_version: u64,
}

impl Snapshot {
    /// Nothing taken yet, asked for in `frame`.
    fn new(source: &TextureCache, frame: u64) -> Self {
        Self {
            source: source.clone(),
            published: Vec::new(),
            pixels: None,
            spares: Vec::new(),
            elements: None,
            policy: crate::snapshot_policy::Policy::default(),
            refused: false,
            holds: None,
            wanted: frame,
            attempted_frame: None,
            was_layer: false,
            results: Vec::new(),
            inputs: None,
            steady_since: frame,
            content_version: 0,
            placement_version: 0,
        }
    }
}

/// What a published snapshot holds (`Snapshot`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Held {
    /// The extent it covers in the source's layout space (a texture no layer
    /// draws: its logical pixels), its texels per pixel, and its parts (one
    /// when it fits a texture).
    pub(crate) extent: Rectangle,
    /// S(0, 0), the source widget's authored layout origin, expressed in
    /// the stored snapshot coordinates used by `extent` and `parts`.
    pub(crate) layout_origin: Point,
    pub(crate) scale: f32,
    /// Physical pixels per logical pixel of the completed source window.
    /// Independent of the snapshot's texel density (`scale`).
    pub(crate) window_scale: f32,
    pub(crate) parts: Vec<Part>,
    /// From its space (the source's layout space) to the window's logical
    /// pixels, where the frame it was taken from drew the source: logical,
    /// so that a scale change since leaves it where it lay.
    pub(crate) to_root: Homography,
    /// The source as it was taken (`Taken::stamp`).
    pub(crate) stamp: u64,
    /// Exact structured content evidence. Hashes may index caches, but never
    /// prove an unchanged publication (D12/D21 Q5).
    content: SnapshotContent,
    /// Whether the store knows where it lies, for glass to read it
    /// (`place_for_glass`).
    pub(crate) placed: bool,
    /// The boundary that produced this placement record. Idle boundaries do
    /// not change it.
    pub(crate) source_frame: u64,
}

/// Exact source state whose equality permits reusing published pixels.
#[derive(Debug, Clone, PartialEq)]
enum SnapshotContent {
    Layer(Box<LayerSnapshotContent>),
    Texture {
        id: TextureCacheId,
        generation: u64,
        records: u64,
        size: Size<u32>,
    },
    /// The exact projected plane structure rendered into a context snapshot,
    /// expressed relative to the snapshot extent so a pure placement move
    /// changes Vp without invalidating unchanged pixels.
    Context(Box<ContextSnapshotContent>),
}

#[derive(Debug, Clone)]
struct ContextSnapshotContent {
    pieces: Vec<(Vec<ContextPlane>, ClipPolygon)>,
    /// Cache handles share mutable counters. Capture those counters now,
    /// rather than reading the prior evidence's handles after a rerecord.
    caches: Vec<ContextCacheVersion>,
    /// Complex deferred sampling must use the existing native comparison
    /// until all of its non-cache inputs have structural equality here.
    reusable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContextCacheVersion {
    id: TextureCacheId,
    generation: u64,
    records: u64,
    invalidated: bool,
}

impl ContextCacheVersion {
    fn capture(cache: &TextureCache) -> Self {
        Self {
            id: cache.id(),
            generation: cache.generation(),
            records: cache.record_count(),
            invalidated: cache.is_invalidated(),
        }
    }
}

fn context_picture_cache_versions(
    picture: &crate::runs::GlassPicture,
    caches: &mut Vec<ContextCacheVersion>,
) {
    caches.extend(
        picture
            .parts
            .iter()
            .map(|part| ContextCacheVersion::capture(&part.cache)),
    );
    caches.extend(picture.post.iter().map(ContextCacheVersion::capture));
}

fn context_plane_cache_versions(
    plane: &ContextPlane,
    caches: &mut Vec<ContextCacheVersion>,
) -> bool {
    caches.push(ContextCacheVersion::capture(&plane.cache));
    let mut reusable =
        plane.snapshot.is_none() && plane.snapshot_area.is_none() && plane.sample_read.is_none();
    #[cfg(feature = "tiny-skia")]
    {
        reusable &= plane.snapshot_prepared.is_none();
    }
    if let Some(glass) = &plane.glass {
        match &glass.backdrop {
            crate::runs::GlassBackdrop::Named(named) => {
                caches.push(ContextCacheVersion::capture(&named.cache));
            }
            crate::runs::GlassBackdrop::Prepared(published)
            | crate::runs::GlassBackdrop::NamedPrepared(published) => {
                context_picture_cache_versions(&published.picture, caches);
            }
            crate::runs::GlassBackdrop::Root | crate::runs::GlassBackdrop::NamedTransparent => {}
        }
        reusable &= context_plane_cache_versions(&glass.reader, caches);
        caches.push(ContextCacheVersion::capture(&glass.source));
        if let Some(picture) = &glass.picture {
            caches.push(ContextCacheVersion::capture(picture));
        }
        if let Some(filtered) = &glass.filtered {
            context_picture_cache_versions(filtered, caches);
        }
        reusable &= glass.post_filter.is_none();
    }
    reusable
}

impl PartialEq for ContextSnapshotContent {
    fn eq(&self, other: &Self) -> bool {
        if self.pieces.len() != other.pieces.len()
            || self.caches != other.caches
            || self.reusable != other.reusable
        {
            return false;
        }
        let mut families = (
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        );
        let mut blocks = (
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        );
        self.pieces
            .iter()
            .zip(&other.pieces)
            .all(|((a, ac), (b, bc))| {
                ac == bc
                    && a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(a, b)| context_plane_content_eq(a, b, &mut families, &mut blocks))
            })
    }
}

fn equivalent_label(
    a: u64,
    b: u64,
    labels: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    if a == 0 || b == 0 {
        return a == b;
    }
    match (labels.0.get(&a), labels.1.get(&b)) {
        (Some(mapped), Some(back)) => *mapped == b && *back == a,
        (None, None) => {
            let _ = labels.0.insert(a, b);
            let _ = labels.1.insert(b, a);
            true
        }
        _ => false,
    }
}

fn cache_content_eq(a: &TextureCache, b: &TextureCache) -> bool {
    a.id() == b.id()
        && a.generation() == b.generation()
        && a.record_count() == b.record_count()
        && a.is_invalidated() == b.is_invalidated()
}

fn glass_picture_content_eq(a: &crate::runs::GlassPicture, b: &crate::runs::GlassPicture) -> bool {
    a.region == b.region
        && a.parts.len() == b.parts.len()
        && a.parts.iter().zip(&b.parts).all(|(a, b)| {
            cache_content_eq(&a.cache, &b.cache)
                && a.to_device == b.to_device
                && a.size == b.size
                && a.storage == b.storage
                && a.owned == b.owned
        })
}

fn glass_backdrop_content_eq(
    a: &crate::runs::GlassBackdrop,
    b: &crate::runs::GlassBackdrop,
) -> bool {
    match (a, b) {
        (crate::runs::GlassBackdrop::Root, crate::runs::GlassBackdrop::Root)
        | (
            crate::runs::GlassBackdrop::NamedTransparent,
            crate::runs::GlassBackdrop::NamedTransparent,
        ) => true,
        (crate::runs::GlassBackdrop::Named(a), crate::runs::GlassBackdrop::Named(b)) => {
            a == b && cache_content_eq(&a.cache, &b.cache)
        }
        (crate::runs::GlassBackdrop::Prepared(a), crate::runs::GlassBackdrop::Prepared(b)) => {
            a == b && glass_picture_content_eq(&a.picture, &b.picture)
        }
        (
            crate::runs::GlassBackdrop::NamedPrepared(a),
            crate::runs::GlassBackdrop::NamedPrepared(b),
        ) => a == b && glass_picture_content_eq(&a.picture, &b.picture),
        _ => false,
    }
}

fn context_glass_content_eq(
    a: &crate::runs::GlassPlane,
    b: &crate::runs::GlassPlane,
    families: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
    blocks: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    a.identity == b.identity
        && a.root == b.root
        && glass_backdrop_content_eq(&a.backdrop, &b.backdrop)
        && context_plane_content_eq(&a.reader, &b.reader, families, blocks)
        && cache_content_eq(&a.source, &b.source)
        && match (&a.picture, &b.picture) {
            (Some(a), Some(b)) => cache_content_eq(a, b),
            (None, None) => true,
            _ => false,
        }
        && a.picture_version == b.picture_version
        // `publication` is an output side channel, not a pixel input.
        && a.frost == b.frost
        && a.mirror == b.mirror
        && match (&a.filtered, &b.filtered) {
            (Some(a), Some(b)) => glass_picture_content_eq(a, b),
            (None, None) => true,
            _ => false,
        }
}

fn context_plane_content_eq(
    a: &ContextPlane,
    b: &ContextPlane,
    families: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
    blocks: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    cache_content_eq(&a.cache, &b.cache)
        && a.bounds == b.bounds
        && a.content == b.content
        && a.transform == b.transform
        && a.backface == b.backface
        && a.opacity.to_bits() == b.opacity.to_bits()
        && a.corners == b.corners
        && a.filter == b.filter
        && a.clip == b.clip
        && a.shape == b.shape
        && a.window == b.window
        && equivalent_label(a.sample_family, b.sample_family, families)
        && a.sample_owned == b.sample_owned
        && a.sample_grid == b.sample_grid
        && a.sample_only == b.sample_only
        && a.warp == b.warp
        && a.piece == b.piece
        && a.hit == b.hit
        && a.support == b.support
        && a.nested_order == b.nested_order
        && equivalent_label(u64::from(a.block), u64::from(b.block), blocks)
        && a.op == b.op
        && match (&a.glass, &b.glass) {
            (Some(a), Some(b)) => context_glass_content_eq(a, b, families, blocks),
            (None, None) => true,
            _ => false,
        }
}

#[derive(Debug, Clone, PartialEq)]
struct LayerSnapshotContent {
    identity: u64,
    picture: Option<Picture>,
    own: (TextureCacheId, u64, u64, bool),
    tiles: Vec<(TileKey, u64, bool)>,
    strategy: Strategy,
    content_version: u64,
    list_version: u64,
    members: Vec<(Option<Rectangle>, LayerSnapshotContent)>,
}

type SurfaceBackdropEvidence = (u64, Option<(TextureCacheId, u64, u64, Rectangle)>);

/// Exact inputs of an intentional pre-composite P store. The version
/// hash remains a quick invalidation hint, never the equality witness.
#[derive(Debug, Clone, PartialEq)]
struct SurfaceEvidence {
    content: LayerSnapshotContent,
    placement: Option<Homography>,
    backdrops: Vec<SurfaceBackdropEvidence>,
}

fn surface_evidence(
    node: &Rc<Node>,
    keeps: bool,
    include_backdrop: bool,
    placement: Option<Homography>,
) -> SurfaceEvidence {
    fn collect(
        node: &Rc<Node>,
        root: bool,
        keeps: bool,
        include_backdrop: bool,
        backdrops: &mut Vec<SurfaceBackdropEvidence>,
    ) -> LayerSnapshotContent {
        let mut picture = node.picture.get();
        if root && let Some(picture) = &mut picture {
            // These operations happen after P. Child operations remain
            // untouched because they are actually recorded into P.
            picture.composite = Composite::new(FilterQuality::Bilinear);
            picture.children = Matrix3d::IDENTITY;
            picture.filter = iced_animate::filter::FilterList::none();
            if !include_backdrop {
                picture.backdrop = None;
            }
        }
        if !root || include_backdrop {
            backdrops.push((
                node.context_scope,
                node.backdrop_drawn
                    .borrow()
                    .as_ref()
                    .map(|(cache, bounds)| {
                        (
                            cache.id(),
                            cache.generation(),
                            cache.record_count(),
                            *bounds,
                        )
                    }),
            ));
        }
        let members = if root && keeps {
            Vec::new()
        } else {
            node.members
                .borrow()
                .iter()
                .map(|member| {
                    let attachment = member.attachment.get();
                    let mut held = collect(member, false, false, true, backdrops);
                    if let Some(picture) = &mut held.picture {
                        let at = matrix_of(attachment.relative);
                        picture.composite.transform =
                            Transform::from(at * picture.composite.transform.to_matrix());
                        picture.children = at * picture.children;
                    }
                    (attachment.clip, held)
                })
                .collect()
        };
        let own = node.own.borrow();
        LayerSnapshotContent {
            identity: node.context_scope,
            picture,
            own: (
                own.id(),
                own.generation(),
                own.record_count(),
                own.is_invalidated(),
            ),
            tiles: tile_generations(node, None),
            strategy: node.strategy.get(),
            content_version: node.content_version.get(),
            list_version: node.list_version.get(),
            members,
        }
    }
    let mut backdrops = Vec::new();
    let content = collect(node, true, keeps, include_backdrop, &mut backdrops);
    SurfaceEvidence {
        content,
        placement: reads_placed(node).then_some(placement).flatten(),
        backdrops,
    }
}

/// The snapshots of one renderer texture store and the state of its frame
/// boundaries (D19), owned by the store (D22): freed with it, so a dropped
/// renderer leaves nothing behind, and a renderer created at its address
/// starts with nothing of it.
#[derive(Default)]
pub(crate) struct Registry {
    /// Its store's identity (`SnapshotStore::id`).
    id: usize,
    /// The snapshots, by their source's texture.
    snapshots: std::collections::HashMap<TextureCacheId, Snapshot>,
    /// Native parts of tiled layers whose last reader left. Kept only while
    /// they still describe the completed source, even if its viewport tiles go.
    dormant_sources: std::collections::HashMap<TextureCacheId, Previous>,
    /// Largest version component of any evicted snapshot. A returning source
    /// starts above this even if an older transfer is still in flight.
    retired_version: u64,
    /// The frame the last boundary published for (`publish_feedback`).
    published: Option<u64>,
    late_record_epoch: Option<u64>,
    captured_frame: Option<u64>,
    /// The two latest frames in whose update a snapshot read asked for the
    /// next frame (`Node::feedback_redraw`).
    asked: Option<(u64, u64)>,
    /// The comparisons left on the GPU (D12), by tag: the snapshot's source
    /// and the boundary frame whose parts each compares.
    comparisons: std::collections::HashMap<u64, (TextureCacheId, u64)>,
    /// Per snapshot and boundary whose comparisons are not all back: how
    /// many parts are left and whether any changed so far.
    deciding: std::collections::HashMap<(TextureCacheId, u64), (usize, bool)>,
    /// Snapshot textures recorded (`testing::snapshot_counts`), tiles kept
    /// from the version before, boundaries that took any snapshot and the
    /// time they took (`testing::snapshot_stats`).
    records: u64,
    reused: u64,
    boundaries: u64,
    nanos: u64,
}

/// A store's registry, shared by its renderers.
type Shared = std::sync::Arc<std::sync::Mutex<Registry>>;

/// The source snapshots (D19) of one renderer texture store (D22): what its
/// frame boundaries take and its snapshot reads sample. A backend keeps one
/// per store, created with [`SnapshotStore::new`], and hands it out from
/// [`SnapshotRenderer::snapshots`]; renderers sharing the store share it, and
/// it is freed with the store. Its contents are this crate's.
///
/// Its identity, [`id`](Self::id), is drawn from a process-wide count and
/// never given twice: a store created where a dropped one lay in memory is
/// another store, and a reader's handle to a dropped one names nothing.
pub struct SnapshotStore {
    id: usize,
    registry: Shared,
    // Shared by the window renderer and every nested recording. A boundary
    // publishes the preceding frame even after begin_frame adopts a new DPI.
    window_scale: std::sync::atomic::AtomicU32,
    completed_window_scale: std::sync::atomic::AtomicU32,
}

impl SnapshotStore {
    /// An empty store with a new identity.
    ///
    /// # Panics
    /// Panics if the process exhausts the store identity space.
    #[must_use]
    pub fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
        let id = NEXT
            .try_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |id| id.checked_add(1),
            )
            .unwrap_or_else(|_| panic!("snapshot store identity space exhausted"));
        Self {
            id,
            window_scale: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            completed_window_scale: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            registry: std::sync::Arc::new(std::sync::Mutex::new(Registry {
                id,
                ..Registry::default()
            })),
        }
    }

    pub(crate) fn set_window_scale(&self, scale: f32) {
        self.window_scale
            .store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn finish_window_frame(&self, scale: f32) {
        self.completed_window_scale
            .store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    fn window_scale(&self) -> f32 {
        f32::from_bits(self.window_scale.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn completed_window_scale(&self) -> f32 {
        f32::from_bits(
            self.completed_window_scale
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// The store's identity: unique within the process, never reused.
    #[must_use]
    pub const fn id(&self) -> usize {
        self.id
    }
}

impl Default for SnapshotStore {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SnapshotStore {
    /// Its renderer's notings (`Noted`) go at the next boundary on each
    /// thread they were made on (`forget_dropped_stores`, D27).
    fn drop(&mut self) {
        crate::publication::forget_reader(self.id);
        let _ = dropped_stores().insert(self.id);
    }
}

impl std::fmt::Debug for SnapshotStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotStore")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Locks a registry. Never held while anything is drawn: a boundary's
/// captures and a reader's draw ask for snapshots themselves.
fn lock(registry: &Shared) -> std::sync::MutexGuard<'_, Registry> {
    registry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The identity of the store a registry belongs to.
fn shared_id(shared: &Shared) -> usize {
    lock(shared).id
}

/// `renderer`'s registry.
fn registry_of<R: SnapshotRenderer>(renderer: &R) -> Shared {
    std::sync::Arc::clone(&renderer.snapshots().registry)
}

thread_local! {
    /// The registries whose boundaries ran on this thread, not kept alive:
    /// what tells which sources some live renderer still reads (a gone
    /// layer's noting stands for its closure while read).
    static LIVE: RefCell<Vec<std::sync::Weak<std::sync::Mutex<Registry>>>> =
        const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// Reads of a source another renderer drew, reported
    /// (`testing::foreign_source_reads`).
    static FOREIGN: Cell<u64> = const { Cell::new(0) };
}

/// See `testing::foreign_source_reads`.
pub(crate) fn foreign_source_reads() -> u64 {
    FOREIGN.with(Cell::get)
}

thread_local! {
    /// The (reading store, source) pairs reported (`note_foreign`).
    static FOREIGN_SEEN: RefCell<std::collections::HashSet<(usize, TextureCacheId)>> =
        RefCell::new(std::collections::HashSet::new());
}

/// Reports, once per reading renderer's store and source, a named source
/// that only another renderer drew: read transparent, as nothing carries
/// it across windows yet (D15) and its pixels are not this window's.
fn note_foreign(store: usize, source: TextureCacheId) {
    let first = FOREIGN_SEEN.with(|seen| seen.borrow_mut().insert((store, source)));
    if first {
        FOREIGN.with(|count| count.set(count.get() + 1));
        log::warn!(
            "{source}: a backdrop filter names a source that only another window's renderer \
             draws; nothing carries it across windows yet, so it reads nothing"
        );
    }
}

/// See `testing::snapshot_counts`.
pub(crate) fn snapshot_counts<R: SnapshotRenderer>(renderer: &R) -> (usize, u64) {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    (registry.snapshots.len(), registry.records)
}

/// See `testing::snapshot_stats`.
pub(crate) fn snapshot_stats<R: SnapshotRenderer>(renderer: &R) -> (u64, u64, u64, u64) {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    (
        registry.records,
        registry.reused,
        registry.boundaries,
        registry.nanos,
    )
}

/// The coherent `(generation, content, placement, source frame)` version of
/// a source's current local publication (`testing::snapshot_version`).
pub(crate) fn snapshot_version<R: SnapshotRenderer>(
    renderer: &R,
    source: TextureCacheId,
) -> Option<(u64, u64, u64, u64)> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source)?;
    let held = snapshot.holds.as_ref()?;
    Some((
        u64::try_from(registry.id)
            .expect("snapshot store identity does not fit a publication generation"),
        snapshot.content_version,
        snapshot.placement_version,
        held.source_frame,
    ))
}

/// A handle on a store's registry that does not keep it
/// (`testing::snapshot_probe`).
#[derive(Debug, Clone)]
pub(crate) struct Probe(std::sync::Weak<std::sync::Mutex<Registry>>);

impl Probe {
    /// The store's snapshot count, `None` once its registry is freed.
    pub(crate) fn alive(&self) -> Option<usize> {
        self.0
            .upgrade()
            .map(|registry| lock(&registry).snapshots.len())
    }
}

/// See `testing::snapshot_probe`.
pub(crate) fn snapshot_probe<R: SnapshotRenderer>(renderer: &R) -> Probe {
    Probe(std::sync::Arc::downgrade(&renderer.snapshots().registry))
}

/// A reader of a snapshot (`Backdrop::of` a source it reads a frame late):
/// which store's snapshot of which source — the store by a handle that does
/// not keep it, so a reader outliving its renderer names nothing (D22) —
/// and whether the read is feedback (D8).
#[derive(Debug)]
struct Reader {
    store: std::sync::Weak<std::sync::Mutex<Registry>>,
    source: TextureCacheId,
    feedback: bool,
}

/// One named source read shared by `Backdrop::of` and `Frosted` (D19/D20).
/// The public D21 mapping and publisher decorate this same value; snapshot
/// selection itself is never reimplemented by either widget.
#[derive(Debug, Clone)]
pub(crate) struct SourceRead {
    source: TextureCache,
    publisher: Option<crate::effect::Publisher>,
    mapping: crate::effect::SourceMapping,
}

/// Planning evidence from the nearest Cached layout, independent of whether
/// its drawing strategy can retain a display list. Readiness is queried from
/// the same immutable frame boundary as `SourceRead`, without importing pixels
/// or refreshing publication interest.
#[derive(Debug, Clone)]
pub(crate) struct ReaderDeclaration {
    pub(crate) source: TextureCacheId,
    pub(crate) publisher: Option<crate::effect::Publisher>,
    pub(crate) mapping: crate::effect::SourceMapping,
    pub(crate) opacity: iced_animate::Anim<f32>,
    pub(crate) frost: Option<crate::Frost>,
}

/// Inputs baked into the owner's recording when a pane draws a snapshot.
/// The opacity handle is sampled during planning, even without a new layout.
#[derive(Debug, Clone, PartialEq)]
struct ReaderSelection {
    version: ImportedVersion,
    placement: ResolvedPlacement,
    opacity: f32,
    radius: f32,
    corners: [u32; 4],
    filter: iced_animate::filter::FilterList,
}

impl ReaderDeclaration {
    fn selection<R: SnapshotRenderer>(&self, renderer: &R) -> Option<ReaderSelection> {
        use crate::effect::SourceMapping;
        let frost = self.frost.as_ref()?;
        let opacity = self.opacity.get();
        if opacity.is_nan() || opacity <= 0.0 {
            return None;
        }
        let valid = match self.mapping {
            SourceMapping::AsDrawn => true,
            SourceMapping::Explicit(mapping) => mapping.is_valid(),
            SourceMapping::Desktop(origins) => [
                origins.source.x,
                origins.source.y,
                origins.reader.x,
                origins.reader.y,
            ]
            .iter()
            .all(|value| value.is_finite()),
        };
        if !valid {
            return None;
        }
        let Ok(Some(transfer)) = renderer.source_transfer_at_boundary(self.source, self.publisher)
        else {
            return None;
        };
        if transfer.store != renderer.frames_of() && matches!(self.mapping, SourceMapping::AsDrawn)
        {
            return None;
        }
        let held = transfer.snapshot.held.as_ref()?;
        if held.parts.is_empty() {
            return None;
        }
        let placement = resolved_placement(self.mapping, held, renderer.snapshots())?;
        Some(ReaderSelection {
            version: ImportedVersion::new(
                self.source,
                &transfer,
                !matches!(self.mapping, SourceMapping::Explicit(_)),
            ),
            placement,
            opacity: opacity.min(1.0),
            radius: frost.radius,
            corners: <[f32; 4]>::from(frost.corners).map(f32::to_bits),
            filter: frost.filter.clone(),
        })
    }
}

impl SourceRead {
    pub(crate) fn configured(
        source: TextureCache,
        publisher: Option<crate::effect::Publisher>,
        mapping: crate::effect::SourceMapping,
    ) -> Self {
        Self {
            source,
            publisher,
            mapping,
        }
    }

    fn register_interest<R: SnapshotRenderer>(
        &self,
        renderer: &R,
        instance: &mut ReadInstance,
    ) -> bool {
        let mapping_valid = match self.mapping {
            crate::effect::SourceMapping::AsDrawn => true,
            crate::effect::SourceMapping::Explicit(mapping) => mapping.is_valid(),
            crate::effect::SourceMapping::Desktop(origins) => [
                origins.source.x,
                origins.source.y,
                origins.reader.x,
                origins.reader.y,
            ]
            .iter()
            .all(|value| value.is_finite()),
        };
        if !mapping_valid {
            instance.interest = None;
            instance.binding = None;
            if !instance.invalid_mapping {
                log::warn!(
                    "{}: invalid source mapping; the read is transparent",
                    self.source.id()
                );
            }
            instance.invalid_mapping = true;
            return false;
        }
        instance.invalid_mapping = false;
        let uses_placement = !matches!(self.mapping, crate::effect::SourceMapping::Explicit(_));
        renderer.refresh_source_publication_interest(
            &self.source,
            self.publisher,
            uses_placement,
            &mut instance.interest,
        );
        true
    }

    fn selected<R: SnapshotRenderer>(
        &self,
        renderer: &R,
        instance: &mut ReadInstance,
    ) -> Option<crate::ResolvedTransfer> {
        if !self.register_interest(renderer, instance) {
            return None;
        }
        let transfer = match renderer.source_transfer_at_boundary(self.source.id(), self.publisher)
        {
            Ok(transfer) => {
                instance.ambiguity = None;
                transfer?
            }
            Err(candidates) => {
                if instance.ambiguity != Some(candidates) {
                    log::warn!(
                        "{}: source publication is ambiguous between {candidates} candidates; the read is transparent",
                        self.source.id()
                    );
                }
                instance.ambiguity = Some(candidates);
                return None;
            }
        };
        if transfer.store != renderer.frames_of()
            && matches!(self.mapping, crate::effect::SourceMapping::AsDrawn)
        {
            if !instance.foreign_as_drawn {
                log::warn!(
                    "{}: a cross-renderer AsDrawn source has no explicit map; the read is transparent",
                    self.source.id()
                );
            }
            instance.foreign_as_drawn = true;
            return None;
        }
        instance.foreign_as_drawn = false;
        Some(transfer)
    }

    /// Resolves the immutable source-owned version selected at this store's
    /// frame boundary. No publication yet is transparent; there is no live
    /// texture fallback.
    pub(crate) fn resolve<R: SnapshotRenderer>(
        &self,
        renderer: &R,
        instance: &mut ReadInstance,
    ) -> Option<SourceSnapshot> {
        let transfer = self.selected(renderer, instance)?;
        let uses_placement = !matches!(self.mapping, crate::effect::SourceMapping::Explicit(_));
        let key = ImportedVersion::new(self.source.id(), &transfer, uses_placement);
        if instance.binding.as_ref().map(|binding| binding.key) != Some(key) {
            let mut held = transfer.snapshot.held.clone()?;
            let reuse = instance
                .binding
                .as_ref()
                .filter(|binding| binding.key.same_pixels(key))
                .map(|binding| {
                    (
                        binding.textures.clone(),
                        binding.held.parts.clone(),
                        binding.pixels.clone(),
                    )
                });
            let (textures, pixels) = if let Some((textures, parts, pixels)) = reuse {
                // The publisher's placement can advance without changing
                // Vc. Keep this receiver's private storage partition while
                // adopting the new coherent placement metadata.
                held.parts = parts;
                (textures, pixels)
            } else if transfer.store == renderer.frames_of() {
                let (textures, local, version, pixels) = demand_snapshot(renderer, &self.source)?;
                let version = reader_version(version, uses_placement);
                if version != key.version || local != held {
                    return None;
                }
                (textures, pixels)
            } else {
                if transfer.snapshot.images.len() != held.parts.len() {
                    return None;
                }
                let (imported, textures) =
                    import_snapshot(renderer, &held, transfer.snapshot.images.as_ref())?;
                held = imported;
                let pixels = std::sync::Arc::new(crate::snapshot_mip::Pixels::new(
                    key.version.content,
                    textures.clone(),
                    &held,
                ));
                (textures, pixels)
            };
            instance.binding = Some(ImportedBinding {
                key,
                textures,
                held,
                pixels,
            });
        }
        let binding = instance.binding.as_ref()?;
        let placement = resolved_placement(self.mapping, &binding.held, renderer.snapshots())?;
        Some(SourceSnapshot {
            textures: binding.textures.clone(),
            held: binding.held.clone(),
            pixels: binding.pixels.clone(),
            version: binding.key.version,
            placement,
        })
    }
}

/// Whether one transfer texture fits the real receiver and any narrower
/// receiver-only test limit.
fn transfer_fits<R: SnapshotRenderer>(renderer: &R, size: Size<u32>) -> bool {
    renderer.fits(size)
        && crate::diagnostics::settings()
            .transfer_texture_size
            .is_none_or(|max| size.width <= max && size.height <= max)
}

/// Imports one foreign snapshot into the receiver's private texture
/// namespace. A publisher part larger than this receiver's device limit is
/// split directly from its canonical transfer bytes. Children own a
/// half-open partition of the same global texel lattice and retain the
/// source snapshot gutter, so changing device limits changes no sample.
fn import_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    held: &SourceHeld,
    images: &[crate::TransferImage],
) -> Option<(SourceHeld, Vec<TextureCache>)> {
    if images.len() != held.parts.len() {
        return None;
    }
    let mut parts = Vec::new();
    let mut textures = Vec::new();
    for (part, image) in held.parts.iter().copied().zip(images) {
        let expected = usize::try_from(image.size.width)
            .ok()?
            .checked_mul(usize::try_from(image.size.height).ok()?)?
            .checked_mul(4)?;
        if image.size != part.size
            || image.scale.to_bits() != held.scale.to_bits()
            || image.bytes.len() != expected
        {
            return None;
        }
        if transfer_fits(renderer, image.size) {
            textures.push(renderer.import_transfer_image(image)?);
            parts.push(part);
            continue;
        }
        for (child, image) in repartition_transfer(renderer, held, part, image)? {
            textures.push(renderer.import_transfer_image(&image)?);
            parts.push(child);
        }
    }
    let mut imported = held.clone();
    imported.parts = parts;
    Some((imported, textures))
}

/// Receiver-side children of one source part. Ownership is split; stored
/// texels overlap only by the sampling gutter required at each new edge.
fn repartition_transfer<R: SnapshotRenderer>(
    renderer: &R,
    held: &SourceHeld,
    part: Part,
    image: &crate::TransferImage,
) -> Option<Vec<(Part, crate::TransferImage)>> {
    let owned = if part.own.is_some() {
        let gutter = SNAPSHOT_GUTTER;
        (
            gutter,
            gutter,
            image.size.width.checked_sub(gutter)?,
            image.size.height.checked_sub(gutter)?,
        )
    } else {
        (0, 0, image.size.width, image.size.height)
    };
    let mut pending = vec![owned];
    let mut children = Vec::new();
    while let Some((x0, y0, x1, y1)) = pending.pop() {
        let crop = (
            x0.saturating_sub(SNAPSHOT_GUTTER),
            y0.saturating_sub(SNAPSHOT_GUTTER),
            x1.saturating_add(SNAPSHOT_GUTTER).min(image.size.width),
            y1.saturating_add(SNAPSHOT_GUTTER).min(image.size.height),
        );
        let size = Size::new(crop.2 - crop.0, crop.3 - crop.1);
        if !transfer_fits(renderer, size) {
            let width = x1 - x0;
            let height = y1 - y0;
            if width >= height && width > 1 {
                let middle = x0 + width / 2;
                pending.push((middle, y0, x1, y1));
                pending.push((x0, y0, middle, y1));
            } else if height > 1 {
                let middle = y0 + height / 2;
                pending.push((x0, middle, x1, y1));
                pending.push((x0, y0, x1, middle));
            } else {
                log::error!(
                    "receiver texture limit cannot hold one source texel and its sampling gutter"
                );
                return None;
            }
            continue;
        }
        let grid = (
            part.grid.0.checked_add(i32::try_from(crop.0).ok()?)?,
            part.grid.1.checked_add(i32::try_from(crop.1).ok()?)?,
        );
        let own_grid = (
            part.grid.0.checked_add(i32::try_from(x0).ok()?)?,
            part.grid.1.checked_add(i32::try_from(y0).ok()?)?,
            part.grid.0.checked_add(i32::try_from(x1).ok()?)?,
            part.grid.1.checked_add(i32::try_from(y1).ok()?)?,
        );
        let at = |origin: f32, texel: i32| {
            (f64::from(origin) + f64::from(texel) / f64::from(held.scale)) as f32
        };
        children.push((
            Part {
                rect: Rectangle::new(
                    Point::new(at(held.extent.x, grid.0), at(held.extent.y, grid.1)),
                    Size::new(
                        (f64::from(size.width) / f64::from(held.scale)) as f32,
                        (f64::from(size.height) / f64::from(held.scale)) as f32,
                    ),
                ),
                size,
                own: Some([
                    at(held.extent.x, own_grid.0),
                    at(held.extent.y, own_grid.1),
                    at(held.extent.x, own_grid.2),
                    at(held.extent.y, own_grid.3),
                ]),
                grid,
            },
            crop_transfer(image, crop)?,
        ));
    }
    Some(children)
}

fn crop_transfer(
    image: &crate::TransferImage,
    crop: (u32, u32, u32, u32),
) -> Option<crate::TransferImage> {
    let width = crop.2.checked_sub(crop.0)?;
    let height = crop.3.checked_sub(crop.1)?;
    let row = usize::try_from(width).ok()?.checked_mul(4)?;
    let source_row = usize::try_from(image.size.width).ok()?.checked_mul(4)?;
    let mut bytes = Vec::with_capacity(row.checked_mul(usize::try_from(height).ok()?)?);
    for y in crop.1..crop.3 {
        let start = usize::try_from(y)
            .ok()?
            .checked_mul(source_row)?
            .checked_add(usize::try_from(crop.0).ok()?.checked_mul(4)?)?;
        bytes.extend_from_slice(image.bytes.get(start..start.checked_add(row)?)?);
    }
    Some(crate::TransferImage {
        size: Size::new(width, height),
        scale: image.scale,
        encoding: image.encoding,
        bytes: std::sync::Arc::from(bytes),
    })
}

const fn reader_version(version: SnapshotVersion, uses_placement: bool) -> SnapshotVersion {
    SnapshotVersion {
        placement: if uses_placement { version.placement } else { 0 },
        ..version
    }
}

/// Per-reader D19/D20 binding. Placement-dependent derivative state will be
/// added here for D21 rather than attached to the shared snapshot texture.
#[derive(Debug, Default)]
pub(crate) struct ReadInstance {
    binding: Option<ImportedBinding>,
    interest: Option<crate::PublicationInterest>,
    invalid_mapping: bool,
    foreign_as_drawn: bool,
    ambiguity: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImportedVersion {
    source: TextureCacheId,
    store: usize,
    store_generation: u64,
    claim_generation: Option<u64>,
    version: SnapshotVersion,
}

impl ImportedVersion {
    fn new(
        source: TextureCacheId,
        transfer: &crate::ResolvedTransfer,
        uses_placement: bool,
    ) -> Self {
        Self {
            source,
            store: transfer.store,
            store_generation: transfer.store_generation,
            claim_generation: transfer.claim_generation,
            version: reader_version(transfer.snapshot.version, uses_placement),
        }
    }

    /// Whether two adopted pairs name the same immutable pixels. Placement
    /// (Vp) may change independently and must update `held`/mapping without
    /// uploading the unchanged foreign images again.
    fn same_pixels(self, other: Self) -> bool {
        self.source == other.source
            && self.store == other.store
            && self.store_generation == other.store_generation
            && self.claim_generation == other.claim_generation
            && self.version.generation == other.version.generation
            && self.version.content == other.version.content
    }
}

#[derive(Debug)]
struct ImportedBinding {
    key: ImportedVersion,
    textures: Vec<TextureCache>,
    held: SourceHeld,
    pixels: std::sync::Arc<crate::snapshot_mip::Pixels>,
}

/// One immutable published source version. Pixels, parts and source-space
/// placement are adopted as one unit at the frame boundary.
pub(crate) struct SourceSnapshot {
    textures: Vec<TextureCache>,
    held: SourceHeld,
    /// Retains this exact content version and its lazily built mip levels.
    pixels: std::sync::Arc<crate::snapshot_mip::Pixels>,
    version: SnapshotVersion,
    placement: ResolvedPlacement,
}

/// One read instance's mapping from stored source coordinates into the
/// reader's anchor space. It is placement state, never a shared
/// derivative/cache key.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResolvedPlacement {
    pub(crate) anchor: crate::effect::Anchor,
    pub(crate) source_to_anchor: Homography,
    pub(crate) source_clip: Option<Rectangle>,
    pub(crate) destination_clip: Option<Rectangle>,
}

fn resolved_placement(
    mapping: crate::effect::SourceMapping,
    held: &SourceHeld,
    reader: &SnapshotStore,
) -> Option<ResolvedPlacement> {
    use crate::effect::{Anchor, SourceMapping};
    match mapping {
        SourceMapping::AsDrawn => Some(ResolvedPlacement {
            anchor: Anchor::Window,
            source_to_anchor: held.to_root,
            source_clip: None,
            destination_clip: None,
        }),
        SourceMapping::Explicit(mapping) => {
            // Public explicit mappings address source-local S, whose origin
            // is the source layout box. Snapshot parts retain the source's
            // layout coordinates so overflow can extend before S(0, 0);
            // carry the authored result into those stored coordinates only
            // at this consumer boundary.
            let from_stored = Homography::from(Affine::with_translation(Vector::new(
                -held.layout_origin.x,
                -held.layout_origin.y,
            )));
            let source_clip = mapping.source_clip().map(|clip| {
                Rectangle::new(
                    clip.position() + Vector::new(held.layout_origin.x, held.layout_origin.y),
                    clip.size(),
                )
            });
            Some(ResolvedPlacement {
                anchor: mapping.anchor(),
                source_to_anchor: mapping.reader_to_source().inverse()? * from_stored,
                source_clip,
                destination_clip: mapping.destination_clip(),
            })
        }
        SourceMapping::Desktop(origins) => {
            let reader_scale = reader.window_scale();
            if !reader_scale.is_finite()
                || reader_scale <= 0.0
                || !held.window_scale.is_finite()
                || held.window_scale <= 0.0
            {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            // form the desktop offset before narrowing to layout coordinates
            let reader_window = Homography::from(Affine::new(
                held.window_scale / reader_scale,
                0.0,
                0.0,
                held.window_scale / reader_scale,
                ((f64::from(origins.source.x) - f64::from(origins.reader.x))
                    / f64::from(reader_scale)) as f32,
                ((f64::from(origins.source.y) - f64::from(origins.reader.y))
                    / f64::from(reader_scale)) as f32,
            ));
            Some(ResolvedPlacement {
                anchor: Anchor::Window,
                source_to_anchor: reader_window * held.to_root,
                source_clip: None,
                destination_clip: None,
            })
        }
    }
}

/// Complete transportable source metadata. Exact pixel/content evidence
/// remains publisher-local; readers need only the immutable parts and the
/// placement paired with their Vc/Vp.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceHeld {
    pub(crate) extent: Rectangle,
    pub(crate) layout_origin: Point,
    pub(crate) scale: f32,
    /// Physical pixels per logical pixel of the completed source window.
    /// Independent of the snapshot's texel density (`scale`).
    pub(crate) window_scale: f32,
    pub(crate) parts: Vec<Part>,
    pub(crate) to_root: Homography,
    pub(crate) placed: bool,
    pub(crate) source_frame: u64,
}

impl From<&Held> for SourceHeld {
    fn from(held: &Held) -> Self {
        Self {
            extent: held.extent,
            layout_origin: held.layout_origin,
            scale: held.scale,
            window_scale: held.window_scale,
            parts: held.parts.clone(),
            to_root: held.to_root,
            placed: held.placed,
            source_frame: held.source_frame,
        }
    }
}

/// Opaque identity of the coherent content and placement version adopted by
/// one reader frame. Renderer implementations may compare or retain this token;
/// its components are assigned by the snapshot owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapshotVersion {
    pub(crate) generation: u64,
    pub(crate) content: u64,
    pub(crate) placement: u64,
}

impl SourceSnapshot {
    pub(crate) const fn version(&self) -> SnapshotVersion {
        self.version
    }

    /// Retains every immutable snapshot part for one logical Frosted read.
    /// The concrete backend resolves the current recording target when it
    /// enqueues the graph operation; allocation identities are never used as
    /// content or placement versions.
    pub(crate) fn frosted_input(
        &self,
        source: TextureCacheId,
        identity: TextureCacheId,
        quality: FilterQuality,
    ) -> crate::record::FrostedSnapshotInput {
        assert_eq!(
            self.textures.len(),
            self.held.parts.len(),
            "a published snapshot must retain one texture per canonical part"
        );
        let mut windows: Vec<_> = self
            .textures
            .iter()
            .zip(&self.held.parts)
            .map(|(cache, part)| crate::record::FrostedSnapshotWindow {
                cache: cache.clone(),
                size: part.size,
                grid: part.grid,
                owned: part.own,
            })
            .collect();
        if crate::diagnostics::settings().reverse_snapshot_windows {
            windows.reverse();
        }
        crate::record::FrostedSnapshotInput {
            source,
            identity,
            windows,
            pixels: std::sync::Arc::clone(&self.pixels),
            extent: self.held.extent,
            scale: self.held.scale,
            placement: self.placement,
            quality,
            version: self.version,
        }
    }
}

/// Asks for `source`'s snapshot on `renderer` (D19): the next boundaries
/// take it while it is asked for, by every reader alike. The published
/// snapshot, if there is one: its textures, and what they hold.
fn demand_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<(
    Vec<TextureCache>,
    SourceHeld,
    SnapshotVersion,
    std::sync::Arc<crate::snapshot_mip::Pixels>,
)> {
    let frame = renderer.frame();
    let registry = registry_of(renderer);
    let mut registry = lock(&registry);
    let generation = u64::try_from(registry.id)
        .expect("snapshot store identity does not fit a publication generation");
    let snapshot = registry
        .snapshots
        .entry(source.id())
        .or_insert_with(|| Snapshot::new(source, frame));
    snapshot.wanted = snapshot.wanted.max(frame);
    let held = SourceHeld::from(snapshot.holds.as_ref()?);
    let textures = snapshot.published.clone();
    let pixels = snapshot.pixels.clone()?;
    let version = SnapshotVersion {
        generation,
        content: snapshot.content_version,
        placement: snapshot.placement_version,
    };
    drop(registry);
    // A texture freed meanwhile holds nothing: the next boundary takes the
    // source again.
    textures
        .iter()
        .all(|texture| renderer.holds(texture))
        .then_some((textures, held, version, pixels))
}

/// The published snapshot `node`'s read names, without asking for it.
fn published_snapshot(node: &Node) -> Option<(Vec<TextureCache>, Held)> {
    let (store, source) = node
        .backdrop_history
        .borrow()
        .as_ref()
        .map(|reader| (reader.store.clone(), reader.source))?;
    let registry = store.upgrade()?;
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source)?;
    Some((snapshot.published.clone(), snapshot.holds.clone()?))
}

/// Notes `node` as a snapshot reader of `source` and asks for the snapshot:
/// on its draw, and on its update (`demand_backdrop`), so that a boundary
/// before its first draw takes it.
fn note_reader<R: SnapshotRenderer>(node: &Node, source: &TextureCache, renderer: &R) {
    let store = std::sync::Arc::downgrade(&renderer.snapshots().registry);
    node.drawn_by.set(renderer.frames_of());
    let feedback = is_feedback(node, source.id());
    let mut reader = node.backdrop_history.borrow_mut();
    match reader.as_mut() {
        Some(reader)
            if reader.source == source.id() && std::sync::Weak::ptr_eq(&reader.store, &store) =>
        {
            reader.feedback = feedback;
        }
        _ => {
            *reader = Some(Reader {
                store,
                source: source.id(),
                feedback,
            });
        }
    }
    drop(reader);
    let _ = demand_snapshot(renderer, source);
}

/// On a layer's update (before the frame's boundary): a layer reading a
/// named source as a snapshot asks for it now, so the boundary takes it for
/// the reader's first frame when the source was drawn before (D19, the
/// first-read contract).
pub(crate) fn demand_backdrop<R: SnapshotRenderer>(node: &Node, renderer: &R) {
    node.drawn_by.set(renderer.frames_of());
    let picture = node.picture.get();
    let named_backdrop = picture
        .as_ref()
        .and_then(|picture| picture.backdrop.as_ref())
        .and_then(|(_, backdrop)| Some((backdrop, backdrop.source()?)));
    let Some((backdrop, named)) = named_backdrop else {
        // A cached widget can outlive its named backdrop. Release the tree's
        // lease and imported textures as soon as the new picture drops it.
        *node.source_read.borrow_mut() = ReadInstance::default();
        return;
    };
    note_reader(node, named, renderer);
    let read = SourceRead::configured(named.clone(), backdrop.publisher(), backdrop.mapping());
    let _ = read.register_interest(renderer, &mut node.source_read.borrow_mut());
}

/// Whether `node`, on this frame's update, is a source some reader of this
/// renderer reads as a snapshot (D19) and changed: its first picture, a
/// picture or version other than the frame before's, or its texture to be
/// recorded again. Its readers adopt the change at the next frame's
/// boundary, so that frame is asked for: an idle reader, or one updated
/// before the source, cannot see the change itself.
pub(crate) fn read_late_changed<R: SnapshotRenderer>(node: &Node, renderer: &R) -> bool {
    let id = node.own.borrow().id();
    let frame = renderer.frame();
    let registry = registry_of(renderer);
    let read = lock(&registry)
        .snapshots
        .get(&id)
        .is_some_and(|snapshot| snapshot.wanted.saturating_add(1) >= frame);
    if !read {
        return false;
    }
    let changed = node.before.borrow().as_ref().is_some_and(|before| {
        before.frame == frame && (before.picture.is_none() || before.version != node.version.get())
    });
    changed || node.own.borrow().is_invalidated()
}

/// The rectangle a pane's backdrop is captured over in its layout space,
/// and its size in texels: its border box with `Mirror`; with
/// `Surrounding`, everything the filter reads to draw the box — its
/// *input* region (`FilterList::input_for`), not where it draws: a shadow
/// cast to the right reads what lies to the box's left (review r1
/// finding 5). Every capture of a backdrop (`prepare_backdrop`, its stamp,
/// feedback, the 3D planes') goes through this.
fn backdrop_rect(
    picture: &Picture,
    list: &iced_animate::filter::FilterList,
    backdrop: &crate::effect::Backdrop,
) -> (Rectangle, Size<u32>) {
    let scale = picture.geometry.texture_scale;
    let content = picture.content;
    let rect = if backdrop.edge() == crate::effect::BackdropEdge::Mirror {
        content
    } else {
        // Out to whole blocks of the coarsest reduction in the pane's
        // lattice, where the filter's reductions are anchored
        // (`FilterJob::with_anchor`): every reduced sample the box reads is
        // then formed from recorded texels.
        let input = list.input_for(content, scale);
        #[allow(clippy::cast_precision_loss)] // a power of two
        let block = reduction_block(list, scale) as f64;
        let (s, x0, y0) = (f64::from(scale), f64::from(input.x), f64::from(input.y));
        let (x1, y1) = (x0 + f64::from(input.width), y0 + f64::from(input.height));
        let low = |v: f64| (v * s / block).floor() * block / s;
        let high = |v: f64| (v * s / block).ceil() * block / s;
        #[allow(clippy::cast_possible_truncation)] // layout coordinates
        Rectangle {
            x: low(x0) as f32,
            y: low(y0) as f32,
            width: (high(x1) - low(x0)) as f32,
            height: (high(y1) - low(y0)) as f32,
        }
    };
    // Whole texels over all of it, a part of a texel included: the pane's
    // box is cut exactly from them where it ends inside one (D28).
    let texels = |v: f32| (v * scale).ceil() as i64;
    let size = Size::new(
        u32::try_from(texels(rect.width).max(1)).unwrap_or(u32::MAX),
        u32::try_from(texels(rect.height).max(1)).unwrap_or(u32::MAX),
    );
    (rect, size)
}

/// The coarsest reduction of `list` at `scale`, in texels: `2^halvings` of
/// its most reduced blur (`FrostPlan::block`'s rule); 1 when nothing halves.
fn reduction_block(list: &iced_animate::filter::FilterList, scale: f32) -> u64 {
    let mut block = 1_u64;
    for pass in list.plan(scale).passes() {
        let axes = match pass {
            iced_animate::filter::chain::Pass::Blur(blur) => [blur.x(), blur.y()],
            iced_animate::filter::chain::Pass::Shadow(shadow) => [shadow.x(), shadow.y()],
            iced_animate::filter::chain::Pass::Matrix(_) => continue,
        };
        for axis in axes {
            block = block.max(axis.downscale());
        }
    }
    block
}

/// The texels of gutter around each part of a snapshot taken in parts:
/// room for a reader's bilinear footprint across a part's edge, so the
/// parts meet without a seam (`Composite::owned`).
pub(crate) const SNAPSHOT_GUTTER: u32 = 2;

/// The smallest owned side, in texels, of a part of a snapshot taken in parts.
/// The complete allocation may add [`SNAPSHOT_GUTTER`] on both edges, so the
/// backend must fit that halo even when a test supplies a small simulated cap.
const SNAPSHOT_MIN_OWNED: u32 = 1;

/// One texture of a snapshot: recorded over `rect` (in the snapshot's
/// space) at `size` texels; when the snapshot is in parts, owning `own`
/// (`[x0, y0, x1, y1]`, half-open) of it, the rest its gutter. `grid` is
/// its first texel in the snapshot's texel grid (`(0, 0)` at the extent's
/// corner; negative into the gutter): every part is recorded in that one
/// grid (`TextureRenderer::record_in_grid`), so each holds exactly the
/// texels the snapshot in one texture would (D28).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Part {
    pub(crate) rect: Rectangle,
    pub(crate) size: Size<u32>,
    pub(crate) own: Option<[f32; 4]>,
    pub(crate) grid: (i32, i32),
}

/// The parts a snapshot of `extent` at `scale` texels per pixel, `size`
/// texels, is taken in: the whole when it fits one texture; else squares of
/// the largest side (a power of two, at most 4 096) that fits with its
/// gutter, on the extent's texel grid from its corner. `None` when not even
/// the smallest part fits.
fn snapshot_parts<R: SnapshotRenderer>(
    renderer: &R,
    extent: Rectangle,
    scale: f32,
    size: Size<u32>,
    tiles: Option<u32>,
) -> Vec<Part> {
    if tiles.is_none() && renderer.fits(size) {
        return vec![Part {
            rect: extent,
            size,
            own: None,
            grid: (0, 0),
        }];
    }
    let gutter = SNAPSHOT_GUTTER;
    let side = bounded_snapshot_side(tiles.unwrap_or(4096), |size| renderer.fits(size));
    let texel = |texels: i64| (texels as f64 / f64::from(scale)) as f32;
    let at = |origin: f32, texels: u32| {
        (f64::from(origin) + f64::from(texels) / f64::from(scale)) as f32
    };
    let mut parts = Vec::new();
    let mut y = 0;
    while y < size.height {
        let height = side.min(size.height - y);
        let mut x = 0;
        while x < size.width {
            let width = side.min(size.width - x);
            let own = [
                at(extent.x, x),
                at(extent.y, y),
                at(extent.x, x + width),
                at(extent.y, y + height),
            ];
            let g = i64::from(gutter);
            parts.push(Part {
                rect: Rectangle {
                    x: own[0] - texel(g),
                    y: own[1] - texel(g),
                    width: texel(i64::from(width) + 2 * g),
                    height: texel(i64::from(height) + 2 * g),
                },
                size: Size::new(width + 2 * gutter, height + 2 * gutter),
                own: Some(own),
                // At most 2^24 texels a side (`fits`), less the gutter.
                #[allow(clippy::cast_possible_wrap)]
                grid: (x as i32 - gutter as i32, y as i32 - gutter as i32),
            });
            x += side;
        }
        y += side;
    }
    parts
}

/// Select an owned side whose complete allocation, including both gutters,
/// fits the backend. A device which cannot fit one owned texel plus its halo
/// is invalid for snapshot storage and must fail explicitly; it must not turn
/// into an uncacheable/transparent source. The closure is kept generic so the
/// arithmetic can be checked without constructing a renderer.
fn bounded_snapshot_side(requested: u32, fits: impl Fn(Size<u32>) -> bool) -> u32 {
    let halo = 2 * SNAPSHOT_GUTTER;
    let minimum = SNAPSHOT_MIN_OWNED
        .checked_add(halo)
        .expect("snapshot gutter arithmetic overflow");
    assert!(
        fits(Size::new(minimum, minimum)),
        "invalid snapshot texture limit: one owned texel plus its {halo}-texel halo does not fit"
    );

    let mut side = requested.clamp(SNAPSHOT_MIN_OWNED, 4096);
    while !fits(Size::new(
        side.checked_add(halo)
            .expect("snapshot allocation side overflow"),
        side.checked_add(halo)
            .expect("snapshot allocation side overflow"),
    )) {
        // `minimum` above guarantees that the side reaches one without an
        // uncacheable fallback; this guard keeps the loop total if the
        // backend's predicate ever changes while this function runs.
        assert!(side > SNAPSHOT_MIN_OWNED, "snapshot side cannot be reduced");
        side = (side / 2).max(SNAPSHOT_MIN_OWNED);
    }
    side
}

/// The side, in texels, of the tiles a layer's snapshot past one texture is
/// taken in (D23), gutter excluded. Measured (`tests/snapshot_tiles.rs`
/// `measure_snapshot_tiles`, 2 048² source, 64 members, tiny-skia): with
/// one member changing, copy-on-write tiles of 256 / 512 / 1 024 took 67 /
/// 91 / 192 ms a boundary; with 16 changing 200 / 194 / 328 ms; with all
/// of them about 600 ms each, as a full copy in any tiles. 512 is the
/// steadiest.
const SNAPSHOT_TILE: u32 = 512;

/// How a layer's snapshot is laid out (D23/D24): an explicit diagnostic
/// choice, or the measured automatic choice. Past one texture, automatic
/// storage is tiled regardless of its retained policy state.
fn snapshot_layout(fits: bool, automatic: crate::snapshot_policy::Storage) -> (Option<u32>, bool) {
    use crate::diagnostics::SnapshotTiling;
    match crate::diagnostics::settings().snapshot_tiling {
        SnapshotTiling::Auto if fits && automatic == crate::snapshot_policy::Storage::Whole => {
            (None, false)
        }
        SnapshotTiling::Auto => (Some(SNAPSHOT_TILE), true),
        SnapshotTiling::Whole => (None, false),
        SnapshotTiling::Tiles { side, reuse } => (Some(side), reuse),
    }
}

/// What a layer's snapshot was taken from, element by element, in the
/// snapshot's space (D23): what tells which of its tiles a change since
/// damaged. Each element is the footprint it may cover (`footprint`: its
/// extent grown by its reach and by every filter's extent, carried as
/// `render_source` draws it, cut by its clip) and what it draws from.
#[derive(Debug, Clone, PartialEq)]
struct Elements {
    /// The source's own picture and the space its members are carried in:
    /// changed, every tile is damaged.
    picture: Evidence<(Option<Picture>, Strategy)>,
    /// Its own plane: what it draws from, and where.
    plane: Evidence<PlaneContent>,
    plane_rect: Rectangle,
    /// Each member by identity, in paint order: its footprint and what its
    /// subtree draws from.
    members: Vec<(u64, Damage, Evidence<LayerSnapshotContent>)>,
    /// Each member's own texture, in the same order: what the snapshot's
    /// membership is checked by (`testing::snapshot_members`, D26).
    member_textures: Vec<TextureCacheId>,
}

#[derive(Debug, Clone, PartialEq)]
enum Evidence<T> {
    Exact(T),
    AlwaysChanged(u64),
}

#[derive(Debug, Clone, PartialEq)]
struct PlaneContent {
    id: TextureCacheId,
    generation: u64,
    records: u64,
    invalidated: bool,
    tiles: Vec<(TileKey, u64, bool)>,
}

thread_local! {
    /// Stamps that never repeat: an element whose drawing cannot be told
    /// from what it draws from (`element_stamp`) counts as changed at every
    /// boundary.
    static NEVER_SAME: Cell<u64> = const { Cell::new(0) };
}

fn never_same() -> u64 {
    NEVER_SAME.with(|next| {
        let stamp = next.get();
        next.set(
            stamp
                .checked_add(1)
                .unwrap_or_else(|| panic!("snapshot change identity space exhausted")),
        );
        stamp
    })
}

fn unstable_snapshot_subtree(node: &Rc<Node>) -> bool {
    node.strategy.get() == Strategy::Live
        || node
            .picture
            .get()
            .is_some_and(|picture| picture.backdrop.is_some())
        || node.members.borrow().iter().any(unstable_snapshot_subtree)
}

fn element_evidence(node: &Rc<Node>, map: Matrix3d) -> Evidence<LayerSnapshotContent> {
    if unstable_snapshot_subtree(node) {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact(layer_snapshot_content(node, map))
    }
}

/// `node`'s elements as `render_source` draws them under `map` (its own
/// layout space: the snapshot's).
fn elements_of(node: &Rc<Node>, picture: &Picture, map: Matrix3d) -> Elements {
    let normalised = layer_snapshot_content(node, map);
    let picture_evidence = if picture.backdrop.is_some() {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact((normalised.picture.clone(), node.strategy.get()))
    };
    // The own plane draws what its texture holds: its records and tiles. A
    // version or generation moved by a member (an invalidation passed up)
    // changes neither; a texture waiting to be recorded again counts as
    // changed, as does a plane drawn live.
    let own = node.own.borrow().clone();
    let plane = if node.strategy.get() == Strategy::Live || own.is_invalidated() {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact(PlaneContent {
            id: own.id(),
            generation: own.generation(),
            records: own.record_count(),
            invalidated: false,
            tiles: tile_generations(node, None),
        })
    };
    let to_own = map * picture.composite.transform.to_matrix();
    let plane_rect = ClipPolygon::mapped_rect(
        to_own.flatten(),
        picture.geometry.cache_bounds.expand(node.reach()),
    )
    .map_or(picture.geometry.cache_bounds, |shown| shown.bounds());
    let carried = map * picture.children;
    let members = node
        .members
        .borrow()
        .iter()
        .map(|member| {
            let attachment = member.attachment.get();
            let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
            (
                member.context_scope,
                clipped(footprint(member, to_member), attachment.clip, carried),
                element_evidence(member, to_member),
            )
        })
        .collect();
    let member_textures = node
        .members
        .borrow()
        .iter()
        .map(|member| member.own.borrow().id())
        .collect();
    Elements {
        picture: picture_evidence,
        plane,
        plane_rect,
        members,
        member_textures,
    }
}

/// What changed between the elements a version was taken from and those
/// of now, in the snapshot's space: a member that joins, its footprint; one
/// that leaves, its old one; one that moved, grew, shrank or changed what it
/// draws from, both; the own plane likewise. Everything when the source's
/// own picture changed or its members were drawn in another order.
fn damage_between(before: &Elements, now: &Elements) -> Damage {
    if before.picture != now.picture {
        return Damage::Whole;
    }
    let mut damage = Damage::None;
    if before.plane != now.plane || before.plane_rect != now.plane_rect {
        damage.add(&Damage::Regions(vec![before.plane_rect, now.plane_rect]));
    }
    let find = |members: &[(u64, Damage, Evidence<LayerSnapshotContent>)], key: u64| {
        members.iter().position(|(other, _, _)| *other == key)
    };
    let kept_before: Vec<u64> = before
        .members
        .iter()
        .map(|(key, _, _)| *key)
        .filter(|key| find(&now.members, *key).is_some())
        .collect();
    let kept_now: Vec<u64> = now
        .members
        .iter()
        .map(|(key, _, _)| *key)
        .filter(|key| find(&before.members, *key).is_some())
        .collect();
    if kept_before != kept_now {
        return Damage::Whole;
    }
    for (key, footprint, stamp) in &now.members {
        match find(&before.members, *key).map(|at| &before.members[at]) {
            None => damage.add(footprint),
            Some((_, old, old_stamp)) => {
                if old != footprint || old_stamp != stamp {
                    damage.add(old);
                    damage.add(footprint);
                }
            }
        }
    }
    for (key, old, _) in &before.members {
        if find(&now.members, *key).is_none() {
            damage.add(old);
        }
    }
    damage
}

/// Whether `damage` reaches `part` (its gutter included), with two texels
/// of margin for what drawing at a fractional place spreads.
fn damages(damage: &Damage, part: &Part, scale: f32) -> bool {
    match damage {
        Damage::None => false,
        Damage::Whole => true,
        Damage::Regions(regions) => {
            let margin = 2.0 / scale.max(f32::MIN_POSITIVE);
            let rect = part.rect.expand(margin);
            regions.iter().any(|region| {
                region.x < rect.x + rect.width
                    && rect.x < region.x + region.width
                    && region.y < rect.y + rect.height
                    && rect.y < region.y + region.height
            })
        }
    }
}

/// D24's canonical work estimate, independent of the layout ultimately
/// selected. Every candidate is a 512-COW part with a two-texel gutter; cost
/// uses only its owned texels, while damage tests the gutter too.
fn snapshot_work(
    fits: bool,
    size: Size<u32>,
    parts: &[Part],
    damage: &Damage,
    scale: f32,
) -> crate::snapshot_policy::Work {
    let mut total_texels = 0_u64;
    let mut damaged_texels = 0_u64;
    let mut damaged_parts = 0_u32;
    for part in parts {
        debug_assert!(part.own.is_some(), "canonical D24 parts are tiled");
        let width = part.size.width.saturating_sub(2 * SNAPSHOT_GUTTER);
        let height = part.size.height.saturating_sub(2 * SNAPSHOT_GUTTER);
        let texels = u64::from(width) * u64::from(height);
        total_texels = total_texels.saturating_add(texels);
        if damages(damage, part, scale) {
            damaged_texels = damaged_texels.saturating_add(texels);
            damaged_parts = damaged_parts.saturating_add(1);
        }
    }
    crate::snapshot_policy::Work {
        fits,
        width: size.width,
        height: size.height,
        total_texels,
        damaged_texels,
        total_parts: u32::try_from(parts.len()).unwrap_or(u32::MAX),
        damaged_parts,
    }
}

/// The version a boundary takes a snapshot against: what it holds, its
/// textures, and what it was taken from.
#[derive(Debug)]
struct Previous {
    holds: Option<Held>,
    published: Vec<TextureCache>,
    elements: Option<Elements>,
    policy: crate::snapshot_policy::Policy,
}

/// What a boundary did with a snapshot's source (`take_snapshot`).
enum Taken {
    /// Closed (a layer that was drawn and is gone) or drawn by no frame:
    /// nothing to read.
    Nothing,
    /// Too large for even the smallest part: nothing to read, logged.
    Refused,
    /// The source as published, taken alike: the published parts stand.
    Unchanged(Held),
    /// Taken anew: each part either kept from the published version (no
    /// change damaged it) or recorded into a texture no published version
    /// holds; whether every part was recorded, what it was taken from (a
    /// layer's), and how many parts were kept.
    Anew {
        held: Held,
        textures: Vec<TextureCache>,
        cacheable: bool,
        elements: Option<Box<Elements>>,
        /// Updated only for a layer under the automatic D24 policy.
        policy: Option<crate::snapshot_policy::Policy>,
        reused: u64,
    },
}

/// Takes `source` as the frame before `frame` completed it (D19), unless
/// it is the same as `holds`, into `targets` (grown to its parts), never
/// into the textures being read. A layer is drawn as a backdrop root is
/// behind its panes (`render_source`: its own plane without its own
/// effects, then its members) in its own layout space, over its extent
/// grown by its members' overflow (`overflowing`), at its texture scale,
/// with the pictures its textures were recorded for (`as_last_drawn`); a
/// pane inside it, drawn inside the capture, keeps the backdrop it was last
/// drawn with (`prepare_backdrop`). A texture no layer draws is copied
/// texel for texel. Also whether a layer drew it.
fn take_snapshot<R: SnapshotRenderer>(
    renderer: &mut R,
    frame: u64,
    source: &TextureCache,
    was_layer: bool,
    previous: &Previous,
    spares: &mut Vec<TextureCache>,
    restored: bool,
) -> (Taken, bool) {
    let holds = previous.holds.as_ref();
    let store = renderer.frames_of();
    let dormant = lock(&registry_of(renderer))
        .dormant_sources
        .remove(&source.id());
    // A 3D context's root (noted in `CONTEXTS`, not as a layer): its planes,
    // when this renderer drew it.
    let context = CONTEXTS.with(|contexts| {
        contexts
            .borrow()
            .get(&(store, source.id()))
            .and_then(|context| context.node.upgrade())
    });
    if let Some(node) = context
        && let Some(taken) = take_context(renderer, &node, holds, spares)
    {
        return (taken, true);
    }
    let entry = layer_entry(store, source.id());
    // A source only another renderer (another window's) drew lies in that
    // window's pixels: never taken as this one's (D21 review Q10). Until
    // D15 carries it, it reads nothing, reported once.
    if entry.is_none() && drawn_elsewhere(store, source.id()) {
        note_foreign(store, source.id());
        return (Taken::Nothing, true);
    }
    match entry {
        // A layer's texture whose layer is gone is a closed source (D11):
        // nothing, not the texture it left. Its noting is kept while read.
        // Its widget state having left the tree since the last boundary,
        // it is still here (`CLOSING`, D31): taken as last drawn, it is
        // gone from the next boundary on.
        Some(entry) => match entry.node.upgrade() {
            Some(node) => {
                let dormant = dormant.filter(|_| previous.holds.is_none());
                let previous = dormant.as_ref().unwrap_or(previous);
                let outcome = if restored {
                    take_layer(renderer, &node, &entry, previous, spares)
                } else {
                    as_last_drawn(&node, frame, || {
                        take_layer(renderer, &node, &entry, previous, spares)
                    })
                };
                // A new reader lifetime gets a new version, even when it can use
                // exactly the native source parts the previous lifetime completed.
                let outcome = match (outcome, dormant) {
                    (Taken::Unchanged(held), Some(prior)) => Taken::Anew {
                        held,
                        reused: prior.published.len() as u64,
                        textures: prior.published,
                        cacheable: true,
                        elements: prior.elements.map(Box::new),
                        policy: Some(prior.policy),
                    },
                    (outcome, _) => outcome,
                };
                (outcome, true)
            }
            None => (Taken::Nothing, true),
        },
        None if was_layer => (Taken::Nothing, true),
        None => (take_texture(renderer, source, holds, spares), false),
    }
}

/// Reuse only completed source evidence. Physical viewport tile eviction
/// does not alter an immutable source already published in full. Pending
/// invalidation likewise describes future raster work, not completed pixels.
/// Every replaced tile generation calls [`Node::changed`]; `content_version` and
/// the own texture's record count therefore remain mandatory exact witnesses.
/// This directional predicate does not change equality used by other caches.
fn same_completed_snapshot(before: &SnapshotContent, now: &SnapshotContent) -> bool {
    if before == now {
        return true;
    }
    match (before, now) {
        (SnapshotContent::Layer(before), SnapshotContent::Layer(now)) => {
            same_completed_layer(before, now)
        }
        _ => false,
    }
}

fn same_completed_layer(before: &LayerSnapshotContent, now: &LayerSnapshotContent) -> bool {
    let own = if before.strategy == Strategy::Tiled && now.strategy == Strategy::Tiled {
        before.own.0 == now.own.0
            && before.own.2 == now.own.2
            && now.tiles.iter().all(|(key, generation, _)| {
                before
                    .tiles
                    .binary_search_by_key(key, |(key, _, _)| *key)
                    .is_ok_and(|index| before.tiles[index].1 == *generation)
            })
    } else {
        before.own == now.own && before.tiles == now.tiles
    };
    own && before.identity == now.identity
        && before.picture == now.picture
        && before.strategy == now.strategy
        && before.content_version == now.content_version
        && before.list_version == now.list_version
        && before.members.len() == now.members.len()
        && before
            .members
            .iter()
            .zip(&now.members)
            .all(|((old_clip, old), (clip, member))| {
                old_clip == clip && same_completed_layer(old, member)
            })
}

/// An idle source may lose viewport tiles or move without replacing its
/// completed pixels. Use the same source-local evidence as a returning reader.
fn dormant_source_matches(node: &Rc<Node>, previous: &Previous) -> bool {
    let Some(held) = &previous.holds else {
        return false;
    };
    let SnapshotContent::Layer(before) = &held.content else {
        return false;
    };
    if node.strategy.get() != Strategy::Tiled {
        return false;
    }
    let Some(picture) = node.picture.get() else {
        return false;
    };
    let Some(own) = picture.composite.transform.flatten().inverse() else {
        return false;
    };
    held.extent == overflowing(node, &picture)
        && held.scale.to_bits() == picture.geometry.texture_scale.to_bits()
        && same_completed_layer(
            before,
            &layer_snapshot_content(node, matrix_of_homography(own)),
        )
}

/// Whether two snapshots hold the same projected content. Placement is a
/// separate Q5 record: moving unchanged pixels must not record, compare or
/// copy them again.
fn content_alike(a: &Held, b: &Held) -> bool {
    a.extent == b.extent
        && a.scale.to_bits() == b.scale.to_bits()
        && a.parts == b.parts
        && same_completed_snapshot(&a.content, &b.content)
}

fn placement_alike(a: &Held, b: &Held) -> bool {
    a.to_root == b.to_root
        && a.layout_origin == b.layout_origin
        && a.window_scale.to_bits() == b.window_scale.to_bits()
}

/// The source subtree exactly as `render_source` places it in the snapshot's
/// source space. Absolute placement of the source root is cancelled by
/// `map`; placement of members inside it remains part of the pixels.
fn layer_snapshot_content(node: &Rc<Node>, map: Matrix3d) -> LayerSnapshotContent {
    let mut picture = node.picture.get();
    let members = if let Some(picture) = picture.as_mut() {
        let own = picture.composite.transform.to_matrix();
        picture.composite.opacity = 1.0;
        picture.composite.transform = Transform::from(map * own);
        let carried = map * picture.children;
        picture.children = carried;
        node.members
            .borrow()
            .iter()
            .map(|member| {
                let attachment = member.attachment.get();
                let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
                (attachment.clip, layer_snapshot_content(member, to_member))
            })
            .collect()
    } else {
        Vec::new()
    };
    let own = node.own.borrow().clone();
    LayerSnapshotContent {
        identity: node.context_scope,
        picture,
        own: (
            own.id(),
            own.generation(),
            own.record_count(),
            own.is_invalidated(),
        ),
        tiles: tile_generations(node, None),
        strategy: node.strategy.get(),
        content_version: node.content_version.get(),
        list_version: node.list_version.get(),
        members,
    }
}

fn snapshot_damage(
    previous: &Previous,
    elements: &Elements,
    extent: Rectangle,
    scale: f32,
) -> Damage {
    match (previous.holds.as_ref(), &previous.elements) {
        (Some(holds), Some(before))
            if holds.scale.to_bits() == scale.to_bits()
                && holds.extent.x.to_bits() == extent.x.to_bits()
                && holds.extent.y.to_bits() == extent.y.to_bits() =>
        {
            damage_between(before, elements)
        }
        _ => Damage::Whole,
    }
}

fn layer_snapshot_stamp(node: &Rc<Node>, picture: &Picture) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    node.total_version().hash(&mut hasher);
    total_records(node).hash(&mut hasher);
    format!("{picture:?}").hash(&mut hasher);
    hasher.finish()
}

fn trace_culling_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    node: &Node,
    entry: &TiledSource,
    prior: bool,
) {
    let trace_tiles = std::env::var_os("LUMINATE_TRACE_CULLING_TILES").is_some()
        && node.picture.get().is_some_and(|picture| {
            picture.content.height >= 1000.0 && picture.content.width <= 64.0
        });
    if trace_tiles {
        eprintln!(
            "culling capture store={} frame={} source={:?} noted_frame={} strategy={:?} picture={:?} to_root={:?} version={} tiles={:?} prior={}",
            renderer.frames_of(),
            renderer.frame(),
            node.own.borrow().id(),
            entry.frame,
            node.strategy.get(),
            node.picture.get().map(|picture| (
                picture.content,
                picture.layout_origin,
                picture.composite.transform
            )),
            to_root(renderer, entry),
            node.tile_version.get(),
            node.tiles
                .borrow()
                .iter()
                .map(|(key, entry)| (
                    *key,
                    entry.generation,
                    entry.version,
                    renderer.holds(&entry.cache)
                ))
                .collect::<Vec<_>>(),
            prior,
        );
    }
}

fn take_layer<R: SnapshotRenderer>(
    renderer: &mut R,
    node: &Rc<Node>,
    entry: &TiledSource,
    previous: &Previous,
    spares: &mut Vec<TextureCache>,
) -> Taken {
    trace_culling_snapshot(renderer, node, entry, previous.holds.is_some());
    let holds = previous.holds.as_ref();
    if let Some(taken) = take_context(renderer, node, holds, spares) {
        return taken;
    }
    let Some(picture) = node.picture.get() else {
        return Taken::Nothing;
    };
    let extent = overflowing(node, &picture);
    let scale = picture.geometry.texture_scale;
    let texels = |v: f32| {
        u32::try_from((v * scale).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1)
    };
    let size = Size::new(texels(extent.width), texels(extent.height));
    // Where the frame drew it: its layout space to the window's logical
    // pixels.
    let Some(to_root) = to_root(renderer, entry) else {
        return Taken::Nothing;
    };
    let Some(own) = picture.composite.transform.flatten().inverse() else {
        return Taken::Nothing;
    };
    let stamp = layer_snapshot_stamp(node, &picture);
    let map = matrix_of_homography(own);
    let content = SnapshotContent::Layer(Box::new(layer_snapshot_content(node, map)));
    // P records alone do not identify a backdrop subtree's completed pixels:
    // its immutable selected B can change while every P allocation is kept.
    // Such subtrees already use AlwaysChanged element evidence below. Do not
    // bypass that capture with a weaker content-only shortcut; the resulting
    // native comparison still establishes the feedback fixed point.
    let content_is_complete = !unstable_snapshot_subtree(node);
    let same_content = content_is_complete
        && holds.is_some_and(|holds| {
            holds.extent == extent
                && holds.scale.to_bits() == scale.to_bits()
                && same_completed_snapshot(&holds.content, &content)
        });
    let setting = crate::diagnostics::settings().snapshot_tiling;

    // Placement and an unchanged source do not constitute evidence for a
    // storage switch. Keep the exact published partition under Auto; an
    // explicit diagnostic layout remains able to force a byte-for-byte
    // transition without changing the authored source.
    if setting == crate::diagnostics::SnapshotTiling::Auto
        && let Some(holds) = holds
        && same_content
    {
        return Taken::Unchanged(Held {
            extent,
            layout_origin: picture.layout_origin,
            window_scale: renderer.snapshots().completed_window_scale(),
            scale,
            parts: holds.parts.clone(),
            to_root,
            stamp,
            content,
            placed: false,
            source_frame: 0,
        });
    }
    let elements = elements_of(node, &picture, map);
    // Damage is found before choosing storage, against one canonical source
    // grid. This is conservative when the extent or scale changes and keeps
    // the policy independent of the layout it selected last time.
    let damage = snapshot_damage(previous, &elements, extent, scale);
    let fits = renderer.fits(size);
    let mut policy = previous.policy;
    let automatic = if setting == crate::diagnostics::SnapshotTiling::Auto {
        let canonical = snapshot_parts(renderer, extent, scale, size, Some(SNAPSHOT_TILE));
        let work = snapshot_work(fits, size, &canonical, &damage, scale);
        policy.observe(
            work,
            crate::snapshot_policy::Costs::measured(renderer.backend(), work),
        )
    } else {
        policy.storage()
    };
    let (tiles, reuse) = snapshot_layout(fits, automatic);
    let parts = snapshot_parts(renderer, extent, scale, size, tiles);
    let held = Held {
        extent,
        layout_origin: picture.layout_origin,
        window_scale: renderer.snapshots().completed_window_scale(),
        scale,
        parts,
        to_root,
        stamp,
        content,
        placed: false,
        source_frame: 0,
    };
    if content_is_complete && holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Taken::Unchanged(held);
    }
    // Copy-on-write (D23): a part of the published version on the same
    // texel grid that no change since damaged is kept, shared with it.
    let kept = |part: &Part| {
        if !reuse || damages(&damage, part, scale) {
            return None;
        }
        let at = holds?.parts.iter().position(|old| old == part)?;
        previous.published.get(at).cloned()
    };
    let (textures, cacheable, reused) = take_parts(renderer, &held, spares, kept, |r, viewport| {
        render_source(node, r, map, viewport, Some(&elements));
    });
    Taken::Anew {
        held,
        textures,
        cacheable,
        elements: Some(Box::new(elements)),
        policy: (setting == crate::diagnostics::SnapshotTiling::Auto).then_some(policy),
        reused,
    }
}

/// The exact context inputs in the same source-local coordinates in which
/// `take_context` records them. Absolute translation is placement state;
/// removing the snapshot extent's origin lets a pure move reuse identical
/// projected pixels, while every transform, clip, sample owner and cache
/// generation that can change a byte remains structural evidence.
fn context_snapshot_content(
    pieces: &[(Vec<ContextPlane>, ClipPolygon)],
    extent: Rectangle,
) -> Option<ContextSnapshotContent> {
    let affine =
        iced_animate::transform::Affine::with_translation(Vector::new(-extent.x, -extent.y));
    let matrix = Matrix3d::with_translation(-extent.x, -extent.y, 0.0);
    let pieces = pieces
        .iter()
        .map(|(planes, shown)| {
            let shown = shown.map_affine(affine)?;
            let planes = planes
                .iter()
                .map(|plane| {
                    let mut plane = plane.clone();
                    plane.carry(matrix);
                    plane.clip = match &plane.clip {
                        Some(clip) => Some(clip.map_affine(affine)?),
                        None => None,
                    };
                    Some(plane)
                })
                .collect::<Option<Vec<_>>>()?;
            Some((planes, shown))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut caches = Vec::new();
    let mut reusable = true;
    for (planes, _) in &pieces {
        for plane in planes {
            reusable &= context_plane_cache_versions(plane, &mut caches);
        }
    }
    Some(ContextSnapshotContent {
        pieces,
        caches,
        reusable,
    })
}

/// A 3D context's root, taken as glass reads one (`flatten_context_for_glass`):
/// its planes as last drawn, projected, over the device pixels they cover,
/// one texel per device pixel. A context has no flat layout space of its
/// own: its snapshot lies in the space its planes were projected into (the
/// root's logical pixels), placed from there to device pixels. `None` when
/// `node` established no context.
#[allow(clippy::too_many_lines)] // one context taken, top to bottom
fn take_context<R: SnapshotRenderer>(
    renderer: &mut R,
    node: &Rc<Node>,
    holds: Option<&Held>,
    spares: &mut Vec<TextureCache>,
) -> Option<Taken> {
    use iced_animate::transform::Affine;
    use std::hash::{Hash, Hasher};
    let own = node.own.borrow().id();
    let root = CONTEXTS.with(|contexts| {
        contexts
            .borrow()
            .get(&(renderer.frames_of(), own))
            .is_some_and(|context| context.node.strong_count() > 0)
    });
    if !root || node.context.borrow().is_none() {
        return None;
    }
    let Some(layout_origin) = node.picture.get().map(|picture| picture.layout_origin) else {
        return Some(Taken::Nothing);
    };
    // The source is the last completed context, not a rerender at a scale
    // the reader happened to adopt before this boundary. Prefer its direct
    // window part; a context drawn only into recordings uses its last part's
    // target scale. Every part's map still resolves independently below.
    let device = {
        let parts = node.context_parts.borrow();
        parts
            .iter()
            .rev()
            .find(|part| part.space.is_none())
            .or_else(|| parts.last())
            .map_or(renderer.scale_factor(), |part| part.scale)
    };
    if !device.is_finite() || device <= 0.0 {
        return Some(Taken::Nothing);
    }
    let current = Affine::with_scale(device, device) * Affine::from(renderer.transformation());
    let Some(back) = current.inverse() else {
        return Some(Taken::Nothing);
    };
    let pieces = context_pieces(node, renderer, back);
    let Some(shown) = pieces
        .iter()
        .map(|(_, shown)| shown.bounds())
        .reduce(|a, b| a.union(&b))
    else {
        return Some(Taken::Nothing);
    };
    // On the device's pixel grid.
    let (x0, y0) = ((shown.x * device).floor(), (shown.y * device).floor());
    let (x1, y1) = (
        ((shown.x + shown.width) * device).ceil(),
        ((shown.y + shown.height) * device).ceil(),
    );
    let projected = Rectangle {
        x: x0 / device,
        y: y0 / device,
        width: (x1 - x0).max(1.0) / device,
        height: (y1 - y0).max(1.0) / device,
    };
    // Context snapshots retain pixels normalized to the projected extent's
    // corner. Public S_ctx is instead the parent's flattened plane relative
    // to the context root's authored layout box (D21 Q4). Express that box
    // origin in this normalized storage: b - projected.min. A pure move
    // shifts both by the same amount, keeps this offset and Vc stable, and
    // changes only the `to_root` placement below. Negative overflow before
    // the box therefore never becomes S_ctx(0, 0).
    let extent = Rectangle::new(Point::ORIGIN, projected.size());
    let size = Size::new((x1 - x0).max(1.0) as u32, (y1 - y0).max(1.0) as u32);
    let parts = snapshot_parts(renderer, extent, device, size, None);
    let Some(content) = context_snapshot_content(&pieces, projected) else {
        return Some(Taken::Refused);
    };
    let structurally_reusable = content.reusable;
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for (planes, shown) in &pieces {
            format!("{shown:?}").hash(&mut hasher);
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
    let held = Held {
        extent,
        layout_origin: Point::new(layout_origin.x - projected.x, layout_origin.y - projected.y),
        window_scale: renderer.snapshots().completed_window_scale(),
        scale: device,
        parts,
        // Source-local projected pixels to the window's logical pixels.
        to_root: Homography::from(
            Affine::from(renderer.transformation())
                * Affine::with_translation(Vector::new(projected.x, projected.y)),
        ),
        stamp,
        content: SnapshotContent::Context(Box::new(content)),
        placed: false,
        source_frame: 0,
    };
    if structurally_reusable && holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Some(Taken::Unchanged(held));
    }
    let targets: Vec<TextureCache> = held.parts.iter().map(|_| spare(spares)).collect();
    let mut cacheable = true;
    for (target, part) in targets.iter().zip(&held.parts) {
        // Each plane carried into the snapshot's texel grid and cut to the
        // region its piece shows, as glass draws them: every part in the
        // one grid, from the extent's corner, placed in it by whole texels
        // (`record_in_grid`, D28).
        let shift = Matrix3d::with_translation(-projected.x, -projected.y, 0.0);
        let to_texture = Affine::with_translation(Vector::new(-projected.x, -projected.y));
        let region = part.rect;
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
                        plane.carry(shift);
                        plane.clip = Some(clip.map_affine(to_texture)?);
                        Some(plane)
                    })
                    .collect()
            })
            .collect();
        target.invalidate();
        let record = renderer.record_in_grid(target, part.size, device, part.grid, |r| {
            CAPTURING.with(|depth| depth.set(depth.get() + 1));
            crate::record::without_placing(|| {
                for planes in &drawn {
                    r.draw_context(planes, region);
                }
            });
            CAPTURING.with(|depth| depth.set(depth.get() - 1));
        });
        lock(&registry_of(renderer)).records += 1;
        cacheable &= !matches!(record, Record::Uncacheable);
    }
    Some(Taken::Anew {
        held,
        textures: targets,
        cacheable,
        elements: None,
        policy: None,
        reused: 0,
    })
}

fn take_texture<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    holds: Option<&Held>,
    spares: &mut Vec<TextureCache>,
) -> Taken {
    use iced_animate::transform::Affine;
    use std::hash::{Hash, Hasher};
    let Some((size, scale)) = renderer.recorded_of(source) else {
        return Taken::Nothing;
    };
    let Some(placement) = renderer.placement_of(source.id()) else {
        return Taken::Nothing;
    };
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let extent = Rectangle::new(
        Point::ORIGIN,
        Size::new(
            size.width.max(1) as f32 / scale,
            size.height.max(1) as f32 / scale,
        ),
    );
    // The store places a texture in the window's logical pixels, from its
    // normalised coordinates; the snapshot lies in its logical pixels.
    let to_root =
        placement * Homography::from(Affine::with_scale(1.0 / extent.width, 1.0 / extent.height));
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (source.id(), source.record_count()).hash(&mut hasher);
        hasher.finish()
    };
    let held = Held {
        extent,
        layout_origin: Point::ORIGIN,
        window_scale: renderer.snapshots().completed_window_scale(),
        scale,
        parts: vec![Part {
            rect: extent,
            size,
            own: None,
            grid: (0, 0),
        }],
        to_root,
        stamp,
        content: SnapshotContent::Texture {
            id: source.id(),
            generation: source.generation(),
            records: source.record_count(),
            size,
        },
        placed: false,
        source_frame: 0,
    };
    if holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Taken::Unchanged(held);
    }
    // The renderer's own tier, resolved (D54): an automatic `Snap` reads
    // bilinearly.
    let quality = renderer.read_quality();
    let (textures, cacheable, _) = take_parts(
        renderer,
        &held,
        spares,
        |_| None,
        |r, viewport| {
            r.draw_cached_in_viewport(source, extent, extent, viewport, Composite::new(quality));
        },
    );
    Taken::Anew {
        held,
        textures,
        cacheable,
        elements: None,
        policy: None,
        reused: 0,
    }
}

/// A texture to record a snapshot part into: a spare that nothing else
/// holds — a reader or a transfer still holding a texture of a replaced
/// version keeps it as it was until it lets go (D23) — else a new one.
fn spare(spares: &mut Vec<TextureCache>) -> TextureCache {
    while let Some(texture) = spares.pop() {
        if texture.is_sole_handle() {
            return texture;
        }
    }
    TextureCache::new()
}

/// See `testing::hold_snapshot`.
pub(crate) fn hold_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Vec<TextureCache> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    registry
        .snapshots
        .get(&source.id())
        .filter(|snapshot| snapshot.holds.is_some())
        .map(|snapshot| snapshot.published.clone())
        .unwrap_or_default()
}

/// Retains the exact published native snapshot pixels, including lazily
/// built mip levels. Diagnostics use this to prove that a publication held
/// across later boundaries cannot be backed by a recycled source texture.
pub(crate) fn hold_snapshot_state<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<(std::sync::Arc<crate::snapshot_mip::Pixels>, SourceHeld)> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source.id())?;
    Some((
        snapshot.pixels.clone()?,
        SourceHeld::from(snapshot.holds.as_ref()?),
    ))
}

/// The own textures of the members `source`'s published snapshot on
/// `renderer` was taken with, in paint order (`testing::snapshot_members`,
/// D26); `None` when none is published or it was not taken from a layer's
/// members (a texture, a 3D context).
pub(crate) fn snapshot_members<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<Vec<TextureCacheId>> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    registry
        .snapshots
        .get(&source.id())
        .filter(|snapshot| snapshot.holds.is_some())
        .and_then(|snapshot| snapshot.elements.as_ref())
        .map(|elements| elements.member_textures.clone())
}

/// Records each of `held`'s parts with `draw` (in the snapshot's space, cut
/// to the part) — inside a capture, placing nothing it composites
/// (`record::without_placing`) — unless `kept` names a texture of the
/// published version that already holds it (D23), which is then shared, as
/// long as the store still holds it. A part recorded goes into a spare (a
/// texture no published version holds), else a new texture: never into one
/// being read. Also whether every part was recorded, and how many were
/// kept.
fn take_parts<R: SnapshotRenderer>(
    renderer: &mut R,
    held: &Held,
    spares: &mut Vec<TextureCache>,
    kept: impl Fn(&Part) -> Option<TextureCache>,
    mut draw: impl FnMut(&mut R, Rectangle),
) -> (Vec<TextureCache>, bool, u64) {
    let mut textures = Vec::with_capacity(held.parts.len());
    let mut cacheable = true;
    let mut reused = 0;
    for part in &held.parts {
        if let Some(texture) = kept(part).filter(|texture| renderer.holds(texture)) {
            textures.push(texture);
            reused += 1;
            continue;
        }
        let target = spare(spares);
        target.invalidate();
        // Every part in the snapshot's one texel grid, from the extent's
        // corner, as the snapshot in one texture is recorded (D28): the
        // same translation for all, and the part's place in the grid by
        // whole texels, so no part computes a position another would not.
        let origin = Vector::new(-held.extent.x, -held.extent.y);
        let record = renderer.record_in_grid(&target, part.size, held.scale, part.grid, |r| {
            r.with_translation(origin, |r| {
                CAPTURING.with(|depth| depth.set(depth.get() + 1));
                crate::record::without_placing(|| draw(r, part.rect));
                CAPTURING.with(|depth| depth.set(depth.get() - 1));
            });
        });
        lock(&registry_of(renderer)).records += 1;
        cacheable &= !matches!(record, Record::Uncacheable);
        textures.push(target);
    }
    (textures, cacheable, reused)
}

/// Notes where a snapshot in one texture lies, as a composite of it would,
/// so a pane of glass reads it (`draw_frosted`) — placed as `flatten_for_glass`
/// places a flattened picture. Only outside any recording (a boundary
/// before anything is drawn): whether it was noted.
fn place_for_glass<R: SnapshotRenderer>(
    renderer: &mut R,
    texture: &TextureCache,
    held: &Held,
) -> bool {
    use iced_animate::transform::Affine;
    let [part] = held.parts.as_slice() else {
        return false;
    };
    if part.own.is_some() || renderer.recording().is_some() {
        return false;
    }
    // The store's placements are in the window's logical pixels, as the
    // snapshot's is: carried back through the current transformation.
    let Some(back) = Affine::from(renderer.transformation()).inverse() else {
        return false;
    };
    let placed = Transform::from(matrix_of_homography(Homography::from(back) * held.to_root));
    renderer.note_placed(texture, part.rect, placed);
    renderer.placement_of(texture.id()).is_some()
}

thread_local! {
    /// The next comparison tag (D12): unique on the thread, so a store's
    /// results (`TextureRenderer::take_changes`) name its own comparisons.
    static NEXT_COMPARISON: Cell<u64> = const { Cell::new(0) };
}

/// The frame boundary (D8, D11, D19): before anything of a frame is drawn,
/// once per frame of a renderer, every snapshot some reader asked for in the
/// frame before or in this frame's update is taken from its source as the
/// frame before completed it, into the textures not being read — every
/// capture sees the snapshots published at the last boundary, readers inside
/// a captured source included — and all are published together, so a cycle
/// (A reads B, B reads A) reads one boundary's snapshots throughout. Each new
/// snapshot is compared with the one it replaces, exactly (D12); one known
/// to be the same keeps the published texture. Snapshots no reader asked for
/// are let go of.
#[allow(clippy::too_many_lines)] // one boundary, read top to bottom
pub(crate) fn publish_feedback<R: SnapshotRenderer>(renderer: &mut R) {
    let frame = renderer.frame();
    // Glass sources no layer draws, not read for a while: their nodes (and
    // the handles to the textures they hold) go (`texture_source`).
    // This store's: another's count by its own frames.
    let store = renderer.frames_of();
    TEXTURE_SOURCES.with(|sources| {
        sources.borrow_mut().retain(|(noted, _), (_, used)| {
            *noted != store || used.wrapping_add(GLASS_KEEP) > frame
        });
    });
    // What dropped renderers noted goes (D27): their stores never return.
    forget_dropped_stores();
    let shared = registry_of(renderer);
    if lock(&shared).published.replace(frame) == Some(frame) {
        return;
    }
    LIVE.with(|live| {
        let mut live = live.borrow_mut();
        live.retain(|registry| registry.strong_count() > 0);
        if !live
            .iter()
            .any(|registry| std::ptr::eq(registry.as_ptr(), std::sync::Arc::as_ptr(&shared)))
        {
            live.push(std::sync::Arc::downgrade(&shared));
        }
    });
    take_decided(renderer, &shared);
    // A foreign reader can be the first reader of an otherwise idle source.
    // Turn every coalesced domain demand into this store's ordinary snapshot
    // request before choosing the boundary's keys; no live texture is
    // exported and no partial publication becomes eligible.
    let demands = renderer.demanded_source_publications();
    for demand in &demands {
        let _ = demand_snapshot(renderer, &demand.source);
    }
    let demanded: std::collections::HashMap<_, _> = demands
        .into_iter()
        .map(|demand| {
            (
                demand.source.id(),
                (demand.uses_placement, demand.requires_transfer),
            )
        })
        .collect();
    let keys: Vec<TextureCacheId> = {
        let mut registry = lock(&shared);
        let Registry {
            snapshots,
            dormant_sources,
            retired_version,
            ..
        } = &mut *registry;
        snapshots.retain(|_, snapshot| {
            let wanted = snapshot.wanted.saturating_add(1) >= frame;
            if !wanted {
                if snapshot.holds.as_ref().is_some_and(|held| {
                    matches!(&held.content, SnapshotContent::Layer(layer) if layer.strategy == Strategy::Tiled)
                }) {
                    dormant_sources.insert(snapshot.source.id(), Previous {
                        holds: snapshot.holds.take(),
                        published: std::mem::take(&mut snapshot.published),
                        elements: snapshot.elements.take(),
                        policy: snapshot.policy,
                    });
                }
                *retired_version = (*retired_version)
                    .max(snapshot.content_version)
                    .max(snapshot.placement_version);
            }
            wanted
        });
        dormant_sources.retain(|id, previous| {
            layer_entry(store, *id)
                .and_then(|entry| entry.node.upgrade())
                .is_some_and(|node| {
                    as_last_drawn(&node, frame, || dormant_source_matches(&node, previous))
                })
        });
        registry.snapshots.keys().copied().collect()
    };
    // Gone layers' notings stand for their closure while some live
    // renderer of the thread reads them.
    let read: std::collections::HashSet<TextureCacheId> = LIVE.with(|live| {
        live.borrow()
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .flat_map(|registry| {
                lock(&registry)
                    .snapshots
                    .keys()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    LAYERS.with(|registry| {
        registry
            .borrow_mut()
            .retain(|(_, id), entry| entry.node.strong_count() > 0 || read.contains(id));
    });
    let taken = capture_feedback(renderer, &shared, &keys, frame, false);
    adopt_feedback(renderer, &shared, taken, frame);
    // Publish only complete payloads after the boundary adopted all parts.
    // A never-published source (version zero) is not an unavailable payload;
    // a source that closed after publication has a newer version with no
    // held picture and is published explicitly as closed.
    let completed: Vec<_> = {
        let registry = lock(&shared);
        let generation = u64::try_from(registry.id)
            .expect("snapshot store identity does not fit a publication generation");
        registry
            .snapshots
            .iter()
            .filter_map(|(&source, snapshot)| {
                if snapshot.content_version == 0 {
                    return None;
                }
                let (uses_placement, requires_transfer) = *demanded.get(&source)?;
                Some((
                    source,
                    SnapshotVersion {
                        generation,
                        content: snapshot.content_version,
                        placement: if uses_placement {
                            snapshot.placement_version
                        } else {
                            0
                        },
                    },
                    snapshot.holds.as_ref().map(SourceHeld::from),
                    snapshot.published.clone(),
                    requires_transfer,
                ))
            })
            .collect()
    };
    for (source, version, held, textures, requires_transfer) in completed {
        if held
            .as_ref()
            .is_some_and(|held| held.parts.len() != textures.len())
        {
            continue;
        }
        let transfer = crate::TransferSnapshot {
            source,
            version,
            held,
            images: std::sync::Arc::from([]),
        };
        // Same-store readers select the immutable textures from this store
        // and need only coherent Held/Vc/Vp metadata. Publish that local
        // payload first; staging host bytes is exclusively foreign-reader
        // work and must not be charged to ordinary local named glass.
        let _ = renderer.publish_source_transfer(transfer.clone());
        if !requires_transfer || !renderer.source_transfer_needed(source, version) {
            continue;
        }
        // A missing backend image makes the entire transfer incomplete. The
        // prior complete version remains selected. GPU implementations stage
        // the complete set asynchronously and publish only from completion.
        crate::diagnostics::add(|local| &local.transport_exports, 1);
        let _ = renderer.complete_source_transfer(transfer, &textures);
    }
    // Adoption/export above is the boundary state readers in this frame
    // select. Freezing earlier (when the previous frame was presented)
    // would add a frame of latency and make first-use timing observable.
    renderer.freeze_source_publication_boundary();
    // Every source that left the tree before this boundary has been taken
    // as the frame before completed it: the next boundary finds it closed
    // (D31).
    release_closing(store);
}

type TakenSnapshot = (TextureCacheId, Taken, bool, Option<u64>);

fn capture_feedback<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    keys: &[TextureCacheId],
    frame: u64,
    restore_prior: bool,
) -> Vec<TakenSnapshot> {
    let mut taken = Vec::new();
    let started = std::time::Instant::now();
    let mut anew = false;
    for &key in keys {
        let Some((source, was_layer, previous, mut spares)) =
            lock(shared).snapshots.get_mut(&key).map(|snapshot| {
                snapshot.attempted_frame = Some(frame);
                (
                    snapshot.source.clone(),
                    snapshot.was_layer,
                    Previous {
                        holds: snapshot.holds.clone(),
                        published: snapshot.published.clone(),
                        elements: snapshot.elements.clone(),
                        policy: snapshot.policy,
                    },
                    // What this boundary does not record into is let go of.
                    std::mem::take(&mut snapshot.spares),
                )
            })
        else {
            continue;
        };
        let (outcome, layer, inputs) = if restore_prior {
            let Some(node) = prior_completed_layer(renderer.frames_of(), source.id(), frame) else {
                continue;
            };
            as_last_drawn(&node, frame, || {
                let (outcome, layer) = take_snapshot(
                    renderer,
                    frame,
                    &source,
                    was_layer,
                    &previous,
                    &mut spares,
                    true,
                );
                let inputs = snapshot_inputs(&source, renderer.frames_of());
                (outcome, layer, inputs)
            })
        } else {
            let (outcome, layer) = take_snapshot(
                renderer,
                frame,
                &source,
                was_layer,
                &previous,
                &mut spares,
                false,
            );
            let inputs = snapshot_inputs(&source, renderer.frames_of());
            (outcome, layer, inputs)
        };
        anew |= matches!(outcome, Taken::Anew { .. });
        drop(spares);
        taken.push((key, outcome, layer, inputs));
    }
    if anew {
        let mut registry = lock(shared);
        if registry.captured_frame != Some(frame) {
            registry.boundaries += 1;
            registry.captured_frame = Some(frame);
        }
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        registry.nanos = registry.nanos.saturating_add(nanos);
    }
    taken
}

fn adopt_feedback<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    taken: Vec<TakenSnapshot>,
    frame: u64,
) {
    for (key, outcome, layer, inputs) in taken {
        // The comparison with the published snapshot, made before anything
        // is published.
        let same = match &outcome {
            Taken::Anew {
                held,
                textures,
                cacheable: true,
                ..
            } => {
                let published = {
                    let registry = lock(shared);
                    registry.snapshots.get(&key).and_then(|snapshot| {
                        let alike = snapshot.holds.as_ref().is_some_and(|holds| {
                            holds.extent == held.extent
                                && holds.scale.to_bits() == held.scale.to_bits()
                                && holds.parts == held.parts
                        });
                        alike.then(|| snapshot.published.clone())
                    })
                };
                match published {
                    Some(published) if !crate::diagnostics::settings().feedback_never_same => {
                        compare_parts(renderer, shared, key, frame, textures, &published)
                    }
                    _ => Some(false),
                }
            }
            _ => None,
        };
        if let Taken::Anew { reused, .. } = &outcome {
            lock(shared).reused += reused;
        }
        let published = {
            let mut registry = lock(shared);
            let retired_version = registry.retired_version;
            registry.snapshots.get_mut(&key).is_some_and(|snapshot| {
                adopt(
                    snapshot,
                    outcome,
                    same,
                    layer,
                    inputs,
                    frame,
                    retired_version,
                )
            })
        };
        if !published {
            continue;
        }
        // Content published or its placement changed: where the immutable
        // pixels lie for same-renderer glass.
        let (texture, held) = {
            let registry = lock(shared);
            let snapshot = &registry.snapshots[&key];
            (snapshot.published.first().cloned(), snapshot.holds.clone())
        };
        if let (Some(texture), Some(held)) = (texture, held) {
            let placed = place_for_glass(renderer, &texture, &held);
            if let Some(holds) = lock(shared)
                .snapshots
                .get_mut(&key)
                .and_then(|snapshot| snapshot.holds.as_mut())
            {
                holds.placed = placed;
            }
        }
    }
}

/// Only an explicit begin permits the later pre-draw local admission phase.
pub(crate) fn begin_local_read_phase<R: SnapshotRenderer>(renderer: &R) {
    lock(&registry_of(renderer)).late_record_epoch = Some(crate::record::next_epoch());
}

/// A late first demand is admitted only at the first reset after begin, and
/// only for a layer whose completed records still predate this frame.
fn prior_completed_layer(store: usize, source: TextureCacheId, frame: u64) -> Option<Rc<Node>> {
    fn prior(node: &Rc<Node>, store: usize, frame: u64) -> bool {
        if layer_entry(store, node.own.borrow().id()).is_some_and(|entry| entry.frame >= frame)
            || node
                .context_parts
                .borrow()
                .iter()
                .any(|part| part.frame >= frame)
        {
            return false;
        }
        let members = node
            .members_drawn
            .borrow()
            .clone()
            .unwrap_or_else(|| node.members.borrow().clone());
        members.iter().all(|member| prior(member, store, frame))
    }
    let entry = layer_entry(store, source)?;
    if entry.frame >= frame {
        return None;
    }
    let node = entry.node.upgrade()?;
    // A dual layer/context registration must name the same retained owner;
    // the outer restoration then also covers take_snapshot's context branch.
    let same_context_owner = CONTEXTS.with(|contexts| {
        contexts
            .borrow()
            .get(&(store, source))
            .is_none_or(|context| {
                context
                    .node
                    .upgrade()
                    .is_some_and(|context| Rc::ptr_eq(&context, &node))
            })
    });
    if !same_context_owner {
        return None;
    }
    prior(&node, store, frame).then_some(node)
}

pub(crate) fn publish_late_local_reads<R: SnapshotRenderer>(renderer: &mut R) {
    let frame = renderer.frame();
    let store = renderer.frames_of();
    let shared = registry_of(renderer);
    if lock(&shared).published != Some(frame) {
        return;
    }
    let demands = renderer.demanded_source_publications();
    let mut keys = Vec::new();
    let mut captured = Vec::new();
    let mut prior_records = false;
    for demand in demands {
        let source = demand.source;
        let key = source.id();
        let Some(frozen) = renderer.late_local_source_version(key) else {
            continue;
        };
        if lock(&shared)
            .snapshots
            .get(&key)
            .is_some_and(|snapshot| snapshot.attempted_frame == Some(frame))
        {
            // Replacing the entire UI can release its last lease before
            // begin_frame. The store still captured the preceding frame,
            // even though no reader requested its metadata at the boundary.
            if frozen.content == 0 {
                captured.push(key);
            }
            continue;
        }
        let Some(_) = prior_completed_layer(store, key, frame) else {
            continue;
        };
        if !prior_records {
            let Some(epoch) = lock(&shared).late_record_epoch else {
                continue;
            };
            if !renderer.records_precede(epoch) {
                continue;
            }
            prior_records = true;
        }
        let _ = demand_snapshot(renderer, &source);
        {
            let registry = lock(&shared);
            let Some(snapshot) = registry.snapshots.get(&key) else {
                continue;
            };
            if snapshot.content_version != 0 || snapshot.holds.is_some() {
                continue;
            }
        }
        keys.push(key);
    }
    let taken = capture_feedback(renderer, &shared, &keys, frame, true);
    adopt_feedback(renderer, &shared, taken, frame);
    let transfers: Vec<_> = {
        let registry = lock(&shared);
        let generation = u64::try_from(registry.id).expect("snapshot store identity fits u64");
        keys.into_iter()
            .chain(captured)
            .filter_map(|source| {
                let snapshot = registry.snapshots.get(&source)?;
                Some(crate::TransferSnapshot {
                    source,
                    version: SnapshotVersion {
                        generation,
                        content: snapshot.content_version,
                        placement: snapshot.placement_version,
                    },
                    held: Some(SourceHeld::from(snapshot.holds.as_ref()?)),
                    images: std::sync::Arc::from([]),
                })
            })
            .collect()
    };
    for transfer in transfers {
        let _ = renderer.publish_late_local_source(transfer);
    }
}

/// Adopts what a boundary took of a snapshot's source (`take_snapshot`) and
/// whether it is known the same as the published one (`same`): whether a
/// new version was published (to place for glass). A version once
/// published is never written: a new one replaces it, sharing the textures
/// it kept of it, and the replaced version's other textures become spares
/// for the next boundary to record into (D23).
fn replace_snapshot_pixels(
    snapshot: &mut Snapshot,
    prior: Option<&std::sync::Arc<crate::snapshot_mip::Pixels>>,
) {
    let held = SourceHeld::from(
        snapshot
            .holds
            .as_ref()
            .expect("published snapshot pixels need held grid metadata"),
    );
    snapshot.pixels = Some(std::sync::Arc::new(crate::snapshot_mip::Pixels::successor(
        snapshot.content_version,
        snapshot.published.clone(),
        &held,
        prior,
    )));
}

fn bump_snapshot_version(version: &mut u64, kind: &str) {
    *version = version
        .checked_add(1)
        .unwrap_or_else(|| panic!("snapshot {kind} version space exhausted"));
}

fn adopt_snapshot_placement(
    held: &mut Held,
    before: Option<&Held>,
    version: &mut u64,
    frame: u64,
) -> bool {
    let changed = before.is_some_and(|before| !placement_alike(before, held));
    if changed {
        held.placed = false;
        held.source_frame = frame;
        bump_snapshot_version(version, "placement");
    } else if let Some(before) = before {
        held.placed = before.placed;
        held.source_frame = before.source_frame;
    }
    changed
}

fn unpublished_textures(textures: &[TextureCache], of: Vec<TextureCache>) -> Vec<TextureCache> {
    of.into_iter()
        .filter(|texture| textures.iter().all(|other| other.id() != texture.id()))
        .collect()
}

fn note_snapshot_refusal(snapshot: &mut Snapshot, refused: bool) {
    if refused && !snapshot.refused {
        log::error!(
            "{}: the snapshot of this source does not fit even the smallest \
             part a texture holds; its readers read nothing",
            snapshot.source.id()
        );
    }
    snapshot.refused = refused;
}

fn adopt(
    snapshot: &mut Snapshot,
    outcome: Taken,
    same: Option<bool>,
    layer: bool,
    inputs: Option<u64>,
    frame: u64,
    retired_version: u64,
) -> bool {
    let before = snapshot.holds.clone();
    snapshot.was_layer = layer;
    if snapshot.inputs != inputs {
        snapshot.steady_since = frame;
    }
    snapshot.inputs = inputs;
    let refused = matches!(outcome, Taken::Refused);
    note_snapshot_refusal(snapshot, refused);
    match outcome {
        Taken::Nothing | Taken::Refused => {
            let changed = before.is_some() || !snapshot.published.is_empty();
            snapshot.holds = None;
            snapshot.published.clear();
            snapshot.pixels = None;
            snapshot.elements = None;
            snapshot.policy = crate::snapshot_policy::Policy::default();
            snapshot.results.clear();
            snapshot.inputs = None;
            if changed {
                bump_snapshot_version(&mut snapshot.content_version, "content");
                bump_snapshot_version(&mut snapshot.placement_version, "placement");
            }
            false
        }
        Taken::Unchanged(mut held) => {
            let placement_changed = adopt_snapshot_placement(
                &mut held,
                before.as_ref(),
                &mut snapshot.placement_version,
                frame,
            );
            snapshot.holds = Some(held);
            note_result(snapshot, frame, false);
            placement_changed
        }
        Taken::Anew {
            mut held,
            textures,
            cacheable,
            elements,
            policy,
            ..
        } => {
            let elements = elements.map(|elements| *elements);
            if !cacheable {
                let changed = before.is_some() || !snapshot.published.is_empty();
                snapshot.spares = unpublished_textures(&snapshot.published, textures);
                snapshot.holds = None;
                snapshot.pixels = None;
                snapshot.elements = None;
                if changed {
                    bump_snapshot_version(&mut snapshot.content_version, "content");
                    bump_snapshot_version(&mut snapshot.placement_version, "placement");
                }
                return false;
            }
            if let Some(policy) = policy {
                snapshot.policy = policy;
            }
            if let Some(same) = same {
                note_result(snapshot, frame, !same);
            }
            // Known the same, taken alike: the published textures stand, so
            // nothing drawn from them changes, and the new ones are spares.
            // Not known (the GPU answers later): the new version is
            // published, equal or not.
            if same == Some(true) {
                let placement_changed = adopt_snapshot_placement(
                    &mut held,
                    before.as_ref(),
                    &mut snapshot.placement_version,
                    frame,
                );
                snapshot.holds = Some(held);
                snapshot.spares = unpublished_textures(&snapshot.published, textures);
                snapshot.elements = elements;
                return placement_changed;
            }
            held.placed = false;
            held.source_frame = frame;
            // A reader may retain the prior content-version owner beyond
            // this boundary. Its level-zero handles are then immutable:
            // do not turn replaced targets into recording spares while the
            // old Arc exists. Clean tiles shared into the successor remain
            // in `published` and are excluded by `not_in` below.
            let old_pixels = snapshot.pixels.take();
            let old_is_retained = old_pixels
                .as_ref()
                .is_some_and(|pixels| std::sync::Arc::strong_count(pixels) > 1);
            let replaced = std::mem::replace(&mut snapshot.published, textures);
            snapshot.spares = if old_is_retained {
                Vec::new()
            } else {
                unpublished_textures(&snapshot.published, replaced)
            };
            snapshot.holds = Some(held);
            snapshot.elements = elements;
            if snapshot.content_version == 0 {
                snapshot.content_version = retired_version;
                snapshot.placement_version = retired_version;
            }
            bump_snapshot_version(&mut snapshot.content_version, "content");
            bump_snapshot_version(&mut snapshot.placement_version, "placement");
            replace_snapshot_pixels(snapshot, old_pixels.as_ref());
            true
        }
    }
}

/// A snapshot's new parts (`targets`, taken at boundary `frame`) against the
/// published ones, which are the complete state the next frame reads: every
/// texel's values, alpha included, their sizes, scales and formats (D12),
/// exact, no hash. `Some(true)`: the same; `Some(false)`: not; `None`: left
/// on the GPU, the answer to come under tags (`take_decided`).
fn compare_parts<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    key: TextureCacheId,
    frame: u64,
    targets: &[TextureCache],
    published: &[TextureCache],
) -> Option<bool> {
    if targets.len() != published.len() {
        return Some(false);
    }
    let mut left = 0;
    let mut changed = false;
    for (target, published) in targets.iter().zip(published) {
        // A tile kept from the published version (D23) is that version's.
        if target.id() == published.id() {
            continue;
        }
        let tag = NEXT_COMPARISON.with(|next| {
            let tag = next.get();
            next.set(tag.wrapping_add(1));
            tag
        });
        if let Some(differs) = renderer.compare_textures(target, published, tag) {
            changed |= differs;
        } else {
            left += 1;
            let _ = lock(shared).comparisons.insert(tag, (key, frame));
        }
    }
    if left == 0 {
        return Some(!changed);
    }
    let _ = lock(shared).deciding.insert((key, frame), (left, changed));
    None
}

/// Hands the comparisons the GPU has decided since the last boundary (D12)
/// to the snapshots that asked for them, by tag: a boundary's result once
/// all its parts are back.
fn take_decided<R: SnapshotRenderer>(renderer: &mut R, shared: &Shared) {
    let decided = renderer.take_changes();
    if decided.is_empty() {
        return;
    }
    let mut guard = lock(shared);
    let registry = &mut *guard;
    for (tag, changed) in decided {
        let Some((key, boundary)) = registry.comparisons.remove(&tag) else {
            continue;
        };
        let Some(entry) = registry.deciding.get_mut(&(key, boundary)) else {
            continue;
        };
        entry.0 = entry.0.saturating_sub(1);
        entry.1 |= changed;
        let (left, changed) = *entry;
        if left > 0 {
            continue;
        }
        let _ = registry.deciding.remove(&(key, boundary));
        if let Some(snapshot) = registry.snapshots.get_mut(&key) {
            note_result(snapshot, boundary, changed);
        }
    }
    let snapshots = &registry.snapshots;
    registry
        .comparisons
        .retain(|_, (key, _)| snapshots.contains_key(key));
    registry
        .deciding
        .retain(|(key, _), _| snapshots.contains_key(key));
}

/// Keeps a decided comparison: the newest few, by boundary frame.
fn note_result(snapshot: &mut Snapshot, boundary: u64, changed: bool) {
    snapshot.results.retain(|(frame, _)| *frame != boundary);
    snapshot.results.push((boundary, changed));
    snapshot.results.sort_unstable_by_key(|(frame, _)| *frame);
    let excess = snapshot.results.len().saturating_sub(8);
    let _ = snapshot.results.drain(..excess);
}

/// What a snapshot's source draws from (D12): every layer of the source by
/// version, own texture records, tiles and picture, its backdrops that are
/// not snapshot reads by their stamps, and where it was drawn; a texture no
/// layer draws, by its record and placement. `None` once the source is gone.
/// A change here is an input change: a snapshot is no fixed point until one
/// taken wholly after it compares unchanged.
fn snapshot_inputs(source: &TextureCache, store: usize) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    fn walk(node: &Rc<Node>, hasher: &mut std::collections::hash_map::DefaultHasher) {
        node.version.get().hash(hasher);
        let own = node.own.borrow().clone();
        (own.id(), own.record_count()).hash(hasher);
        tile_generations(node, None).hash(hasher);
        let picture = node.picture.get();
        format!("{picture:?}").hash(hasher);
        if let Some(picture) = &picture
            && let Some((_, backdrop)) = &picture.backdrop
        {
            let fed = backdrop.source().is_some();
            if !fed {
                backdrop_stamp(node).hash(hasher);
            }
        }
        for member in node.members.borrow().iter() {
            walk(member, hasher);
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    match layer_entry(store, source.id()) {
        Some(entry) => {
            format!("{:?}{:?}", entry.to_device, entry.space).hash(&mut hasher);
            walk(&entry.node.upgrade()?, &mut hasher);
        }
        None => (source.id(), source.record_count()).hash(&mut hasher),
    }
    Some(hasher.finish())
}

/// Whether anything of a snapshot's source is to be recorded again before
/// the next draw: a texture invalidated, which the inputs at the last
/// boundary cannot show yet.
fn inputs_pending(source: &TextureCache, store: usize) -> bool {
    fn walk(node: &Rc<Node>) -> bool {
        node.own.borrow().is_invalidated() || node.members.borrow().iter().any(walk)
    }
    match layer_entry(store, source.id()).and_then(|entry| entry.node.upgrade()) {
        Some(node) => walk(&node),
        None => source.is_invalidated(),
    }
}

impl Node {
    /// Whether a snapshot read (D8, D11, D19) needs another frame, asked
    /// once per frame (on `RedrawRequested`). Nothing taken yet: one more
    /// while a layer draws the source (the next boundary takes it). Else it
    /// stops only at an established fixed point of the source's snapshot
    /// (D12): the newest decided comparison found a snapshot equal to the
    /// one before it, every input of the source stayed the same from the
    /// frame before that snapshot's predecessor until now, and nothing of
    /// the source is waiting to be recorded. A result about an older
    /// snapshot says nothing of inputs that came after it, and a result not
    /// yet back from the GPU keeps the read running. For feedback, a frame
    /// not asked for by the feedback may have changed the source: one more
    /// is asked. Feedback that never reaches a fixed point (oscillating, or
    /// always changing) runs on.
    pub(crate) fn feedback_redraw(&self, frame: u64) -> bool {
        let Some((store, key, feedback)) = self
            .backdrop_history
            .borrow()
            .as_ref()
            .map(|reader| (reader.store.clone(), reader.source, reader.feedback))
        else {
            return false;
        };
        // The renderer is gone: nothing left to read.
        let Some(shared) = store.upgrade() else {
            return false;
        };
        let store_id = shared_id(&shared);
        let (requested, state) = {
            let registry = lock(&shared);
            // Whether this frame was asked for by a snapshot read of this
            // renderer — any, not only this one: two feedback reads each
            // taking the frame the other asked for as unasked would ask in
            // turn for ever (the cross-scene cycle that never settled).
            let requested = registry.asked.is_some_and(|(latest, previous)| {
                frame
                    .checked_sub(1)
                    .is_some_and(|before| latest == before || previous == before)
            });
            let state = registry.snapshots.get(&key).map(|snapshot| {
                (
                    snapshot.holds.is_some(),
                    snapshot.results.last().copied(),
                    snapshot.inputs,
                    snapshot.steady_since,
                    snapshot.source.clone(),
                )
            });
            (requested, state)
        };
        let ask = match state {
            None => false,
            Some((false, _, _, _, source)) => layer_entry(store_id, source.id())
                .is_some_and(|entry| entry.node.strong_count() > 0),
            Some((true, last, inputs, steady_since, source)) => {
                let now = snapshot_inputs(&source, store_id);
                let pending = inputs_pending(&source, store_id);
                let fixed = last.is_some_and(|(boundary, changed)| {
                    !changed && steady_since.saturating_add(1) <= boundary
                }) && inputs == now
                    && !pending;
                // Its widget state left the tree (D31): the next boundary
                // takes it as last drawn, and the one after publishes its
                // absence, which this asks for.
                let closing = is_closing(store_id, source.id());
                // The source is gone: nothing left to run.
                now.is_some() && (closing || (feedback && !requested) || !fixed)
            }
        };
        if ask {
            let mut registry = lock(&shared);
            let entry = registry.asked.get_or_insert((frame, frame));
            if entry.0 != frame {
                *entry = (frame, entry.0);
            }
        }
        ask
    }
}

/// For a backdrop filter over a named source (`Backdrop::of`): the source's
/// flattened picture under the layer, filtered as a pane of glass's is
/// (`TextureRenderer::draw_frosted`, its chain after no blur), read past the
/// layer's box as far as the filter reaches, with the layer's map, corners
/// and opacity. Two cases are logged, once per layer, and drawn as
/// described (deferred questions D5 and D6): `Mirror` edges, read as
/// `Surrounding`; and a layer whose backdrop and content would be one group
/// (opacity below one with content, members, a filter), drawn as backdrop
/// then content, each with the layer's opacity.
fn draw_named_backdrop<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    let Some((list, backdrop)) = &picture.backdrop else {
        return;
    };
    let Some(named) = backdrop.source() else {
        return;
    };
    note_reader(node, named, renderer);
    let read = SourceRead::configured(named.clone(), backdrop.publisher(), backdrop.mapping());
    let Some(snapshot) = read.resolve(renderer, &mut node.source_read.borrow_mut()) else {
        return;
    };
    let identity = node.own.borrow().id();
    let input = snapshot.frosted_input(named.id(), identity, drawn.quality);
    // Re-entry through an immutable published texture remains invalid, even
    // though selecting the source can no longer recurse into its live node.
    let reentered = NAMED_BACKDROPS.with(|drawing| drawing.borrow().contains(&named.id()));
    if reentered {
        if !node.backdrop_logged.replace(true) {
            log::error!(
                "a backdrop filter's named source is being drawn already, through \
                 a cycle the scene does not show: not drawn"
            );
        }
        return;
    }
    let clip = drawn
        .clip
        .as_ref()
        .map_or(Some(viewport), |clip| clip.bounds().intersection(&viewport));
    let Some(clip) = clip else {
        return;
    };
    NAMED_BACKDROPS.with(|drawing| drawing.borrow_mut().push(named.id()));
    // D20/D42/D56: the same immutable whole-or-partitioned snapshot input
    // Frosted consumes, filtered once in its one canonical source lattice.
    renderer.draw_frosted_snapshot(
        &input,
        picture.content,
        clip,
        drawn.transform,
        drawn.opacity,
        crate::record::Frost {
            radius: 0.0,
            corners: drawn.corners,
            filter: list.clone(),
        },
    );
    NAMED_BACKDROPS.with(|drawing| {
        let _ = drawing.borrow_mut().pop();
    });
}

thread_local! {
    /// The named sources whose backdrops are being drawn, innermost last
    /// (`draw_named_backdrop`).
    static NAMED_BACKDROPS: RefCell<Vec<TextureCacheId>> = const { RefCell::new(Vec::new()) };
}

/// A grouped run's backdrop after the retained scene has made the D19/D20
/// temporal choice, but before P is built. Live-scene and snapshot reads
/// are captured synchronously into one immutable, unfiltered canonical B;
/// filtering remains the graph's one operation. During a nested backdrop
/// capture, the prior published F is used with its captured map epochs.
#[derive(Clone)]
enum GroupedGlassRead {
    Root,
    Named(Vec<crate::node::NamedGlassSource>),
    NamedTransparent,
    Prepared(crate::runs::PublishedGlass),
    NamedPrepared(crate::runs::PublishedGlass),
    Unavailable,
}

fn grouped_frost(
    picture: &Picture,
    list: &iced_animate::filter::FilterList,
) -> crate::record::Frost {
    crate::record::Frost {
        radius: 0.0,
        corners: picture.composite.corners,
        filter: list.clone(),
    }
}

fn grouped_backdrops(
    read: GroupedGlassRead,
    root_source: impl FnOnce() -> TextureCache,
    other_source: impl FnOnce() -> TextureCache,
) -> Option<(Vec<crate::runs::GlassBackdrop>, TextureCache)> {
    Some(match read {
        GroupedGlassRead::Root => (vec![crate::runs::GlassBackdrop::Root], root_source()),
        GroupedGlassRead::Named(named) => {
            let source = named[0].cache.clone();
            (
                named
                    .into_iter()
                    .map(crate::runs::GlassBackdrop::Named)
                    .collect(),
                source,
            )
        }
        GroupedGlassRead::NamedTransparent => (
            vec![crate::runs::GlassBackdrop::NamedTransparent],
            other_source(),
        ),
        GroupedGlassRead::Prepared(published) => (
            vec![crate::runs::GlassBackdrop::Prepared(published)],
            other_source(),
        ),
        GroupedGlassRead::NamedPrepared(published) => (
            vec![crate::runs::GlassBackdrop::NamedPrepared(published)],
            other_source(),
        ),
        GroupedGlassRead::Unavailable => return None,
    })
}

fn grouped_surface_content(picture: &Picture, surface: &Picture) -> Rectangle {
    if picture.crop.is_none()
        && !contains(picture.geometry.cache_bounds, surface.geometry.cache_bounds)
    {
        picture.content.union(&surface.geometry.cache_bounds)
    } else {
        picture.content
    }
}

fn grouped_surface_picture_planes(
    node: &Rc<Node>,
    picture: &Picture,
    drawn: &Composite,
    shown: Vec<(TextureCache, Tile)>,
    surface: &Picture,
    content: Rectangle,
    opacity: f32,
) -> (Vec<ContextPlane>, Vec<usize>) {
    let shape = painted_shape(node, picture);
    let mut planes = Vec::new();
    let mut pictures = Vec::new();
    let picture_family = crate::sampling::fresh_family();
    for (texture, tile) in shown {
        let composite = tile_composite(drawn, surface, &tile).cut(shape.clone());
        for mut plane in crate::runs::planes_of(
            &texture,
            tile.texture,
            content,
            &composite,
            composite.transform.to_matrix(),
            1.0,
        ) {
            plane.support = Some(crate::runs::FLAT_SUPPORT);
            // These are storage windows of one semantic P. Centre ownership
            // must select among all of them while C is assembled; a family
            // per tile would leave every other tile's pixels ownerless.
            plane.sample_family = picture_family;
            if plane.sample_only {
                planes.push(plane);
                continue;
            }
            plane.opacity = 1.0;
            plane.op = crate::runs::RunOp::Replace { opacity };
            pictures.push(planes.len());
            planes.push(plane);
        }
    }
    (planes, pictures)
}

fn named_transparent_grouped_read() -> GroupedGlassRead {
    crate::diagnostics::add(|local| &local.transparent_grouped_reads, 1);
    GroupedGlassRead::NamedTransparent
}

fn surface_group_reader(
    plane: &ContextPlane,
    picture: &Picture,
    drawn: &Composite,
) -> ContextPlane {
    let mut reader = ContextPlane::new(
        plane.cache.clone(),
        picture.geometry.cache_bounds,
        picture.content,
        drawn.transform.to_matrix(),
    );
    reader.shape = Some(picture.content);
    reader.corners = picture.composite.corners;
    reader.clip.clone_from(&drawn.clip);
    reader.support = Some(crate::runs::FLAT_SUPPORT);
    reader.sample_family = crate::sampling::fresh_family();
    reader
}

fn empty_group_reader(reader: &mut ContextPlane) {
    let empty = Rectangle::new(Point::ORIGIN, Size::ZERO);
    reader.bounds = empty;
    reader.content = empty;
    reader.shape = Some(empty);
    reader.sample_family = 0;
}

/// Emits a tiled picture-only surface as one logical glass operation. Tile
/// boundaries select storage windows only; group opacity and the Reader are
/// folded once at the shared painting position.
fn draw_grouped_surface_tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    read: GroupedGlassRead,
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
    let content = grouped_surface_content(picture, &surface);
    let Some((backdrops, source)) = grouped_backdrops(
        read,
        || {
            shown
                .first()
                .map_or_else(|| node.surface(), |(cache, _)| cache.clone())
        },
        || node.surface(),
    ) else {
        draw_surface_tiles(node, picture, renderer, drawn, viewport);
        return;
    };
    let Some((list, effect)) = &picture.backdrop else {
        draw_surface_tiles(node, picture, renderer, drawn, viewport);
        return;
    };
    let identity = node.surface();
    let opacity = picture.composite.opacity.clamp(0.0, 1.0);
    let frost = grouped_frost(picture, list);
    let (mut planes, pictures) =
        grouped_surface_picture_planes(node, picture, drawn, shown, &surface, content, opacity);
    // `pictures` are the visible semantic P roles that receive a glass
    // payload. C additionally needs every storage-only witness retained by
    // `planes_of`: they own source texels even though they paint no role.
    let source_pictures: Vec<_> = (0..planes.len()).collect();
    let post_filter = context_group_filter(picture, renderer, &planes, &pictures, &source_pictures);
    let backdrop = backdrops[0].clone();
    let authored_scope = authored_scope(node, &backdrops[0]);
    let mut owns_reader = true;
    let mut reader_template = None;
    for &index in &pictures {
        let plane = &mut planes[index];
        let mut reader = surface_group_reader(plane, picture, drawn);
        if owns_reader {
            reader_template = Some(reader.clone());
        }
        // P storage windows may be culled independently by a later target
        // recording. The semantic Reader is emitted separately below, so
        // no physical P tile owns the only surviving backdrop geometry.
        empty_group_reader(&mut reader);
        owns_reader = false;
        plane.glass = Some(crate::runs::GlassPlane {
            identity: identity.id(),
            root: identity.id(),
            authored_scope,
            backdrop: backdrop.clone(),
            reader: Box::new(reader),
            source: source.clone(),
            picture: Some(plane.cache.clone()),
            post_filter: post_filter.clone(),
            picture_version: node.picture_version(),
            publication: node.glass_publication.borrow().clone(),
            frost: frost.clone(),
            mirror: effect.edge() == crate::effect::BackdropEdge::Mirror,
            filtered: None,
        });
    }
    if let Some(reader) = reader_template {
        for backdrop in backdrops {
            let source = match &backdrop {
                crate::runs::GlassBackdrop::Named(named) => named.cache.clone(),
                crate::runs::GlassBackdrop::NamedTransparent
                | crate::runs::GlassBackdrop::Prepared(_)
                | crate::runs::GlassBackdrop::NamedPrepared(_)
                | crate::runs::GlassBackdrop::Root => source.clone(),
            };
            let mut outer = reader.clone();
            outer.op = crate::runs::RunOp::Replace { opacity };
            outer.opacity = 1.0;
            outer.glass = Some(crate::runs::GlassPlane {
                identity: identity.id(),
                root: identity.id(),
                authored_scope,
                backdrop,
                reader: Box::new(reader.clone()),
                source,
                picture: None,
                post_filter: post_filter.clone(),
                picture_version: node.picture_version(),
                publication: node.glass_publication.borrow().clone(),
                frost: frost.clone(),
                mirror: effect.edge() == crate::effect::BackdropEdge::Mirror,
                filtered: None,
            });
            planes.push(outer);
        }
    }
    renderer.draw_context(&planes, viewport);
}

#[allow(clippy::too_many_lines)]
fn prepare_grouped_glass_read<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<&Composite>,
) -> GroupedGlassRead {
    let Some((_, backdrop)) = &picture.backdrop else {
        return GroupedGlassRead::Unavailable;
    };
    let Some(named) = backdrop.source() else {
        // A capture of the completed frame must sample the Root pane as it
        // was drawn. Re-filtering the current destination would turn each
        // snapshot part's storage boundary into an edge of its backdrop.
        if CAPTURING.with(Cell::get) > 0
            && let Some(published) = node
                .glass_publication
                .borrow()
                .as_ref()
                .and_then(crate::runs::GlassPublication::snapshot)
        {
            return GroupedGlassRead::Prepared(published);
        }
        return GroupedGlassRead::Root;
    };
    if CAPTURING.with(Cell::get) > 0 {
        return node
            .glass_publication
            .borrow()
            .as_ref()
            .and_then(crate::runs::GlassPublication::snapshot)
            .map_or_else(
                named_transparent_grouped_read,
                GroupedGlassRead::NamedPrepared,
            );
    }
    let Some(drawn) = drawn else {
        return named_transparent_grouped_read();
    };

    note_reader(node, named, renderer);
    let read = SourceRead::configured(named.clone(), backdrop.publisher(), backdrop.mapping());
    let Some(snapshot) = read.resolve(renderer, &mut node.source_read.borrow_mut()) else {
        // D19: the first/closed-source read has transparent B, but remains a
        // logical glass operation so Reader Replace and post-C semantics are
        // preserved. It never falls through to an ordinary P draw.
        return named_transparent_grouped_read();
    };
    if PLANNING.with(Cell::get) {
        return named_transparent_grouped_read();
    }
    let input = snapshot.frosted_input(named.id(), node.own.borrow().id(), drawn.quality);
    renderer
        .resolve_frosted_snapshot_sources(&input, picture.content, drawn.transform)
        .filter(|sources| !sources.is_empty())
        .map_or_else(named_transparent_grouped_read, GroupedGlassRead::Named)
}

/// Draws a grouped layer's picture-only surface through the composition-run
/// glass protocol. The retained scene performs named-source temporal
/// selection here, exactly where the old standalone path does it; the
/// renderer only resolves the selected cache's canonical placement.
#[allow(clippy::too_many_arguments)]
fn draw_grouped_backdrop<R: SnapshotRenderer>(
    node: &Rc<Node>,
    read: GroupedGlassRead,
    picture: &Picture,
    renderer: &mut R,
    surface: &TextureCache,
    surface_bounds: Rectangle,
    surface_content: Rectangle,
    viewport: Rectangle,
    composite: &Composite,
    post_filter: Option<&crate::record::GroupedGlassFilter>,
    reader_is_outer_content: bool,
) {
    let ordinary = |renderer: &mut R| {
        renderer.draw_cached_in_viewport(
            surface,
            surface_bounds,
            surface_content,
            viewport,
            composite.clone(),
        );
    };
    let Some((list, effect)) = &picture.backdrop else {
        ordinary(renderer);
        return;
    };
    let frost = crate::record::Frost {
        radius: 0.0,
        corners: composite.corners,
        filter: list.clone(),
    };
    let call = |renderer: &mut R, mut backdrops: Vec<crate::runs::GlassBackdrop>| {
        let backdrop = backdrops.remove(0);
        let scope = authored_scope(node, &backdrop);
        let mut input = crate::record::GroupedGlassInput::new(
            node.glass_publication
                .borrow()
                .clone()
                .expect("a backdrop pane has a publication slot"),
            node.picture_version(),
            backdrop,
        )
        .in_authored_scope(scope)
        .with_backdrops(backdrops)
        .with_reader_frame(reader_is_outer_content);
        if let Some(filter) = post_filter.cloned() {
            input = input.with_post_filter(filter);
        }
        // A leaf can supply its own texture as P. Keep its authored glass
        // identity stable if it later acquires members or switches to tiles.
        renderer.draw_grouped_glass(
            node.surface_peek().id(),
            input,
            surface,
            surface_bounds,
            surface_content,
            picture.content,
            viewport,
            composite.clone(),
            frost.clone(),
            effect.edge() == crate::effect::BackdropEdge::Mirror,
        )
    };
    if PLANNING.with(Cell::get) {
        ordinary(renderer);
        return;
    }
    match read {
        GroupedGlassRead::Root => {
            *node.backdrop_history.borrow_mut() = None;
            if !call(renderer, vec![crate::runs::GlassBackdrop::Root]) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::Named(named) => {
            let backdrops = named
                .into_iter()
                .map(crate::runs::GlassBackdrop::Named)
                .collect();
            if !call(renderer, backdrops) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::NamedTransparent => {
            if !call(renderer, vec![crate::runs::GlassBackdrop::NamedTransparent]) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::Prepared(published) => {
            if !call(
                renderer,
                vec![crate::runs::GlassBackdrop::Prepared(published)],
            ) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::NamedPrepared(published) => {
            if !call(
                renderer,
                vec![crate::runs::GlassBackdrop::NamedPrepared(published)],
            ) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::Unavailable => ordinary(renderer),
    }
}

/// Draws a pane's filtered backdrop (`prepare_backdrop`) under `drawn`, its
/// composite: its corners cut it. Minified, it is reduced first (as a
/// filtered picture is, `filtered_mip`), never read at full resolution,
/// which aliases.
fn draw_backdrop<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    let Some((texture, bounds)) = node.backdrop_drawn.borrow().clone() else {
        return;
    };
    // The backdrop shows over the border box (CSS), exactly: its texture
    // covers the box in whole texels (`prepare_backdrop`), a part of a texel
    // past a box edge that does not fall on one, so it is cut to the box as
    // a pane of glass is (`Composite::cut_to_content`) — never shown over
    // the rest of that texel (D28: glass and this grid were up to 113 steps
    // apart at a scale of 1.25).
    let drawn = &drawn.clone().cut_to_content();
    let content = picture.content;
    let scale = picture.geometry.texture_scale;
    let size = Size::new(
        (bounds.width * scale).round().max(1.0) as u32,
        (bounds.height * scale).round().max(1.0) as u32,
    );
    let stamp = node.backdrop_stamp.get().unwrap_or(0);
    match filtered_mip(
        &node.backdrop_mip,
        renderer,
        drawn,
        &texture,
        bounds,
        scale,
        size,
        stamp,
    ) {
        Some((reduced_texture, level_scale, reduced)) => {
            crate::diagnostics::local(|local| {
                local.backdrop_reduction.set(Some(reduced_texture.id()));
            });
            let covered = Rectangle {
                width: reduced.width as f32 / level_scale,
                height: reduced.height as f32 / level_scale,
                ..bounds
            };
            renderer.draw_cached_in_viewport(
                &reduced_texture,
                covered,
                content,
                viewport,
                drawn
                    .clone()
                    .owned(Some((everything(covered), covered, level_scale))),
            );
        }
        None => {
            renderer.draw_cached_in_viewport(&texture, bounds, content, viewport, drawn.clone());
        }
    }
}

/// Whether `node`'s own plane, drawn as `drawn` within `viewport`, needs a
/// level of detail past [`EXACT_LEVELS`] anywhere it shows: the tiles
/// [`visible_tiles`] would show it in, chosen as it chooses them. There one
/// texture's level would be the exact area average of all of its texels
/// ([`mip`]), while a tile's is assembled from areas drawn
/// [`SUPERSAMPLED_LEVELS`] finer than itself ([`area_level`], so that a
/// tile's work stays bounded): two approximations of one area average, a
/// few levels apart. Such a layer is drawn in tiles whether or not one
/// texture holds it, so that one texture is only ever read at levels where
/// it and its tiles show the same pixels, as a minified group is drawn in
/// surface tiles ([`surface_minified`]); `tests/overflow_cut.rs`,
/// `a_layer_minifies_alike_past_level_four`.
fn minified_past_exact<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    drawn: &Composite,
    viewport: Rectangle,
) -> bool {
    // Cheaply first: no visible point minified past it (the coarsest level
    // any needs bounds every tile's), as for nearly every layer drawn.
    let scale = picture.geometry.texture_scale.max(f32::MIN_POSITIVE);
    let Some(visible) = visible_local(picture, drawn, viewport)
        .and_then(|local| local.intersection(&picture.geometry.cache_bounds))
    else {
        return false;
    };
    let map = drawn.transform.flatten();
    if coarsest_needed(map, visible, scale, device_scale(renderer)) <= EXACT_LEVELS {
        return false;
    }
    visible_tiles(
        &addressed(node, picture),
        drawn,
        viewport,
        device_scale(renderer),
    )
    .iter()
    .any(|tile| tile.key.0 > EXACT_LEVELS)
}

/// Whether the latest plan drew `node`'s own plane minified past
/// [`EXACT_LEVELS`] ([`minified_past_exact`]): it is then recorded in tiles
/// whether or not one texture holds it (`Cached::prepare`).
pub(crate) fn tiled_past_exact(node: &Node) -> bool {
    node.past_exact.get() == PLAN.with(Cell::get)
}

/// While planning: notes that `node`'s own plane, drawn as `drawn`, is
/// minified past [`EXACT_LEVELS`] in this plan, and asks for the node to be
/// reached when that changes what it is recorded as — one texture to tiles,
/// or back once no draw of the plan needs it (a layer one texture holds is
/// tiled for no other reason).
fn note_past_exact<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    if directly_reads(node, renderer) {
        return;
    }
    if !PLANNING.with(Cell::get) {
        return;
    }
    let plan = PLAN.with(Cell::get);
    if node.past_exact.get() == plan {
        return;
    }
    if minified_past_exact(node, picture, renderer, drawn, viewport) {
        node.past_exact.set(plan);
        if node.strategy.get() == Strategy::Texture {
            node.mark_pending();
        }
    } else if node.strategy.get() == Strategy::Tiled && renderer.fits(picture.geometry.physical) {
        node.mark_pending();
    }
}

/// Draws `node`'s own plane under `drawn` (its composite in the current
/// space; `None`: nothing of it shows), by its strategy.
fn draw_own_plane<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<Composite>,
    viewport: Rectangle,
) {
    let own = node.own.borrow().clone();
    if let Some(composite) = &drawn {
        note_past_exact(node, picture, &*renderer, composite, viewport);
    }
    match node.strategy.get() {
        Strategy::Texture => {
            if let Some(composite) = drawn {
                // Minified — on screen, or into a coarse tile of a group
                // surface — prefiltered, from the level its own footprint
                // there calls for, as its tiles would be were it too large
                // for one texture: never one texture read at full
                // resolution, which aliases.
                let mip = mip(node, picture, renderer, &composite, viewport);
                match mip {
                    Some((texture, scale)) => renderer.draw_cached_in_viewport(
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
                    None => renderer.draw_cached_in_viewport(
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
            // Live, members or not: its list keeps its place among the
            // composites (no empty layer reaches the backend: see
            // `renderer::Opening`).
            if !draw_live(node, picture, renderer, drawn.as_ref(), viewport) {
                // Not expressible by iced here (turned, or clipped by a
                // polygon): the list recorded into the texture instead.
                if record_list(node, picture, renderer)
                    && let Some(composite) = drawn
                {
                    renderer.draw_cached_in_viewport(
                        &own,
                        picture.geometry.cache_bounds,
                        picture.content,
                        viewport,
                        composite,
                    );
                }
            }
        }
        Strategy::Tiled => {
            if let Some(mut composite) = drawn {
                let shown = tiles(node, picture, renderer, &composite, viewport);
                let grid = addressed(node, picture);
                composite.snapshot = reader_tile_sampling(&grid, renderer, &shown);
                if composite.snapshot.is_some() {
                    composite.sample_family = crate::sampling::fresh_family();
                }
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
}

/// Draws `node`'s members: `carried` is from the node's own layout space to
/// the current space (`None` for the identity), `perspective` the node's,
/// `clip` the clips around the node in the current space.
pub(crate) fn render_members<R: SnapshotRenderer>(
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
fn draw_live<R: SnapshotRenderer>(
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

/// The whole-texel offset of `window` from `origin` on the texel grid of
/// `scale` texels per unit from `origin`, when `window` lies on that grid
/// (D44 R1'). Both were placed on it in `f64` and narrowed to `f32`, so each
/// is within a few of its `f32` ulps of the grid: 4 of them (scaled to
/// texels) is the slack. `None` off the grid (`Mirror`'s pane box, say) or
/// where `f32` no longer tells texels apart (past `2^22` texels).
fn grid_offset(origin: Point, window: Point, scale: f32) -> Option<(i32, i32)> {
    let axis = |origin: f32, window: f32| -> Option<i32> {
        let texels = (f64::from(window) - f64::from(origin)) * f64::from(scale);
        let whole = texels.round();
        let ulps = 4.0 * (f64::from(window.abs()) + f64::from(origin.abs())) * f64::from(scale)
            / f64::from(1_u32 << 24);
        let slack = ulps.max(1.0 / f64::from(1_u32 << 20));
        ((texels - whole).abs() <= slack && whole.abs() < f64::from(1_u32 << 22) && ulps < 0.125)
            .then_some(whole as i32)
    };
    Some((axis(origin.x, window.x)?, axis(origin.y, window.y)?))
}

/// Records `cache` (`size` texels at `scale` per unit) as the window from
/// texel `grid` of a logical render target whose texel grid starts at
/// `origin` in the drawing's space: through `record_in_grid`, with the
/// target's own translation `-origin`, the same for every window of it. So
/// no window computes a position another would not, and the windows of one
/// target, however it is partitioned, hold its texels (D44 R1', the
/// revision's P1). Inside `f` coordinates are the drawing's own.
///
/// `placed`: where the owner composites the target this frame, from the
/// drawing's space to the window's logical pixels ([`owner_placement`]):
/// what a reader inside is placed by (P2). `None`: through where the
/// texture was last composited.
#[allow(clippy::too_many_arguments)]
fn record_window<R: SnapshotRenderer>(
    renderer: &mut R,
    cache: &TextureCache,
    size: Size<u32>,
    scale: f32,
    origin: Point,
    grid: (i32, i32),
    placed: Option<Homography>,
    f: impl FnOnce(&mut R),
) -> Record {
    let to_target = Vector::new(-origin.x, -origin.y);
    // From the target's grid (the drawing's space less `origin`) on.
    let placed = placed.map(|placed| {
        placed
            * Homography::from(iced_animate::transform::Affine::with_translation(
                Vector::new(origin.x, origin.y),
            ))
    });
    placing(cache, placed, || {
        renderer.record_in_grid(cache, size, scale, grid, |r| {
            r.with_translation(to_target, f);
        })
    })
}

/// [`record_window`] for the window whose first texel's corner is `window`
/// (in the drawing's space), found on the target's grid by
/// [`grid_offset`]. Off that grid it is no window of the target: recorded
/// from its own corner, a texture of its own (and placed alike).
#[allow(clippy::too_many_arguments)]
fn record_at<R: SnapshotRenderer>(
    renderer: &mut R,
    cache: &TextureCache,
    size: Size<u32>,
    scale: f32,
    origin: Point,
    window: Point,
    placed: Option<Homography>,
    f: impl FnOnce(&mut R),
) -> Record {
    if let Some(grid) = grid_offset(origin, window, scale) {
        return record_window(renderer, cache, size, scale, origin, grid, placed, f);
    }
    let placed = placed.map(|placed| {
        placed
            * Homography::from(iced_animate::transform::Affine::with_translation(
                Vector::new(window.x, window.y),
            ))
    });
    placing(cache, placed, || {
        renderer.record(cache, size, scale, |r| {
            r.with_translation(Vector::new(-window.x, -window.y), f);
        })
    })
}

/// The very same grid choice `record_at` made. Allocation is an integer
/// window of this grid; an off-grid recording owns its own origin.
fn recorded_grid(origin: Point, window: Point, scale: f32) -> crate::sampling::SourceGrid {
    match grid_offset(origin, window, scale) {
        Some(offset) => crate::sampling::SourceGrid {
            origin,
            scale,
            offset,
            frame: None,
        },
        None => crate::sampling::SourceGrid {
            origin: window,
            scale,
            offset: (0, 0),
            frame: None,
        },
    }
}

/// Records a node's list into its own texture, if it is stale. Returns
/// whether there is a texture to show.
fn record_list<R: SnapshotRenderer>(node: &Node, picture: &Picture, renderer: &mut R) -> bool {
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
    let record = node.record_own(
        renderer,
        &own,
        geometry.physical,
        geometry.texture_scale,
        Vector::ZERO,
        |r| {
            r.with_translation(origin, |r| {
                let _ = r.replay(&list);
            });
        },
    );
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
pub(crate) fn release_dropped<R: SnapshotRenderer>(node: &Rc<Node>, renderer: &mut R) {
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
    visible_within(composite, viewport, picture.geometry.cache_bounds)
}

/// What of `content` (in the layout space `composite` maps from) shows
/// within `viewport` and the composite's clip: as [`visible_local`], within
/// any rectangle.
fn visible_within(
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

thread_local! {
    /// While a surface tile's members are planned: the device pixels per
    /// unit they will be recorded at (the tile's texels per unit), which the
    /// renderer, not recording, does not say.
    static PLAN_SCALE: Cell<Option<f32>> = const { Cell::new(None) };
}

/// Device pixels per unit of the renderer's current space: what a texel of
/// a layer has to match to show every detail.
fn device_scale<R: SnapshotRenderer>(renderer: &R) -> f32 {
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
/// corners and centre) and the layer stays within its [`tile_budget`] — the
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
    let side = tile_side(picture) / scale;
    let Some(visible) = visible_local(picture, composite, viewport)
        .and_then(|local| local.expand(side).intersection(&content))
    else {
        return Vec::new();
    };
    let (columns, rows) = grid(picture);
    let map = composite.transform.flatten();
    let budget = tile_budget(picture);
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
        // A visible tile whose local bounding rectangle reaches the eye
        // plane includes unbounded magnification. Dropping such corners
        // measures only its minified part and can erase the whole source.
        let Some(stretch) = points.into_iter().try_fold(0.0_f32, |largest, point| {
            Some(largest.max(stretch_at(map, point)?))
        }) else {
            return 0;
        };
        let stretch = stretch * device_scale;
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
            if count - 1 + children.len() <= budget {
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
    /// The drawing renderer's scale factor then: device pixels per logical
    /// pixel, for a layer drawn straight to the device (`to_root`).
    device_scale: f32,
}

/// From `entry`'s layout space to the window's logical pixels, where the
/// frame that noted it drew it: a snapshot's placement (D19), which a scale
/// change since does not move. Drawn straight to the device, its map is in
/// that frame's device pixels; drawn inside a recording, `resolve` carries
/// it through the recording's placement, which the store keeps in logical
/// pixels already.
fn to_root<R: SnapshotRenderer>(renderer: &R, entry: &TiledSource) -> Option<Homography> {
    use iced_animate::transform::Affine;
    if entry.space.is_none() {
        let scale = entry.device_scale.max(f32::MIN_POSITIVE);
        return Some(
            Homography::from(Affine::with_scale(1.0 / scale, 1.0 / scale)) * entry.to_device,
        );
    }
    resolve(renderer, entry.to_device, entry.space)
}

/// What the glass registries are keyed by: the drawing renderer's store
/// (`SnapshotStore::id`, never reused) and the layer's own texture. One
/// cache drawn by several windows' renderers is noted once per renderer,
/// each where that renderer drew it, so none reads another's noting or
/// forgets it (D27); a reader's own placement is never kept here (each read
/// carries it, D21 v2 §5).
type Noted = (usize, TextureCacheId);

thread_local! {
    /// The tiled layers drawn lately, by drawing store and own texture
    /// (`Noted`): what panes of glass over them read.
    static TILED: RefCell<std::collections::HashMap<Noted, TiledSource>> =
        RefCell::new(std::collections::HashMap::new());
}

thread_local! {
    /// The layers with members drawn lately, by drawing store and own
    /// texture (`Noted`): glass over one reads its flattened picture.
    static FLAT: RefCell<std::collections::HashMap<Noted, TiledSource>> =
        RefCell::new(std::collections::HashMap::new());
}

/// The stores (`SnapshotStore::id`, never reused) dropped: what their
/// renderers noted is let go of at the next boundary
/// (`forget_dropped_stores`). A renderer without a store of its own
/// (`TextureRenderer::frames_of`'s default, 0) is never in it.
static DROPPED_STORES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn dropped_stores() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    DROPPED_STORES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Lets go of every noting on this thread of a renderer whose store was
/// dropped (D27): a renderer created later has another identity, and a
/// dropped one's notings would otherwise stand for a source drawn
/// "elsewhere" as long as its layers live.
fn forget_dropped_stores() {
    let dropped = dropped_stores().clone();
    if dropped.is_empty() {
        return;
    }
    let alive = |store: &usize| !dropped.contains(store);
    TILED.with(|registry| registry.borrow_mut().retain(|(store, _), _| alive(store)));
    FLAT.with(|registry| registry.borrow_mut().retain(|(store, _), _| alive(store)));
    LAYERS.with(|registry| registry.borrow_mut().retain(|(store, _), _| alive(store)));
    CONTEXTS.with(|registry| registry.borrow_mut().retain(|(store, _), _| alive(store)));
    TEXTURE_SOURCES.with(|registry| registry.borrow_mut().retain(|(store, _), _| alive(store)));
    for store in dropped {
        release_closing(store);
    }
}

thread_local! {
    /// Every layer drawn lately, by its own texture, with where it was
    /// drawn: what a backdrop filter over a named source
    /// (`Backdrop::of`) renders into the pane's grid (`capture_named`).
    /// Keyed by the drawing renderer's store too (`Noted`): every renderer
    /// takes and reads only what it drew itself — another window's source
    /// lies in that window's pixels, which no reader may take for its own
    /// (D21 review Q10).
    static LAYERS: RefCell<std::collections::HashMap<Noted, TiledSource>> =
        RefCell::new(std::collections::HashMap::new());
}

thread_local! {
    /// Snapshot sources whose widget state left the tree since their
    /// store's last boundary (D31), by drawing store and own texture
    /// (`Noted`): each node kept, and nothing else, until that store's next
    /// boundary has taken it as the frame before completed it. Absence is
    /// then published one boundary later, as any other change of the
    /// source is: frame N, which removed it, still reads frame N − 1's
    /// source, and frame N + 1 reads it closed. A source made anew in the
    /// same frame (a new container around it, another `Stack` slot) under
    /// the same store notes its new node in that frame's draw, after the
    /// boundary, so no boundary finds it closed: continuity goes by the
    /// source (store and texture), not by its widget state.
    static CLOSING: RefCell<std::collections::HashMap<Noted, Rc<Node>>> =
        RefCell::new(std::collections::HashMap::new());
}

/// `node`'s widget state left the tree (`State`'s drop): if a live
/// renderer's snapshot reads it (D19) and that renderer noted this node as
/// the source, the node is kept for the renderer's next boundary
/// (`CLOSING`, D31), which takes it as last drawn. Glass reading it live
/// (`TILED`, `FLAT`, and the oversized and context reads, which skip a
/// closing source) reads it as gone, as before: it is drawn no more. A
/// node no snapshot reads is not kept.
pub(crate) fn left_tree(node: &Rc<Node>) {
    let id = node.own.borrow().id();
    // The stores some live renderer of this thread reads `id` from.
    let Ok(stores) = LIVE.try_with(|live| {
        live.borrow()
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .filter_map(|registry| {
                let registry = lock(&registry);
                registry.snapshots.contains_key(&id).then_some(registry.id)
            })
            .collect::<Vec<usize>>()
    }) else {
        return;
    };
    let this = |weak: &Weak<Node>| std::ptr::eq(weak.as_ptr(), Rc::as_ptr(node));
    for store in stores {
        let key = (store, id);
        let layer = LAYERS
            .try_with(|registry| {
                registry
                    .borrow()
                    .get(&key)
                    .is_some_and(|entry| this(&entry.node))
            })
            .unwrap_or(false);
        let context = CONTEXTS
            .try_with(|registry| {
                registry
                    .borrow()
                    .get(&key)
                    .is_some_and(|context| this(&context.node))
            })
            .unwrap_or(false);
        if !layer && !context {
            continue;
        }
        let _ = TILED.try_with(|registry| {
            let mut registry = registry.borrow_mut();
            if registry.get(&key).is_some_and(|entry| this(&entry.node)) {
                let _ = registry.remove(&key);
            }
        });
        let _ = FLAT.try_with(|registry| {
            let mut registry = registry.borrow_mut();
            if registry.get(&key).is_some_and(|entry| this(&entry.node)) {
                let _ = registry.remove(&key);
            }
        });
        let _ = CLOSING.try_with(|closing| closing.borrow_mut().insert(key, Rc::clone(node)));
    }
}

/// How many sources store `store` drew are kept for its next boundary
/// (`CLOSING`, D31; `testing::closing_sources`).
pub(crate) fn closing_sources(store: usize) -> usize {
    CLOSING.with(|closing| {
        closing
            .borrow()
            .keys()
            .filter(|(noted, _)| *noted == store)
            .count()
    })
}

/// Whether the source store `store` drew into `id` left the tree since
/// that store's last boundary (`CLOSING`, D31).
fn is_closing(store: usize, id: TextureCacheId) -> bool {
    CLOSING.with(|closing| closing.borrow().contains_key(&(store, id)))
}

/// After store `store`'s boundary: the sources that left the tree before it
/// were taken as last drawn, and are let go of (D31). Dropped outside the
/// registry's borrow.
fn release_closing(store: usize) {
    release_closing_matching(|(noted, _), _| *noted == store);
}

/// An explicit frame can freeze feedback before iced reconciles the tree.
/// Its draw reset may release nodes last drawn before that freeze: the
/// snapshots already own their completed pixels. A node drawn this frame
/// still belongs to the next boundary, even if the caller resets again.
pub(crate) fn release_late_closing(store: usize, frame: u64) {
    release_closing_matching(|key, node| {
        if key.0 != store {
            return false;
        }
        let layer_frame = LAYERS.with(|layers| {
            layers
                .borrow()
                .get(key)
                .filter(|entry| std::ptr::eq(entry.node.as_ptr(), Rc::as_ptr(node)))
                .map(|entry| entry.frame)
        });
        let parts = node.context_parts.borrow();
        (layer_frame.is_some() || !parts.is_empty())
            && layer_frame != Some(frame)
            && parts.iter().all(|part| part.frame != frame)
    });
}

fn release_closing_matching(matches: impl Fn(&Noted, &Rc<Node>) -> bool) {
    let released: Vec<Rc<Node>> = CLOSING.with(|closing| {
        let mut closing = closing.borrow_mut();
        let keys: Vec<Noted> = closing
            .iter()
            .filter_map(|(key, node)| matches(key, node).then_some(*key))
            .collect();
        keys.into_iter()
            .filter_map(|key| closing.remove(&key))
            .collect()
    });
    drop(released);
}

/// Notes `node`, drawn under `map` (from its layout space to the current
/// space) now, as what glass over it reads: a tiled layer through its tiles
/// (`draw_frosted_tiled`), one with members through its flattened picture
/// (`flatten_for_glass`); and forgets what no longer holds.
#[allow(clippy::too_many_arguments)] // where and how it was drawn
fn note_for_glass<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    map: Matrix3d,
    own: &TextureCache,
    members: &[Rc<Node>],
    keeps: bool,
    in_chunks: bool,
) {
    // A snapshot can replay this layer before its own snapshot is taken
    // at the same boundary. Its recording has no window placement.
    if !crate::record::placing() {
        return;
    }
    node.drawn_by.set(renderer.frames_of());
    let scale = renderer.scale_factor();
    let to_device = in_own_pixels(
        renderer,
        Homography::from(
            iced_animate::transform::Affine::with_scale(scale, scale)
                * iced_animate::transform::Affine::from(renderer.transformation()),
        ) * map.flatten(),
    );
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
        device_scale: scale,
    };
    // Drawn straight to the device and, the same frame, inside a recording
    // too (into a surface around it, say): the device's noting stands. Its
    // map is the same placement reached two ways, which round differently,
    // and a pane's inputs are stamped with it: whichever came last would
    // otherwise decide, and a frame that recorded the surface again would
    // record the pane's inputs again (seed 79).
    let key = (renderer.frames_of(), own.id());
    let insert = |registry: &mut std::collections::HashMap<Noted, TiledSource>| {
        let direct = registry
            .get(&key)
            .is_some_and(|noted| noted.frame == frame && noted.space.is_none());
        if !(direct && space.is_some()) {
            let _ = registry.insert(key, source());
        }
    };
    // Read part by part as a tiled layer is when its flattened picture is
    // too large for one texture: glass then sees its members' overflow.
    // So is a filtered plane drawn in chunks (`in_chunks`): glass reads its
    // parts through the layer's filter (`draw_frosted_tiled`).
    let in_parts = tiled
        || in_chunks
        || (!members.is_empty() && !keeps && !flat_surface_fits(node, picture, renderer, keeps));
    TILED.with(|registry| {
        let mut registry = registry.borrow_mut();
        if in_parts {
            insert(&mut registry);
        } else {
            let _ = registry.remove(&key);
        }
    });
    FLAT.with(|registry| {
        let mut registry = registry.borrow_mut();
        if in_parts || members.is_empty() {
            let _ = registry.remove(&key);
        } else {
            insert(&mut registry);
        }
    });
    LAYERS.with(|registry| insert(&mut registry.borrow_mut()));
}

/// The layer drawn into `id` by the renderer of store `store` (`Noted`).
fn layer_entry(store: usize, id: TextureCacheId) -> Option<TiledSource> {
    LAYERS.with(|registry| registry.borrow().get(&(store, id)).cloned())
}

/// The layer drawn into `id` by the reader's renderer (store `store`, the
/// reader's `Node::drawn_by`): never another renderer's, whatever order
/// the registry holds them in (D21 review Q7).
fn reader_layer(store: usize, id: TextureCacheId) -> Option<TiledSource> {
    layer_entry(store, id)
}

/// Whether a renderer other than store `store`'s drew a live layer, or a
/// context, into `id`: a source of another window.
fn drawn_elsewhere(store: usize, id: TextureCacheId) -> bool {
    let layer = LAYERS.with(|registry| {
        registry.borrow().iter().any(|((other, key), entry)| {
            *key == id && *other != store && entry.node.strong_count() > 0
        })
    });
    layer
        || CONTEXTS.with(|contexts| {
            contexts.borrow().iter().any(|((other, key), context)| {
                *key == id && *other != store && context.node.strong_count() > 0
            })
        })
}

/// How many notings of what store `store` drew stand on this thread
/// (`testing::glass_registrations`, D27).
pub(crate) fn glass_registrations(store: usize) -> usize {
    fn count<V>(registry: &std::collections::HashMap<Noted, V>, store: usize) -> usize {
        registry.keys().filter(|(noted, _)| *noted == store).count()
    }
    TILED.with(|registry| count(&registry.borrow(), store))
        + FLAT.with(|registry| count(&registry.borrow(), store))
        + LAYERS.with(|registry| count(&registry.borrow(), store))
        + CONTEXTS.with(|registry| count(&registry.borrow(), store))
        + TEXTURE_SOURCES.with(|registry| count(&registry.borrow(), store))
}

/// Forgets `own` as a source of glass drawn by store `store`: that renderer
/// drew it nowhere this frame. Another renderer's notings of it stand
/// (D27).
fn forget_for_glass(own: &TextureCache, store: usize) {
    if !crate::record::placing() {
        return;
    }
    let key = (store, own.id());
    TILED.with(|registry| {
        let _ = registry.borrow_mut().remove(&key);
    });
    LAYERS.with(|registry| {
        let _ = registry.borrow_mut().remove(&key);
    });
    FLAT.with(|registry| {
        let _ = registry.borrow_mut().remove(&key);
    });
}

/// Forgets the context `node` established, if it did, as store `store`'s
/// renderer drew it: drawn now as anything but a context's root (flat, a
/// plane of another context, not at all), its old planes are no longer what
/// glass over it reads or what the pointer hits. Another renderer's context
/// of the same cache stands (D27).
fn forget_context(node: &Node, store: usize) {
    if !crate::record::placing() {
        return;
    }
    node.context_parts.borrow_mut().clear();
    if node.context.borrow_mut().take().is_some() {
        *node.captures.borrow_mut() = crate::pointer::Captures::default();
        let own = node.own.borrow().id();
        CONTEXTS.with(|contexts| {
            let _ = contexts.borrow_mut().remove(&(store, own));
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
    /// Device texels per logical unit of the target this completed part was
    /// drawn into. A later reader boundary may already have adopted another
    /// window scale; the immutable source still belongs to this one.
    scale: f32,
    to_device: Homography,
    space: Option<(TextureCacheId, Size<u32>)>,
    surface: TextureCache,
    stamp: Option<(u64, u64)>,
}

thread_local! {
    /// The contexts drawn lately, by drawing store and their root's own
    /// texture (`Noted`).
    static CONTEXTS: RefCell<std::collections::HashMap<Noted, ContextSource>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Glass over a context's root: its whole picture, the planes drawn into
/// its surface over the device pixels they cover, one texel per pixel, and
/// noted placed there. `false` if `source` is no context root.
#[allow(clippy::too_many_lines)] // one read, top to bottom
fn flatten_context_for_glass<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    pane: Rectangle,
    frost: &crate::record::Frost,
) -> bool {
    let store = renderer.frames_of();
    let context = CONTEXTS.with(|contexts| {
        let mut contexts = contexts.borrow_mut();
        contexts.retain(|_, context| context.node.strong_count() > 0);
        contexts.get(&(store, source.id())).cloned()
    });
    // Left the tree, kept only for the boundary (D31): read as gone.
    let context = context.filter(|_| !is_closing(store, source.id()));
    let Some(context) = context else {
        // Only another renderer's (another window's): not this one's to
        // read. Drawn here too, as anything but a context, it is read as
        // that (D27).
        if layer_entry(store, source.id()).is_none() && drawn_elsewhere(store, source.id()) {
            note_foreign(store, source.id());
            return true;
        }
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
        // The chain's reach, and a texel for the bilinear read.
        let gutter = crate::effect::FrostPlan::resolve(frost, scale)
            .map_or(0.0, |plan| (plan.reach() + 1) as f32 / scale);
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
                    plane.carry(shift);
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
fn context_pieces<R: SnapshotRenderer>(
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
                plane.carry(map);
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
fn resolve<R: SnapshotRenderer>(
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

/// The map from the layout space of the layer `flat` notes to the
/// renderer's current space, as the layer was drawn: where a picture of it
/// built for a pane of glass is placed (`note_placed`).
fn glass_placement<R: SnapshotRenderer>(renderer: &R, flat: &TiledSource) -> Option<Transform> {
    let device_scale = renderer.scale_factor();
    let current = iced_animate::transform::Affine::with_scale(device_scale, device_scale)
        * iced_animate::transform::Affine::from(renderer.transformation());
    let back = current.inverse()?;
    let to_device = resolve(renderer, flat.to_device, flat.space)?;
    Some(Transform::from(matrix_of_homography(
        Homography::from(back) * to_device,
    )))
}

/// Before a pane of glass reads `source`: if it is a layer with members
/// whose flattened picture no glass asked for before, the picture is built
/// now and noted, placed as the layer is — so the pane reads the members
/// on its first frame, not on the frame after its first read registered
/// the demand (which, in an idle interface, may never come).
pub(crate) fn flatten_for_glass<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    viewport: Rectangle,
    frost: &crate::record::Frost,
) {
    if flatten_context_for_glass(renderer, source, viewport, frost) {
        return;
    }
    let store = renderer.frames_of();
    // Drawn through its filter, with or without members: glass reads its
    // filtered picture, which a minified layer neither keeps nor places
    // (it composites only the picture's reduced level): made again if it
    // was let go, and placed as the layer composites it (D88).
    if let Some(layer) = layer_entry(store, source.id())
        && let Some(node) = layer.node.upgrade()
        && node.flattened_filtered.get()
    {
        node.forget_evicted(renderer, false);
        if let Some(placed) = glass_placement(renderer, &layer) {
            refilter_for_glass(&node, renderer, placed);
        }
        return;
    }
    let flat = FLAT.with(|flat| {
        let mut flat = flat.borrow_mut();
        flat.retain(|_, entry| entry.node.strong_count() > 0);
        flat.get(&(store, source.id())).cloned()
    });
    let Some(flat) = flat else {
        // Only another renderer's layer (another window's): not this one's
        // to build (D27).
        if layer_entry(store, source.id()).is_none() && drawn_elsewhere(store, source.id()) {
            note_foreign(store, source.id());
        }
        return;
    };
    let Some(node) = flat.node.upgrade() else {
        return;
    };
    node.forget_evicted(renderer, false);
    // Drawn through its filter: glass reads the filtered picture, noted
    // where it was drawn (`draw_filtered`) — never the unfiltered one built
    // here, which would also take the place of that note.
    if node.flattened_filtered.get() {
        return;
    }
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
    let Some(placed) = glass_placement(renderer, &flat) else {
        return;
    };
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
pub(crate) fn derived_held<R: SnapshotRenderer>(
    renderer: &R,
    id: TextureCacheId,
) -> (usize, usize) {
    let key = (renderer.frames_of(), id);
    let Some(node) = TILED.with(|tiled| tiled.borrow().get(&key).and_then(|s| s.node.upgrade()))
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

/// A pane of glass over a layer in one texture whose derivative — the
/// layer grown by the chain's reach (D13) — is larger than one texture:
/// read in cells, as a tiled layer is (`draw_frosted_tiled`), which cover
/// the same grown extent and agree with the derivative of the whole. A
/// texture no layer drew (so no cells can be cut from it) is not drawn,
/// and that is logged: drawing the derivative cut to the source would
/// change the pane's edge semantics silently.
#[allow(clippy::too_many_arguments)] // `draw_frosted`'s own
pub(crate) fn draw_frosted_oversized<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    read: crate::record::OversizedSource,
    bounds: Rectangle,
    clip: Rectangle,
    transform: Transform,
    opacity: f32,
    frost: &crate::record::Frost,
) {
    let entry = LAYERS.with(|registry| {
        let mut registry = registry.borrow_mut();
        registry.retain(|_, entry| entry.node.strong_count() > 0);
        registry.get(&(renderer.frames_of(), source.id())).cloned()
    });
    // Left the tree, kept only for the boundary (D31): drawn no more, so
    // nothing to read live.
    if entry.is_some() && is_closing(renderer.frames_of(), source.id()) {
        return;
    }
    // Another renderer's layer (another window's): not this one's to read.
    if entry.is_none() && drawn_elsewhere(renderer.frames_of(), source.id()) {
        note_foreign(renderer.frames_of(), source.id());
        return;
    }
    let entry = match entry {
        Some(entry) => entry,
        // No layer drew it (a texture an application records and
        // composites itself): read in cells of the texture itself.
        None => match texture_source(renderer, source, read) {
            Some(entry) => entry,
            None => return,
        },
    };
    draw_frosted_tiled(renderer, &entry, bounds, clip, transform, opacity, frost);
}

thread_local! {
    /// Glass sources no layer draws, read in cells (`texture_source`): per
    /// texture, a node standing for it — its own texture the source, no
    /// members — which keeps the cells' inputs, and the frame it was last
    /// read in.
    static TEXTURE_SOURCES: RefCell<std::collections::HashMap<Noted, (Rc<Node>, u64)>> =
        RefCell::new(std::collections::HashMap::new());
}

/// A texture no layer draws, as a glass source read in cells
/// (`draw_frosted_tiled`): a node whose own texture is `source`, its layout
/// space the texture's logical pixels (`read.size / read.scale`), drawn
/// where the texture was last composited. Its cells' inputs are the
/// texture's texels, copied as a layer's own texture is (`draw_flattened`),
/// re-recorded when it is recorded again or moves (`glass_stamp`). Nodes
/// not read for `GLASS_KEEP` frames, or whose texture is gone, are let go
/// of. `None` when the texture is not the one the store read (a flattened
/// picture, which only a layer notes).
fn texture_source<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
    read: crate::record::OversizedSource,
) -> Option<TiledSource> {
    if read.id != source.id() {
        return None;
    }
    let frame = renderer.frame();
    // Per store (D27): its cells' inputs are that store's textures, and its
    // frames that renderer's.
    let key = (renderer.frames_of(), source.id());
    let node = TEXTURE_SOURCES.with(|sources| {
        let mut sources = sources.borrow_mut();
        sources.retain(|noted, (node, used)| {
            *noted == key
                || noted.0 != key.0
                || (used.wrapping_add(GLASS_KEEP) > frame && renderer.holds(&node.own.borrow()))
        });
        let (node, used) = sources
            .entry(key)
            .or_insert_with(|| (Node::new(source.clone()), frame));
        *used = frame;
        Rc::clone(node)
    });
    let scale = if read.scale.is_finite() && read.scale > 0.0 {
        read.scale
    } else {
        1.0
    };
    let extent = Rectangle::new(
        Point::ORIGIN,
        Size::new(
            read.size.width.max(1) as f32 / scale,
            read.size.height.max(1) as f32 / scale,
        ),
    );
    let picture = Picture {
        layout_origin: Point::ORIGIN,
        geometry: CompositeGeometry {
            physical: read.size,
            texture_scale: scale,
            cache_bounds: extent,
            content_bounds: extent,
            inset: 0.0,
        },
        content: extent,
        crop: None,
        composite: Composite::new(FilterQuality::Bilinear),
        children: Matrix3d::IDENTITY,
        perspective: None,
        preserves: false,
        grouped: false,
        backface: BackfaceVisibility::default(),
        hidden: false,
        grown_from: None,
        filter: iced_animate::filter::FilterList::none(),
        backdrop: None,
    };
    node.picture.set(Some(picture.clone()));
    // From its logical pixels to its normalised coordinates, then where it
    // was composited.
    let normalise = Homography::from(iced_animate::transform::Affine::with_scale(
        1.0 / extent.width,
        1.0 / extent.height,
    ));
    Some(TiledSource {
        node: Rc::downgrade(&node),
        picture,
        to_device: read.placement * normalise,
        space: None,
        keeps: true,
        tiled: false,
        frame,
        // Its placement is the store's, in logical pixels already.
        device_scale: 1.0,
    })
}

/// The tiled layer drawn into `id` by the renderer of store `store`, for
/// glass to read; one another renderer drew is not this one's to read.
pub(crate) fn tiled_source(id: TextureCacheId, store: usize) -> Option<TiledSource> {
    let entry = tiled_entry((store, id));
    // Only another renderer drew it (another window's): reported (D27).
    if entry.is_none() && layer_entry(store, id).is_none() && drawn_elsewhere(store, id) {
        note_foreign(store, id);
    }
    entry
}

fn tiled_entry(key: Noted) -> Option<TiledSource> {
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
        tiled.get(&key).cloned()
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
pub(crate) fn draw_frosted_tiled<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TiledSource,
    bounds: Rectangle,
    clip: Rectangle,
    transform: Transform,
    opacity: f32,
    frost: &crate::record::Frost,
) {
    use iced_animate::filter::chain::TexelRect;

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
    let scale = geometry.texture_scale;
    let Some(resolved) = crate::effect::FrostPlan::resolve(frost, scale) else {
        return;
    };
    // A layer with a CSS filter is read as it paints, filtered, through the
    // same stored intermediate as the layer in one texture (D75): each
    // cell's input is the layer's picture over the cell, cut by the layer's
    // corners and filtered by the layer's filter in ONE job — the job
    // `filter_picture` runs, in its lattice (the picture's texel grid from
    // the corner of the region it filters), the mask moved by whole texels
    // only — and stored, the 8-bit rounding the filtered texture makes; the
    // pane's own frost then reads that store. The chain composed of both
    // (the layer's filter, then the pane's blur and filter) only sizes the
    // cells: their reach, gutter and blocks.
    let source_filter = &layer.filter;
    let layer_job = (!source_filter.is_identity()).then(|| {
        // The region the layer in one texture filters, and what it shows of
        // its picture, as `draw_filtered` takes them.
        let (lattice, shown) = if source.keeps || node.members.borrow().is_empty() {
            (layer.geometry.cache_bounds, layer.content)
        } else {
            let region = overflowing(&node, &layer);
            let shown = if layer.crop.is_none() && !contains(layer.geometry.cache_bounds, region) {
                layer.content.union(&region)
            } else {
                layer.content
            };
            (region, shown)
        };
        let mask = crate::cached::has_corners(layer.composite.corners).then(|| {
            crate::effect::CornerMask::new(
                [
                    (shown.x - lattice.x) * scale,
                    (shown.y - lattice.y) * scale,
                    (shown.x + shown.width - lattice.x) * scale,
                    (shown.y + shown.height - lattice.y) * scale,
                ],
                <[f32; 4]>::from(layer.composite.corners).map(|r| r * scale),
            )
        });
        (
            std::sync::Arc::new(source_filter.plan(scale)),
            lattice.position(),
            mask,
        )
    });
    let (extent, resolved) = if source_filter.is_identity() {
        (geometry.cache_bounds, resolved)
    } else {
        let mut functions: Vec<iced_animate::filter::Filter> = source_filter.filters().to_vec();
        if frost.radius > 0.0 {
            functions.push(iced_animate::filter::Filter::Blur(
                iced_animate::values::Length::px(frost.radius),
            ));
        }
        functions.extend(frost.filter.filters().iter().copied());
        let composed = crate::record::Frost {
            radius: 0.0,
            filter: iced_animate::filter::FilterList::new(functions),
            ..frost.clone()
        };
        let Some(resolved) = crate::effect::FrostPlan::resolve(&composed, scale) else {
            return;
        };
        // The filter's extent on the layer's texel grid, as the layer
        // filters it (`filter_picture`).
        let texels = TexelRect::new(
            0,
            0,
            i64::from(geometry.physical.width.max(1)),
            i64::from(geometry.physical.height.max(1)),
        );
        let Some(grown) = bounding_texels(source_filter.plan(scale).extent(&[texels])) else {
            return;
        };
        let (Ok(width), Ok(height)) = (
            u32::try_from(grown.x1 - grown.x0),
            u32::try_from(grown.y1 - grown.y0),
        ) else {
            return;
        };
        let bounds = geometry.cache_bounds;
        (
            Rectangle {
                x: (f64::from(bounds.x) + grown.x0 as f64 / f64::from(scale)) as f32,
                y: (f64::from(bounds.y) + grown.y0 as f64 / f64::from(scale)) as f32,
                width: (f64::from(width) / f64::from(scale)) as f32,
                height: (f64::from(height) / f64::from(scale)) as f32,
            },
            resolved,
        )
    };
    // Where the whole chain draws (D13): the layer's picture grown by its
    // reach — the layer's filter, then the pane's blur and filter — on the
    // layer's grid. Cells cover it all, so the spill past the layer is
    // drawn as the layer in one texture draws it (its derivative covers the
    // same, `record::derivative_extent`) and as the grid path draws it.
    // Cells stay anchored at `extent`'s corner (their reductions with them).
    let Some(reach) = resolved.grown(
        Size::new(
            geometry.physical.width.max(1),
            geometry.physical.height.max(1),
        ),
        (0, 0),
    ) else {
        return;
    };
    let (Ok(reach_width), Ok(reach_height)) = (
        u32::try_from(reach.x1 - reach.x0),
        u32::try_from(reach.y1 - reach.y0),
    ) else {
        return;
    };
    let reach_grid = Size::new(reach_width, reach_height);
    let reach_extent = {
        let bounds = geometry.cache_bounds;
        Rectangle {
            x: (f64::from(bounds.x) + reach.x0 as f64 / f64::from(scale)) as f32,
            y: (f64::from(bounds.y) + reach.y0 as f64 / f64::from(scale)) as f32,
            width: (f64::from(reach_width) / f64::from(scale)) as f32,
            height: (f64::from(reach_height) / f64::from(scale)) as f32,
        }
    };
    // The cells' anchor, in texels from the grown grid's corner.
    let anchor = (
        ((f64::from(extent.x) - f64::from(reach_extent.x)) * f64::from(scale)).round() as f32,
        ((f64::from(extent.y) - f64::from(reach_extent.y)) * f64::from(scale)).round() as f32,
    );
    // The chain's reach, plus a texel: what a derivative's texel needs
    // around it, and the bilinear read of the derivative.
    let gutter = (resolved.reach() + 1) as f32 / scale;
    // The part of the layer `local` (layout space) reads, with the gutter,
    // on the layer's grid, from its corner in whole blocks of the chain's
    // coarsest reduction: each part's reductions are anchored at its own
    // corner, so they then fall on the whole layer's (`FrostPlan::block`),
    // and inside each part the filter equals the filter of the whole.
    let block = resolved.block() as f32 / scale;
    let input_of = |local: Rectangle| -> Option<Rectangle> {
        // Within what the chain draws; what lies past the picture in it is
        // transparent, as the layer in one texture reads it.
        let local = local.expand(gutter).intersection(&reach_extent)?;
        let snap = |value: f32, origin: f32, up: bool| {
            let blocks = (value - origin) / block;
            origin + if up { blocks.ceil() } else { blocks.floor() } * block
        };
        let x0 = snap(local.x, extent.x, false);
        let y0 = snap(local.y, extent.y, false);
        let x1 =
            snap(local.x + local.width, extent.x, true).min(reach_extent.x + reach_extent.width);
        let y1 =
            snap(local.y + local.height, extent.y, true).min(reach_extent.y + reach_extent.height);
        Some(Rectangle::new(
            Point::new(x0, y0),
            Size::new(x1 - x0, y1 - y0),
        ))
    };
    // The level: cells of a power of two texels, anchored at the layer's
    // corner, chosen by the pane's footprint (gutter included) and by what
    // is kept already.
    let downscale = u32::try_from(resolved.block()).unwrap_or(u32::MAX);
    let plan = GlassPlan::new(seen, scale, gutter * scale, downscale);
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
        // The slack, and one texel for the bilinear read of the filtered
        // derivative around a point (the gutter is the chain's own reach).
        let region = input_of(rect.expand(units * GLASS_SLACK + 1.0 / scale))?;
        let physical = Size::new(
            (region.width * scale).round().max(1.0) as u32,
            (region.height * scale).round().max(1.0) as u32,
        );
        // The chain decides what a cell holds: its hash (cut to 32 bits; a
        // collision also needs the same level, cell and reach).
        let key: GlassKey = (
            side.to_bits(),
            cell,
            gutter.to_bits(),
            resolved.chain() as u32,
        );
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
            if cells_over(seen, extent, reach_extent, side / scale)
                .nth(GLASS_JUDGED_CELLS)
                .is_some()
            {
                return (f32::INFINITY, 0);
            }
            for (key, _, physical, stamp) in cells_over(seen, extent, reach_extent, side / scale)
                .filter_map(|cell| fresh_input(side, cell))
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
            // Every cell a window of the layer's texel grid from its corner
            // (D44 R1').
            let at = region.position();
            match &layer_job {
                None => {
                    let _ = record_at(
                        renderer,
                        &input,
                        physical,
                        scale,
                        extent.position(),
                        at,
                        None,
                        |r| draw_flattened(&node, &layer, r, region, source.keeps),
                    );
                }
                Some((plan, lattice, mask)) => {
                    // Recorded, then cut and filtered as the layer in one
                    // texture is, in its lattice: this cell's texel (0, 0)
                    // is the lattice's texel `shift`.
                    let raw = TextureCache::new();
                    let _ = record_at(
                        renderer,
                        &raw,
                        physical,
                        scale,
                        extent.position(),
                        at,
                        None,
                        |r| draw_flattened(&node, &layer, r, region, source.keeps),
                    );
                    let texels = |value: f32, origin: f32| {
                        ((f64::from(value) - f64::from(origin)) * f64::from(scale)).round() as i64
                    };
                    let shift = (texels(region.x, lattice.x), texels(region.y, lattice.y));
                    let job = crate::effect::FilterJob::new(
                        std::sync::Arc::clone(plan),
                        (0, 0),
                        physical,
                        scale,
                        mask.map(|mask| mask.translated(shift.0, shift.1)),
                    )
                    .with_anchor(shift);
                    if !renderer.filter_texture(&raw, &input, &job) {
                        // Recorded again next frame; meanwhile nothing
                        // drawn from this cell.
                        if let Some(entry) = node.glass_inputs.borrow_mut().get_mut(&key) {
                            entry.stamp = entry.stamp.wrapping_add(1);
                        }
                        log::warn!("a glass cell's input could not be filtered as its layer");
                        continue;
                    }
                }
            }
        }
        if first {
            // Placed as the layer is, and read as a window of the layer's
            // texel grid: every cell, at every level, and the layer in one
            // texture compute the same weights for the same point. The grid
            // is the one grown to where the chain draws (D13), so a read past
            // the layer is not clamped to its edge.
            let offset = |value: f32, origin: f32| ((value - origin) * scale).round();
            renderer.note_window(
                &input,
                Some([
                    anchor.0 + offset(region.x, extent.x),
                    anchor.1 + offset(region.y, extent.y),
                    reach_grid.width as f32,
                    reach_grid.height as f32,
                ]),
            );
            renderer.note_placed(&input, reach_extent, placed);
        }
        let Some(part_clip) = back.bounds_of(part).intersection(&clip) else {
            continue;
        };
        renderer.with_layer(part_clip, |r| {
            r.draw_frosted(&input, bounds, part_clip, transform, opacity, frost.clone());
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
/// within `limit` (where the chain draws, D13: past it there is nothing to
/// read): never more than the limit's, however far or large `seen` is;
/// none for a `seen` that is not finite.
fn cells_over(
    seen: Rectangle,
    extent: Rectangle,
    limit: Rectangle,
    units: f32,
) -> impl Iterator<Item = (i64, i64)> {
    let units = f64::from(units);
    let range = |start: f32, length: f32, origin: f32, low: f32, size: f32| {
        // The cells `limit` meets, from `extent`'s corner (negative before it).
        let lowest = ((f64::from(low) - f64::from(origin)) / units).floor();
        let cells = ((f64::from(low) + f64::from(size) - f64::from(origin)) / units).ceil();
        // `seen` cut to `limit` first: a cell `limit` meets only in part is
        // not met where `seen` lies past `limit`.
        let (low, high) = (f64::from(low), f64::from(low) + f64::from(size));
        // (Checked before `max` and `min`, which drop a NaN.)
        if start.is_nan() || length.is_nan() {
            return 0..0;
        }
        let (from, to) = (
            f64::from(start).max(low),
            (f64::from(start) + f64::from(length)).min(high),
        );
        if from.is_nan() || to.is_nan() || from > to {
            return 0..0;
        }
        let first = ((from - f64::from(origin)) / units).floor();
        let last = ((to - f64::from(origin)) / units).ceil().max(first + 1.0);
        // A NaN is no cell (before `max` and `min`, which drop it).
        if first.is_nan()
            || last.is_nan()
            || lowest.is_nan()
            || cells.is_nan()
            || units.is_nan()
            || units <= 0.0
        {
            return 0..0;
        }
        let (first, last) = (first.max(lowest), last.min(cells));
        if first >= last {
            return 0..0;
        }
        first as i64..last as i64
    };
    let columns = range(seen.x, seen.width, extent.x, limit.x, limit.width);
    range(seen.y, seen.height, extent.y, limit.y, limit.height)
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
fn draw_flattened<R: SnapshotRenderer>(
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
        renderer.draw_cached_in_viewport(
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
    let mut flat = Composite::new(FilterQuality::Bilinear);
    flat.sample_family = crate::sampling::fresh_family();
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
            &flat,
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
fn mip<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    composite: &Composite,
    viewport: Rectangle,
) -> Option<(TextureCache, f32)> {
    if renderer.reader_derived(&node.own.borrow()) {
        return None;
    }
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
    let side = tile_side(picture) / picture.geometry.texture_scale.max(f32::MIN_POSITIVE);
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
    let side = f64::from(tile_side(picture)) / f64::from(scale);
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
        texture: tile_texture(picture, (level, x, y), rect, tile_scale),
        owned: owned_rect(edges, content.expand(side as f32)),
        edges,
    })
}

/// The recorded window of one tile, including its reconstruction gutters.
fn tile_texture(
    picture: &Picture,
    (level, x, y): TileKey,
    rect: Rectangle,
    scale: f32,
) -> Rectangle {
    let texture = anchored(
        rect.expand(GUTTER_TEXELS / scale),
        picture.grown_from.map(|extent| extent.position()),
        scale,
    );
    let (Some(anchor), Some(limit)) = (
        picture.grown_from,
        crate::diagnostics::settings().max_texture_size,
    ) else {
        return texture;
    };
    // Outward rounding can add an extra cell when a layout edge lies
    // between texels, or when f32 rounds a grid-aligned edge just past
    // its texel. If it would exceed the cap, use the native texel centres
    // the tile owns plus the full reconstruction gutter on both sides.
    let fit = |window: (f32, f32), origin: f32, anchor: f32, cell: i32, physical: u32| {
        if (window.1 * scale).round() <= limit as f32 {
            return window;
        }
        let scale = f64::from(scale);
        let side = f64::from(tile_side(picture));
        let phase = ((f64::from(origin) - f64::from(anchor)) * scale).fract();
        let start = f64::from(cell) * side;
        let end = (start + side).min(f64::from(physical) / f64::from(1 << level));
        // The half-open interval owns centres at its near edge. Work
        // relative to this cell, even when the anchor is far away.
        let shift = (phase - 0.5).ceil() - phase;
        let first = start + shift - f64::from(GUTTER_TEXELS);
        let owned = (end - start - shift - 0.5).ceil();
        (
            (f64::from(origin) + first / scale).clamp(-f64::from(f32::MAX), f64::from(f32::MAX))
                as f32,
            ((owned + f64::from(TILE_GUTTER_TEXELS)) / scale).min(f64::from(f32::MAX)) as f32,
        )
    };
    let geometry = picture.geometry;
    let (left, width) = fit(
        (texture.x, texture.width),
        geometry.cache_bounds.x,
        anchor.x,
        x,
        geometry.physical.width,
    );
    let (top, height) = fit(
        (texture.y, texture.height),
        geometry.cache_bounds.y,
        anchor.y,
        y,
        geometry.physical.height,
    );
    Rectangle::new(Point::new(left, top), Size::new(width, height))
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
        // The backdrops its panes draw here: made from what lies behind
        // them, which no change of theirs tells.
        backdrops_within(member).hash(&mut hasher);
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
    if !picture.filter.is_identity() {
        return filtered_covered(node, &picture, map, grow, bound);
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

/// [`covered`] for a layer drawn through a CSS filter: what it and its
/// members cover in its own layout space (as its picture holds them),
/// grown by the filter's extent — every blur's and shadow's reach — and
/// carried by `map`, its composite's map into the current space.
fn filtered_covered(
    node: &Node,
    picture: &Picture,
    map: Matrix3d,
    grow: bool,
    bound: bool,
) -> Damage {
    let extent = if grow {
        picture.geometry.cache_bounds.expand(node.reach())
    } else {
        picture.geometry.cache_bounds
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
        let grown = picture.filter.extent(region, scale);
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
fn tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    composite: &Composite,
    viewport: Rectangle,
) -> Vec<(TextureCache, Tile)> {
    aim(node, picture, visible_local(picture, composite, viewport));
    let picture = &addressed(node, picture);
    let visible = if directly_reads(node, renderer) {
        native_visible_tiles(picture, composite, viewport)
    } else {
        visible_tiles(picture, composite, viewport, device_scale(renderer))
    };
    want(node, &visible);
    if PLANNING.with(Cell::get) {
        return Vec::new();
    }
    recorded(node, visible)
}

fn directly_reads<R: SnapshotRenderer>(node: &Node, renderer: &R) -> bool {
    node.list
        .borrow()
        .as_ref()
        .is_some_and(crate::DisplayList::directly_reads)
        || node
            .reader_declarations
            .borrow()
            .iter()
            .any(|declaration| declaration.selection(renderer).is_some())
}

/// A direct reader's native output is the R4 operand. Ordinary coarse
/// layer recordings would alter its bytes before R4 gets to choose a mip.
fn native_visible_tiles(
    picture: &Picture,
    composite: &Composite,
    viewport: Rectangle,
) -> Vec<Tile> {
    let extent = picture.geometry.cache_bounds;
    let side = tile_side(picture) / picture.geometry.texture_scale;
    let Some(visible) = visible_local(picture, composite, viewport)
        .and_then(|local| local.expand(side).intersection(&extent))
    else {
        return Vec::new();
    };
    let (columns, rows) = grid(picture);
    let first = |at: f32, origin: f32| {
        ((f64::from(at) - f64::from(origin)) / f64::from(side)).floor() as i32
    };
    let last = |at: f32, origin: f32| {
        ((f64::from(at) - f64::from(origin)) / f64::from(side)).ceil() as i32
    };
    let mut tiles = Vec::new();
    for y in first(visible.y, extent.y).max(0)..last(visible.y + visible.height, extent.y).min(rows)
    {
        for x in first(visible.x, extent.x).max(0)
            ..last(visible.x + visible.width, extent.x).min(columns)
        {
            if let Some(tile) = tile_of(picture, (0, x, y)) {
                tiles.push(tile);
            }
        }
    }
    tiles
}

fn reader_tile_sampling<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &mut R,
    tiles: &[(TextureCache, Tile)],
) -> Option<crate::ReaderSampling> {
    if tiles.is_empty()
        || tiles.iter().any(|(_, tile)| tile.key.0 != 0)
        || !tiles
            .iter()
            .any(|(cache, _)| renderer.reader_derived(cache))
    {
        return None;
    }
    native_tile_sampling(picture, renderer, tiles)
}

fn native_tile_sampling<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &mut R,
    tiles: &[(TextureCache, Tile)],
) -> Option<crate::ReaderSampling> {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let logical = picture.geometry.physical;
    let mut windows = Vec::new();
    for (cache, tile) in tiles {
        assert_eq!(
            tile.key.0, 0,
            "a reader's output must be retained before ordinary mip reduction"
        );
        let sampling = renderer.reader_sampling(cache).expect("reader native tile");
        let origin = (
            ((f64::from(tile.texture.x) - f64::from(extent.x)) * f64::from(scale)).round() as i32,
            ((f64::from(tile.texture.y) - f64::from(extent.y)) * f64::from(scale)).round() as i32,
        );
        let size = Size::new(
            (tile.texture.width * scale).round() as u32,
            (tile.texture.height * scale).round() as u32,
        );
        let end = (
            i64::from(origin.0) + i64::from(size.width),
            i64::from(origin.1) + i64::from(size.height),
        );
        let start = (origin.0.max(0), origin.1.max(0));
        let clipped = Size::new(
            (end.0.min(i64::from(logical.width)) - i64::from(start.0)) as u32,
            (end.1.min(i64::from(logical.height)) - i64::from(start.1)) as u32,
        );
        if clipped.width == 0 || clipped.height == 0 {
            continue;
        }
        let held = if start == origin && clipped == size {
            sampling.pixels.level0[0].clone()
        } else {
            let held = TextureCache::new();
            assert!(
                renderer.snapshot_reduce(
                    &sampling.pixels.level0[0],
                    &held,
                    0,
                    (origin.0 - start.0, origin.1 - start.1),
                    clipped,
                    scale
                ),
                "exact native gutter crop"
            );
            held
        };
        windows.push((held, start, clipped));
    }
    crate::snapshot_mip::Sampling::filtered(logical, windows)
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
fn draw_tile<R: SnapshotRenderer>(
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
        renderer.draw_cached_in_viewport(
            texture,
            tile.texture,
            content,
            viewport,
            tile_composite(composite, picture, tile).cut(cut),
        );
        return;
    };
    // Geometry can use a small local frame without changing the native
    // source grid's authored map. Admit only the actual recorded integer
    // grid and an exactly representable origin translation.
    let sampling = picture.grown_from.and_then(|extent| {
        let source_origin = extent.position();
        let offset = grid_offset(source_origin, tile.texture.position(), tile.scale)?;
        crate::sampling::SourceGrid {
            origin: source_origin,
            scale: tile.scale,
            offset,
            frame: None,
        }
        .rebased(composite.transform.to_matrix(), tile.texture.position())
    });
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
    if let Some(sampling) = sampling {
        composite.sample_grid = Some(sampling);
    }
    renderer.draw_cached_in_viewport(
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
    let mut composite = composite.clone().owned(Some((
        tile.edges,
        grid_rect(picture, tile.scale),
        tile.scale,
    )));
    if let Some(extent) = picture.grown_from {
        composite.sample_grid = Some(recorded_grid(
            extent.position(),
            tile.texture.position(),
            tile.scale,
        ));
    }
    composite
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
fn surface_tiles<R: SnapshotRenderer>(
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
        let mut flat = Composite::new(FilterQuality::Bilinear).warp(warp);
        if tiled {
            // All own tiles contributing to this surface tile share its centre read.
            flat.sample_family = crate::sampling::fresh_family();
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
            // A coarse group tile reads the same prefiltered own level as
            // the tiled-source route. Reading the full texture bilinearly
            // here aliases, even though the surface itself is one group.
            let reduced = (!PLANNING.with(Cell::get))
                .then(|| mip(node, picture, r, &flat, tile.texture))
                .flatten();
            let (source, flat) = match reduced {
                Some((texture, scale)) => (
                    texture,
                    flat.owned(Some((
                        everything(picture.geometry.cache_bounds),
                        picture.geometry.cache_bounds,
                        scale,
                    ))),
                ),
                None => (own_texture.clone(), flat),
            };
            r.draw_cached_in_viewport(
                &source,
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
    // Each physical surface tile records through its own nested renderer.
    // Recording an unrelated target must leave the parent's semantic run
    // open: flushing here quantizes its prefix merely because P is tiled.
    // record_in_grid still closes the parent when it reads the target being
    // replaced or one of its captured sources has become stale.
    node.surface_tiles
        .borrow_mut()
        .retain(|key, _| visible.iter().any(|tile| tile.key == *key));
    // What its members' changes damaged, in its layout space, each member
    // accounted for on its own: the surface tiles there record again.
    let damage = member_damage(node, picture);
    // The surface's texel grid starts at the layer's corner (`anchored`);
    // its own tiles' grid, kept by a surface of planes kept in 3D, at its
    // content's.
    let target_origin = surface.grown_from.map_or_else(
        || surface.geometry.cache_bounds.position(),
        |extent| extent.position(),
    );
    // Where its tiles are composited this frame (`draw_tile`, under
    // `drawn`): what a snapshot reader inside is placed by, the same for
    // every tile (D44 P2); a tile holding one is recorded again when it
    // moves.
    let placed = owner_placement(renderer, drawn);
    let placed_bits = placed_stamp(node, placed);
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
            placed_bits.hash(&mut hasher);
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
        // A window of the surface's texel grid of its level, from the
        // layer's corner (`anchored`): every tile, and the surface in one
        // texture, in that one grid (D44 R1').
        let record = record_at(
            renderer,
            &cache,
            physical,
            tile.scale,
            target_origin,
            tile.texture.position(),
            placed,
            |r| {
                crate::diagnostics::add(|local| &local.surface_tile_records, 1);
                draw(r, &tile, &own);
            },
        );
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
fn draw_surface_tiles<R: SnapshotRenderer>(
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
fn surface_minified<R: SnapshotRenderer>(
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
/// The region [`build_surface`] records `node`'s group surface over: the
/// whole layer and whatever of its members overflows it, on its texel
/// grid; `None` past one texture.
fn surface_region<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
) -> Option<Rectangle> {
    let scale = picture.geometry.texture_scale;
    let region = overflowing(node, picture);
    let physical = Size::new(
        (region.width * scale).round().max(1.0) as u32,
        (region.height * scale).round().max(1.0) as u32,
    );
    renderer.fits(physical).then_some(region)
}

fn build_surface<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    include_backdrop: bool,
) -> Option<Rectangle> {
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
    // The whole layer and whatever of its members overflows it (overflow is
    // visible), on its texel grid; past one texture, `None`: the caller
    // draws the group in surface tiles instead.
    let _ = (drawn, viewport, extent);
    let region = surface_region(node, picture, renderer)?;
    let physical = Size::new(
        (region.width * scale).round().max(1.0) as u32,
        (region.height * scale).round().max(1.0) as u32,
    );
    let tiled = node.strategy.get() == Strategy::Tiled;
    let draw_own = |r: &mut R| {
        // A backdrop filter's result first, under its content; the group's
        // composite then cuts it by the corners with the rest.
        if include_backdrop && let Some((texture, bounds)) = node.backdrop_drawn.borrow().clone() {
            r.draw_cached_in_viewport(
                &texture,
                bounds,
                bounds,
                region,
                Composite::new(FilterQuality::Bilinear),
            );
        }
        if tiled {
            let flat = Composite::new(FilterQuality::Bilinear);
            let shown = tiles(node, picture, r, &flat, region);
            let grid = addressed(node, picture);
            for (texture, tile) in shown {
                draw_tile(r, &texture, &grid, &tile, tile.texture, region, &flat);
            }
        } else {
            let own = node.own.borrow().clone();
            r.draw_cached_in_viewport(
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
    let version = if include_backdrop {
        node.filtered_version()
    } else {
        node.picture_version()
    };
    // Composited under `drawn` (the caller's `draw_cached`): a snapshot
    // reader inside is placed by that (D44 P2), and moved it is made again.
    let placed = owner_placement(renderer, drawn);
    let placed_bits = placed_stamp(node, placed);
    let evidence = surface_evidence(node, false, include_backdrop, placed);
    if node.surface_built.get() != version
        || node.surface_evidence.borrow().as_ref() != Some(&evidence)
        || node.surface_region.get() != region
        || node.surface_keeps.get() != Some(false)
        || node.surface_has_backdrop.get() != include_backdrop
        || node.surface_placed.get() != placed_bits
    {
        node.surface().invalidate();
    }
    node.surface_keeps.set(Some(false));
    node.surface_has_backdrop.set(include_backdrop);
    node.surface_placed.set(placed_bits);
    // A live layer may hold its content only as a display list: into its
    // texture first, which the surface copies — only when the surface is
    // recorded, so that an unchanged surface leaves that texture unused
    // (and freed) rather than recording it again (`kept`).
    let mut kept = true;
    // A window of the layer's texel grid from its corner, as its surface
    // tiles are (D44 R1').
    let record = record_at(
        renderer,
        &node.surface(),
        physical,
        scale,
        extent.position(),
        region.position(),
        placed,
        |r| {
            if node.strategy.get() == Strategy::Live && !record_list(node, picture, r) {
                kept = false;
                return;
            }
            draw_own(r);
            // The layer's own map is applied to the surface as a whole.
            render_members(node, r, None, picture.perspective, None, region);
        },
    );
    if !kept {
        node.surface().invalidate();
        return None;
    }
    if matches!(record, Record::Fresh) {
        crate::diagnostics::add(|local| &local.group_surface_records, 1);
    }
    node.surface_built.set(version);
    *node.surface_evidence.borrow_mut() =
        Some(surface_evidence(node, false, include_backdrop, placed));
    node.surface_in_tiles.set(false);
    node.surface_region.set(region);
    (!matches!(record, Record::Uncacheable)).then_some(region)
}

/// What [`filter_picture`] made of a picture.
enum Filtered {
    /// `filtered` holds the picture through its filter, over `bounds` (the
    /// picture's layout space).
    Done {
        filtered: TextureCache,
        bounds: Rectangle,
    },
    /// The filter's output is empty: nothing to draw.
    Nothing,
    /// The backend could not filter (the source not recorded, say).
    Failed,
    /// The source could not be made (a group surface past one texture, or
    /// a live layer's list not recorded): drawn in chunks instead.
    Unprepared,
    /// The picture fits one texture, its filter's extent does not.
    PastOneTexture,
    /// Not representable; why, for the log.
    Refused(&'static str),
}

/// Filters `source` — `picture` over `region` (its layout space), of which
/// it shows `shown` — through the layer's filter into `node`'s filtered
/// texture, unless that already holds it: the one filtering both a layer
/// drawn flat (`draw_filtered`) and a plane of a 3D context (`collect`)
/// go through.
fn filter_picture<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    source: &TextureCache,
    region: Rectangle,
    shown: Rectangle,
    prepare: &mut dyn FnMut(&mut R) -> bool,
) -> Filtered {
    match plan_filtered(node, picture, renderer, source, region, shown) {
        Ok(planned) => run_planned(node, renderer, source, planned, prepare),
        Err(filtered) => filtered,
    }
}

/// What [`filter_picture`] makes, planned and not yet made: the filtered
/// texture, where it lies and its texels, the stamp of what it is made
/// from, and the job making it.
#[derive(Debug, Clone)]
struct Planned {
    filtered: TextureCache,
    bounds: Rectangle,
    size: Size<u32>,
    stamp: u64,
    job: crate::effect::FilterJob,
}

impl Planned {
    /// Whether the filtered texture holds what it is planned to.
    fn is_current<R: SnapshotRenderer>(&self, node: &Node, renderer: &R) -> bool {
        node.filtered_stamp.get() == Some(self.stamp) && renderer.holds(&self.filtered)
    }

    fn done(self) -> Filtered {
        Filtered::Done {
            filtered: self.filtered,
            bounds: self.bounds,
        }
    }
}

/// [`filter_picture`]'s plan, nothing run: `Err` with what to report when
/// there is nothing to run.
fn plan_filtered<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    source: &TextureCache,
    region: Rectangle,
    shown: Rectangle,
) -> Result<Planned, Filtered> {
    let (job, extent, size, mask) = filter_job(picture, renderer, region, shown)?;
    let scale = picture.geometry.texture_scale;
    let (w, h) = (size.width, size.height);
    let stamp = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        // What the source's content depends on, not where it is composited
        // (D102): a transform-only change does not run the filter again.
        node.filtered_version().hash(&mut hasher);
        source.id().hash(&mut hasher);
        format!("{:?}{:?}{:?}{:?}", picture.filter, region, shown, mask).hash(&mut hasher);
        scale.to_bits().hash(&mut hasher);
        hasher.finish()
    };
    Ok(Planned {
        filtered: node.filtered.borrow().clone(),
        bounds: Rectangle {
            x: region.x + extent.x0 as f32 / scale,
            y: region.y + extent.y0 as f32 / scale,
            width: w as f32 / scale,
            height: h as f32 / scale,
        },
        size,
        stamp,
        job,
    })
}

/// Runs `planned` unless the filtered texture holds it already.
fn run_planned<R: SnapshotRenderer>(
    node: &Node,
    renderer: &mut R,
    source: &TextureCache,
    planned: Planned,
    prepare: &mut dyn FnMut(&mut R) -> bool,
) -> Filtered {
    if !planned.is_current(node, renderer) {
        // The source, recorded now if it is not current (a group surface
        // is recorded only when the filter reads it).
        if !prepare(renderer) {
            node.filtered_stamp.set(None);
            return Filtered::Unprepared;
        }
        crate::diagnostics::add(|local| &local.filter_runs, 1);
        if !renderer.filter_texture(source, &planned.filtered, &planned.job) {
            node.filtered_stamp.set(None);
            return Filtered::Failed;
        }
        node.filtered_stamp.set(Some(planned.stamp));
    }
    planned.done()
}

/// How a layer's filtered picture was last made (`draw_filtered`): enough
/// to make it again outside the layer's own draw (`refilter_for_glass`).
#[derive(Debug, Clone)]
pub(crate) struct FilterRecipe {
    planned: Planned,
    source: TextureCache,
    /// The source is the layer's own texture (else its group surface,
    /// built from `picture` as `drawn` within `viewport` over `region`).
    alone: bool,
    picture: Picture,
    drawn: Composite,
    viewport: Rectangle,
    region: Rectangle,
}

/// Before a pane of glass reads the filtered picture of `node` (noted as
/// what glass over it reads, `draw_filtered`): made again if it was let go
/// while only its reduced level was drawn (D88), and placed under `placed`
/// (the layer's layout space to the current one) — a minified layer
/// composites its reduced level, never the picture glass reads. The layer
/// then keeps and places it while glass reads it (`draw_filtered`).
fn refilter_for_glass<R: SnapshotRenderer>(node: &Rc<Node>, renderer: &mut R, placed: Transform) {
    let Some(recipe) = node.filter_recipe.borrow().clone() else {
        return;
    };
    let (filtered, bounds) = (recipe.planned.filtered.clone(), recipe.planned.bounds);
    if renderer.holds(&filtered) {
        // Placed by the layer's own draw (composited, or noted for glass
        // reading it): left as it is.
        if !node.filtered_unplaced.get() {
            return;
        }
        renderer.note_placed(&filtered, bounds, placed);
        node.filtered_unplaced.set(false);
        return;
    }
    let FilterRecipe {
        planned,
        source,
        alone,
        picture,
        drawn,
        viewport,
        region,
    } = recipe;
    // Made from what it was made from: a stamp that no longer matches is
    // the layer's to make again when next drawn.
    if node.filtered_stamp.get() != Some(planned.stamp) {
        return;
    }
    let live = node.strategy.get() == Strategy::Live;
    let mut prepare = |r: &mut R| {
        if alone {
            !live || record_list(node, &picture, r)
        } else {
            build_surface(node, &picture, r, &drawn, viewport, true) == Some(region)
        }
    };
    if matches!(
        run_planned(node, renderer, &source, planned, &mut prepare),
        Filtered::Done { .. }
    ) {
        renderer.note_placed(&filtered, bounds, placed);
        node.filtered_unplaced.set(false);
    }
}

/// The job filtering a picture over `region` (its layout space), of which
/// it shows `shown`, through the layer's filter — its corners cut first —
/// with the texels of `region`'s grid its output covers, their size and
/// the corner mask: what `filter_picture` runs, and what a 3D plane's
/// group with its backdrop is filtered by (`compose_plane`). `Err` with
/// what to report when there is nothing to run.
fn filter_job<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &R,
    region: Rectangle,
    shown: Rectangle,
) -> Result<
    (
        crate::effect::FilterJob,
        iced_animate::filter::chain::TexelRect,
        Size<u32>,
        Option<crate::effect::CornerMask>,
    ),
    Filtered,
> {
    use iced_animate::filter::chain::TexelRect;

    let scale = picture.geometry.texture_scale;
    let width = (region.width * scale).round().max(1.0) as i64;
    let height = (region.height * scale).round().max(1.0) as i64;
    let plan = std::sync::Arc::new(picture.filter.plan(scale));
    let extent = plan
        .extent(&[TexelRect::new(0, 0, width, height)])
        .into_iter()
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        });
    let Some(extent) = extent else {
        return Err(Filtered::Nothing);
    };
    let (Ok(w), Ok(h)) = (
        u32::try_from(extent.x1 - extent.x0),
        u32::try_from(extent.y1 - extent.y0),
    ) else {
        return Err(Filtered::Refused(
            "a filtered layer's extent is past a texture",
        ));
    };
    let size = Size::new(w, h);
    if !renderer.fits(size) {
        // The picture fits, its filter's extent does not: in chunks.
        return Err(Filtered::PastOneTexture);
    }
    let corners = picture.composite.corners;
    let radii = <[f32; 4]>::from(corners);
    let mask = crate::cached::has_corners(corners).then(|| {
        crate::effect::CornerMask::new(
            [
                (shown.x - region.x) * scale,
                (shown.y - region.y) * scale,
                (shown.x + shown.width - region.x) * scale,
                (shown.y + shown.height - region.y) * scale,
            ],
            radii.map(|r| r * scale),
        )
    });
    let job = crate::effect::FilterJob::new(plan, (extent.x0, extent.y0), size, scale, mask);
    Ok((job, extent, size, mask))
}

/// Draws `node` through its CSS filter: its picture — the group surface of
/// it and its members, or its own texture alone — cut by its corners,
/// filtered into a texture of its own (`TextureRenderer::filter_texture`)
/// over the filter's extent, and that composited as the layer would be,
/// its corners already cut. The filter re-runs only when what it reads or
/// the filter changes. `false` when it cannot draw so (the caller then
/// draws the layer unfiltered, which is logged).
#[allow(clippy::too_many_lines)] // one filtered composite, read top to bottom
fn draw_filtered<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    members: &[Rc<Node>],
) -> bool {
    let scale = picture.geometry.texture_scale;
    let own = node.own.borrow().clone();
    // With a backdrop, the picture is a surface even without members: the
    // filter applies to the backdrop and the content together.
    let alone = members.is_empty() && node.backdrop_drawn.borrow().is_none();
    let (source, region) = if alone {
        if node.strategy.get() == Strategy::Tiled {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        if PLANNING.with(Cell::get) {
            return true;
        }
        if node.strategy.get() == Strategy::Live && !record_list(node, picture, renderer) {
            return false;
        }
        (own.clone(), picture.geometry.cache_bounds)
    } else {
        if node.strategy.get() == Strategy::Tiled {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        if PLANNING.with(Cell::get) {
            if build_surface(node, picture, renderer, drawn, viewport, true).is_none() {
                return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
            }
            return true;
        }
        // The surface is recorded only when the filter runs again (in
        // `filter_picture`, below): while its filtered texture is current
        // nothing reads the surface, which is then freed, and recording it
        // again would be work for nothing (it was, every other frame at
        // rest). Its key and the filter's are the same version and region.
        let Some(region) = surface_region(node, picture, renderer) else {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        };
        (node.surface(), region)
    };
    let mut prepare =
        |r: &mut R| alone || build_surface(node, picture, r, drawn, viewport, true) == Some(region);
    // What the layer shows of the picture, as the unfiltered composite
    // would cut it: its content, and its members' overflow.
    let shown = if members.is_empty() {
        picture.content
    } else if picture.crop.is_none() && !contains(picture.geometry.cache_bounds, region) {
        picture.content.union(&region)
    } else {
        picture.content
    };
    let planned = match plan_filtered(node, picture, renderer, &source, region, shown) {
        Ok(planned) => planned,
        Err(Filtered::Nothing) => return true,
        Err(Filtered::PastOneTexture | Filtered::Unprepared) => {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        Err(Filtered::Refused(why)) => return refuse(node, why),
        Err(Filtered::Failed | Filtered::Done { .. }) => return false,
    };
    let (filtered, bounds, size, stamp) = (
        planned.filtered.clone(),
        planned.bounds,
        planned.size,
        planned.stamp,
    );
    // Glass over it reads what it shows: the filtered picture. Noted before
    // it is made: whether glass read it lately decides whether it is kept.
    let glass = renderer.note_flattened(&own, Some(&filtered));
    node.flattened_filtered.set(true);
    *node.filter_recipe.borrow_mut() = Some(FilterRecipe {
        planned: planned.clone(),
        source: source.clone(),
        alone,
        picture: picture.clone(),
        drawn: drawn.clone(),
        viewport,
        region,
    });
    let composite = drawn.clone().corners(iced_core::border::Radius::default());
    // The filtered picture at full resolution is needed to draw it
    // unminified, to reduce it to a level not kept, and while glass reads
    // it. Drawn minified from a level kept for this very stamp, with no
    // glass reading it, it is not: the filter does not run again because
    // the full-resolution texture was let go (D88), which the store does
    // once a frame passes without a use of it.
    let reduced_kept = (!renderer.reader_derived(&filtered))
        .then(|| mip_level(renderer, &composite, bounds, scale, size))
        .flatten()
        .and_then(|(level, _, _)| kept_mip(&node.filtered_mip, renderer, level, stamp));
    if reduced_kept.is_none() || glass {
        match run_planned(node, renderer, &source, planned, &mut prepare) {
            Filtered::Done { .. } => {}
            Filtered::Unprepared | Filtered::PastOneTexture => {
                return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
            }
            Filtered::Refused(why) => return refuse(node, why),
            Filtered::Nothing | Filtered::Failed => return false,
        }
    }
    // Kept while glass reads it: freed once glass stops (its reads lapse,
    // `FLATTENED_FRAMES`) and a frame passes without a use.
    if glass {
        renderer.set_evictable(&filtered, false);
    }
    // Minified: reduced from the filtered picture (Q6), never read at full
    // resolution, which aliases.
    if let Some((texture, level_scale, reduced)) = filtered_mip(
        &node.filtered_mip,
        renderer,
        &composite,
        &filtered,
        bounds,
        scale,
        size,
        stamp,
    ) {
        // Glass reads the picture itself, which is not composited: it is
        // placed where compositing would place it (D88: else a pane over a
        // minified filtered layer showed none of it).
        if glass {
            renderer.note_placed(&filtered, bounds, composite.transform);
        }
        node.filtered_unplaced.set(!glass);
        // Exactly where its texels lie: a reduced odd size reaches half a
        // texel further, transparent (the halving pads with nothing).
        let covered = Rectangle {
            width: reduced.width as f32 / level_scale,
            height: reduced.height as f32 / level_scale,
            ..bounds
        };
        renderer.draw_cached_in_viewport(
            &texture,
            covered,
            shown,
            viewport,
            composite.owned(Some((everything(covered), covered, level_scale))),
        );
    } else {
        node.filtered_unplaced.set(false);
        renderer.draw_cached_in_viewport(&filtered, bounds, shown, viewport, composite);
    }
    true
}

/// The longest side of a windowed filter's chunk, in texels: halved until
/// the chunk, with the filter's reach around it, fits one texture.
const CHUNK_TEXELS: i64 = 2048;
/// Texels a chunk's filtered texture holds past the part it draws, for the
/// compositor's reads across its edge (a tile's gutter).
const CHUNK_GUTTER: i64 = 2;
/// The backend capability required to partition an arbitrarily large exact
/// filter output: one owned texel and its reconstruction gutter on both
/// sides. Built-in backends exceed this by orders of magnitude; a smaller
/// diagnostic/custom limit is unsupported rather than an oversized-picture
/// case.
const MIN_FILTER_TEXTURE_SIDE: u32 = (CHUNK_GUTTER * 2 + 1) as u32;

/// The smallest rectangle holding `rects`.
fn bounding_texels(
    rects: impl IntoIterator<Item = iced_animate::filter::chain::TexelRect>,
) -> Option<iced_animate::filter::chain::TexelRect> {
    use iced_animate::filter::chain::TexelRect;
    rects.into_iter().reduce(|a, b| {
        TexelRect::new(
            a.x0.min(b.x0),
            a.y0.min(b.y0),
            a.x1.max(b.x1),
            a.y1.max(b.y1),
        )
    })
}

/// `a ∩ b`, `None` when empty.
fn meet(
    a: iced_animate::filter::chain::TexelRect,
    b: iced_animate::filter::chain::TexelRect,
) -> Option<iced_animate::filter::chain::TexelRect> {
    let r = iced_animate::filter::chain::TexelRect::new(
        a.x0.max(b.x0),
        a.y0.max(b.y0),
        a.x1.min(b.x1),
        a.y1.min(b.y1),
    );
    (r.x0 < r.x1 && r.y0 < r.y1).then_some(r)
}

#[derive(Debug, Clone)]
struct BoundedGroupFilterPart {
    owned: iced_animate::filter::chain::TexelRect,
    output: iced_animate::filter::chain::TexelRect,
    source_bounds: Rectangle,
    streamed: bool,
    job: crate::effect::FilterJob,
}

#[derive(Debug, Clone)]
struct BoundedGroupFilter {
    source_bounds: Rectangle,
    output_bounds: Rectangle,
    output_content: Rectangle,
    parts: Vec<BoundedGroupFilterPart>,
}

fn bounded_group_windows(
    whole: iced_animate::filter::chain::TexelRect,
    whole_input: iced_animate::filter::chain::TexelRect,
    fits: impl Fn(iced_animate::filter::chain::TexelRect) -> bool,
) -> Result<Vec<iced_animate::filter::chain::TexelRect>, Filtered> {
    use iced_animate::filter::chain::TexelRect;
    if fits(whole) && fits(whole_input) {
        return Ok(vec![whole]);
    }
    let mut side = CHUNK_TEXELS;
    loop {
        let cells = || {
            (whole.y0.div_euclid(side)..=(whole.y1 - 1).div_euclid(side)).flat_map(|cy| {
                (whole.x0.div_euclid(side)..=(whole.x1 - 1).div_euclid(side)).filter_map(
                    move |cx| {
                        meet(
                            TexelRect::new(cx * side, cy * side, (cx + 1) * side, (cy + 1) * side),
                            whole,
                        )
                    },
                )
            })
        };
        let valid = cells().all(|part| {
            let output = meet(
                TexelRect::new(
                    part.x0 - CHUNK_GUTTER,
                    part.y0 - CHUNK_GUTTER,
                    part.x1 + CHUNK_GUTTER,
                    part.y1 + CHUNK_GUTTER,
                ),
                whole,
            )
            .unwrap_or(part);
            fits(output)
        });
        if valid {
            return Ok(cells().collect());
        }
        if side == 1 {
            return Err(Filtered::PastOneTexture);
        }
        side = (side / 2).max(1);
    }
}

/// Plans one logical post-C filter as bounded storage windows. Planning is
/// performed in the source's global texel lattice: output gutters may
/// overlap, but `owned` partitions G exactly and every job reads only the
/// intersection of its mathematical reach with finite C support.
fn bounded_group_filter<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &R,
    source_bounds: Rectangle,
    output_content: Rectangle,
) -> Result<BoundedGroupFilter, Filtered> {
    use iced_animate::filter::chain::TexelRect;

    let scale = picture.geometry.texture_scale;
    let texels = |value: f32| (f64::from(value) * f64::from(scale)).round() as i64;
    let source_texels = TexelRect::new(
        0,
        0,
        texels(source_bounds.width).max(1),
        texels(source_bounds.height).max(1),
    );
    let plan = std::sync::Arc::new(picture.filter.plan(scale));
    let Some(whole) = bounding_texels(plan.extent(&[source_texels])) else {
        return Err(Filtered::Nothing);
    };
    let local = |rect: TexelRect| Rectangle {
        x: (f64::from(source_bounds.x) + rect.x0 as f64 / f64::from(scale)) as f32,
        y: (f64::from(source_bounds.y) + rect.y0 as f64 / f64::from(scale)) as f32,
        width: ((rect.x1 - rect.x0) as f64 / f64::from(scale)) as f32,
        height: ((rect.y1 - rect.y0) as f64 / f64::from(scale)) as f32,
    };
    let output_bounds = local(whole);
    let fits = |rect: TexelRect| {
        u32::try_from(rect.x1 - rect.x0)
            .ok()
            .zip(u32::try_from(rect.y1 - rect.y0).ok())
            .is_some_and(|(width, height)| renderer.fits(Size::new(width, height)))
    };
    let input_for = |output: TexelRect| {
        bounding_texels(plan.input_for(&[output]))
            .and_then(|input| meet(input, source_texels))
            // A job still needs a concrete C window when its mathematical
            // reach misses finite support entirely; using C is conservative
            // and preserves the transparent result without inventing input.
            .unwrap_or(source_texels)
    };
    let whole_input = input_for(whole);
    let owned = bounded_group_windows(whole, whole_input, fits)?;

    let corners = picture.composite.corners;
    let radii = <[f32; 4]>::from(corners);
    let parts = owned
        .into_iter()
        .map(|owned| {
            let output = meet(
                TexelRect::new(
                    owned.x0 - CHUNK_GUTTER,
                    owned.y0 - CHUNK_GUTTER,
                    owned.x1 + CHUNK_GUTTER,
                    owned.y1 + CHUNK_GUTTER,
                ),
                whole,
            )
            .unwrap_or(owned);
            let input = input_for(output);
            let source_bounds = local(input);
            let streamed = !fits(input);
            let mask = crate::cached::has_corners(corners).then(|| {
                crate::effect::CornerMask::new(
                    [
                        (output_content.x - source_bounds.x) * scale,
                        (output_content.y - source_bounds.y) * scale,
                        (output_content.x + output_content.width - source_bounds.x) * scale,
                        (output_content.y + output_content.height - source_bounds.y) * scale,
                    ],
                    radii.map(|radius| radius * scale),
                )
            });
            let job = crate::effect::FilterJob::new(
                std::sync::Arc::clone(&plan),
                (output.x0 - input.x0, output.y0 - input.y0),
                Size::new(
                    u32::try_from(output.x1 - output.x0).expect("fitting post-C output width"),
                    u32::try_from(output.y1 - output.y0).expect("fitting post-C output height"),
                ),
                scale,
                mask,
            )
            .with_anchor((input.x0, input.y0));
            BoundedGroupFilterPart {
                owned,
                output,
                source_bounds,
                streamed,
                job,
            }
        })
        .collect::<Vec<_>>();
    crate::diagnostics::add(
        |local| &local.streamed_group_filter_parts,
        parts.iter().filter(|part| part.streamed).count() as u64,
    );
    Ok(BoundedGroupFilter {
        source_bounds,
        output_bounds,
        output_content,
        parts,
    })
}

struct Loaded {
    window: iced_animate::filter::chain::TexelRect,
    width: usize,
    bytes: std::sync::Arc<[u8]>,
}
struct LoadedSet {
    windows: std::collections::VecDeque<Loaded>,
    bytes: usize,
}
impl LoadedSet {
    fn contains(&self, window: iced_animate::filter::chain::TexelRect) -> bool {
        self.windows.iter().any(|loaded| loaded.window == window)
    }

    fn push(&mut self, loaded: Loaded) {
        const BUDGET: usize = 4 << 20;
        let bytes = loaded.bytes.len();
        while !self.windows.is_empty() && self.bytes.saturating_add(bytes) > BUDGET {
            if let Some(evicted) = self.windows.pop_front() {
                self.bytes = self.bytes.saturating_sub(evicted.bytes.len());
            }
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.windows.push_back(loaded);
    }

    fn sample(
        &mut self,
        window: iced_animate::filter::chain::TexelRect,
        input: iced_animate::filter::chain::TexelRect,
        x: i64,
        y: i64,
    ) -> Option<[u8; 4]> {
        let index = self
            .windows
            .iter()
            .position(|loaded| loaded.window == window)?;
        let loaded = self.windows.remove(index)?;
        let at = usize::try_from(y - (loaded.window.y0 - input.y0))
            .ok()
            .and_then(|row| row.checked_mul(loaded.width))
            .and_then(|at| {
                usize::try_from(x - (loaded.window.x0 - input.x0))
                    .ok()
                    .and_then(|column| at.checked_add(column))
            })
            .and_then(|at| at.checked_mul(4));
        let texel = at
            .and_then(|at| loaded.bytes.get(at..at.saturating_add(4)))
            .and_then(|bytes| bytes.try_into().ok());
        // Least-recently-used eviction changes transfer cost
        // only. Every requested texel is still sampled from
        // its exact immutable window.
        self.windows.push_back(loaded);
        texel
    }
}

/// `draw_filtered` for a picture past one texture — a layer in tiles, or a
/// group past one surface. What of its filtered picture is in view is
/// filtered in chunks on the picture's texel grid, each from a window of
/// the picture holding everything the filter reads for it (the plan's
/// `input_for`: its reach, an apron around the chunk), recorded over that
/// window alone — its own tiles or texture, its backdrop, its members —
/// as one surface would hold it there. A texel's filtered value depends only
/// on the picture within its reach, which the window holds whole, so each
/// chunk shows exactly what one filtered texture of the whole picture
/// would; the chunks are composited as tiles are, each over the part it
/// owns, reading its gutter across the seams. A chunk re-filters only when
/// what it reads or the filter changes; one whose own tiles are not all
/// recorded yet is drawn and filtered again next frame.
fn draw_filtered_windowed<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    members: &[Rc<Node>],
) -> bool {
    let chunks = match filtered_chunks(node, picture, renderer, drawn, viewport, members) {
        Ok(chunks) => chunks,
        Err(done) => return done,
    };
    let mut composite = drawn.clone().corners(iced_core::border::Radius::default());
    composite.snapshot = chunks.reader_sampling(renderer);
    if composite.snapshot.is_some() {
        composite.sample_family = crate::sampling::fresh_family();
    }
    for chunk in chunks.parts {
        renderer.draw_cached_in_viewport(
            &chunk.texture,
            chunk.bounds,
            chunks.shown,
            viewport,
            composite
                .clone()
                .owned(Some((chunk.edges, chunks.whole, chunks.scale))),
        );
    }
    true
}

/// A filtered picture past one texture, as [`filtered_chunks`] filters what
/// of it is in view: the chunks, what the layer shows of the picture
/// (`shown`), the filtered picture's whole extent and its texels per unit.
struct Chunks {
    parts: Vec<Chunk>,
    shown: Rectangle,
    whole: Rectangle,
    scale: f32,
}

impl Chunks {
    /// One immutable native owner for the logical filtered output. Flat
    /// composites and context planes must use the same producer grid.
    fn reader_sampling<R: SnapshotRenderer>(&self, renderer: &R) -> Option<crate::ReaderSampling> {
        if !self
            .parts
            .iter()
            .any(|part| renderer.reader_derived(&part.texture))
        {
            return None;
        }
        let parts = self
            .parts
            .iter()
            .map(|part| {
                let sampling = renderer.reader_sampling(&part.texture)?;
                Some((
                    sampling,
                    (
                        ((f64::from(part.bounds.x) - f64::from(self.whole.x))
                            * f64::from(self.scale))
                        .round() as i32,
                        ((f64::from(part.bounds.y) - f64::from(self.whole.y))
                            * f64::from(self.scale))
                        .round() as i32,
                    ),
                ))
            })
            .collect::<Option<Vec<_>>>()
            .expect("a retained reader output must retain every native window");
        Some(
            crate::snapshot_mip::Sampling::combine(
                Size::new(
                    (f64::from(self.whole.width) * f64::from(self.scale)).round() as u32,
                    (f64::from(self.whole.height) * f64::from(self.scale)).round() as u32,
                ),
                parts,
            )
            .expect("reader output windows must share the full grid"),
        )
    }
}

/// One filtered chunk: its texture, where it lies (layout space, its
/// gutter included), and the edges of the part it owns (open where it
/// meets the filtered picture's own edge).
struct Chunk {
    texture: TextureCache,
    bounds: Rectangle,
    edges: [f32; 4],
}

/// The chunks of `draw_filtered_windowed`, for a picture composited under
/// `drawn` (a layer drawn flat, or a plane of a 3D context): `Err` with what
/// the caller returns when there is nothing to composite (`true`: done, a
/// planning pass or nothing in view; `false`: draw it unfiltered, logged).
#[allow(clippy::too_many_lines)] // one windowed filter, read top to bottom
fn filtered_chunks<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    members: &[Rc<Node>],
) -> Result<Chunks, bool> {
    use iced_animate::filter::chain::TexelRect;

    let scale = picture.geometry.texture_scale;
    let grouped = !members.is_empty() || node.backdrop_drawn.borrow().is_some();
    let region = if grouped {
        overflowing(node, picture)
    } else {
        picture.geometry.cache_bounds
    };
    let texels = |v: f32| (f64::from(v) * f64::from(scale)).round() as i64;
    let picture_texels = TexelRect::new(
        0,
        0,
        texels(region.width).max(1),
        texels(region.height).max(1),
    );
    let plan = std::sync::Arc::new(picture.filter.plan(scale));
    let Some(whole) = bounding_texels(plan.extent(&[picture_texels])) else {
        return Err(true);
    };
    let local = |r: TexelRect| Rectangle {
        x: (f64::from(region.x) + r.x0 as f64 / f64::from(scale)) as f32,
        y: (f64::from(region.y) + r.y0 as f64 / f64::from(scale)) as f32,
        width: ((r.x1 - r.x0) as f64 / f64::from(scale)) as f32,
        height: ((r.y1 - r.y0) as f64 / f64::from(scale)) as f32,
    };
    let whole_local = local(whole);
    // What of the filtered picture is in view, on its grid.
    let Some(seen) = visible_within(drawn, viewport, whole_local) else {
        return Err(true);
    };
    let window = TexelRect::new(
        ((f64::from(seen.x - region.x)) * f64::from(scale)).floor() as i64,
        ((f64::from(seen.y - region.y)) * f64::from(scale)).floor() as i64,
        ((f64::from(seen.x + seen.width - region.x)) * f64::from(scale)).ceil() as i64,
        ((f64::from(seen.y + seen.height - region.y)) * f64::from(scale)).ceil() as i64,
    );
    let Some(window) = meet(window, whole) else {
        return Err(true);
    };
    let fits = |rect: TexelRect| {
        u32::try_from(rect.x1 - rect.x0)
            .ok()
            .zip(u32::try_from(rect.y1 - rect.y0).ok())
            .is_some_and(|(width, height)| renderer.fits(Size::new(width, height)))
    };
    let input_for = |output: TexelRect| {
        bounding_texels(plan.input_for(&[output]))
            .and_then(|input| meet(input, picture_texels))
            .unwrap_or(TexelRect::new(
                output.x0,
                output.y0,
                output.x0 + 1,
                output.y0 + 1,
            ))
    };
    // The chunk side: the largest whose actual finite-source read and
    // filtered storage fit one texture. A filter's mathematical reach may
    // be arbitrarily wider than C without requiring that transparent area
    // to be allocated.
    let mut side = CHUNK_TEXELS;
    loop {
        let mut valid = true;
        'cells: for cy in window.y0.div_euclid(side)..=(window.y1 - 1).div_euclid(side) {
            for cx in window.x0.div_euclid(side)..=(window.x1 - 1).div_euclid(side) {
                let cell = TexelRect::new(cx * side, cy * side, (cx + 1) * side, (cy + 1) * side);
                let Some(part) = meet(cell, whole) else {
                    continue;
                };
                let output = meet(
                    TexelRect::new(
                        part.x0 - CHUNK_GUTTER,
                        part.y0 - CHUNK_GUTTER,
                        part.x1 + CHUNK_GUTTER,
                        part.y1 + CHUNK_GUTTER,
                    ),
                    whole,
                )
                .unwrap_or(part);
                // G storage must fit. Its finite C read may be wider than a
                // texture; that is consumed through bounded recorded windows
                // below rather than drawing the picture unfiltered.
                if !fits(output) {
                    valid = false;
                    break 'cells;
                }
            }
        }
        if valid {
            break;
        }
        assert!(
            side != 1,
            "the texture backend cannot hold the smallest exact filter window; \
                 at least {MIN_FILTER_TEXTURE_SIDE} texels per side are required"
        );
        side = (side / 2).max(1);
    }
    // On a grid of whole chunks from the picture's corner, so a chunk keeps
    // its texels (and its cache) as the view moves.
    let mut chunks = Vec::new();
    for cy in window.y0.div_euclid(side)..=(window.y1 - 1).div_euclid(side) {
        for cx in window.x0.div_euclid(side)..=(window.x1 - 1).div_euclid(side) {
            let cell = TexelRect::new(cx * side, cy * side, (cx + 1) * side, (cy + 1) * side);
            if let Some(part) = meet(cell, whole) {
                chunks.push(part);
            }
        }
    }
    // Each chunk: the part it draws, the texels it filters (with a gutter),
    // and the window it reads.
    let jobs: Vec<(TexelRect, TexelRect, TexelRect, bool)> = chunks
        .iter()
        .map(|&part| {
            let out = meet(
                TexelRect::new(
                    part.x0 - CHUNK_GUTTER,
                    part.y0 - CHUNK_GUTTER,
                    part.x1 + CHUNK_GUTTER,
                    part.y1 + CHUNK_GUTTER,
                ),
                whole,
            )
            .unwrap_or(part);
            let input = input_for(out);
            (part, out, input, !fits(input))
        })
        .collect();
    // The own tiles' grid aimed once, at every window read.
    if node.strategy.get() == Strategy::Tiled {
        let reads = bounding_texels(jobs.iter().map(|job| job.2));
        aim(
            node,
            picture,
            reads.and_then(|reads| local(reads).intersection(&picture.geometry.cache_bounds)),
        );
    }
    if PLANNING.with(Cell::get) {
        PLAN_SCALE.with(|plan| plan.set(Some(scale)));
        for &(_, _, input, _) in &jobs {
            let _ = draw_window(node, picture, renderer, local(input), grouped);
        }
        PLAN_SCALE.with(|plan| plan.set(None));
        return Err(true);
    }
    if node.strategy.get() == Strategy::Live && !record_list(node, picture, renderer) {
        return Err(false);
    }
    let shown = if !grouped || members.is_empty() {
        picture.content
    } else if picture.crop.is_none() && !contains(picture.geometry.cache_bounds, region) {
        picture.content.union(&region)
    } else {
        picture.content
    };
    let corners = picture.composite.corners;
    let radii = <[f32; 4]>::from(corners);
    let mut parts = Vec::with_capacity(jobs.len());
    let keys: Vec<[i64; 4]> = jobs
        .iter()
        .map(|(part, ..)| [part.x0, part.y0, part.x1, part.y1])
        .collect();
    node.filtered_chunks
        .borrow_mut()
        .retain(|key, _| keys.contains(key));
    let own = node.own.borrow().clone();
    for (&(part, out, input, streamed), key) in jobs.iter().zip(keys) {
        let input_local = local(input);
        let mask = crate::cached::has_corners(corners).then(|| {
            crate::effect::CornerMask::new(
                [
                    (shown.x - input_local.x) * scale,
                    (shown.y - input_local.y) * scale,
                    (shown.x + shown.width - input_local.x) * scale,
                    (shown.y + shown.height - input_local.y) * scale,
                ],
                radii.map(|r| r * scale),
            )
        });
        let stamp = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            node.total_version().hash(&mut hasher);
            node.tile_version.get().hash(&mut hasher);
            (own.id(), own.record_count(), own.generation()).hash(&mut hasher);
            // Its tiles under the window (grown by a tile side, as
            // `visible_tiles` grows what it shows) and its members' as
            // recorded, by generation: a window drawn from them is stale
            // once one is recorded again.
            let grid = addressed(node, picture);
            let side = TILE_TEXELS / grid.geometry.texture_scale.max(f32::MIN_POSITIVE);
            tile_generations(node, Some((&grid, input_local.expand(side)))).hash(&mut hasher);
            for member in node.members.borrow().iter() {
                total_records(member).hash(&mut hasher);
            }
            format!(
                "{:?}{:?}{:?}{:?}{:?}{:?}",
                picture.filter, region, out, input, shown, mask
            )
            .hash(&mut hasher);
            scale.to_bits().hash(&mut hasher);
            hasher.finish()
        };
        let (source, mut filtered, kept) = {
            let mut entries = node.filtered_chunks.borrow_mut();
            let entry = entries
                .entry(key)
                .or_insert_with(|| (TextureCache::new(), TextureCache::new(), None));
            (entry.0.clone(), entry.1.clone(), entry.2)
        };
        if kept != Some(stamp) || !renderer.holds(&filtered) {
            let mut complete = true;
            let target = Size::new(
                u32::try_from(out.x1 - out.x0).unwrap_or(1),
                u32::try_from(out.y1 - out.y0).unwrap_or(1),
            );
            let job = crate::effect::FilterJob::new(
                std::sync::Arc::clone(&plan),
                (out.x0 - input.x0, out.y0 - input.y0),
                target,
                scale,
                mask,
            )
            // Every window is part of the picture's one canonical filter
            // lattice. Reduction grids are anchored at the picture origin,
            // not restarted at this input window's corner; otherwise a
            // wide blur can differ by one stored byte between partitions.
            .with_anchor((input.x0, input.y0));
            if streamed {
                let input_width = input.x1 - input.x0;
                let input_height = input.y1 - input.y0;
                let mut side = CHUNK_TEXELS;
                while !renderer.fits(Size::new(
                    u32::try_from(input_width.min(side)).unwrap_or(1),
                    u32::try_from(input_height.min(side)).unwrap_or(1),
                )) {
                    if side == 1 {
                        return Err(refuse(
                            node,
                            "a streamed filtered chunk's smallest input window does not fit",
                        ));
                    }
                    side = (side / 2).max(1);
                }
                // `Plan::run_streamed` may revisit the same source windows
                // for neighbouring output texels. Re-reading a WGPU window
                // is a synchronous transfer; retaining only the last one
                // turns a three-window blur into hundreds of GPU round
                // trips. Keep a byte-budgeted LRU working set instead. Its
                // resident memory is bounded independently of logical C, so
                // a small source's active stripe is loaded once without ever
                // assembling an arbitrarily large source implicitly.
                let loaded = RefCell::new(LoadedSet {
                    windows: std::collections::VecDeque::new(),
                    bytes: 0,
                });
                let failed = Cell::new(false);
                let streamed_complete = Cell::new(true);
                let renderer_cell = RefCell::new(&mut *renderer);
                let output = crate::effect::run_transfer_streamed(
                    TexelRect::new(0, 0, input_width, input_height),
                    &job,
                    |x, y| {
                        if x < 0 || y < 0 || x >= input_width || y >= input_height {
                            return [0; 4];
                        }
                        let tx0 = x.div_euclid(side) * side;
                        let ty0 = y.div_euclid(side) * side;
                        let window = TexelRect::new(
                            input.x0 + tx0,
                            input.y0 + ty0,
                            input.x0 + (tx0 + side).min(input_width),
                            input.y0 + (ty0 + side).min(input_height),
                        );
                        if !loaded.borrow().contains(window) {
                            source.invalidate();
                            let mut renderer = renderer_cell.borrow_mut();
                            let window_local = local(window);
                            let window_size = Size::new(
                                u32::try_from(window.x1 - window.x0).unwrap_or(1),
                                u32::try_from(window.y1 - window.y0).unwrap_or(1),
                            );
                            let mut window_complete = true;
                            // Every streamed window is on the same global
                            // picture lattice as the ordinary input texture.
                            let record = match (i32::try_from(window.x0), i32::try_from(window.y0))
                            {
                                (Ok(wx), Ok(wy)) => record_window(
                                    &mut **renderer,
                                    &source,
                                    window_size,
                                    scale,
                                    region.position(),
                                    (wx, wy),
                                    None,
                                    |r| {
                                        window_complete =
                                            draw_window(node, picture, r, window_local, grouped);
                                    },
                                ),
                                _ => record_at(
                                    &mut **renderer,
                                    &source,
                                    window_size,
                                    scale,
                                    region.position(),
                                    window_local.position(),
                                    None,
                                    |r| {
                                        window_complete =
                                            draw_window(node, picture, r, window_local, grouped);
                                    },
                                ),
                            };
                            streamed_complete.set(streamed_complete.get() && window_complete);
                            let image = (!matches!(record, Record::Uncacheable))
                                .then(|| renderer.export_transfer_image(&source))
                                .flatten();
                            let Some(image) = image else {
                                failed.set(true);
                                return [0; 4];
                            };
                            let bytes = image
                                .bytes_for(crate::TransferEncoding::EncodedSrgbPremultipliedRgba8);
                            crate::diagnostics::add(|local| &local.streamed_filter_windows, 1);
                            loaded.borrow_mut().push(Loaded {
                                window,
                                width: image.size.width as usize,
                                bytes,
                            });
                        }
                        loaded
                            .borrow_mut()
                            .sample(window, input, x, y)
                            .unwrap_or_else(|| {
                                failed.set(true);
                                [0; 4]
                            })
                    },
                );
                complete &= streamed_complete.get();
                if failed.get() {
                    return Err(refuse(
                        node,
                        "a streamed filtered chunk's input window could not be exported",
                    ));
                }
                let image = crate::TransferImage {
                    size: job.size(),
                    scale,
                    encoding: crate::TransferEncoding::EncodedSrgbPremultipliedRgba8,
                    bytes: std::sync::Arc::from(output),
                };
                let Some(imported) = renderer.import_transfer_image(&image) else {
                    return Err(refuse(
                        node,
                        "a streamed filtered chunk's output could not be imported",
                    ));
                };
                renderer.inherit_reader_provenance(&source, &imported);
                filtered = imported;
                if let Some(entry) = node.filtered_chunks.borrow_mut().get_mut(&key) {
                    entry.1.clone_from(&filtered);
                }
                crate::diagnostics::add(|local| &local.streamed_filter_chunks, 1);
            } else {
                source.invalidate();
                let size = Size::new(
                    u32::try_from(input.x1 - input.x0).unwrap_or(1),
                    u32::try_from(input.y1 - input.y0).unwrap_or(1),
                );
                // Every chunk is a window of the filtered picture's global
                // texel grid, at its exact offset (D44 R1').
                let draw =
                    |r: &mut R| complete = draw_window(node, picture, r, input_local, grouped);
                let record = match (i32::try_from(input.x0), i32::try_from(input.y0)) {
                    (Ok(x), Ok(y)) => record_window(
                        renderer,
                        &source,
                        size,
                        scale,
                        region.position(),
                        (x, y),
                        None,
                        draw,
                    ),
                    _ => record_at(
                        renderer,
                        &source,
                        size,
                        scale,
                        region.position(),
                        input_local.position(),
                        None,
                        draw,
                    ),
                };
                if matches!(record, Record::Uncacheable) {
                    return Err(refuse(
                        node,
                        "a filtered chunk's window could not be recorded",
                    ));
                }
                if !renderer.filter_texture(&source, &filtered, &job) {
                    return Err(false);
                }
            }
            if let Some(entry) = node.filtered_chunks.borrow_mut().get_mut(&key) {
                entry.2 = complete.then_some(stamp);
            }
        }
        // The part it owns, by edges its neighbours compute alike; open
        // where it meets the filtered picture's own edge.
        let open = everything(whole_local);
        let at =
            |texel: i64, origin: f32| (f64::from(origin) + texel as f64 / f64::from(scale)) as f32;
        let edges = [
            if part.x0 == whole.x0 {
                open[0]
            } else {
                at(part.x0, region.x)
            },
            if part.y0 == whole.y0 {
                open[1]
            } else {
                at(part.y0, region.y)
            },
            if part.x1 == whole.x1 {
                open[2]
            } else {
                at(part.x1, region.x)
            },
            if part.y1 == whole.y1 {
                open[3]
            } else {
                at(part.y1, region.y)
            },
        ];
        parts.push(Chunk {
            texture: filtered,
            bounds: local(out),
            edges,
        });
    }
    Ok(Chunks {
        parts,
        shown,
        whole: whole_local,
        scale,
    })
}

/// Draws what a picture holds over `rect` (its layout space, the current
/// space): its backdrop, its own plane (its tiles there, or its texture),
/// and, `grouped`, its members. `false` when some own tile there is not
/// recorded yet.
fn draw_window<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    rect: Rectangle,
    grouped: bool,
) -> bool {
    let flat = Composite::new(FilterQuality::Bilinear);
    if let Some((texture, bounds)) = node.backdrop_drawn.borrow().clone() {
        renderer.draw_cached_in_viewport(&texture, bounds, bounds, rect, flat.clone());
    }
    let mut complete = true;
    if node.strategy.get() == Strategy::Tiled {
        let grid = addressed(node, picture);
        let visible = visible_tiles(&grid, &flat, rect, device_scale(renderer));
        want(node, &visible);
        if !PLANNING.with(Cell::get) {
            let wanted = visible.len();
            let shown = recorded(node, visible);
            complete = shown.len() == wanted;
            for (texture, tile) in shown {
                if renderer.reader_derived(&texture) {
                    renderer.mark_reader_recording();
                }
                draw_tile(renderer, &texture, &grid, &tile, tile.texture, rect, &flat);
            }
        }
    } else {
        let own = node.own.borrow().clone();
        let extent = picture.geometry.cache_bounds;
        if renderer.reader_derived(&own) {
            renderer.mark_reader_recording();
        }
        renderer.draw_cached_in_viewport(&own, extent, extent, rect, flat);
    }
    if grouped {
        render_members(node, renderer, None, picture.perspective, None, rect);
    }
    complete
}

/// The level a filtered picture of `size` texels over `bounds` at `scale`
/// texels per unit is drawn at under `composite`: the finest any point of
/// `bounds` needs, its texels per unit and its size; `None` when it is not
/// minified.
fn mip_level<R: SnapshotRenderer>(
    renderer: &R,
    composite: &Composite,
    bounds: Rectangle,
    scale: f32,
    size: Size<u32>,
) -> Option<(u32, f32, Size<u32>)> {
    let map = composite.transform.flatten();
    let points = [
        Point::new(bounds.x, bounds.y),
        Point::new(bounds.x + bounds.width, bounds.y),
        Point::new(bounds.x, bounds.y + bounds.height),
        Point::new(bounds.x + bounds.width, bounds.y + bounds.height),
        bounds.center(),
    ];
    let mut stretch = 0.0_f32;
    for point in points {
        stretch = stretch.max(stretch_at(map, point)?);
    }
    let stretch = stretch * device_scale(renderer);
    if stretch.is_nan() || stretch <= 0.0 {
        return None;
    }
    let level = (scale / stretch).log2().floor();
    if level.is_nan() || level < 1.0 {
        return None;
    }
    let level = (level as u32).min(MAX_LEVEL);
    let level_scale = scale / (1_u32 << level) as f32;
    let reduced = Size::new(
        size.width.div_ceil(1 << level),
        size.height.div_ceil(1 << level),
    );
    Some((level, level_scale, reduced))
}

/// The reduced level `slot` keeps, if it is `level` reduced from the
/// filtered picture of `stamp` and still held: valid whether or not the
/// full-resolution picture it was reduced from is (D88).
fn kept_mip<R: SnapshotRenderer>(
    slot: &RefCell<Option<(u32, u64, TextureCache)>>,
    renderer: &R,
    level: u32,
    stamp: u64,
) -> Option<TextureCache> {
    slot.borrow()
        .as_ref()
        .filter(|(at, from, texture)| *at == level && *from == stamp && renderer.holds(texture))
        .map(|(_, _, texture)| texture.clone())
}

/// The filtered picture's prefiltered level for `composite`, as [`mip`]
/// picks one for a layer's own texture: the finest any point of `bounds`
/// needs; `None` when it is not minified.
#[allow(clippy::too_many_arguments)]
fn filtered_mip<R: SnapshotRenderer>(
    slot: &RefCell<Option<(u32, u64, TextureCache)>>,
    renderer: &mut R,
    composite: &Composite,
    filtered: &TextureCache,
    bounds: Rectangle,
    scale: f32,
    size: Size<u32>,
    stamp: u64,
) -> Option<(TextureCache, f32, Size<u32>)> {
    // R4 is the first projection of a directly recorded reader lattice.
    // Its native-storage mip policy is applied per destination pixel by the
    // compositor. Ordinary CSS pictures retain the existing Q-R6 reducer.
    if renderer.reader_derived(filtered) {
        return None;
    }
    let (level, level_scale, reduced) = mip_level(renderer, composite, bounds, scale, size)?;
    let note = |texture: &TextureCache| {
        crate::diagnostics::local(|local| {
            local
                .filtered_reduction
                .set(Some(crate::testing::FilteredReduction {
                    bounds,
                    scale,
                    filtered: filtered.id(),
                    reduced: texture.id(),
                    level,
                }));
        });
    };
    if let Some(texture) = kept_mip(slot, renderer, level, stamp) {
        note(&texture);
        return Some((texture, level_scale, reduced));
    }
    let texture = TextureCache::new();
    if !renderer.reduce(
        filtered,
        &texture,
        level,
        (0, 0),
        reduced,
        level_scale,
        None,
    ) {
        return None;
    }
    note(&texture);
    *slot.borrow_mut() = Some((level, stamp, texture.clone()));
    Some((texture, level_scale, reduced))
}

/// A filtered layer drawn unfiltered: logged once per layer.
fn refuse(node: &Node, why: &str) -> bool {
    if node.filtered_stamp.replace(Some(u64::MAX)) != Some(u64::MAX) {
        log::warn!("{why}: drawn unfiltered");
    }
    false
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
fn render_context<R: SnapshotRenderer>(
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
        to_current.unwrap_or(Matrix3d::IDENTITY),
        &[],
        clip,
        true,
        viewport,
        &mut planes,
        &mut ids,
    );
    // A planning pass collects planes without their tiles' pieces: what is
    // noted for hit testing and glass is the drawing pass's.
    if PLANNING.with(Cell::get) {
        plan_backdrops_3d(node, renderer, &planes, &ids);
        renderer.draw_context(&planes, viewport);
        return;
    }
    // D81/D109: a context stays one depth-ordered run block. Backdrop panes
    // inside it are logical Reader/P groups in that block, not legacy
    // prefix textures baked piece by piece (which both introduced stores and
    // lost the reverse dependency of crossing planes). Named inputs are
    // resolved here through the same immutable SourceRead boundary as flat
    // grouped glass.
    context_grouped_backdrops(node, renderer, &mut planes, &mut ids);
    let placing = crate::record::placing();
    if placing {
        let frame = renderer.frame();
        let space = renderer.recording();
        let device_scale = renderer.scale_factor();
        let to_device = in_own_pixels(
            renderer,
            Homography::from(
                iced_animate::transform::Affine::with_scale(device_scale, device_scale)
                    * iced_animate::transform::Affine::from(renderer.transformation()),
            ),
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
                scale: device_scale,
                to_device,
                space,
                surface,
                stamp,
            });
            if first || space.is_none() {
                let scale = renderer.scale_factor() * renderer.transformation().scale_factor();
                node.context
                    .borrow_mut()
                    .get_or_insert_with(Default::default)
                    .update(scale, &planes, &ids);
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
                (renderer.frames_of(), own.id()),
                ContextSource {
                    node: Rc::downgrade(node),
                },
            );
        });
    }
    // With backdrop filters on planes: drawn piece by piece, each piece of a
    // filtered plane over what is painted before it (`context_with_backdrops`).
    let drawn = if planes.iter().any(|plane| plane.glass.is_some()) {
        None
    } else {
        context_with_backdrops(node, renderer, &planes, &ids)
    };
    // Glass over it reads its pieces as drawn, their backdrops in them (the
    // class of review r1 finding 6); hit testing keeps the planes.
    if placing
        && let Some(drawn) = &drawn
        && let Some(part) = node.context_parts.borrow_mut().last_mut()
    {
        part.planes.clone_from(drawn);
    }
    renderer.draw_context(drawn.as_deref().unwrap_or(&planes), viewport);
}

fn context_group_reader(output: &ContextPlane, picture: &Picture) -> ContextPlane {
    let mut reader = output.clone();
    reader.bounds = picture.geometry.cache_bounds;
    reader.content = picture.content;
    reader.shape = Some(picture.content);
    reader.window = None;
    reader.sample_grid = None;
    reader.sample_owned = None;
    reader.sample_only = false;
    reader.sample_family = crate::sampling::fresh_family();
    reader.warp = None;
    reader.corners = picture.composite.corners;
    reader.opacity = 1.0;
    reader.op = crate::runs::RunOp::Over;
    reader.glass = None;
    reader
}

/// Carries backdrop panes collected inside a 3D context into the exact
/// composition-run graph. The enclosing context remains one painting block;
/// every role keeps the plane's support and nested-context provenance, so
/// depth still selects the prefix independently at every partition region.
fn context_grouped_backdrops<R: SnapshotRenderer>(
    context: &Rc<Node>,
    renderer: &mut R,
    planes: &mut Vec<ContextPlane>,
    ids: &mut Vec<TextureCacheId>,
) {
    if !crate::runs::enabled() {
        return;
    }
    let mut handled = std::collections::HashSet::new();
    for (first, pane) in backdrop_planes(context, ids) {
        let identity = pane.surface();
        if !handled.insert(identity.id()) {
            continue;
        }
        let Some(picture) = pane.picture.get() else {
            continue;
        };
        // The collected plane is already this layer's canonical P role.
        // A grouped layer may hold a flattened P surface; an ungrouped one
        // uses its own recorded picture. Neither needs another semantic
        // context store merely to participate in the glass graph.
        if picture.backdrop.is_none() {
            continue;
        }
        let Some(plane) = planes.get(first) else {
            continue;
        };
        let drawn = plane_composite(plane);
        let read = prepare_grouped_glass_read(&pane, &picture, renderer, Some(&drawn));
        let Some((backdrops, source)) =
            grouped_backdrops(read, || plane.cache.clone(), || plane.cache.clone())
        else {
            continue;
        };
        let Some((list, effect)) = &picture.backdrop else {
            continue;
        };
        let indices: Vec<_> = ids
            .iter()
            .enumerate()
            .filter_map(|(index, id)| (*id == pane.own.borrow().id()).then_some(index))
            .collect();
        let post_filter = context_group_filter(&picture, renderer, planes, &indices, &indices);
        let opacity = picture.composite.opacity.clamp(0.0, 1.0);
        let frost = grouped_frost(&picture, list);
        let authored_scope = authored_scope(&pane, &backdrops[0]);
        let mut owns_reader = true;
        let mut reader_template = None;
        for &index in &indices {
            let Some(output) = planes.get_mut(index) else {
                continue;
            };
            let mut reader = context_group_reader(output, &picture);
            if owns_reader {
                reader_template = Some(reader.clone());
            }
            // Keep the logical Reader independent of physical P windows:
            // selecting a later tile must not cull the group's only reader.
            empty_group_reader(&mut reader);
            reader.sample_only = false;
            owns_reader = false;

            output.opacity = 1.0;
            output.op = crate::runs::RunOp::Replace { opacity };
            output.glass = Some(crate::runs::GlassPlane {
                identity: identity.id(),
                // The renderer replaces this placeholder with the actual
                // target root immediately before enqueueing the context.
                root: identity.id(),
                authored_scope,
                backdrop: backdrops[0].clone(),
                reader: Box::new(reader),
                source: source.clone(),
                picture: Some(output.cache.clone()),
                post_filter: post_filter.clone(),
                picture_version: pane.picture_version(),
                publication: pane.glass_publication.borrow().clone(),
                frost: frost.clone(),
                mirror: effect.edge() == crate::effect::BackdropEdge::Mirror,
                filtered: None,
            });
        }
        if let Some(reader) = reader_template {
            for backdrop in backdrops {
                let source = match &backdrop {
                    crate::runs::GlassBackdrop::Named(named) => named.cache.clone(),
                    crate::runs::GlassBackdrop::Prepared(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
                    | crate::runs::GlassBackdrop::NamedTransparent
                    | crate::runs::GlassBackdrop::Root => source.clone(),
                };
                let mut outer = reader.clone();
                outer.opacity = 1.0;
                outer.op = crate::runs::RunOp::Replace { opacity };
                outer.glass = Some(crate::runs::GlassPlane {
                    identity: identity.id(),
                    root: identity.id(),
                    authored_scope,
                    backdrop,
                    reader: Box::new(reader.clone()),
                    source,
                    picture: None,
                    post_filter: post_filter.clone(),
                    picture_version: pane.picture_version(),
                    publication: pane.glass_publication.borrow().clone(),
                    frost: frost.clone(),
                    mirror: effect.edge() == crate::effect::BackdropEdge::Mirror,
                    filtered: None,
                });
                planes.push(outer);
                ids.push(pane.own.borrow().id());
            }
        }
    }
}

fn context_filter_outputs(
    plane: &ContextPlane,
    planned: &BoundedGroupFilter,
    source_bounds: Rectangle,
    scale: f32,
) -> Vec<ContextPlane> {
    let local = |rect: iced_animate::filter::chain::TexelRect| Rectangle {
        x: (f64::from(source_bounds.x) + rect.x0 as f64 / f64::from(scale)) as f32,
        y: (f64::from(source_bounds.y) + rect.y0 as f64 / f64::from(scale)) as f32,
        width: ((rect.x1 - rect.x0) as f64 / f64::from(scale)) as f32,
        height: ((rect.y1 - rect.y0) as f64 / f64::from(scale)) as f32,
    };
    let output_bounds = planned.output_bounds;
    let output_family = crate::sampling::fresh_family();
    let multipart = planned.parts.len() > 1;
    planned
        .parts
        .iter()
        .map(|part| {
            let mut output = plane.clone();
            output.bounds = local(part.output);
            // G covers the filter's complete output extent, including spill.
            // The retained destination clip still cuts G later.
            output.content = output_bounds;
            output.shape = Some(output_bounds);
            output.corners = iced_core::border::Radius::default();
            output.opacity = 1.0;
            output.op = crate::runs::RunOp::Over;
            output.glass = None;
            output.window = multipart.then_some((output_bounds, scale));
            output.sample_grid = None;
            let owned = local(part.owned);
            output.sample_owned = multipart.then_some([
                owned.x,
                owned.y,
                owned.x + owned.width,
                owned.y + owned.height,
            ]);
            output.sample_only = false;
            output.sample_family = output_family;
            output
        })
        .collect()
}

/// The one intentional post-C CSS stage of a context glass group. Its C
/// roles live in the pane's local lattice; its G coverage is carried by the
/// original context support/nested-order geometry, so no context surface is
/// introduced merely to apply the filter.
fn context_group_filter<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &R,
    planes: &[ContextPlane],
    role_indices: &[usize],
    source_indices: &[usize],
) -> Option<std::sync::Arc<crate::runs::GroupFilter>> {
    if picture.filter.is_identity() {
        return None;
    }
    let first = *role_indices.first()?;
    let plane = planes.get(first)?;
    // A tiled P is still one semantic source lattice. Each plane's `layer()`
    // is its bounded storage window; their union is the one logical C input.
    // Include sample-only witnesses: they own source texels even though they
    // have no visible role footprint.
    let source_bounds = source_indices
        .iter()
        .filter_map(|&index| planes.get(index).map(ContextPlane::layer))
        .reduce(|whole, window| whole.union(&window))?;
    let output_content = picture.content;
    let scale = picture.geometry.texture_scale;
    let planned = match bounded_group_filter(picture, renderer, source_bounds, output_content) {
        Ok(planned) => planned,
        Err(Filtered::Nothing) => {
            return Some(std::sync::Arc::new(crate::runs::GroupFilter {
                filter: picture.filter.clone(),
                source_bounds,
                output_bounds: Rectangle::new(source_bounds.position(), Size::ZERO),
                output_content,
                local_to_run: plane.transform,
                local_reader: plane.clone(),
                local_pictures: Vec::new(),
                output_planes: Vec::new(),
                parts: Vec::new(),
            }));
        }
        Err(Filtered::PastOneTexture) => {
            panic!(
                "the device limit cannot hold one post-C output texel plus its exact \
                 reconstruction gutter"
            )
        }
        Err(
            Filtered::Done { .. } | Filtered::Failed | Filtered::Unprepared | Filtered::Refused(_),
        ) => {
            panic!("unexpected post-C planning result")
        }
    };
    let output_bounds = planned.output_bounds;
    let localise = |mut plane: ContextPlane| {
        plane.transform = Matrix3d::IDENTITY;
        plane.support = Some(crate::runs::FLAT_SUPPORT);
        plane.nested_order.clear();
        plane.clip = None;
        plane.warp = None;
        plane.block = 0;
        plane.op = crate::runs::RunOp::Over;
        plane.opacity = 1.0;
        plane.glass = None;
        plane
    };
    let mut local_reader = localise(plane.clone());
    local_reader.bounds = picture.geometry.cache_bounds;
    local_reader.content = picture.content;
    local_reader.shape = Some(picture.content);
    local_reader.window = None;
    local_reader.sample_grid = None;
    local_reader.sample_owned = None;
    local_reader.sample_only = false;
    local_reader.sample_family = crate::sampling::fresh_family();

    let local_pictures = source_indices
        .iter()
        .filter_map(|&index| planes.get(index).cloned())
        .map(localise)
        .collect();
    let output_planes = context_filter_outputs(plane, &planned, source_bounds, scale);
    let parts = planned
        .parts
        .iter()
        .zip(&output_planes)
        .map(|(part, output)| crate::runs::GroupFilterPart {
            job: part.job.clone(),
            source_bounds: part.source_bounds,
            streamed: part.streamed,
            output: output.clone(),
        })
        .collect();
    Some(std::sync::Arc::new(crate::runs::GroupFilter {
        filter: picture.filter.clone(),
        source_bounds,
        output_bounds,
        output_content,
        local_to_run: plane.transform,
        local_reader,
        local_pictures,
        output_planes,
        parts,
    }))
}

/// The layer of `root`'s subtree whose own texture is `id`.
fn find_layer(root: &Rc<Node>, id: TextureCacheId) -> Option<Rc<Node>> {
    if root.own.borrow().id() == id {
        return Some(Rc::clone(root));
    }
    let members = root.members.borrow().clone();
    members.iter().find_map(|member| find_layer(member, id))
}

/// The own textures of `root` and every layer under it.
fn subtree_ids(root: &Node, into: &mut std::collections::HashSet<TextureCacheId>) {
    let _ = into.insert(root.own.borrow().id());
    for member in root.members.borrow().iter() {
        subtree_ids(member, into);
    }
}

/// The planes of a 3D context (`ids` per plane) with a backdrop filter:
/// their layers, by plane index — whether they read their backdrop root or
/// a named source (review r1 finding 8), and the context's own root, whose
/// backdrop `render` prepares (finding 9).
fn backdrop_planes(context: &Rc<Node>, ids: &[TextureCacheId]) -> Vec<(usize, Rc<Node>)> {
    let mut found = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        let Some(layer) = find_layer(context, *id) else {
            continue;
        };
        let filters = layer.picture.get().is_some_and(|picture| {
            picture
                .backdrop
                .as_ref()
                .is_some_and(|(list, _)| !list.is_none())
        });
        if filters {
            found.push((index, layer));
        }
    }
    found
}

/// How a 3D plane's composite is drawn: the map from its layout space to
/// the space the context is drawn into, and its clip — what
/// `prepare_backdrop` places a named source by.
fn plane_composite(plane: &ContextPlane) -> Composite {
    Composite::new(plane.filter)
        .transform(Transform::from(plane.transform))
        .clip(plane.clip.clone())
}

/// Planning: what a 3D plane's backdrop needs from outside the context —
/// the tiles of the layers painted before the context, or of a named
/// source, as `prepare_backdrop` plans them. (The context's root plans its
/// own in `render`.)
fn plan_backdrops_3d<R: SnapshotRenderer>(
    context: &Rc<Node>,
    renderer: &mut R,
    planes: &[ContextPlane],
    ids: &[TextureCacheId],
) {
    for (index, pane) in backdrop_planes(context, ids) {
        if Rc::ptr_eq(&pane, context) {
            continue;
        }
        let Some(picture) = pane.picture.get() else {
            continue;
        };
        let Some((list, backdrop)) = &picture.backdrop else {
            continue;
        };
        if backdrop.source().is_some() {
            let drawn = plane_composite(&planes[index]);
            prepare_backdrop(&pane, &picture, renderer, Some(&drawn), true);
            continue;
        }
        let Some(path) = backdrop_path(&pane) else {
            continue;
        };
        let Some(at) = path.iter().position(|layer| Rc::ptr_eq(layer, context)) else {
            continue;
        };
        if at == 0 {
            continue;
        }
        let Some(to_pane) = pane_from_root(&path) else {
            continue;
        };
        let scale = picture.geometry.texture_scale;
        let (rect, _) = backdrop_rect(&picture, list, backdrop);
        PLAN_SCALE.with(|plan| plan.set(Some(scale)));
        render_prefix(&path[..=at], 0, renderer, Some(to_pane), None, rect);
        PLAN_SCALE.with(|plan| plan.set(None));
    }
}

/// A 3D context with backdrop filters on its planes (Q9), drawn exactly:
/// its planes ordered once (`scene::order`) and drawn piece by piece in
/// that order (`ContextPlane::piece`); each piece of a filtered plane shows
/// its own backdrop — everything painted before that piece, from the
/// plane's backdrop root: the layers painted before the context (when the
/// root is outside it, `render_prefix`) and the context's pieces ordered
/// before it, its own and its descendants' left out — drawn in the plane's
/// own grid (through its projection), filtered (mirrored at its box by
/// default), and under its own texture, so its corners and opacity apply to
/// both, as in 2D. Pieces of one plane with the same prefix share one
/// backdrop. `None` when no plane has a backdrop filter.
///
/// The pieces are resolved in their order, each reading the pieces before
/// it as they are drawn — their own backdrops in them (review r1
/// finding 6) — except its backdrop root's own plane, which, as in 2D
/// (`render_prefix`), shows without its own effects, its backdrop
/// included. A plane reading a named source (finding 8) and the context's
/// root (finding 9) have one backdrop for all their pieces, prepared in
/// their grid as a layer drawn flat has (`prepare_backdrop`). A filtered
/// plane's filter applies to its backdrop and picture as one group
/// (finding 7, `compose_plane`).
#[allow(clippy::too_many_lines)] // one context, read top to bottom
fn context_with_backdrops<R: SnapshotRenderer>(
    context: &Rc<Node>,
    renderer: &mut R,
    planes: &[ContextPlane],
    ids: &[TextureCacheId],
) -> Option<Vec<ContextPlane>> {
    let panes = backdrop_planes(context, ids);
    if panes.is_empty() {
        return None;
    }
    let scale = renderer.scale_factor() * renderer.transformation().scale_factor();
    let scene: Vec<iced_animate::transform::scene::Plane> =
        planes.iter().map(ContextPlane::as_scene_plane).collect();
    let fragments = iced_animate::transform::scene::order(&scene, scale);
    let mut drawn: Vec<ContextPlane> = fragments
        .iter()
        .map(|fragment| {
            let mut piece = planes[fragment.plane].clone();
            piece.piece = Some(fragment.polygon.clone());
            piece
        })
        .collect();
    // Each pane, by its plane: how its backdrop is made.
    let mut readers: std::collections::HashMap<usize, (Rc<Node>, Reads)> =
        std::collections::HashMap::new();
    for (index, pane) in &panes {
        for kept in pane.backdrops_3d.borrow_mut().values_mut() {
            kept.used = false;
        }
        let plane = &planes[*index];
        // A plane in tiles is not given a backdrop (deferred with D4).
        let tiled = planes
            .iter()
            .filter(|other| other.cache.id() == plane.cache.id())
            .count()
            > 1
            || plane.window.is_some();
        if tiled {
            let _ = refuse(
                pane,
                "a backdrop filter on a tiled plane of a 3D context (D4)",
            );
            continue;
        }
        let Some(picture) = pane.picture.get() else {
            continue;
        };
        let named = picture
            .backdrop
            .as_ref()
            .is_some_and(|(_, backdrop)| backdrop.source().is_some());
        let reads = if Rc::ptr_eq(pane, context) {
            // Prepared in `render`, before the context was collected.
            Reads::Prepared
        } else if named {
            let drawn = plane_composite(plane);
            prepare_backdrop(pane, &picture, renderer, Some(&drawn), true);
            Reads::Prepared
        } else {
            // What it may read: the root's subtree when the root is in the
            // context, else the whole context; never itself or what is
            // under it.
            let Some(path) = backdrop_path(pane) else {
                continue;
            };
            let context_at = path.iter().position(|layer| Rc::ptr_eq(layer, context));
            let mut allowed = std::collections::HashSet::new();
            subtree_ids(
                if context_at.is_some() {
                    context
                } else {
                    &path[0]
                },
                &mut allowed,
            );
            let mut own = std::collections::HashSet::new();
            subtree_ids(pane, &mut own);
            let root_id = path[0].own.borrow().id();
            Reads::Prefix {
                path,
                context_at,
                allowed,
                own,
                root_id,
                prefix: 0,
            }
        };
        let _ = readers.insert(*index, (Rc::clone(pane), reads));
    }
    for (k, fragment) in fragments.iter().enumerate() {
        let id = ids[fragment.plane];
        if let Some((pane, reads)) = readers.get(&fragment.plane) {
            let plane = &planes[fragment.plane];
            let texture = match reads {
                Reads::Prepared => {
                    let backdrop = pane.backdrop_drawn.borrow().clone();
                    backdrop.and_then(|backdrop| compose_plane(pane, renderer, plane, &backdrop, 0))
                }
                Reads::Prefix {
                    path,
                    context_at,
                    allowed,
                    own,
                    root_id,
                    prefix,
                } => backdrop_3d(
                    pane,
                    renderer,
                    planes,
                    &drawn[..k],
                    &fragments[..k],
                    *prefix,
                    plane,
                    path,
                    *context_at,
                    *root_id,
                    allowed,
                    own,
                    ids,
                ),
            };
            if let Some(texture) = texture {
                drawn[k].set_source(texture);
            }
        }
        // What each prefix reader may read of this piece: the pieces before
        // its own, as drawn.
        for (index, (_, reads)) in &mut readers {
            if let Reads::Prefix {
                allowed,
                own,
                prefix,
                ..
            } = reads
                && fragment.plane != *index
                && allowed.contains(&id)
                && !own.contains(&id)
            {
                *prefix = k + 1;
            }
        }
    }
    for (_, pane) in &panes {
        pane.backdrops_3d.borrow_mut().retain(|_, kept| kept.used);
    }
    Some(drawn)
}

/// How a 3D plane's backdrop is made (`context_with_backdrops`).
enum Reads {
    /// Prepared already in the plane's grid (`prepare_backdrop`):
    /// `backdrop_drawn`.
    Prepared,
    /// From its backdrop root along `path` (`context_at` the context's
    /// place on it): what of the context it may read (`allowed`, never
    /// `own`), the root's own texture, and how many pieces before the
    /// current one count.
    Prefix {
        path: Vec<Rc<Node>>,
        context_at: Option<usize>,
        allowed: std::collections::HashSet<TextureCacheId>,
        own: std::collections::HashSet<TextureCacheId>,
        root_id: TextureCacheId,
        prefix: usize,
    },
}

/// The texture of plane `plane` (the layer `pane`) for a piece whose
/// backdrop is the pieces `before` (ordered; `drawn` as they are drawn), as
/// far as `prefix` of them count (see `context_with_backdrops`): the
/// backdrop drawn in the plane's own grid, filtered, under the plane's own
/// picture (`compose_plane`). `None` when it cannot be made (logged where
/// it is a limit).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn backdrop_3d<R: SnapshotRenderer>(
    pane: &Rc<Node>,
    renderer: &mut R,
    planes: &[ContextPlane],
    drawn: &[ContextPlane],
    before: &[iced_animate::transform::scene::Fragment],
    prefix: usize,
    plane: &ContextPlane,
    path: &[Rc<Node>],
    context_at: Option<usize>,
    root_id: TextureCacheId,
    allowed: &std::collections::HashSet<TextureCacheId>,
    own: &std::collections::HashSet<TextureCacheId>,
    ids: &[TextureCacheId],
) -> Option<TextureCache> {
    use iced_animate::filter::chain::TexelRect;
    let picture = pane.picture.get()?;
    let (list, backdrop) = picture.backdrop.as_ref()?;
    let scale = picture.geometry.texture_scale;
    let content = picture.content;
    let mirror = backdrop.edge() == crate::effect::BackdropEdge::Mirror;
    let (rect, size) = backdrop_rect(&picture, list, backdrop);
    let texels = |v: f32| (v * scale).round() as i64;
    if !renderer.fits(size) {
        let _ = refuse(
            pane,
            "a backdrop filter's backdrop is past one texture (D4)",
        );
        return None;
    }
    // From the space the context is drawn into to the plane's own: the
    // inverse of its projection, over the region the backdrop covers.
    let projection = plane.transform.flatten();
    let into_plane = projection.inverse()?;
    let Some(region) = ClipPolygon::mapped_rect(projection, rect) else {
        let _ = refuse(
            pane,
            "a backdrop filter on a plane seen across the eye's plane",
        );
        return None;
    };
    // The pieces painted before it that it may read, cut to their clips and
    // to the region, carried into the plane's grid.
    let carried = matrix_of_homography(into_plane);
    let mut pieces = Vec::new();
    for (fragment, as_drawn) in before[..prefix.min(before.len())].iter().zip(drawn) {
        let id = ids[fragment.plane];
        if !allowed.contains(&id) || own.contains(&id) {
            continue;
        }
        // As drawn, its own backdrop under it (finding 6); the root's own
        // plane without its own effects, its backdrop among them (as
        // `render_prefix` draws it).
        let source = if id == root_id {
            &planes[fragment.plane]
        } else {
            as_drawn
        };
        let mut outline = fragment.polygon.clone();
        if let Some(clip) = &source.clip {
            outline = clip.cut(&outline);
        }
        // Carried whole when it can be (the backdrop texture's own extent
        // bounds what is drawn, with no edge of its own); cut to the region
        // first only where a point does not map — past the plane's horizon.
        let carry = |outline: &[Point]| {
            outline
                .iter()
                .map(|point| into_plane.map_point(*point))
                .collect::<Option<Vec<Point>>>()
                .filter(|points| points.iter().all(|p| p.x.is_finite() && p.y.is_finite()))
        };
        let outline = if let Some(carried) = carry(&outline) {
            carried
        } else {
            let mut cut = region.cut(&outline);
            cut.dedup();
            if cut.len() > 1 && cut.first() == cut.last() {
                let _ = cut.pop();
            }
            if cut.len() < 3 {
                continue;
            }
            let Some(carried) = carry(&cut) else {
                continue;
            };
            carried
        };
        if outline.len() < 3 {
            continue;
        }
        let mut piece = source.clone();
        piece.transform = carried * source.transform;
        piece.clip = None;
        piece.piece = Some(outline);
        // The root's own plane without its own effects (as `render_prefix`).
        if id == root_id {
            piece.opacity = 1.0;
        }
        pieces.push(piece);
    }
    let outside = context_at.filter(|at| *at > 0);
    let to_pane = if outside.is_some() {
        Some(pane_from_root(path)?)
    } else {
        None
    };
    let stamp = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        if outside.is_some() {
            backdrop_stamp(pane).hash(&mut hasher);
        }
        path[context_at.unwrap_or(0)]
            .total_version()
            .hash(&mut hasher);
        total_records(&path[context_at.unwrap_or(0)]).hash(&mut hasher);
        format!(
            "{pieces:?}{:?}{list:?}{backdrop:?}{rect:?}",
            to_pane.map(Matrix3d::to_array),
        )
        .hash(&mut hasher);
        // The pieces as drawn: another plane's texture with its backdrop is
        // made again under the same name.
        for piece in &pieces {
            (piece.cache.id(), piece.cache.record_count()).hash(&mut hasher);
        }
        pane.version.get().hash(&mut hasher);
        scale.to_bits().hash(&mut hasher);
        hasher.finish()
    };
    let kept = {
        let mut kept = pane.backdrops_3d.borrow_mut();
        let entry = kept.entry(prefix).or_insert_with(Backdrop3d::new);
        entry.used = true;
        entry.clone()
    };
    let box_texels = TexelRect::new(
        texels(content.x - rect.x),
        texels(content.y - rect.y),
        texels(content.x - rect.x) + texels(content.width).max(1),
        texels(content.y - rect.y) + texels(content.height).max(1),
    );
    let bounds = Rectangle {
        x: rect.x + box_texels.x0 as f32 / scale,
        y: rect.y + box_texels.y0 as f32 / scale,
        width: (box_texels.x1 - box_texels.x0) as f32 / scale,
        height: (box_texels.y1 - box_texels.y0) as f32 / scale,
    };
    if kept.stamp != Some(stamp) || !renderer.holds(&kept.filtered) {
        // What lies behind: the layers before the context, then its pieces.
        // Made again: recorded whatever the texture last held.
        kept.source.invalidate();
        let behind = |r: &mut R| {
            if let (Some(at), Some(to_pane)) = (outside, to_pane) {
                render_prefix(&path[..=at], 0, r, Some(to_pane), None, rect);
            }
            if !pieces.is_empty() {
                r.draw_context(&pieces, rect);
            }
        };
        // A window of the pane's texel grid, as `prepare_backdrop`'s (D44
        // R1'); `Mirror`'s box from its own corner (D47).
        let record = if mirror {
            let origin = Vector::new(-rect.x, -rect.y);
            renderer.record(&kept.source, size, scale, |r| {
                r.with_translation(origin, behind);
            })
        } else {
            record_at(
                renderer,
                &kept.source,
                size,
                scale,
                Point::ORIGIN,
                rect.position(),
                None,
                behind,
            )
        };
        if matches!(record, Record::Uncacheable) {
            return None;
        }
        let target = Size::new(
            u32::try_from(box_texels.x1 - box_texels.x0).unwrap_or(1),
            u32::try_from(box_texels.y1 - box_texels.y0).unwrap_or(1),
        );
        let mut job = crate::effect::FilterJob::new(
            std::sync::Arc::new(list.plan(scale)),
            (box_texels.x0, box_texels.y0),
            target,
            scale,
            None,
        );
        if mirror {
            job = job.with_mirror(box_texels);
        } else {
            // Its reductions anchored at the pane's lattice's origin, not at
            // the recorded texture's corner, as glass's are at the device
            // lattice's (D44 point 3, D57.0: glass and this grid reduced a
            // halved blur over texel pairs one apart, 1 step at whole
            // positions). `rect` lies on whole texels of that lattice.
            #[allow(clippy::cast_possible_truncation)] // whole texels
            let anchor = (
                (f64::from(rect.x) * f64::from(scale)).round() as i64,
                (f64::from(rect.y) * f64::from(scale)).round() as i64,
            );
            job = job.with_anchor(anchor);
        }
        if !renderer.filter_texture(&kept.source, &kept.filtered, &job) {
            return None;
        }
        if let Some(entry) = pane.backdrops_3d.borrow_mut().get_mut(&prefix) {
            entry.stamp = Some(stamp);
        }
    }
    compose_plane(pane, renderer, plane, &(kept.filtered, bounds), prefix)
}

/// A 3D plane's texture with its backdrop (`backdrop`: the filtered
/// texture and the rectangle it covers in the plane's layout space) under
/// its own picture, texel for texel, kept in `pane.backdrops_3d[key]`. A
/// filtered plane is one group, as a layer drawn flat is (review r1
/// finding 7): its picture before the filter (`Node::plane_group`) over the
/// backdrop, then the filter — its corners cut first — over both, into
/// the texture the filtered plane's geometry already describes. `None`
/// when it cannot be made (logged where it is a limit).
#[allow(clippy::too_many_lines)] // one plane's texture, read top to bottom
fn compose_plane<R: SnapshotRenderer>(
    pane: &Rc<Node>,
    renderer: &mut R,
    plane: &ContextPlane,
    backdrop: &(TextureCache, Rectangle),
    key: usize,
) -> Option<TextureCache> {
    let picture = pane.picture.get()?;
    let scale = picture.geometry.texture_scale;
    let texels = |v: f32| (v * scale).round().max(1.0) as u32;
    let group = pane.plane_group.borrow().clone();
    let kept = {
        let mut kept = pane.backdrops_3d.borrow_mut();
        let entry = kept.entry(key).or_insert_with(Backdrop3d::new);
        entry.used = true;
        entry.clone()
    };
    let (texture, bounds) = backdrop;
    // Kept while the plane is drawn with it, as a layer drawn flat keeps
    // its by reading it every frame: a composed texture reused at rest
    // reads it not, and a freed backdrop would be filtered again
    // (`Node::release_unused` lets it go again next frame).
    renderer.set_evictable(texture, false);
    let stamp = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (texture.id(), texture.record_count()).hash(&mut hasher);
        (plane.cache.id(), plane.cache.record_count()).hash(&mut hasher);
        if let Some((source, region, shown)) = &group {
            (source.id(), source.record_count()).hash(&mut hasher);
            format!("{region:?}{shown:?}{:?}", picture.filter).hash(&mut hasher);
        }
        format!(
            "{bounds:?}{:?}{:?}",
            plane.bounds, picture.composite.corners
        )
        .hash(&mut hasher);
        scale.to_bits().hash(&mut hasher);
        hasher.finish()
    };
    if kept.composed == Some(stamp) && renderer.holds(&kept.surface) {
        return Some(kept.surface);
    }
    let flat = Composite::new(FilterQuality::Bilinear);
    // Made again: recorded whatever the textures last held.
    kept.surface.invalidate();
    if let Some((source, region, shown)) = &group {
        let (job, _, size, _) = match filter_job(&picture, renderer, *region, *shown) {
            Ok(planned) => planned,
            Err(Filtered::Refused(why)) => {
                let _ = refuse(pane, why);
                return None;
            }
            Err(Filtered::PastOneTexture) => {
                let _ = refuse(
                    pane,
                    "a filtered plane of a 3D context whose filter's extent is past a texture (D9)",
                );
                return None;
            }
            Err(_) => return None,
        };
        // The filtered plane's geometry is the same job's over the picture
        // alone: the group covers what the picture does.
        debug_assert_eq!(
            (texels(plane.bounds.width), texels(plane.bounds.height)),
            (size.width, size.height)
        );
        let group_size = Size::new(texels(region.width), texels(region.height));
        if !renderer.fits(group_size) {
            let _ = refuse(
                pane,
                "a backdrop filter's backdrop is past one texture (D4)",
            );
            return None;
        }
        kept.group.invalidate();
        let place = Vector::new(-region.x, -region.y);
        let record = renderer.record(&kept.group, group_size, scale, |r| {
            r.with_translation(place, |r| {
                r.draw_cached_in_viewport(texture, *bounds, *bounds, *region, flat.clone());
                r.draw_cached_in_viewport(source, *region, *region, *region, flat.clone());
            });
        });
        if matches!(record, Record::Uncacheable) {
            return None;
        }
        if !renderer.filter_texture(&kept.group, &kept.surface, &job) {
            return None;
        }
    } else {
        let surface_size = Size::new(texels(plane.bounds.width), texels(plane.bounds.height));
        if !renderer.fits(surface_size) {
            let _ = refuse(
                pane,
                "a backdrop filter's backdrop is past one texture (D4)",
            );
            return None;
        }
        let place = Vector::new(-plane.bounds.x, -plane.bounds.y);
        let record = renderer.record(&kept.surface, surface_size, scale, |r| {
            r.with_translation(place, |r| {
                r.draw_cached_in_viewport(texture, *bounds, *bounds, plane.bounds, flat.clone());
                r.draw_cached_in_viewport(
                    &plane.cache,
                    plane.bounds,
                    plane.bounds,
                    plane.bounds,
                    flat.clone(),
                );
            });
        });
        if matches!(record, Record::Uncacheable) {
            return None;
        }
    }
    if let Some(entry) = pane.backdrops_3d.borrow_mut().get_mut(&key) {
        entry.composed = Some(stamp);
    }
    Some(kept.surface)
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

#[derive(Clone, Copy)]
struct ContextOrder {
    scope: u64,
    map: Matrix3d,
    frame: Matrix3d,
    flat: Option<Matrix3d>,
}

/// Adds `node`'s plane, and its members' when it keeps them in 3D, to a
/// context; `to_current` is from the node's parent's layout space to the
/// current space, its perspective included. `frame` (D110) is a matrix
/// whose image of `z = 0` is the image of `to_current`'s: the complete
/// effective matrix of the nearest ancestor from which every step down to
/// here was in-plane.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn collect<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    frame: Matrix3d,
    order: &[ContextOrder],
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
        forget_context(node, renderer.frames_of());
    }
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    if !root && PLANNING.with(Cell::get) {
        node.refresh_reader_selections(renderer);
    }
    let own = node.own.borrow().clone();
    let members = node.members.borrow().clone();
    // A flat boundary projects geometry into its supporting plane. A group
    // or an isolated backdrop read also needs a surface in that plane.
    let keeps = root || picture.preserves;
    let warped = picture.composite.warp.is_live();
    let to_plane = then(to_current, picture.composite.transform.to_matrix());
    let flattens =
        !members.is_empty() && (picture.grouped || isolates_backdrop_reads(node, &picture));
    let mut order = order.to_vec();
    if root || (keeps && order.last().is_some_and(|o| o.flat.is_some())) {
        let map = own_depth(to_current).unwrap_or(Matrix3d::IDENTITY);
        order.push(ContextOrder {
            scope: node.context_scope,
            map,
            frame: if root { frame } else { map },
            flat: None,
        });
    }
    let supports: Vec<_> = order
        .iter()
        .map(|o| {
            let own_step = picture.composite.transform.to_matrix();
            (
                o.scope,
                o.flat.unwrap_or_else(|| {
                    crate::context::visibility::support_through(o.frame, &[own_step])
                        .unwrap_or(o.map * own_step)
                }),
            )
        })
        .collect();
    let tiled = node.strategy.get() == Strategy::Tiled;
    // Glass over a plane of a context reads it as over any layer: noted with
    // the map to device pixels it is drawn under (see `render`).
    // (A context's root is read whole: see `render_context`.)
    if root {
        // Read as a context: its tiles or flattened picture of a frame it
        // was drawn flat are no longer what glass over it reads.
        forget_for_glass(&own, renderer.frames_of());
    } else {
        note_for_glass(
            node, &picture, renderer, to_plane, &own, &members, keeps, false,
        );
    }
    let placed = Composite::new(picture.composite.quality)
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
    let deferred_flat = flattens
        && !in_tiles
        && !root
        && !picture.filter.is_identity()
        && picture.backdrop.is_none()
        && !PLANNING.with(Cell::get);
    let flat = if flattens && !in_tiles {
        if deferred_flat {
            // As in the flat renderer, a current G does not need P to be
            // allocated or recorded merely to discover its source extent.
            Some(if keeps {
                picture.geometry.cache_bounds
            } else {
                overflowing(node, &picture)
            })
        } else {
            build_flat_surface(node, &picture, renderer, keeps, false)
        }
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
    // Through its CSS filter, before projection (a filtered layer is a
    // plane of its parent's context still, its own members flattened into
    // it): the plane shows its filtered picture, over the filter's extent,
    // its corners already cut; hit as its original rounded box. A planning pass
    // filters nothing.
    let warp_content = picture.composite.warp_frame(picture.content);
    let mut hit = None;
    let mut corners_cut = false;
    let mut empty = false;
    // In tiles: filtered in chunks as a layer drawn flat is
    // (`filtered_chunks`), each chunk a piece of the plane.
    let mut chunked = None;
    // Composition-run context glass retains canonical P here; its authored
    // CSS filter is the graph's one intentional C→G stage, never an eager
    // filter of P followed by another grouped filter.
    let context_run_group = crate::runs::enabled() && picture.backdrop.is_some() && !root;
    let filtered = !picture.filter.is_identity() && !root && !context_run_group;
    if !PLANNING.with(Cell::get) {
        *node.plane_group.borrow_mut() = None;
    }
    let (shown, bounds, content) = if filtered && in_tiles {
        match filtered_chunks(
            node,
            &picture,
            renderer,
            &placed.clone().warp(picture.composite.warp),
            viewport,
            &members,
        ) {
            Ok(chunks) => {
                hit = Some(content);
                corners_cut = true;
                chunked = Some(chunks);
                note_for_glass(
                    node, &picture, renderer, to_plane, &own, &members, keeps, true,
                );
            }
            // Planned, or nothing of it in view.
            Err(true) => empty = true,
            // Not representable (logged): its tiles, unfiltered.
            Err(false) => {}
        }
        (shown, bounds, content)
    } else if !filtered || PLANNING.with(Cell::get) {
        (shown, bounds, content)
    } else if node.strategy.get() == Strategy::Live {
        // (A filter forces a texture: not reached.)
        let _ = refuse(node, "a filtered plane of a 3D context drawn live");
        (shown, bounds, content)
    } else {
        // The plane's picture is already recorded: nothing to prepare.
        let unfiltered = (shown.clone(), bounds, content);
        match filter_picture(
            node,
            &picture,
            renderer,
            &shown,
            bounds,
            content,
            &mut |r| {
                !deferred_flat || build_flat_surface(node, &picture, r, keeps, false).is_some()
            },
        ) {
            Filtered::Done { filtered, bounds } => {
                hit = Some(content);
                corners_cut = true;
                // With a backdrop filter, the group of both is what the
                // filter applies to (`compose_plane`): the picture before
                // its filter is kept for it.
                if picture.backdrop.is_some() {
                    *node.plane_group.borrow_mut() = Some(unfiltered);
                }
                (filtered, bounds, bounds)
            }
            Filtered::Nothing => {
                // The filter's output is empty: no plane to show.
                empty = true;
                (shown, bounds, content)
            }
            Filtered::Failed | Filtered::Unprepared => (shown, bounds, content),
            Filtered::PastOneTexture => {
                let _ = refuse(
                    node,
                    "a filtered plane of a 3D context whose filter's extent is past a texture (D9)",
                );
                (shown, bounds, content)
            }
            Filtered::Refused(why) => {
                let _ = refuse(node, why);
                (shown, bounds, content)
            }
        }
    };
    if !PLANNING.with(Cell::get) {
        node.flattened_filtered.set(corners_cut);
        node.filtered_unplaced.set(false);
    }
    let shows_own = shown.id() == own.id();
    // A context's planes are composited by `draw_context`, which notes no
    // placement: what glass over this layer reads, and where it lies, are
    // noted here (else a placement from an earlier, 2D frame would stand).
    if !tiled && !PLANNING.with(Cell::get) {
        let _ = renderer.note_flattened(&own, (!shows_own).then_some(&shown));
        renderer.note_placed(&shown, bounds, Transform::from(to_plane));
    }
    // D96: the picture is the recorded texture, including its reconstruction
    // gutter. Cutting it again at the layout box multiplies partial-edge
    // coverage already recorded there and differs from the flat composite.
    let mut plane = ContextPlane::new(shown, bounds, bounds, to_plane);
    if renderer.reader_derived(&plane.cache) {
        plane.snapshot = renderer.reader_sampling(&plane.cache);
    }
    plane.sample_family = crate::sampling::fresh_family();
    if flat.is_some() && !filtered {
        plane.sample_grid = Some(recorded_grid(
            picture.geometry.cache_bounds.position(),
            bounds.position(),
            picture.geometry.texture_scale,
        ));
    }
    plane.backface = picture.backface;
    plane.opacity = picture.composite.opacity.clamp(0.0, 1.0);
    plane.corners = if corners_cut {
        iced_core::border::Radius::default()
    } else {
        picture.composite.corners
    };
    if <[f32; 4]>::from(plane.corners).iter().any(|r| *r > 0.0) {
        plane.shape = Some(content);
    }
    if let Some(source) = hit {
        plane.hit_radii =
            crate::geometry::clamp_radii(source.size(), picture.composite.corners.into());
    }
    plane.hit = hit.or(Some(content));
    plane.filter = picture.composite.quality;
    if warped {
        if renderer.backend() == crate::Backend::TinySkia {
            let Some(fallback) = picture.composite.warp.affine_transform(warp_content) else {
                return;
            };
            plane.transform = plane.transform * Matrix3d::from(Affine::from(fallback));
        } else {
            plane.warp = Some(crate::warp::SampleWarp {
                warp: picture.composite.warp,
                content: warp_content,
                corners: plane.corners,
                reader: None,
            });
            plane.corners = iced_core::border::Radius::default();
            plane.shape = None;
        }
    }
    // D110: ordered by its plane-defining ancestor's plane when its own
    // step is in-plane; else it defines its own.
    plane.support = supports.first().map(|(_, support)| *support);
    plane.nested_order = supports.iter().skip(1).copied().collect();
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
    let pieces = match (in_tiles && chunked.is_none() && !empty, flattens) {
        (true, true) => Some(surface_tiles(
            node,
            &picture,
            renderer,
            &placed.warp(picture.composite.warp),
            viewport,
            keeps,
            crate::warp::Warp::None,
        )),
        (true, false) => {
            let composite = Composite::new(plane.filter)
                .transform(Transform::from(plane.transform))
                .warp(picture.composite.warp)
                .clip(plane.clip.clone());
            let shown = tiles(node, &picture, renderer, &composite, viewport);
            Some((shown, addressed(node, &picture)))
        }
        (false, _) => None,
    };
    if shows && !empty {
        match node.strategy.get() {
            _ if chunked.is_some() => {
                let chunks = chunked.take().expect("checked");
                plane.snapshot = chunks.reader_sampling(renderer);
                for chunk in chunks.parts {
                    let mut piece = plane.clone();
                    piece.set_source(chunk.texture);
                    piece.bounds = chunk.bounds;
                    piece.shape = Some(chunks.whole);
                    piece.window = Some((chunks.whole, chunks.scale));
                    piece.sample_owned = Some(chunk.edges);
                    piece.content = owned_rect(chunk.edges, chunks.whole);
                    planes.push(piece);
                    ids.push(own.id());
                }
            }
            _ if in_tiles => {
                let (pieces, grid) = pieces.unwrap_or_else(|| (Vec::new(), picture.clone()));
                if !flattens {
                    plane.snapshot = reader_tile_sampling(&grid, renderer, &pieces);
                }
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
                    piece.set_source(texture);
                    piece.bounds = tile.texture;
                    piece.shape = Some(shown);
                    piece.window = Some((grid.geometry.cache_bounds, tile.scale));
                    piece.sample_owned = Some(tile.edges);
                    if flattens && !filtered {
                        let origin = grid
                            .grown_from
                            .map_or(grid.geometry.cache_bounds.position(), |extent| {
                                extent.position()
                            });
                        piece.sample_grid =
                            Some(recorded_grid(origin, tile.texture.position(), tile.scale));
                    }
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
    if flattens {
        return;
    }
    let carried = then(to_current, picture.children)
        * if keeps {
            Matrix3d::IDENTITY
        } else {
            Matrix3d::IDENTITY.flattened()
        };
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
        // D110: the member's frame stays this one's while every step to it
        // is in-plane (a perspective maps `z = 0` onto itself).
        let member_frame = crate::context::visibility::support_through(
            frame,
            &[
                picture.children,
                picture.perspective.unwrap_or(Matrix3d::IDENTITY),
                matrix_of(attachment.relative),
            ],
        )
        .unwrap_or(to_member);
        let member_order: Vec<_> = order
            .iter()
            .zip(&supports)
            .map(|(o, (_, support))| {
                if o.flat.is_some() || !keeps {
                    ContextOrder {
                        flat: Some(*support),
                        ..*o
                    }
                } else {
                    let steps = [
                        picture.children,
                        picture.perspective.unwrap_or(Matrix3d::IDENTITY),
                        matrix_of(attachment.relative),
                    ];
                    let map = o.map * steps[0] * steps[1] * steps[2];
                    ContextOrder {
                        map,
                        frame: crate::context::visibility::support_through(o.frame, &steps)
                            .unwrap_or(map),
                        ..*o
                    }
                }
            })
            .collect();
        collect(
            member,
            renderer,
            Some(to_member),
            member_frame,
            &member_order,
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
fn flat_surface_fits<R: SnapshotRenderer>(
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
fn build_flat_surface<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    keeps: bool,
    for_glass: bool,
) -> Option<Rectangle> {
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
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
        // This is the genuine unwarped P store. The final plane applies
        // the outer warp after members and the authored CSS filter.
        let flat = Composite::new(FilterQuality::Bilinear);
        r.draw_cached_in_viewport(&own, extent, geometry.content_bounds, region, flat);
        if !keeps {
            render_members(node, r, None, picture.perspective, None, region);
        }
    };
    if PLANNING.with(Cell::get) {
        draw(renderer);
        return renderer.fits(physical).then_some(region);
    }
    let version = node.filtered_version();
    let evidence = surface_evidence(node, keeps, false, None);
    if node.surface_built.get() != version
        || node.surface_evidence.borrow().as_ref() != Some(&evidence)
        || node.surface_region.get() != region
        || node.surface_keeps.get() != Some(keeps)
        || node.surface_has_backdrop.get()
    {
        node.surface().invalidate();
    }
    // A live layer may hold its content only as a display list: into its
    // texture first, which the surface copies — only when the surface is
    // recorded, so that an unchanged surface leaves that texture unused
    // (and freed) rather than recording it again (`kept`).
    let mut kept = true;
    // A window of the layer's texel grid from its corner (D44 R1'). Its
    // owner (a 3D context's plane, glass) knows no one composite: placed
    // where it was last composited.
    let record = record_at(
        renderer,
        &node.surface(),
        physical,
        scale,
        extent.position(),
        region.position(),
        None,
        |r| {
            if node.strategy.get() == Strategy::Live && !record_list(node, picture, r) {
                kept = false;
                return;
            }
            draw(r);
        },
    );
    if !kept {
        node.surface().invalidate();
        return None;
    }
    node.surface_built.set(version);
    *node.surface_evidence.borrow_mut() = Some(surface_evidence(node, keeps, false, None));
    node.surface_in_tiles.set(false);
    node.surface_region.set(region);
    node.surface_keeps.set(Some(keeps));
    node.surface_has_backdrop.set(false);
    if matches!(record, Record::Fresh) {
        crate::diagnostics::add(|local| &local.group_surface_records, 1);
    }
    (!matches!(record, Record::Uncacheable)).then_some(region)
}

/// The plane of a context drawn under `point` (in the current space it was
/// drawn in), and the point of that plane's box there: D78, the plane whose
/// footprint holds the point and which is front-most there, by the drawing's
/// own geometry and per-point depth (`context::LastContext::hit`).
pub(crate) fn context_hit(node: &Node, point: Point) -> Option<(TextureCacheId, Point)> {
    node.context.borrow().as_ref()?.hit(point)
}

/// Continue a captured gesture in its plane's current coordinate system,
/// including the extension of that plane beyond its painted footprint.
pub(crate) fn captured_point(node: &Node, owner: TextureCacheId, point: Point) -> Option<Point> {
    node.context.borrow().as_ref()?.captured_point(owner, point)
}

#[cfg(test)]
mod extent_tests;

#[cfg(test)]
mod snapshot_damage_tests;

#[cfg(test)]
mod resolved_placement_tests {
    use super::*;

    fn reader(scale: f32) -> SnapshotStore {
        let store = SnapshotStore::new();
        store.set_window_scale(scale);
        store
    }

    fn held(to_root: Homography, window_scale: f32) -> SourceHeld {
        SourceHeld {
            extent: Rectangle::with_size(Size::new(1.0, 1.0)),
            layout_origin: Point::ORIGIN,
            window_scale,
            scale: 3.0,
            parts: Vec::new(),
            to_root,
            placed: true,
            source_frame: 1,
        }
    }

    #[test]
    fn desktop_mapping_uses_the_adopted_source_scale_and_placement() {
        let held = held(
            Homography::from(Affine::new(1.0, 0.0, 0.0, 1.0, 2.0, 3.0)),
            2.0,
        );
        let placement = resolved_placement(
            crate::effect::SourceMapping::Desktop(crate::effect::DesktopOrigins {
                source: Point::new(100.0, 200.0),
                reader: Point::new(108.0, 212.0),
            }),
            &held,
            &reader(4.0),
        )
        .unwrap();
        assert_eq!(placement.anchor, crate::effect::Anchor::Window);
        assert_eq!(
            placement.source_to_anchor.map_point(Point::new(4.0, 7.0)),
            Some(Point::new(1.0, 2.0))
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn desktop_mapping_inside_nested_recordings_uses_window_dpi() {
        use crate::TextureRenderer as _;
        use crate::effect::{DesktopOrigins, SourceMapping};
        let mut renderer = crate::testing::headless_tiny_skia();
        let size = Size::new(12, 12);
        renderer
            .begin_frame(crate::FrameTarget::new(size, 1.5).unwrap())
            .unwrap();
        let outer_record = renderer.record(&TextureCache::new(), size, 3.0, |outer| {
            let inner_record = outer.record(&TextureCache::new(), size, 4.0, |inner| {
                assert_eq!(inner.scale_factor(), 4.0);
                let placement = resolved_placement(
                    SourceMapping::Desktop(DesktopOrigins {
                        source: Point::ORIGIN,
                        reader: Point::ORIGIN,
                    }),
                    &held(Homography::IDENTITY, 2.0),
                    inner.snapshots(),
                )
                .unwrap();
                assert_eq!(
                    placement.source_to_anchor.map_point(Point::new(3.0, 6.0)),
                    Some(Point::new(4.0, 8.0))
                );
            });
            assert_eq!(inner_record, crate::Record::Fresh);
        });
        assert_eq!(outer_record, crate::Record::Fresh);
    }

    #[test]
    fn explicit_mapping_keeps_its_anchor_and_separate_clips() {
        let source = Rectangle::new(Point::new(1.0, 2.0), Size::new(3.0, 4.0));
        let destination = Rectangle::new(Point::new(5.0, 6.0), Size::new(7.0, 8.0));
        let mapping = crate::effect::Mapping::at_origin()
            .with_anchor(crate::effect::Anchor::Window)
            .with_source_clip(source)
            .with_destination_clip(destination);
        let placement = resolved_placement(
            crate::effect::SourceMapping::Explicit(mapping),
            &held(Homography::IDENTITY, 1.0),
            &reader(1.0),
        )
        .unwrap();
        assert_eq!(placement.source_to_anchor, Homography::IDENTITY);
        assert_eq!(placement.source_clip, Some(source));
        assert_eq!(placement.destination_clip, Some(destination));
    }

    #[test]
    fn explicit_mapping_uses_layout_origin_not_overflow_extent_origin() {
        let source = Rectangle::new(Point::new(-2.0, 3.0), Size::new(4.0, 5.0));
        let destination = Rectangle::new(Point::new(7.0, 8.0), Size::new(9.0, 10.0));
        let mapping = crate::effect::Mapping::at_origin()
            .with_source_clip(source)
            .with_destination_clip(destination);
        let mut held = held(Homography::IDENTITY, 1.0);
        held.extent = Rectangle::new(Point::new(-19.0, -23.0), Size::new(80.0, 90.0));
        held.layout_origin = Point::new(11.0, 13.0);

        let placement = resolved_placement(
            crate::effect::SourceMapping::Explicit(mapping),
            &held,
            &reader(1.0),
        )
        .unwrap();

        assert_eq!(
            placement.source_to_anchor.map_point(Point::new(13.0, 18.0)),
            Some(Point::new(2.0, 5.0)),
            "stored coordinates are relative to the layout origin in source-local space"
        );
        assert_eq!(
            placement.source_clip,
            Some(Rectangle::new(Point::new(9.0, 16.0), Size::new(4.0, 5.0))),
            "source clips share source-local S and are translated to stored coordinates"
        );
        assert_eq!(placement.destination_clip, Some(destination));
    }
}

#[cfg(test)]
mod filter_capacity_tests {
    use super::*;

    #[test]
    fn built_in_backends_exceed_the_smallest_exact_filter_window() {
        assert_eq!(MIN_FILTER_TEXTURE_SIDE, 5);
        const { assert!(crate::record::CPU_MAX_DIMENSION >= MIN_FILTER_TEXTURE_SIDE) };
        #[cfg(feature = "wgpu")]
        assert!(wgpu::Limits::defaults().max_texture_dimension_2d >= MIN_FILTER_TEXTURE_SIDE);
    }
}

#[cfg(test)]
mod snapshot_part_tests {
    use super::*;

    #[test]
    fn complete_snapshot_allocation_bounds_requested_side() {
        let under_64 = |size: Size<u32>| size.width <= 64 && size.height <= 64;
        assert_eq!(bounded_snapshot_side(32, under_64), 32);
        assert_eq!(bounded_snapshot_side(128, under_64), 32);
        assert_eq!(bounded_snapshot_side(0, under_64), 1);

        let under_1_120 = |size: Size<u32>| size.width <= 1_120 && size.height <= 1_120;
        assert_eq!(bounded_snapshot_side(1_024, under_1_120), 1_024);
    }

    #[test]
    fn one_owned_texel_is_the_explicit_smallest_valid_snapshot() {
        let under_five = |size: Size<u32>| size.width <= 5 && size.height <= 5;
        assert_eq!(bounded_snapshot_side(1, under_five), 1);

        let below_one_plus_halo = |size: Size<u32>| size.width <= 4 && size.height <= 4;
        assert!(
            std::panic::catch_unwind(|| {
                bounded_snapshot_side(32, below_one_plus_halo);
            })
            .is_err()
        );
    }
}

mod glass;
pub use glass::NamedSource as NamedGlassSource;
pub(crate) use glass::{
    Canonical, NamedSourceSpace, Places as GlassPlaces, attempts as canonical_glass_attempts,
    builds as canonical_glass_builds, canonical_glass, canonical_tiled,
    collecting as glass_collecting, fail_filter as canonical_glass_fail_filter,
    frame_boundary as canonical_glass_frame_boundary, held as canonical_glass_held,
    holding_records as glass_holding_records, named_source as named_glass_source,
    note_drawn as note_glass_drawn, plane as glass_plane, recording as glass_recording,
    snapshot_sources as snapshot_glass_sources,
};
