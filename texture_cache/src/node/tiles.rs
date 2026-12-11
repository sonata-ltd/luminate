//! Quadtree tile visibility planning, LOD levels, reduction area pyramids,
//! tile eviction, and tiled own-plane drawing.

use std::rc::Rc;

use iced_animate::transform::{Homography, Transform};
use iced_core::{Point, Rectangle, Size};

use crate::record::{Composite, SnapshotRenderer};
use crate::texture_cache::TextureCache;

use super::frame::{frame, planning, scoped};
use super::{
    Node, Picture, Strategy, addressed, aim, cut_for, grid_offset, recorded_grid, render,
    visible_local,
};

/// The side of a tile, in texels: tiles of one layer sit on one texel grid,
/// so their samples agree where they meet.
pub(crate) const TILE_TEXELS: f32 = 1024.0;

/// The side of `picture`'s tiles, in texels: [`TILE_TEXELS`], but for a
/// group surface's (`Picture::grown_from`) under
/// `testing::force_surface_tiles`.
pub(super) fn tile_side(picture: &Picture) -> f32 {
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
pub(super) const TILE_GUTTER_TEXELS: u32 = 2 * GUTTER_TEXELS as u32;

pub(super) fn bounded_tile_side(side: f32, limit: u32) -> Option<f32> {
    let owned = limit.checked_sub(TILE_GUTTER_TEXELS)?;
    if owned == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)] // a backend texture side
    Some(side.min(owned as f32))
}

/// Whether every group surface is drawn in tiles (`testing::force_surface_tiles`).
pub(super) fn surface_tiles_forced() -> bool {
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
pub(super) const MAX_TILES: usize = 64;

/// The number of this picture's complete allocations that fit in the
/// ordinary tile budget. A backend's smaller allocation limit changes
/// physical partitioning, not the detail a visible source needs.
pub(super) fn tile_budget(picture: &Picture) -> usize {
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
    let mut areas = node.tile_state.areas.borrow_mut();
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
    let before = node.tile_state.pyramid_bytes.replace(bytes);
    crate::diagnostics::add(|local| &local.pyramid_bytes, bytes);
    crate::diagnostics::sub(|local| &local.pyramid_bytes, before);
    let textures: u64 = areas.values().map(|area| area.levels.len() as u64).sum();
    let before = node.tile_state.pyramid_textures.replace(textures);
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

/// The active planning generation counter.
pub(crate) fn current_plan() -> u64 {
    frame(|frame| frame.plan.get())
}

/// Plans what drawing `node` needs this frame without drawing it: every
/// tiled layer works out the tiles it will show — the visible part of it,
/// under every map and clip around — and, if any is missing or stale, asks
/// to be reached so that its own `draw` records them. Called with the same
/// arguments as [`render`], just before it.
pub(crate) fn plan<R: SnapshotRenderer>(node: &Rc<Node>, renderer: &mut R, viewport: Rectangle) {
    crate::diagnostics::add(|local| &local.scene_plans, 1);
    let plan_id = frame(|frame| {
        let next = frame.plan.get().wrapping_add(1);
        frame.plan.set(next);
        next
    });
    scoped(
        |frame| &frame.planning,
        true,
        || {
            renderer.with_primitives(false, |r| render(node, r, None, None, None, viewport));
        },
    );
    prune_unwanted_tiles(node, plan_id);
}

/// Whether `node` (drawn as a `Role::Own` root) requires a full [`plan`]
/// traversal before `prepare`. A plain leaf `Strategy::Texture` node with no
/// members, no backdrop or glass readers, no 3D context, no crop or warp,
/// fitting within a single texture, and not minified past [`EXACT_LEVELS`]
/// has nothing for [`plan`] to discover or mark pending.
pub(crate) fn needs_plan<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    viewport: Rectangle,
) -> bool {
    if node.lifecycle_state.strategy.get() != Strategy::Texture
        || !node.members.borrow().is_empty()
        || node.is_pending()
        || node.tile_state.needs_tiles.get()
        || picture.preserves
        || picture.effects.backdrop.is_some()
        || picture.crop.is_some()
        || picture.composite.warp.is_live()
        || !node.glass_state.reader_declarations.borrow().is_empty()
        || !node.glass_state.reader_selections.borrow().is_empty()
        || !renderer.fits(picture.geometry.physical)
    {
        return true;
    }
    minified_past_exact(node, picture, renderer, &picture.composite, viewport)
}

/// Drops recorded tiles from any tiled node that the just-completed `plan_id`
/// actively visited and no longer wants. Nodes skipped by a reused group
/// surface have `wanted.0 != plan_id` and keep their tiles untouched.
fn prune_unwanted_tiles(node: &Rc<Node>, plan_id: u64) {
    let mut stack = vec![Rc::clone(node)];
    while let Some(current) = stack.pop() {
        if current.lifecycle_state.strategy.get() == Strategy::Tiled {
            let wanted = current.tile_state.wanted.borrow();
            if wanted.0 == plan_id {
                let mut tiles = current.tile_state.tiles.borrow_mut();
                if tiles
                    .keys()
                    .any(|key| !wanted.1.iter().any(|tile| tile.key == *key))
                {
                    tiles.retain(|key, _| wanted.1.iter().any(|tile| tile.key == *key));
                }
            }
        }
        let members = current.members.borrow();
        stack.extend(members.iter().cloned());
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
pub(super) fn minified_past_exact<R: SnapshotRenderer>(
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
    let plan = frame(|frame| frame.plan.get());
    plan != 0 && node.tile_state.past_exact.get() == plan
}

/// While planning: notes that `node`'s own plane, drawn as `drawn`, is
/// minified past [`EXACT_LEVELS`] in this plan, and asks for the node to be
/// reached when that changes what it is recorded as — one texture to tiles,
/// or back once no draw of the plan needs it (a layer one texture holds is
/// tiled for no other reason).
pub(super) fn note_past_exact<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    if directly_reads(node, renderer) {
        return;
    }
    if !planning() {
        return;
    }
    let plan = frame(|frame| frame.plan.get());
    if node.tile_state.past_exact.get() == plan {
        return;
    }
    if minified_past_exact(node, picture, renderer, drawn, viewport) {
        node.tile_state.past_exact.set(plan);
        if node.lifecycle_state.strategy.get() == Strategy::Texture {
            node.mark_pending();
        }
    } else if node.lifecycle_state.strategy.get() == Strategy::Tiled
        && renderer.fits(picture.geometry.physical)
    {
        node.mark_pending();
    }
}

/// Runs `f` with the frame's plan scale set to `Some(scale)`, restoring the
/// previous value when `f` returns or unwinds.
pub(super) fn with_plan_scale<R>(scale: f32, f: impl FnOnce() -> R) -> R {
    scoped(|frame| &frame.plan_scale, Some(scale), f)
}

/// Device pixels per unit of the renderer's current space: what a texel of
/// a layer has to match to show every detail.
pub(super) fn device_scale<R: SnapshotRenderer>(renderer: &R) -> f32 {
    frame(|frame| frame.plan_scale.get())
        .unwrap_or_else(|| renderer.scale_factor() * renderer.transformation().scale_factor())
}

/// The largest stretch of `map` at `point`, in units of its target per
/// unit of its source: how many device pixels (times the device scale) a
/// unit there spans, along the direction it spans most. `None` behind the
/// eye.
pub(super) fn stretch_at(map: iced_animate::transform::Homography, point: Point) -> Option<f32> {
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
pub(super) fn coarsest_needed(
    map: Homography,
    visible: Rectangle,
    scale: f32,
    device_scale: f32,
) -> u32 {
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
pub(super) struct Leaf {
    pub(super) tile: Tile,
    pub(super) needs: u32,
    pub(super) children: Option<Vec<Tile>>,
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
    // its grid's own coarsest level, its one tile there. A
    // layer's own starts at its grid's coarsest level, or coarser where
    // what is in view needs it — the coarsest level any visible point
    // needs — so a layer too large for one texture is minified as one in a
    // texture is (`mip`), not left at its grid's coarsest level, which
    // aliases, while a view at full resolution splits no more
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

/// The edges of a part of `extent` that owns everything: see
/// `Composite::owned`.
pub(super) fn everything(extent: Rectangle) -> [f32; 4] {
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
pub(super) fn open_edge(extent: Rectangle, edge: f32, direction: f64) -> f32 {
    let reach = 64.0 * f64::from(extent.width.max(extent.height)).max(1.0);
    (f64::from(edge) + direction * reach).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
}

/// The rectangle of [`everything`].
pub(super) fn everything_rect(extent: Rectangle) -> Rectangle {
    owned_rect(everything(extent), extent.expand(1.0))
}

/// The part edges `[left, top, right, bottom]` own, as a rectangle: an open
/// end cut at `bounds` (what is drawn and a margin, past which it owns
/// nothing anyone draws), so it stays a rectangle `f32` can hold.
pub(super) fn owned_rect([left, top, right, bottom]: [f32; 4], bounds: Rectangle) -> Rectangle {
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
pub(super) fn mip<R: SnapshotRenderer>(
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
    // there, so it needs full resolution (dropping such a corner would pick
    // a coarse level for a layer magnified where it is hit).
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
        node.lifecycle_state.mips_used.set(true);
        let mut mips = node.lifecycle_state.mips.borrow_mut();
        mips.retain(|_, (cache, at)| *at == version && renderer.holds(cache));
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
            .lifecycle_state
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
pub(super) fn grid(picture: &Picture) -> (i32, i32) {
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
pub(super) fn tile_texture(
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
pub(super) fn anchored(texture: Rectangle, anchor: Option<Point>, scale: f32) -> Rectangle {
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

/// The four cells a tile splits into, a level finer.
pub(super) fn children((level, x, y): TileKey) -> [TileKey; 4] {
    let level = level - 1;
    [
        (level, 2 * x, 2 * y),
        (level, 2 * x + 1, 2 * y),
        (level, 2 * x, 2 * y + 1),
        (level, 2 * x + 1, 2 * y + 1),
    ]
}

/// The tiles of a tiled node shown within `viewport`, each recorded texture
/// with its tile, paired with whether every visible tile was recorded at its
/// exact requested key and current version.
pub(super) fn tiles_checked<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    composite: &Composite,
    viewport: Rectangle,
) -> (Vec<(TextureCache, Tile)>, bool) {
    aim(node, picture, visible_local(picture, composite, viewport));
    let picture = &addressed(node, picture);
    let visible = if directly_reads(node, renderer) {
        native_visible_tiles(picture, composite, viewport)
    } else {
        visible_tiles(picture, composite, viewport, device_scale(renderer))
    };
    want(node, &visible, renderer);
    if planning() {
        return (Vec::new(), false);
    }
    let wanted_keys: Vec<TileKey> = visible.iter().map(|tile| tile.key).collect();
    let shown = recorded(node, picture, visible);
    let complete = shown.len() == wanted_keys.len()
        && shown
            .iter()
            .zip(&wanted_keys)
            .all(|((_, tile), key)| tile.key == *key);
    (shown, complete)
}

/// The tiles of a tiled node shown within `viewport`, each recorded texture
/// with its tile. Planning, it notes them as wanted instead, and asks for
/// the node to be reached if any is missing or stale.
pub(super) fn tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    composite: &Composite,
    viewport: Rectangle,
) -> Vec<(TextureCache, Tile)> {
    tiles_checked(node, picture, renderer, composite, viewport).0
}

pub(super) fn directly_reads<R: SnapshotRenderer>(node: &Node, renderer: &R) -> bool {
    node.lifecycle_state
        .list
        .borrow()
        .as_ref()
        .is_some_and(crate::DisplayList::directly_reads)
        || node
            .glass_state
            .reader_declarations
            .borrow()
            .iter()
            .any(|declaration| declaration.selection(renderer).is_some())
}

/// A direct reader's native output is what its mip chain is built from.
/// Ordinary coarse layer recordings would alter its bytes before the
/// reader gets to choose a mip.
pub(super) fn native_visible_tiles(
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

pub(super) fn reader_tile_sampling<R: SnapshotRenderer>(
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

pub(super) fn native_tile_sampling<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &mut R,
    tiles: &[(TextureCache, Tile)],
) -> Option<crate::ReaderSampling> {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let logical = picture.geometry.physical;
    let mut windows = Vec::new();
    for (cache, tile) in tiles {
        // A reader's output is retained at level 0 only; a tile with no
        // stored view (evicted, uncacheable, never stored) or of another
        // level leaves the frame without the reader's lattice, never panics.
        if tile.key.0 != 0 {
            return None;
        }
        let sampling = renderer.reader_sampling(cache)?;
        let level0 = sampling.pixels.level0.first()?;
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
            level0.clone()
        } else {
            let held = TextureCache::new();
            // The crop fails when the source entry is gone or the size does
            // not fit: no lattice this frame.
            if !renderer.snapshot_reduce(
                level0,
                &held,
                0,
                (origin.0 - start.0, origin.1 - start.1),
                clipped,
                scale,
            ) {
                return None;
            }
            held
        };
        windows.push((held, start, clipped));
    }
    crate::snapshot::Sampling::filtered(logical, windows)
}

/// Notes `tiles` as wanted by the plan under way, if one is, and asks for
/// the node to be reached if any is missing, evicted, or stale.
pub(super) fn want<R: SnapshotRenderer>(node: &Rc<Node>, tiles: &[Tile], renderer: &R) {
    if !planning() {
        return;
    }
    let plan = frame(|frame| frame.plan.get());
    let version = node.tile_state.version.get();
    let mut wanted = node.tile_state.wanted.borrow_mut();
    if wanted.0 != plan {
        *wanted = (plan, Vec::new());
    }
    let recorded = node.tile_state.tiles.borrow();
    for tile in tiles {
        if !wanted.1.iter().any(|t| t.key == tile.key) {
            if recorded
                .get(&tile.key)
                .is_none_or(|entry| entry.version != version || !renderer.holds(&entry.cache))
            {
                node.tile_state.needs_tiles.set(true);
            }
            wanted.1.push(*tile);
        }
    }
    if node.tile_state.needs_tiles.get() {
        node.mark_pending();
    }
}

/// Those of `tiles` recorded from the current content, with their textures.
/// When an exact tile is absent or stale, falls back to the finest current
/// coarser ancestor covering the same cell, clipped to the requested tile's
/// owned partition.
pub(super) fn recorded(
    node: &Node,
    picture: &Picture,
    tiles: Vec<Tile>,
) -> Vec<(TextureCache, Tile)> {
    let version = node.tile_state.version.get();
    let recorded = node.tile_state.tiles.borrow();
    tiles
        .into_iter()
        .filter_map(|tile| {
            if let Some(entry) = recorded.get(&tile.key)
                && entry.version == version
            {
                return Some((entry.cache.clone(), tile));
            }
            let (mut level, mut x, mut y) = tile.key;
            while level < MAX_TILE_LEVEL {
                level += 1;
                x >>= 1;
                y >>= 1;
                if let Some(entry) = recorded.get(&(level, x, y))
                    && entry.version == version
                    && let Some(ancestor) = tile_of(picture, (level, x, y))
                {
                    return Some((
                        entry.cache.clone(),
                        Tile {
                            key: ancestor.key,
                            scale: ancestor.scale,
                            texture: ancestor.texture,
                            owned: tile.owned,
                            edges: tile.edges,
                        },
                    ));
                }
            }
            None
        })
        .collect()
}

/// How far from its layout origin, in texels of a tile's level, a layer's
/// tiles are composited from an origin of their own (see [`draw_tile`]):
/// `2^16`, where `f32` still resolves a texel to `1/256`.
pub(super) const REBASE_TEXELS: f32 = 65_536.0;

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
pub(super) fn draw_tile<R: SnapshotRenderer>(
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
pub(super) fn tile_composite(composite: &Composite, picture: &Picture, tile: &Tile) -> Composite {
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
pub(super) fn grid_rect(picture: &Picture, scale: f32) -> Rectangle {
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

#[cfg(test)]
mod tile_limit_tests {
    use super::*;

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
