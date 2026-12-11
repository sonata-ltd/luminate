//! Tiled area recording and reduction-pyramid orchestration for oversized
//! and minified [`Layer`](super::Layer) surfaces.

use iced_core::layout::Layout;
use iced_core::widget::Tree;
use iced_core::{Point, Rectangle, Size, Vector, mouse, renderer};

use crate::layer_context::{self, Frame};
use crate::node as scene_node;
use crate::record::SnapshotRenderer;
use crate::texture_cache::TextureCache;

#[cfg(test)]
use super::TRAVERSALS;
use super::{Layer, State, pass_counts};

impl<Message, Theme, Renderer> Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    /// Records the tiles of this layer's content that the scene's plan
    /// wants and that are missing or stale, through the content's own
    /// drawing — each tile under its own translation and viewport — and
    /// drops the tiles it no longer wants. When the content changed, every
    /// tile goes stale, and the content is drawn once more, primitives
    /// dropped, so that the layers inside join it as members.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_tiles(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        fresh: bool,
    ) {
        // Its tiles' content draws, made up for and settled as a pass's are: the tiles draw alike.
        self.first_draw(tree, renderer, theme, style, layout, cursor, None);
        let counts = pass_counts();
        self.record_tiles_counted(tree, renderer, theme, style, layout, cursor, fresh);
        Self::settle(tree, renderer, layout, counts);
    }

    /// [`record_tiles`](Self::record_tiles), its content draws not yet
    /// counted for [`settle`](Self::settle).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn record_tiles_counted(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        fresh: bool,
    ) {
        use scene_node::{Area, AreaKey, TILE_TEXELS, TileEntry};
        let state = tree.state.downcast_ref::<State>();
        let node = &state.node;
        let Some(picture) = node.picture.get() else {
            return;
        };
        // The grid its tiles are addressed on: past one grid, the window of
        // the layer's around what is in view (`node::addressed`). A new
        // window starts over (`tiles_released`), as a new size or scale
        // does.
        let plane_origin = picture.geometry.cache_bounds.position();
        let picture = scene_node::addressed(node, &picture);
        let key = (picture.geometry.physical, picture.geometry.texture_scale);
        let content = picture.geometry.cache_bounds;
        // Where the content's layout origin lies in the picture's frame: one
        // texture records it `inset` (`BLEED` in whole texels) into the
        // texture (`record`), at
        // the composited origin, so a snapped origin (`PixelSnap::
        // LayoutOnly`) displaces the image by the snap delta rather than
        // resampling it. The tiles hold that same image: the layout
        // point `p` lands at `p - laid` in the picture's frame, `laid` the
        // layout origin less the composited one (zero unsnapped). In `f64`:
        // the two origins are close, their difference exact.
        let bounds = layout.bounds();
        let placed = picture.geometry.content_bounds;
        let laid = (
            f64::from(bounds.x) - f64::from(placed.x),
            f64::from(bounds.y) - f64::from(placed.y),
        );
        let to_picture = |rect: Rectangle| {
            Rectangle::new(
                Point::new(
                    (f64::from(rect.x) - laid.0) as f32,
                    (f64::from(rect.y) - laid.1) as f32,
                ),
                rect.size(),
            )
        };
        // Full resolution: the layer's own texels per unit; an area drawn
        // at level `base` has `TILE_TEXELS` texels of `2^base` of those a
        // side, on a grid from the window's corner. In `f64`: indices and
        // texel offsets are exact whatever the layer's extent (the grid
        // addressed is at most `MAX_GRID_TEXELS` a side).
        let finest = key.1;
        let side =
            |base: u32| f64::from(TILE_TEXELS) * f64::from(1_u32 << base) / f64::from(finest);
        // The cells, at level `base`, a rectangle (layout space) overlaps,
        // as index ranges within the layer.
        let cells_over = |rect: Rectangle, base: u32| {
            let side = side(base);
            let range = |start: f32, length: f32, origin: f32, size: f32| {
                let index = |value: f64| (value - f64::from(origin)) / side;
                let first = index(f64::from(start)).floor();
                let last = index(f64::from(start) + f64::from(length)).ceil();
                // A NaN is no cell (before `max` and `min`, which drop it).
                if first.is_nan() || last.is_nan() {
                    return 0..0;
                }
                let (first, last) = (first.max(0.0), last.min((f64::from(size) / side).ceil()));
                if first >= last {
                    return 0..0;
                }
                first as i32..last as i32
            };
            (
                range(rect.x, rect.width, content.x, content.width),
                range(rect.y, rect.height, content.y, content.height),
            )
        };
        // The areas at level `base` a rectangle overlaps.
        let areas_over = |rect: Rectangle, base: u32| -> Vec<AreaKey> {
            let (columns, rows) = cells_over(rect, base);
            rows.flat_map(|y| columns.clone().map(move |x| (base, x, y)))
                .collect()
        };

        // What changed. A new size or scale starts over; `invalidate` makes
        // every tile and area stale (areas are drawn again and their bytes
        // compared before anything is reduced); `invalidate_region` only
        // those it overlaps.
        let damage = if fresh || state.tiled.get() != Some(key) || node.tile_state.released.take() {
            let _ = self.own_cache().take_damage();
            // Starting over: no area and no tile of an earlier tiling may
            // stand — a coarse tile remembers its areas by their content
            // counts, which a new area restarts and could match.
            node.tile_state.areas.borrow_mut().clear();
            node.tile_state.tiles.borrow_mut().clear();
            // And the surface tiles recorded from them: their stamps name the
            // old tiles by key and generation, which the new ones restart.
            node.surface_state.tiles.borrow_mut().clear();
            Some(None)
        } else {
            self.own_cache().take_damage()
        };
        let changed = damage.is_some();
        match &damage {
            Some(None) => {
                node.tile_state
                    .version
                    .set(node.tile_state.version.get().wrapping_add(1));
                state.tiled.set(Some(key));
            }
            Some(Some(rects)) => {
                // Damage is given in layout space; the cells and tiles lie in
                // the picture's frame.
                for rect in rects.iter().map(|rect| to_picture(*rect)) {
                    let rect = &rect;
                    // The areas kept that it overlaps, at whatever level they
                    // are drawn: never every cell under a large region.
                    for ((base, x, y), area) in node.tile_state.areas.borrow_mut().iter_mut() {
                        let (columns, rows) = cells_over(*rect, *base);
                        if columns.contains(x) && rows.contains(y) {
                            area.checked = u64::MAX;
                        }
                    }
                    for (key, entry) in node.tile_state.tiles.borrow_mut().iter_mut() {
                        if scene_node::tile_of(&picture, *key)
                            .is_some_and(|tile| tile.texture.intersection(rect).is_some())
                        {
                            entry.version = u64::MAX;
                        }
                    }
                }
            }
            None => {}
        }
        let version = node.tile_state.version.get();
        // The plan's tiles, as the picture recorded now lays them out: a
        // plan made for an earlier picture (another size, or before the layer
        // left tiles and came back) names keys, not their old rectangles. A
        // tiled node that was not visited by the active plan (e.g. clipped off
        // screen while kept alive for a reader) wants no viewport tiles.
        let wanted: Vec<scene_node::Tile> = {
            let planned = node.tile_state.wanted.borrow();
            if planned.0 == scene_node::current_plan() {
                planned
                    .1
                    .iter()
                    .filter_map(|tile| scene_node::tile_of(&picture, tile.key))
                    .collect()
            } else {
                Vec::new()
            }
        };
        let has_unwanted = node
            .tile_state
            .tiles
            .borrow()
            .keys()
            .any(|key| !wanted.iter().any(|tile| tile.key == *key));
        if has_unwanted {
            node.tile_state
                .tiles
                .borrow_mut()
                .retain(|key, _| wanted.iter().any(|tile| tile.key == *key));
        }
        // Content drawn at full resolution into `cache`, `physical` texels
        // over `area` (in the picture's frame), at `scale` texels per unit.
        let draw = |renderer: &mut Renderer,
                    cache: &TextureCache,
                    area: Rectangle,
                    physical: Size<u32>,
                    scale: f32| {
            // The layout point at the area's corner: `area` moved back by
            // `laid` (see above), so the content lands where one texture
            // holds it.
            let corner = (f64::from(area.x) + laid.0, f64::from(area.y) + laid.1);
            let origin = Vector::new(-(corner.0 as f32), -(corner.1 as f32));
            let offset = area.position() - plane_origin;
            let area = Rectangle::new(Point::new(corner.0 as f32, corner.1 as f32), area.size());
            cache.invalidate();
            let _ = node.record_own(renderer, cache, physical, scale, offset, |r| {
                r.with_translation(origin, |r| {
                    #[cfg(test)]
                    TRAVERSALS.with(|count| count.set(count.get() + 1));
                    crate::diagnostics::add(|local| &local.content_draws, 1);
                    // The layers inside are drawn by the scene, not here;
                    // they join this layer in the membership pass below.
                    let origin = r.transformation();
                    layer_context::with_frame(Frame::Skip(origin), || {
                        self.content.as_widget().draw(
                            &tree.children[0],
                            r,
                            theme,
                            style,
                            layout,
                            cursor,
                            &area,
                        );
                    });
                });
            });
        };
        let frame = scene_node::next_frame(node);
        // A transient full-resolution texture an area is drawn into, allocated
        // only when a tile actually draws.
        let mut chunk: Option<TextureCache> = None;
        let full = Size::new(TILE_TEXELS as u32, TILE_TEXELS as u32);
        // Area `at`'s reduction `level` levels below the one it is drawn at,
        // drawn, verified and reduced as little as it needs: kept reductions
        // are reused; an area not verified since the content changed is
        // drawn again and, if its bytes are the same, keeps them; a level
        // missing is reduced from the finest one kept, or from a new draw.
        let mut reduction =
            |renderer: &mut Renderer, at: AreaKey, level: u32| -> Option<TextureCache> {
                let (base, x, y) = at;
                let units = side(base);
                let rect = Rectangle::new(
                    Point::new(
                        (f64::from(content.x) + f64::from(x) * units) as f32,
                        (f64::from(content.y) + f64::from(y) * units) as f32,
                    ),
                    Size::new(units as f32, units as f32),
                );
                // Its texels per unit.
                let finest = finest / (1_u32 << base) as f32;
                let (needs_check, slot) = {
                    let mut areas = node.tile_state.areas.borrow_mut();
                    let area = areas.entry(at).or_insert_with(|| Area {
                        checked: u64::MAX,
                        ..Area::default()
                    });
                    area.used = frame;
                    (area.checked != version, area.slot.clone())
                };
                // Drawn again (not yet verified since the content changed):
                // its hash says whether its reductions change — known now on
                // the CPU; on wgpu decided on the GPU, which gates the
                // reductions below, so they are all passed again. Never hold
                // `node.tile_state.areas` borrowed across user `draw(...)`.
                let mut gated = false;
                let mut drawn = false;
                if needs_check {
                    let chunk_tex = chunk.get_or_insert_with(TextureCache::new).clone();
                    draw(renderer, &chunk_tex, rect, full, finest);
                    crate::diagnostics::add(|local| &local.area_draws, 1);
                    drawn = true;
                    let hashed = renderer.hash_area(&chunk_tex, &slot);
                    let mut areas = node.tile_state.areas.borrow_mut();
                    let area = areas.entry(at).or_insert_with(|| Area {
                        slot: slot.clone(),
                        checked: u64::MAX,
                        ..Area::default()
                    });
                    area.used = frame;
                    match hashed {
                        Some(false) if !area.levels.is_empty() => {}
                        Some(_) => {
                            area.levels.clear();
                            area.content = area.content.wrapping_add(1);
                        }
                        None => {
                            gated = true;
                            area.content = area.content.wrapping_add(1);
                        }
                    }
                    area.checked = version;
                }
                if gated {
                    // Every level kept, again from the new draw, each written
                    // only if the GPU found the area changed.
                    let kept: Vec<(u32, TextureCache)> = node
                        .tile_state
                        .areas
                        .borrow()
                        .get(&at)
                        .map_or_default(|area| {
                            area.levels.iter().map(|(l, t)| (*l, t.clone())).collect()
                        });
                    let mut from = chunk.get_or_insert_with(TextureCache::new).clone();
                    let mut from_level = 0;
                    for (kept_level, texture) in kept {
                        if kept_level != from_level + 1 {
                            break;
                        }
                        let size = (TILE_TEXELS as u32 >> kept_level).max(1);
                        let _ = renderer.reduce(
                            &from,
                            &texture,
                            1,
                            (0, 0),
                            Size::new(size, size),
                            finest / (1_u32 << kept_level) as f32,
                            Some(&slot),
                        );
                        crate::diagnostics::add(|local| &local.area_reductions, 1);
                        from = texture;
                        from_level = kept_level;
                    }
                    // A level past a gap is forgotten: it is made again
                    // below when needed.
                    if let Some(area) = node.tile_state.areas.borrow_mut().get_mut(&at) {
                        area.levels.retain(|l, _| *l <= from_level);
                    }
                }
                let below = {
                    let mut areas = node.tile_state.areas.borrow_mut();
                    if let Some(area) = areas.get_mut(&at) {
                        area.levels.retain(|_, texture| renderer.holds(texture));
                        if let Some(texture) = area.levels.get(&level) {
                            return Some(texture.clone());
                        }
                        area.levels
                            .range(..level)
                            .next_back()
                            .map(|(l, t)| (*l, t.clone()))
                    } else {
                        None
                    }
                };
                // From the finest kept level below, else from full resolution.
                let (mut from_level, mut from) = if let Some(found) = below {
                    found
                } else {
                    let chunk_tex = chunk.get_or_insert_with(TextureCache::new).clone();
                    if !drawn {
                        draw(renderer, &chunk_tex, rect, full, finest);
                        crate::diagnostics::add(|local| &local.area_draws, 1);
                    }
                    (0, chunk_tex)
                };
                let mut added = Vec::new();
                while from_level < level {
                    let next = from_level + 1;
                    let texture = TextureCache::new();
                    let size = (TILE_TEXELS as u32 >> next).max(1);
                    let _ = renderer.reduce(
                        &from,
                        &texture,
                        1,
                        (0, 0),
                        Size::new(size, size),
                        finest / (1_u32 << next) as f32,
                        None,
                    );
                    crate::diagnostics::add(|local| &local.area_reductions, 1);
                    added.push((next, texture.clone()));
                    from = texture;
                    from_level = next;
                }
                if !added.is_empty() {
                    let mut areas = node.tile_state.areas.borrow_mut();
                    let area = areas.entry(at).or_insert_with(|| Area {
                        slot: slot.clone(),
                        checked: version,
                        used: frame,
                        ..Area::default()
                    });
                    for (next, texture) in added {
                        let _ = area.levels.insert(next, texture);
                    }
                }
                Some(from)
            };
        for tile in &wanted {
            let scale = tile.scale;
            let level = tile.key.0;
            let physical = Size::new(
                (tile.texture.width * scale).round().max(1.0) as u32,
                (tile.texture.height * scale).round().max(1.0) as u32,
            );
            if node
                .tile_state
                .tiles
                .borrow()
                .get(&tile.key)
                .is_some_and(|entry| entry.version == version && renderer.holds(&entry.cache))
            {
                continue;
            }
            let entry = {
                let mut tiles = node.tile_state.tiles.borrow_mut();
                let entry = tiles.entry(tile.key).or_insert_with(TileEntry::new);
                if entry.version == version && renderer.holds(&entry.cache) {
                    continue;
                }
                entry.clone()
            };
            crate::diagnostics::add(|local| &local.tile_records, 1);
            let mut generation = entry.generation;
            let mut assembled = entry.areas;
            if level == 0 {
                draw(renderer, &entry.cache, tile.texture, physical, scale);
                generation = scene_node::fresh_generation();
            } else {
                // A coarser level is assembled from the reductions of the
                // areas under it — its gutter included — each a whole
                // area's, on the level's grid: every embedded image filtered
                // over its whole footprint, whatever iced samples it with.
                // The areas are drawn at full resolution, or for the
                // coarsest levels a few levels finer than the tile
                // (`area_level`), so a tile costs a bounded number of draws.
                use std::hash::{Hash, Hasher};
                let base = scene_node::area_level(level);
                let below = level - base;
                let areas = areas_over(tile.texture, base);
                let textures: Vec<(AreaKey, Option<TextureCache>)> = areas
                    .iter()
                    .map(|at| (*at, reduction(renderer, *at, below)))
                    .collect();
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                for (at, _) in &textures {
                    at.hash(&mut hasher);
                    node.tile_state
                        .areas
                        .borrow()
                        .get(at)
                        .map(|area| area.content)
                        .hash(&mut hasher);
                }
                let stamp = hasher.finish();
                if stamp != entry.areas || entry.cache.record_count() == 0 {
                    // Where the tile's texture starts, in texels of the
                    // areas' level from the layer's corner: in `i64`, exact
                    // (at most `MAX_GRID_TEXELS`), never overflowing.
                    let per_unit = f64::from(finest) / f64::from(1_u32 << base);
                    let origin = (
                        ((f64::from(tile.texture.x) - f64::from(content.x)) * per_unit).round()
                            as i64,
                        ((f64::from(tile.texture.y) - f64::from(content.y)) * per_unit).round()
                            as i64,
                    );
                    let per = i64::from(TILE_TEXELS as u32);
                    // Within the tile (and its neighbour areas): far inside
                    // `i32`.
                    let narrow = |value: i64| {
                        i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
                    };
                    let mut first = true;
                    for ((_, x, y), texture) in &textures {
                        let Some(texture) = texture else {
                            continue;
                        };
                        let offset = (
                            narrow((i64::from(*x) * per - origin.0) >> below),
                            narrow((i64::from(*y) * per - origin.1) >> below),
                        );
                        if first {
                            // A clean texture: what no area covers is clear.
                            entry.cache.invalidate();
                            let _ = renderer.record(&entry.cache, physical, scale, |_| {});
                            first = false;
                        }
                        let _ = renderer.reduce(
                            texture,
                            &entry.cache,
                            0,
                            offset,
                            physical,
                            scale,
                            None,
                        );
                    }
                    if first {
                        entry.cache.invalidate();
                        let _ = renderer.record(&entry.cache, physical, scale, |_| {});
                    }
                    generation = scene_node::fresh_generation();
                    assembled = stamp;
                }
            }
            if let Some(stored) = node.tile_state.tiles.borrow_mut().get_mut(&tile.key) {
                stored.version = version;
                stored.areas = assembled;
                if stored.generation != generation {
                    stored.generation = generation;
                    #[cfg(any(test, feature = "internal-testing"))]
                    crate::diagnostics::local(|local| {
                        local
                            .tile_levels
                            .set(local.tile_levels.get() | 1 << level.min(31));
                    });
                    node.changed();
                }
            }
        }
        scene_node::evict_areas(node);
        node.tile_state.needs_tiles.set(false);
        if changed {
            renderer.with_primitives(false, |r| {
                let _ = self.draw_own_plane_culled(tree, r, theme, style, layout, cursor);
            });
        }
    }
}
