//! Tiling at extreme extents: the grid, its cells and their edges stay
//! addressable, bounded and consistent whatever a layer's size or place.

use super::*;
use crate::geometry::composite_geometry;

/// A layer laid out at `bounds`, recorded at `scale`, drawn unmoved.
fn picture(bounds: Rectangle, scale: f32) -> Picture {
    let geometry = composite_geometry(0, bounds, scale, 1.0, None);
    Picture {
        layout_origin: bounds.position(),
        geometry,
        content: geometry.content_bounds,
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
    }
}

fn rect(x: f32, y: f32, width: f32, height: f32) -> Rectangle {
    Rectangle::new(Point::new(x, y), Size::new(width, height))
}

/// F1: a layer more than `u32::MAX` texels long is recorded whole: its
/// texture's rectangle (what is tiled) covers all of its content.
#[test]
fn a_layer_past_u32_texels_is_covered_whole() {
    for length in [5e9_f32, 1e10, 1e12, 1e30, f32::MAX / 2.0] {
        let geometry = composite_geometry(0, rect(0.0, 0.0, length, 100.0), 1.0, 1.0, None);
        let covered = geometry.cache_bounds;
        assert!(
            covered.x <= 0.0 && covered.x + covered.width >= length,
            "{length}: covers {covered:?}"
        );
        assert!(
            geometry.texture_scale > 0.0 && geometry.texture_scale.is_finite(),
            "{length}: scale {}",
            geometry.texture_scale
        );
    }
}

/// F4: the part a tile owns is open-ended only along the layer's own
/// edges, wherever the layer lies: a layer past a million units keeps
/// every tile's left edge left of its right edge, and each tile owns its
/// own cell.
#[test]
fn tiles_own_their_cells_far_from_the_origin() {
    for layer in [
        rect(2e6, 0.0, 5000.0, 100.0),
        rect(0.0, 0.0, 3e6, 100.0),
        rect(-4e6, -3e6, 5000.0, 2500.0),
    ] {
        let picture = picture(layer, 1.0);
        let content = picture.geometry.cache_bounds;
        let columns = (content.width / TILE_TEXELS).ceil() as i32;
        let rows = (content.height / TILE_TEXELS).ceil() as i32;
        for (x, y) in [
            (0, 0),
            (columns - 1, 0),
            (0, rows - 1),
            (columns - 1, rows - 1),
        ] {
            let tile = tile_of(&picture, (0, x, y)).expect("a cell of the layer");
            let [left, top, right, bottom] = tile.edges;
            assert!(
                left < right && top < bottom,
                "{layer:?} ({x}, {y}): {:?}",
                tile.edges
            );
            // Its cell, inside its gutter, is its own.
            let cell = tile.texture.shrink(GUTTER_TEXELS);
            assert!(
                left <= cell.x
                    && cell.x + cell.width <= right
                    && top <= cell.y
                    && cell.y + cell.height <= bottom,
                "{layer:?} ({x}, {y}): owns {:?}, cell {cell:?}",
                tile.edges
            );
        }
    }
}

/// F5: finding the tiles of a huge layer looks at a bounded number of
/// cells, and returns at most the budget.
#[test]
fn finding_the_tiles_of_a_huge_layer_is_bounded() {
    for length in [3e9_f32, 1e12, 1e20, 1e30] {
        let picture = picture(rect(0.0, 0.0, length, length), 1.0);
        let before = crate::diagnostics::get(|local| &local.tile_visits);
        let tiles = visible_tiles(
            &picture,
            &Composite::new(FilterQuality::Bilinear),
            rect(0.0, 0.0, 800.0, 600.0),
            1.0,
        );
        let visits = crate::diagnostics::get(|local| &local.tile_visits) - before;
        assert!(!tiles.is_empty(), "{length}: nothing visible");
        assert!(tiles.len() <= MAX_TILES, "{length}: {} tiles", tiles.len());
        assert!(visits <= 4096, "{length}: {visits} cells looked at");
    }
}

#[test]
fn anchored_surface_tiles_fit_the_limit_with_both_gutters() {
    let previous = crate::diagnostics::settings();
    crate::diagnostics::configure(|settings| settings.max_texture_size = Some(300));
    let mut surface = picture(rect(28., 17.6, 1100., 1100.), 1.25);
    for offset in [0., 0.8, 2., -12.8] {
        let anchor = surface.geometry.cache_bounds.position() + Vector::new(offset, -offset);
        surface.grown_from = Some(Rectangle::new(anchor, surface.geometry.cache_bounds.size()));
        let (columns, rows) = grid(&surface);
        for level in 0..=2 {
            for x in 0..=((columns - 1) >> level) {
                for y in 0..=((rows - 1) >> level) {
                    let tile = tile_of(&surface, (level, x, y)).unwrap();
                    let bounds = surface.geometry.cache_bounds;
                    for (start, length, anchor, base, cell, physical) in [
                        (
                            tile.texture.x,
                            tile.texture.width,
                            anchor.x,
                            bounds.x,
                            x,
                            surface.geometry.physical.width,
                        ),
                        (
                            tile.texture.y,
                            tile.texture.height,
                            anchor.y,
                            bounds.y,
                            y,
                            surface.geometry.physical.height,
                        ),
                    ] {
                        let count = (length * tile.scale).round() as i32;
                        assert!(count <= 300);
                        let (first, _) =
                            grid_offset(Point::new(anchor, 0.), Point::new(start, 0.), tile.scale)
                                .expect("storage aligned to the source lattice");
                        let phase = (f64::from(base) - f64::from(anchor)) * f64::from(tile.scale);
                        let near = phase + f64::from(cell * 292);
                        let far = phase
                            + f64::from((cell + 1) * 292)
                                .min(f64::from(physical) / f64::from(1 << level));
                        for texel in near.floor() as i32..far.ceil() as i32 {
                            if (near..far).contains(&(f64::from(texel) + 0.5)) {
                                assert!(
                                    (first + 4..first + count - 4).contains(&texel),
                                    "texel {texel} must have both gutters"
                                );
                            }
                        }
                    }
                    if x == 0 && y == 0 {
                        assert_eq!((tile.texture.width * tile.scale).round(), 300.);
                        assert_eq!((tile.texture.height * tile.scale).round(), 300.);
                    }
                }
            }
        }
    }
    crate::diagnostics::configure(|settings| *settings = previous);
}

/// Partitioning the same source into smaller physical allocations must
/// not exhaust the ordinary byte budget at its old tile count. Identity
/// views keep their native detail; authored minification still chooses
/// the corresponding reduced level.
#[test]
fn small_physical_tiles_keep_the_demanded_source_detail() {
    struct Restore(crate::diagnostics::Settings);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::diagnostics::configure(|settings| *settings = self.0);
        }
    }
    let _restore = Restore(crate::diagnostics::settings());
    crate::diagnostics::configure(|settings| {
        settings.max_texture_size = None;
        settings.surface_tiles = None;
    });
    let ordinary = picture(rect(0.0, 0.0, 256.0, 128.0), 1.0);
    assert_eq!(tile_budget(&ordinary), MAX_TILES);
    for (cap, forced) in [(Some(16), None), (Some(24), None), (None, Some(8))] {
        crate::diagnostics::configure(|settings| {
            settings.max_texture_size = cap;
            settings.surface_tiles = forced;
        });
        let mut source = ordinary.clone();
        if forced.is_some() {
            source.grown_from = Some(source.geometry.cache_bounds);
        }
        let (columns, rows) = grid(&source);
        let native_count = usize::try_from(columns * rows).expect("small fixture grid");
        assert!(native_count > MAX_TILES);
        let full = visible_tiles(
            &source,
            &Composite::new(FilterQuality::Bilinear),
            source.geometry.cache_bounds,
            1.0,
        );
        assert_eq!(full.len(), native_count, "cap {cap:?}, forced {forced:?}");
        assert!(full.iter().all(|tile| tile.key.0 == 0));
        for view in [rect(0.0, 0.0, 64.0, 64.0), rect(190.0, 62.0, 66.0, 66.0)] {
            for (device_scale, level) in [(1.0, 0), (0.5, 1)] {
                let tiles = visible_tiles(
                    &source,
                    &Composite::new(FilterQuality::Bilinear),
                    view,
                    device_scale,
                );
                assert_ne!(tiles.len(), 0);
                assert!(
                    tiles.iter().all(|tile| tile.key.0 == level),
                    "cap {cap:?}, forced {forced:?}, view {view:?}, scale {device_scale}"
                );
                assert!(tiles.len() <= tile_budget(&source));
            }
        }
    }
}

/// F2: a grid wider than `i32::MAX` cells (a group surface grown to a far
/// member, before it was bounded) is handled without overflow.
#[test]
fn a_grid_past_i32_cells_does_not_overflow() {
    let mut picture = picture(rect(0.0, 0.0, 100.0, 100.0), 1.0);
    picture.geometry.cache_bounds = rect(0.0, 0.0, 3e12, 100.0);
    picture.geometry.physical = Size::new(u32::MAX, 100);
    let _ = visible_tiles(
        &picture,
        &Composite::new(FilterQuality::Bilinear),
        rect(0.0, 0.0, 800.0, 600.0),
        1.0,
    );
}

/// F7: a tile's edges are the layer's grid lines, rounded once: computed
/// exactly from the cell's index, not accumulated in `f32`.
#[test]
fn tile_edges_are_grid_lines_rounded_once() {
    let scale = 3.0_f32;
    let picture = picture(rect(0.37, 0.0, 5_000_000.0, 100.0), scale);
    let content = picture.geometry.cache_bounds;
    let side = f64::from(TILE_TEXELS) / f64::from(scale);
    let columns = (content.width / (TILE_TEXELS / scale)).ceil() as i32;
    let mut wrong = 0;
    for x in 1..columns {
        let tile = tile_of(&picture, (0, x, 0)).expect("a cell of the layer");
        let exact = (f64::from(content.x) + f64::from(x) * side) as f32;
        if tile.edges[0] != exact {
            wrong += 1;
        }
    }
    assert_eq!(wrong, 0, "{wrong} of {columns} edges rounded twice");
}

/// Whatever its extent, one tile of the coarsest level covers all of the
/// grid a layer addresses — the layer, or the window of it around what is
/// in view (`addressed`), wherever that is: nothing of it is out of the
/// grid's reach.
#[test]
fn the_coarsest_tile_covers_any_addressed_grid() {
    for length in [2e4_f32, 3e9, 1e12, 1e20, 1e30, f32::MAX / 2.0] {
        let layer = picture(rect(0.0, 0.0, length, length), 1.0);
        let extent = layer.geometry.cache_bounds;
        for aim in [
            None,
            Some(rect(0.0, 0.0, 800.0, 600.0)),
            Some(rect(length * 0.9, length * 0.5, 800.0, 600.0)),
            Some(extent),
        ] {
            let node = Node::new(TextureCache::new());
            node.tile_state.grid_aim.set(aim);
            let picture = addressed(&node, &layer);
            let content = picture.geometry.cache_bounds;
            let (columns, rows) = grid(&picture);
            let mut top = 0;
            while (1_i32 << top) < columns.max(rows) {
                top += 1;
            }
            assert!(top <= MAX_TILE_LEVEL, "{length} {aim:?}: {top} levels");
            let tile = tile_of(&picture, (top, 0, 0)).expect("the root");
            let [left, top_edge, right, bottom] = tile.edges;
            assert!(
                left <= content.x
                    && top_edge <= content.y
                    && right >= content.x + content.width
                    && bottom >= content.y + content.height,
                "{length} {aim:?}: the root owns {:?} of {content:?}",
                tile.edges
            );
            assert!(
                tile.texture.width >= content.width * (1.0 - 1e-6),
                "{length} {aim:?}: the root records {:?} of {content:?}",
                tile.texture
            );
        }
    }
}

/// The grid a layer addresses keeps the layer's own resolution around a
/// view of ordinary size, however long the layer: content far away never
/// coarsens what is near (the reviewer's 1e10-wide spacer). It holds the
/// view, lies on the layer's texel grid, and is coarser only when the view
/// itself is longer than a grid.
#[test]
fn far_content_never_coarsens_the_addressed_grid() {
    for scale in [1.0_f32, 2.0, 1.5] {
        for length in [2e4_f32, 3e7, 1e10, 1e20, f32::MAX / 4.0] {
            let layer = picture(rect(0.0, 0.0, length, 100.0), scale);
            assert_eq!(layer.geometry.texture_scale, scale, "{length}");
            for view in [rect(0.0, 0.0, 120.0, 90.0), rect(5e6, 0.0, 120.0, 90.0)] {
                if view.x > length {
                    continue;
                }
                let node = Node::new(TextureCache::new());
                aim(&node, &layer, Some(view));
                let grid = addressed(&node, &layer).geometry;
                assert_eq!(grid.texture_scale, scale, "{length} {view:?}");
                let window = grid.cache_bounds;
                let held = view
                    .intersection(&layer.geometry.cache_bounds)
                    .expect("in it");
                assert!(contains(window, held), "{length} {view:?}: {window:?}");
                // On the layer's texel grid.
                let offset = f64::from(window.x - layer.geometry.cache_bounds.x) * f64::from(scale);
                assert_eq!(offset, offset.round(), "{length} {view:?}: {window:?}");
                assert!(
                    f64::from(window.width.max(window.height)) * f64::from(scale)
                        <= f64::from(crate::geometry::MAX_GRID_TEXELS),
                    "{length} {view:?}: {window:?}"
                );
            }
        }
    }
    // A view itself longer than a grid: that view, coarser.
    let layer = picture(rect(0.0, 0.0, 1e10, 100.0), 1.0);
    let node = Node::new(TextureCache::new());
    aim(&node, &layer, Some(rect(0.0, 0.0, 1e9, 100.0)));
    let grid = addressed(&node, &layer).geometry;
    assert!(grid.texture_scale < 1.0 && grid.cache_bounds.width >= 1e9);
    // Back to an ordinary view: its own resolution again.
    aim(&node, &layer, Some(rect(10.0, 0.0, 120.0, 90.0)));
    assert_eq!(addressed(&node, &layer).geometry.texture_scale, 1.0);
}

/// Round 7, item 7: a group surface grown to the left and the top by any
/// number of texels has every level's tile textures on that level's texel
/// grid from the layer's corner, and the rectangle the compositor reads
/// the grid from on it too; its tiles' keys and the parts they own — the
/// partition, so its tile boundaries and counts — are the grid's own.
#[test]
fn a_grown_surface_keeps_every_level_on_the_layers_texel_grid() {
    let layer = rect(-2.0, -2.0, 1815.0, 1284.0);
    for (left, up) in [(7456.0, 0.0), (0.0, 29_327_136.0), (16.0, 48.0), (1e6, 3e6)] {
        let grown = rect(
            layer.x - left,
            layer.y - up,
            layer.width + left,
            layer.height + up,
        );
        let plain = picture(grown, 1.0);
        let surface = Picture {
            grown_from: Some(layer),
            ..plain.clone()
        };
        let (columns, rows) = grid(&plain);
        for level in 0..=MAX_TILE_LEVEL {
            let span = 1_i32 << level;
            let (last_x, last_y) = ((columns - 1) / span, (rows - 1) / span);
            for (x, y) in [(0, 0), (last_x, last_y), (last_x / 2, last_y / 2)] {
                let key = (level, x, y);
                let ours = tile_of(&surface, key).expect("a cell of the surface");
                let theirs = tile_of(&plain, key).expect("a cell of the surface");
                assert_eq!(ours.edges, theirs.edges, "{left} {up} {key:?}");
                assert_eq!(ours.owned, theirs.owned, "{left} {up} {key:?}");
                let unit = f64::from(span);
                let on_grid = |value: f32, corner: f32| {
                    let texels = (f64::from(value) - f64::from(corner)) / unit;
                    texels == texels.round()
                };
                for (value, corner) in [
                    (ours.texture.x, layer.x),
                    (ours.texture.y, layer.y),
                    (grid_rect(&surface, ours.scale).x, layer.x),
                    (grid_rect(&surface, ours.scale).y, layer.y),
                ] {
                    assert!(on_grid(value, corner), "{left} {up} {key:?}: {value}");
                }
                // Moved out by less than one texel of the level, the far
                // edges kept whole texels and the gutter whole.
                let moved = f64::from(theirs.texture.x - ours.texture.x);
                assert!((0.0..unit).contains(&moved), "{left} {up} {key:?}");
                let width = f64::from(ours.texture.width) / unit;
                assert_eq!(width, width.round(), "{left} {up} {key:?}");
                assert!(
                    ours.texture.x + ours.texture.width >= theirs.texture.x + theirs.texture.width,
                    "{left} {up} {key:?}"
                );
            }
        }
    }
}

/// Issue #2: `bounded_group_filter` keeps disconnected `Plan::extent` regions
/// separate, intersects each with visible output demand before tiling, skips
/// empty-input tiles, and never tiles across empty transparent gaps.
#[cfg(feature = "tiny-skia")]
#[test]
fn bounded_group_filter_keeps_disconnected_shadows_separate_and_respects_demand() {
    use iced_animate::filter::chain::TexelRect;
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_animate::values::Length;
    use iced_core::Color;

    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            crate::diagnostics::configure(|s| s.max_texture_size = self.0);
        }
    }
    let previous = crate::diagnostics::settings().max_texture_size;
    let _restore = RestoreLimit(previous);
    crate::diagnostics::configure(|s| s.max_texture_size = Some(64));

    let renderer = crate::renderer::headless_tiny_skia();
    let composite = Composite::new(FilterQuality::Bilinear);

    // Scenario A: 8×8 pane in a 32×32 viewport with DropShadow(192, 192) and
    // simulated 64-px texture limit -> ONLY 1 output tile covering [0..8, 0..8].
    let mut pane = picture(rect(0.0, 0.0, 8.0, 8.0), 1.0);
    pane.effects.filter = FilterList::new([Filter::DropShadow(
        DropShadow::new(Vector::new(192.0, 192.0), Color::from_rgb8(0, 255, 0))
            .with_blur(Length::px(0.0)),
    )]);
    let source_bounds = rect(0.0, 0.0, 8.0, 8.0);
    let demand_a = output_demand(&composite, rect(0.0, 0.0, 32.0, 32.0), source_bounds, 1.0);
    let plan_a = bounded_group_filter(&pane, &renderer, source_bounds, source_bounds, demand_a)
        .ok()
        .expect("scenario A plan");
    assert_eq!(plan_a.parts.len(), 1, "scenario A must plan 1 part, not 49");
    assert_eq!(plan_a.parts[0].owned, TexelRect::new(0, 0, 8, 8));
    assert_eq!(plan_a.parts[0].output, TexelRect::new(0, 0, 8, 8));
    assert_eq!(plan_a.output_bounds, rect(0.0, 0.0, 8.0, 8.0));

    // Scenario B: large 256×256 viewport where both the 8×8 pane and the
    // shadow at (192, 192) are visible -> ONLY 2 parts, zero in the gap.
    let demand_b = output_demand(&composite, rect(0.0, 0.0, 256.0, 256.0), source_bounds, 1.0);
    let plan_b = bounded_group_filter(&pane, &renderer, source_bounds, source_bounds, demand_b)
        .ok()
        .expect("scenario B plan");
    assert_eq!(plan_b.parts.len(), 2, "scenario B must plan 2 parts");
    assert_eq!(plan_b.parts[0].owned, TexelRect::new(0, 0, 8, 8));
    assert_eq!(plan_b.parts[0].region_index, 0);
    assert_eq!(plan_b.parts[1].owned, TexelRect::new(192, 192, 200, 200));
    assert_eq!(plan_b.parts[1].region_index, 1);

    // Scenario C: extreme diagonal offset (16_384, 16_384) on a 32×32 pane ->
    // planned output bytes stay tiny (< 1 MiB, NOT >1 GiB) both clipped and
    // unbounded.
    let mut extreme = picture(rect(0.0, 0.0, 32.0, 32.0), 1.0);
    extreme.effects.filter = FilterList::new([Filter::DropShadow(
        DropShadow::new(Vector::new(16_384.0, 16_384.0), Color::from_rgb8(0, 255, 0))
            .with_blur(Length::px(0.0)),
    )]);
    let extreme_bounds = rect(0.0, 0.0, 32.0, 32.0);
    let demand_c_clipped =
        output_demand(&composite, rect(0.0, 0.0, 64.0, 64.0), extreme_bounds, 1.0);
    let plan_c_clipped = bounded_group_filter(
        &extreme,
        &renderer,
        extreme_bounds,
        extreme_bounds,
        demand_c_clipped,
    )
    .ok()
    .expect("scenario C clipped plan");
    assert_eq!(plan_c_clipped.parts.len(), 1);
    assert_eq!(plan_c_clipped.parts[0].output, TexelRect::new(0, 0, 32, 32));

    let plan_c_all = bounded_group_filter(
        &extreme,
        &renderer,
        extreme_bounds,
        extreme_bounds,
        OutputDemand::Unbounded,
    )
    .ok()
    .expect("scenario C unbounded plan");
    assert_eq!(plan_c_all.parts.len(), 2);
    let total_bytes: u64 = plan_c_all
        .parts
        .iter()
        .map(|part| u64::from(part.job.size().width) * u64::from(part.job.size().height) * 4)
        .sum();
    assert_eq!(total_bytes, 2 * 32 * 32 * 4);
    assert!(total_bytes < 1024 * 1024);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn bounded_group_filter_overlapping_shadow_produces_disjoint_owned_tiles() {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_animate::values::Length;
    use iced_core::Color;

    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            crate::diagnostics::configure(|s| s.max_texture_size = self.0);
        }
    }
    let previous = crate::diagnostics::settings().max_texture_size;
    let _restore = RestoreLimit(previous);
    crate::diagnostics::configure(|s| s.max_texture_size = Some(16));

    let renderer = crate::renderer::headless_tiny_skia();
    let mut overlapping = picture(rect(0.0, 0.0, 16.0, 16.0), 1.0);
    overlapping.effects.filter = FilterList::new([Filter::DropShadow(
        DropShadow::new(Vector::new(4.0, 4.0), Color::from_rgb8(0, 255, 0))
            .with_blur(Length::px(2.0)),
    )]);
    let overlap_bounds = rect(0.0, 0.0, 16.0, 16.0);
    let plan_overlap = bounded_group_filter(
        &overlapping,
        &renderer,
        overlap_bounds,
        overlap_bounds,
        OutputDemand::Unbounded,
    )
    .ok()
    .expect("overlapping plan");
    assert!(plan_overlap.parts.len() > 1);
    for (i, a) in plan_overlap.parts.iter().enumerate() {
        for b in &plan_overlap.parts[i + 1..] {
            let x0 = a.owned.x0.max(b.owned.x0);
            let y0 = a.owned.y0.max(b.owned.y0);
            let x1 = a.owned.x1.min(b.owned.x1);
            let y1 = a.owned.y1.min(b.owned.y1);
            assert!(
                x0 >= x1 || y0 >= y1,
                "overlapping owned parts: {:?} and {:?}",
                a.owned,
                b.owned
            );
        }
    }
}
