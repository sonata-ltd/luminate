//! Direct composite and clip provenance checks (D93 flat composition runs
//! were retired; flat composites draw directly without folding into 3D runs).
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use iced_core::Renderer as _;
use iced_core::renderer::{Headless as _, Quad};
use iced_core::{Color, Point, Rectangle, Size, Vector};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Composite, FilterQuality, Renderer, TextureCache, TextureRenderer};

const SIZE: Size<u32> = Size::new(100, 20);

fn window() -> Rectangle {
    Rectangle::with_size(Size::new(SIZE.width as f32, SIZE.height as f32))
}

/// A draw followed by `end_run` inside a scope that draws nothing (a measuring
/// walk, `with_primitives(false, ..)`) is still stored.
#[test]
fn a_run_ended_inside_a_scope_that_draws_nothing_is_stored() {
    let mut renderer = headless_tiny_skia();
    let cache = TextureCache::new();
    let _ = renderer.record(&cache, Size::new(40, 20), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(40.0, 20.0)),
                ..Quad::default()
            },
            Color::WHITE,
        );
    });
    renderer.reset(window());
    let bounds = Rectangle::new(iced_core::Point::new(10.0, 0.0), Size::new(40.0, 20.0));
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        window(),
        Composite::new(FilterQuality::Bilinear),
    );
    renderer.with_primitives(false, iced_texture_cache::testing::end_run);
    let picture = renderer.screenshot(SIZE, 1.0, Color::BLACK);
    let at = ((10 * SIZE.width + 30) * 4) as usize;
    assert_eq!(
        &picture[at..at + 3],
        &[255, 255, 255],
        "the composite was stored"
    );
}

/// An allocation viewport and an authored clip can be numerically identical
/// but have different provenance: an allocation viewport must not add a
/// painted outer edge, and a coincident target edge owns no outside pixel.
#[test]
fn identical_viewport_and_authored_clip_keep_their_semantics() {
    let mut renderer = headless_tiny_skia();
    let scale = 1.25;
    let target_size = Size::new(132, 132);
    let logical = Size::new(105.6, 105.6);
    let grid = (126, 126);
    let translation = Vector::new(-28.0, -17.6);
    let clip_origin = Point::new(128.799_99, 118.4);
    let source = TextureCache::new();
    let _ = renderer.record(&source, Size::new(134, 134), scale, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(107.2, 107.2)),
                ..Quad::default()
            },
            Color::WHITE,
        );
    });

    let record = |renderer: &mut Renderer, allocation: bool, width: f32| {
        let target = TextureCache::new();
        let _ = renderer.record_in_grid(&target, target_size, scale, grid, |r| {
            r.with_translation(translation, |r| {
                let clip = Rectangle::new(clip_origin, Size::new(width, logical.height));
                let bounds = Rectangle::new(
                    Point::new(127.999_99, 117.6),
                    Size::new(logical.width + 1.6, logical.height + 1.6),
                );
                let composite = Composite::new(FilterQuality::Bilinear);
                if allocation {
                    iced_texture_cache::testing::draw_cached_in_viewport(
                        r, &source, bounds, bounds, clip, composite,
                    );
                } else {
                    r.draw_cached(&source, bounds, bounds, clip, composite);
                }
            });
        });
        iced_texture_cache::testing::texture_bytes(renderer, target.id())
            .expect("the target was recorded")
            .1
    };

    let viewport = record(&mut renderer, true, logical.width);
    assert!(
        viewport
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| *pixel == [255; 4]),
        "an allocation viewport must not add a painted outer edge"
    );

    let authored = record(&mut renderer, false, logical.width);
    assert_eq!(
        authored, viewport,
        "a coincident target edge owns no outside pixel"
    );
}
