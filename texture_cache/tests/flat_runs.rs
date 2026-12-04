//! D93 composition runs (finish pass FLAT): the luminate planes drawn
//! consecutively into one target are valued together, by area, and stored
//! once — so two siblings that meet along an edge inside a pixel leave no
//! seam there (design v4 §3.2: separate stores leaked up to 68.6 levels).
//!
//! Runs are OFF by default until they meet the release performance target
//! (finish pass FLAT handback); these tests switch them on.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Point, Rectangle, Size, Vector};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Composite, FilterQuality, Renderer, TextureCache, TextureRenderer};

const SIZE: Size<u32> = Size::new(100, 20);

fn window() -> Rectangle {
    Rectangle::with_size(Size::new(SIZE.width as f32, SIZE.height as f32))
}

/// Two opaque white 40×20 textures, unpadded, drawn as two composites that
/// meet at x = 40.5: the left over [0.5, 40.5], the right over [40.5, 80.5],
/// over black.
fn siblings(renderer: &mut Renderer) -> Vec<u8> {
    let caches = [TextureCache::new(), TextureCache::new()];
    for cache in &caches {
        let _ = renderer.record(cache, Size::new(40, 20), 1.0, |r| {
            r.fill_quad(
                Quad {
                    bounds: Rectangle::with_size(Size::new(40.0, 20.0)),
                    ..Quad::default()
                },
                Color::WHITE,
            );
        });
    }
    renderer.reset(window());
    for (cache, x) in caches.iter().zip([0.5, 40.5]) {
        let bounds = Rectangle::new(iced_core::Point::new(x, 0.0), Size::new(40.0, 20.0));
        renderer.draw_cached(
            cache,
            bounds,
            bounds,
            window(),
            Composite::new(FilterQuality::Bilinear),
        );
    }
    renderer.screenshot(SIZE, 1.0, Color::BLACK)
}

struct CompositionRuns(bool);

impl CompositionRuns {
    fn new(enabled: bool) -> Self {
        let previous = iced_texture_cache::testing::composition_runs_enabled();
        iced_texture_cache::testing::composition_runs(enabled);
        Self(previous)
    }
}

impl Drop for CompositionRuns {
    fn drop(&mut self) {
        iced_texture_cache::testing::composition_runs(self.0);
    }
}

/// The column where the two meet is wholly covered by opaque white: the
/// run values it as one (area ½ + ½ of white), so it stores white. Drawn as
/// two stores, each half-covered pixel blends half white over what is
/// there, and the seam shows.
fn assert_siblings_meet_without_a_seam(mut renderer: Renderer) {
    let picture = siblings(&mut renderer);
    let row: Vec<u8> = (0..SIZE.width as usize).map(|x| picture[x * 4]).collect();
    println!("row 0, red: {row:?}");
    for y in 0..SIZE.height {
        let at = ((y * SIZE.width + 40) * 4) as usize;
        assert_eq!(
            &picture[at..at + 3],
            &[255, 255, 255],
            "the shared edge's column at row {y} shows a seam"
        );
    }
}

#[test]
fn siblings_meet_without_a_seam() {
    let _runs = CompositionRuns::new(true);
    assert_siblings_meet_without_a_seam(headless_tiny_skia());
}

/// Fail-first: with runs off (each composite its own store, the ramps) the
/// seam is there.
#[test]
fn without_runs_the_seam_shows() {
    let _runs = CompositionRuns::new(false);
    let result = std::panic::catch_unwind(|| {
        assert_siblings_meet_without_a_seam(headless_tiny_skia());
    });
    assert!(result.is_err(), "separate stores leave a seam at x = 40");
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn siblings_meet_without_a_seam_on_a_gpu() {
        let _runs = CompositionRuns::new(true);
        assert_siblings_meet_without_a_seam(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn without_runs_the_seam_shows_on_a_gpu() {
        let _runs = CompositionRuns::new(false);
        let renderer = headless_wgpu();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_siblings_meet_without_a_seam(renderer);
        }));
        assert!(result.is_err(), "separate stores leave a seam at x = 40");
    }
}

/// Finish pass RUNSON (`glass_reach` G5 with runs on: the source under a
/// group vanished, 156 steps over its square): a run whose boundary is met
/// inside a scope that draws nothing (a measuring walk, `with_primitives
/// (false, ..)`) is still stored — its elements were accepted while drawing.
/// RED before the fix: the run was dropped (the window stayed black).
#[test]
fn a_run_ended_inside_a_scope_that_draws_nothing_is_stored() {
    let _runs = CompositionRuns::new(true);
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
    renderer.with_primitives(false, TextureRenderer::end_run);
    let picture = renderer.screenshot(SIZE, 1.0, Color::BLACK);
    let at = ((10 * SIZE.width + 30) * 4) as usize;
    assert_eq!(&picture[at..at + 3], &[255, 255, 255], "the run was stored");
}

/// An allocation viewport and an authored clip can be numerically identical
/// but have different provenance. The coincident target-edge case is
/// visibly identical (the target has no pixels outside it); an independently
/// chosen authored edge through the centre of its last pixel remains a
/// semantic clip. With composition runs enabled, D77/D93 folds that clip as
/// exact area: its last pixel stores half-premultiplied white. Thus
/// provenance, never rectangle equality, selects the allocation path: a
/// viewport does not paint an edge, while an authored clip contributes its
/// independently derived coverage.
#[test]
fn identical_viewport_and_authored_clip_keep_their_semantics() {
    let _runs = CompositionRuns::new(true);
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
                    r.draw_cached_in_viewport(&source, bounds, bounds, clip, composite);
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

    // Keep the complete coordinate chain: the authored f32 clip origin and
    // width, the current translation, the device scale, and the recording
    // grid's whole-pixel origin. Composed in f64 from those actual f32
    // inputs, the left edge is just before target-local zero (and is target
    // clamped) while the right edge is target-local 131.49998…, just below
    // the nominal centre of the target's last pixel. In the run's exact-area
    // contract opaque white over transparent has colour and alpha
    // `255 × coverage`; applying the one 8-bit store rounding therefore
    // gives exactly 127 (not a 127/128 tolerance). The preceding pixel
    // remains wholly white.
    let authored_width = 105.2_f32;
    let fractional = record(&mut renderer, false, authored_width);
    let centre = ((66 * target_size.width + 66) * 4) as usize;
    assert_eq!(&fractional[centre..centre + 4], &[255; 4]);
    let half = ((66 * target_size.width + 131) * 4) as usize;
    let before = ((66 * target_size.width + 130) * 4) as usize;
    assert_eq!(&fractional[before..before + 4], &[255; 4]);
    let half = <[u8; 4]>::try_from(&fractional[half..half + 4]).expect("one pixel");
    let target_x = |x: f32| {
        (f64::from(clip_origin.x) + f64::from(x) + f64::from(translation.x)) * f64::from(scale)
            - f64::from(grid.0)
    };
    let left = target_x(0.0);
    let right = target_x(authored_width);
    assert!(left < 0.0 && left > -0.001, "target clamps left {left}");
    let coverage = right - right.floor();
    let expected = (255.0 * coverage).round() as u8;
    assert_eq!(expected, 127, "the authored f32 edge is below the tie");
    assert_eq!(half, [expected; 4]);
}
