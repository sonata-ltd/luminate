//! A frame's draws against the target it is presented to: the scale of the
//! first frame after a scale change, and caches recorded again within one
//! frame.
//!
//! The `tiny_skia` tests need no GPU; the wgpu ones are `#[ignore]`d (run
//! them with `--include-ignored` on a machine with an adapter).
#![cfg(feature = "tiny-skia")]

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Point, Rectangle, Size};
use iced_texture_cache::{
    Composite, FilterQuality, FrameError, FrameTarget, Record, Renderer, TextureCache,
    TextureRenderer, testing,
};

/// The logical canvas every test draws on.
const LOGICAL: f32 = 8.0;

fn canvas() -> Rectangle {
    Rectangle::with_size(Size::new(LOGICAL, LOGICAL))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn physical(scale: f32) -> Size<u32> {
    let side = (LOGICAL * scale).round() as u32;
    Size::new(side, side)
}

/// Records `cache` as a logical `side` square of `color` at `scale`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn record_solid(
    renderer: &mut Renderer,
    cache: &TextureCache,
    side: f32,
    scale: f32,
    color: Color,
) -> Record {
    let texels = (side * scale).round() as u32;
    renderer.record(cache, Size::new(texels, texels), scale, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(side, side)),
                ..Quad::default()
            },
            color,
        );
    })
}

fn draw_at(renderer: &mut Renderer, cache: &TextureCache, x: f32, y: f32, side: f32) {
    let bounds = Rectangle::new(Point::new(x, y), Size::new(side, side));
    renderer.draw_cached(
        cache,
        bounds,
        bounds,
        canvas(),
        Composite::new(FilterQuality::Bilinear),
    );
}

/// RGBA of the logical pixel at `(x, y)`'s centre in a screenshot at
/// `scale`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn at(shot: &[u8], scale: f32, x: f32, y: f32) -> [u8; 4] {
    let width = physical(scale).width;
    let px = ((x + 0.5) * scale) as u32;
    let py = ((y + 0.5) * scale) as u32;
    let i = ((py * width + px) * 4) as usize;
    [shot[i], shot[i + 1], shot[i + 2], shot[i + 3]]
}

fn close(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 2)
}

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const GREEN: Color = Color::from_rgb(0.0, 1.0, 0.0);

/// A cache recorded, drawn, recorded again at the same size and drawn
/// again, twice, in one frame of a renderer that was reset: each draw shows
/// the version it drew.
fn assert_same_size_rerecords_keep_their_versions(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    renderer.reset(canvas());
    assert_eq!(record_solid(renderer, &cache, 2.0, 1.0, RED), Record::Fresh);
    draw_at(renderer, &cache, 0.0, 0.0, 2.0);
    cache.invalidate();
    assert_eq!(
        record_solid(renderer, &cache, 2.0, 1.0, BLUE),
        Record::Fresh
    );
    draw_at(renderer, &cache, 3.0, 3.0, 2.0);
    cache.invalidate();
    assert_eq!(
        record_solid(renderer, &cache, 2.0, 1.0, GREEN),
        Record::Fresh
    );
    draw_at(renderer, &cache, 6.0, 6.0, 2.0);
    let shot = renderer.screenshot(physical(1.0), 1.0, Color::WHITE);
    let first = at(&shot, 1.0, 1.0, 1.0);
    let second = at(&shot, 1.0, 4.0, 4.0);
    let third = at(&shot, 1.0, 7.0, 7.0);
    assert!(close(first, [255, 0, 0, 255]), "the first draw: {first:?}");
    assert!(
        close(second, [0, 0, 255, 255]),
        "the second draw: {second:?}"
    );
    assert!(close(third, [0, 255, 0, 255]), "the third draw: {third:?}");
}

/// A cache recorded inside another, drawn into it, recorded again and
/// drawn into a second outer cache in one frame: each outer texture holds
/// the inner version drawn into it, and so does each composite of them.
fn assert_nested_rerecords_keep_their_versions(renderer: &mut Renderer) {
    let inner = TextureCache::new();
    let first = TextureCache::new();
    let second = TextureCache::new();
    renderer.reset(canvas());
    for (outer, color) in [(&first, RED), (&second, BLUE)] {
        inner.invalidate();
        let record = renderer.record(outer, Size::new(2, 2), 1.0, |r| {
            assert_eq!(record_solid(r, &inner, 2.0, 1.0, color), Record::Fresh);
            draw_at(r, &inner, 0.0, 0.0, 2.0);
        });
        assert_eq!(record, Record::Fresh);
        // The inner cache drawn directly too, next to its outer one.
        draw_at(
            renderer,
            &inner,
            0.0,
            if color == RED { 4.0 } else { 6.0 },
            2.0,
        );
    }
    draw_at(renderer, &first, 0.0, 0.0, 2.0);
    draw_at(renderer, &second, 4.0, 0.0, 2.0);
    let shot = renderer.screenshot(physical(1.0), 1.0, Color::WHITE);
    for (x, y, expected, what) in [
        (1.0, 1.0, [255, 0, 0, 255], "the first outer"),
        (5.0, 1.0, [0, 0, 255, 255], "the second outer"),
        (1.0, 5.0, [255, 0, 0, 255], "the first inner"),
        (1.0, 7.0, [0, 0, 255, 255], "the second inner"),
    ] {
        let px = at(&shot, 1.0, x, y);
        assert!(close(px, expected), "{what}: {px:?}");
    }
}

/// Records `cache` as a logical 3 x 3 red square crossed by a blue stripe
/// half a logical pixel wide: detail a texture recorded at too low a scale
/// blurs, and one recorded too high resamples differently.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn record_striped(renderer: &mut Renderer, cache: &TextureCache, scale: f32) -> Record {
    let texels = (3.0 * scale).round() as u32;
    renderer.record(cache, Size::new(texels, texels), scale, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(3.0, 3.0)),
                ..Quad::default()
            },
            RED,
        );
        r.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(1.0, 0.0), Size::new(0.5, 3.0)),
                ..Quad::default()
            },
            BLUE,
        );
    })
}

/// One frame drawn the way a widget draws: the cache recorded at the
/// renderer's own scale, then composited.
fn draw_frame(renderer: &mut Renderer, cache: &TextureCache) {
    let scale = renderer.scale_factor();
    cache.invalidate();
    let _ = record_striped(renderer, cache, scale);
    draw_at(renderer, cache, 2.0, 2.0, 3.0);
}

fn target(scale: f32) -> FrameTarget {
    FrameTarget::new(physical(scale), scale).expect("a valid target")
}

/// A frame begun for `scale`, drawn and captured.
fn begun_frame(renderer: &mut Renderer, cache: &TextureCache, scale: f32) -> Vec<u8> {
    renderer.begin_frame(target(scale)).expect("not recording");
    draw_frame(renderer, cache);
    renderer
        .screenshot_frame(target(scale), Color::WHITE)
        .expect("drawn for this target")
}

fn assert_same_pixels(a: &[u8], b: &[u8], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sizes differ");
    let differing = a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "{what}: {differing} pixels differ");
}

/// The first frame begun for `to` after frames at `from` equals that frame
/// on a renderer already at `to`, and a fresh renderer's first capture,
/// without a warm-up frame, equals it too.
fn assert_first_frame_after_a_scale_change(
    mut changed: Renderer,
    mut settled: Renderer,
    mut fresh: Renderer,
    from: f32,
    to: f32,
) {
    let cache = TextureCache::new();
    let _ = begun_frame(&mut changed, &cache, from);
    let first = begun_frame(&mut changed, &cache, to);

    let reference = TextureCache::new();
    let _ = begun_frame(&mut settled, &reference, to);
    let expected = begun_frame(&mut settled, &reference, to);
    assert_same_pixels(&first, &expected, &format!("{from} -> {to}"));

    let unwarmed = begun_frame(&mut fresh, &TextureCache::new(), to);
    assert_same_pixels(&unwarmed, &expected, &format!("fresh at {to}"));
}

/// The frame a window draws and presents without beginning it (iced draws,
/// then presents with the viewport): drawn at the renderer's scale, then
/// ended for `scale`.
fn window_frame(renderer: &mut Renderer, cache: &TextureCache, scale: f32) -> Vec<u8> {
    renderer.reset(canvas());
    draw_frame(renderer, cache);
    renderer.screenshot(physical(scale), scale, Color::WHITE)
}

/// A capture's mismatches are explicit: a frame begun for one target and
/// captured for another, or captured without being begun, is refused;
/// one not begun and captured through `Headless` at another scale yields no
/// image. Each adopts the requested scale, so the next frame is right.
fn assert_mismatches_are_refused(mut renderer: Renderer) {
    let cache = TextureCache::new();
    let before = testing::frame_mismatches();

    renderer.begin_frame(target(1.0)).expect("not recording");
    draw_frame(&mut renderer, &cache);
    assert_eq!(
        renderer.screenshot_frame(target(2.0), Color::WHITE),
        Err(FrameError::TargetMismatch {
            begun: target(1.0),
            requested: target(2.0),
        })
    );
    assert_eq!(
        renderer.scale_factor(),
        2.0,
        "the requested scale is adopted"
    );

    renderer.reset(canvas());
    draw_frame(&mut renderer, &cache);
    assert_eq!(
        renderer.screenshot_frame(target(2.0), Color::WHITE),
        Err(FrameError::NotBegun)
    );

    // Not begun: drawn at 2, captured at 1.5.
    let refused = window_frame(&mut renderer, &cache, 1.5);
    assert!(refused.is_empty(), "a frame drawn at 2 captured at 1.5");
    assert_eq!(testing::frame_mismatches() - before, 2);
    // Drawn at the adopted scale, the next one is captured.
    let shown = window_frame(&mut renderer, &cache, 1.5);
    let mut settled = renderer_like(&renderer);
    let expected = begun_frame(&mut settled, &TextureCache::new(), 1.5);
    assert_same_pixels(&shown, &expected, "the frame after the refusal");

    // Inside a record, a frame cannot begin, nor be captured.
    let outer = TextureCache::new();
    let _ = renderer.record(&outer, Size::new(2, 2), 1.0, |r| {
        assert_eq!(r.begin_frame(target(1.0)), Err(FrameError::InsideRecord));
        assert_eq!(
            r.screenshot_frame(target(1.0), Color::WHITE),
            Err(FrameError::InsideRecord)
        );
    });
}

/// A window moved across monitors: each frame drawn before a scale change
/// is not presented, the one drawn right after it is, and equals the frame
/// a renderer already at that scale draws. A frame at an unchanged scale
/// is never skipped.
fn assert_monitor_transitions(mut window: Renderer, settled: impl Fn() -> Renderer) {
    let cache = TextureCache::new();
    let mut scale = 1.0;
    let _ = window_frame(&mut window, &cache, scale);
    for next in [2.0, 1.0, 1.5, 1.5, 1.25, 2.0, 1.0] {
        let before = testing::frame_mismatches();
        let first = window_frame(&mut window, &cache, next);
        if next == scale {
            assert!(
                !first.is_empty(),
                "{scale} -> {next}: an unchanged scale is presented"
            );
        } else {
            assert!(
                first.is_empty(),
                "{scale} -> {next}: the stale frame is not shown"
            );
            assert_eq!(testing::frame_mismatches() - before, 1);
        }
        let shown = if first.is_empty() {
            window_frame(&mut window, &cache, next)
        } else {
            first
        };
        let expected = begun_frame(&mut settled(), &TextureCache::new(), next);
        assert_same_pixels(&shown, &expected, &format!("{scale} -> {next}"));
        scale = next;
    }
}

/// A renderer of the same backend as `renderer`, fresh.
fn renderer_like(renderer: &Renderer) -> Renderer {
    #[cfg(feature = "wgpu")]
    if matches!(renderer.backend(), iced_texture_cache::Backend::Wgpu) {
        return gpu_renderer();
    }
    let _ = renderer;
    testing::headless_tiny_skia()
}

#[cfg(feature = "wgpu")]
fn gpu_renderer() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced_core::Font::DEFAULT,
        iced_core::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

mod tiny_skia {
    use super::*;
    use iced_texture_cache::testing::headless_tiny_skia;

    #[test]
    fn same_size_rerecords_keep_their_versions() {
        let mut renderer = headless_tiny_skia();
        assert_same_size_rerecords_keep_their_versions(&mut renderer);
        assert_eq!(testing::retained_versions(&renderer), (0, 0));
    }

    #[test]
    fn nested_rerecords_keep_their_versions() {
        assert_nested_rerecords_keep_their_versions(&mut headless_tiny_skia());
    }

    fn first_frame(from: f32, to: f32) {
        assert_first_frame_after_a_scale_change(
            headless_tiny_skia(),
            headless_tiny_skia(),
            headless_tiny_skia(),
            from,
            to,
        );
    }

    #[test]
    fn first_frame_after_a_scale_increase() {
        first_frame(1.0, 2.0);
    }

    #[test]
    fn first_frame_after_a_scale_decrease() {
        first_frame(2.0, 1.0);
    }

    #[test]
    fn first_frame_after_a_fractional_scale() {
        first_frame(1.0, 1.5);
        first_frame(1.5, 1.25);
    }

    #[test]
    fn mismatches_are_refused() {
        assert_mismatches_are_refused(headless_tiny_skia());
    }

    #[test]
    fn monitor_transitions_skip_one_frame_each() {
        assert_monitor_transitions(headless_tiny_skia(), headless_tiny_skia);
    }
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        gpu_renderer()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn same_size_rerecords_keep_their_versions() {
        let mut renderer = headless_wgpu();
        assert_same_size_rerecords_keep_their_versions(&mut renderer);
        // The red and the blue versions were kept for their draws, and are
        // still held by the frame's primitives.
        assert_eq!(testing::retained_versions(&renderer), (2, 2));
        // The next frame drops them; the present after it trims the
        // composite pipeline's bindings of them.
        renderer.reset(canvas());
        let _ = renderer.screenshot(physical(1.0), 1.0, Color::WHITE);
        renderer.reset(canvas());
        let _ = renderer.screenshot(physical(1.0), 1.0, Color::WHITE);
        assert_eq!(testing::retained_versions(&renderer), (2, 0));
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_rerecord_after_the_present_writes_in_place() {
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        renderer.reset(canvas());
        assert_eq!(
            record_solid(&mut renderer, &cache, 2.0, 1.0, RED),
            Record::Fresh
        );
        draw_at(&mut renderer, &cache, 0.0, 0.0, 2.0);
        let _ = renderer.screenshot(physical(1.0), 1.0, Color::WHITE);
        renderer.reset(canvas());
        cache.invalidate();
        assert_eq!(
            record_solid(&mut renderer, &cache, 2.0, 1.0, BLUE),
            Record::Fresh
        );
        draw_at(&mut renderer, &cache, 0.0, 0.0, 2.0);
        let shot = renderer.screenshot(physical(1.0), 1.0, Color::WHITE);
        assert!(close(at(&shot, 1.0, 1.0, 1.0), [0, 0, 255, 255]));
        assert_eq!(testing::retained_versions(&renderer), (0, 0));
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn nested_rerecords_keep_their_versions() {
        assert_nested_rerecords_keep_their_versions(&mut headless_wgpu());
    }

    fn first_frame(from: f32, to: f32) {
        assert_first_frame_after_a_scale_change(
            headless_wgpu(),
            headless_wgpu(),
            headless_wgpu(),
            from,
            to,
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn first_frame_after_a_scale_increase() {
        first_frame(1.0, 2.0);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn first_frame_after_a_scale_decrease() {
        first_frame(2.0, 1.0);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn first_frame_after_a_fractional_scale() {
        first_frame(1.0, 1.5);
        first_frame(1.5, 1.25);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn mismatches_are_refused() {
        assert_mismatches_are_refused(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn monitor_transitions_skip_one_frame_each() {
        assert_monitor_transitions(headless_wgpu(), headless_wgpu);
    }
}
