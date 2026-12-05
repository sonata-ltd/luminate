//! Gradients on both backends: the same paint drawn by the software path
//! and by the GPU shader, compared byte for byte (composited over black and
//! over white), and against an independent `f64` reference
//! (`gradient_reference`) in `gradient_evidence.rs`.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::must_use_candidate, clippy::items_after_statements)]

mod digest;
#[path = "space/mod.rs"]
mod space;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, ColorSpace, Component, Encoding, Extent, Gradient, GradientMix, HueMethod,
    Interpolation, LineOffset, PolarSpace, Position, RadialShape, RectangularSpace, Side,
    StopColor,
};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Renderer, gradient};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
#[cfg(feature = "wgpu")]
const GPU_MIB: &[(&str, u64)] = &[];

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Draws `root` once at `scale` and reads it back over `background`.
fn shot(
    renderer: &mut Renderer,
    root: El<'_>,
    size: Size,
    scale: f32,
    background: Color,
) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), renderer);
    let now = Instant::now() + Duration::from_millis(16);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    // Twice: a screenshot sets the scale factor the next frame draws at,
    // as a window's present does.
    for pass in 0..2 {
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let physical = Size::new(
            (size.width * scale).round() as u32,
            (size.height * scale).round() as u32,
        );
        let shot = crate::digest::note(renderer.screenshot(physical, scale, background));
        if pass == 1 {
            return shot;
        }
    }
    unreachable!()
}

fn oklch(l: f32, c: f32, h: f32) -> StopColor {
    StopColor::new(
        ColorSpace::Oklch,
        [
            Component::Value(l),
            Component::Value(c),
            Component::Value(h),
        ],
        Component::Value(1.0),
    )
    .unwrap()
}

/// The cases both backends draw: every shape, repeating, hints, hard
/// stops, polar and out-of-gamut interpolation, corners.
pub fn cases() -> Vec<(&'static str, Gradient)> {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let clear = Color::TRANSPARENT;
    vec![
        (
            "linear srgb",
            Gradient::linear(Degrees(30.0)).stop(red).stop(blue),
        ),
        (
            "linear oklab hint",
            Gradient::linear(Side::Right)
                .stop(red)
                .hint(LineOffset::fraction(0.2))
                .stop(Color::WHITE)
                .with_interpolation(Interpolation::Rectangular(RectangularSpace::Oklab)),
        ),
        (
            "linear oklch gamut",
            Gradient::linear(Side::Right)
                .stop(oklch(0.65, 0.2, 140.0))
                .stop(oklch(0.5, 0.25, 265.0))
                .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer)),
        ),
        (
            "hard stops",
            Gradient::linear(Degrees(15.0))
                .stop_at(red, LineOffset::fraction(0.33))
                .stop_at(blue, LineOffset::fraction(0.33))
                .stop_at(blue, LineOffset::fraction(0.6))
                .stop_at(clear, LineOffset::fraction(0.6)),
        ),
        (
            "repeating radial",
            Gradient::radial(RadialShape::circle(CircleSize::Extent(
                Extent::FarthestCorner,
            )))
            .stop_at(red, LineOffset::amount(0.0))
            .stop_at(blue, LineOffset::amount(7.0))
            .stop_at(red, LineOffset::amount(14.0))
            .with_repeating(true),
        ),
        (
            "minified repeating",
            Gradient::linear(Side::Right)
                .stop_at(red, LineOffset::amount(0.0))
                .stop_at(blue, LineOffset::amount(0.2))
                .with_repeating(true),
        ),
        (
            "conic",
            Gradient::conic(
                Degrees(20.0),
                Position::new(
                    iced_texture_cache::iced_animate::values::LengthPercentage::fraction(0.4),
                    iced_texture_cache::iced_animate::values::LengthPercentage::fraction(0.55),
                ),
            )
            .stop(red)
            .stop(Color::from_rgb(1.0, 1.0, 0.0))
            .stop(blue),
        ),
        (
            "repeating conic",
            Gradient::conic(Degrees(0.0), Position::center())
                .stop_at(Color::BLACK, LineOffset::amount(0.0))
                .stop_at(Color::BLACK, LineOffset::amount(15.0))
                .stop_at(Color::WHITE, LineOffset::amount(15.0))
                .stop_at(Color::WHITE, LineOffset::amount(30.0))
                .with_repeating(true),
        ),
    ]
}

fn element(gradient_value: Gradient, dither: bool) -> El<'static> {
    gradient(gradient_value)
        .border_radius(13.5)
        .dither(dither)
        .width(96.5)
        .height(61.25)
        .into()
}

/// Worst channel difference and how many bytes differ.
fn worst(a: &[u8], b: &[u8]) -> (u8, usize) {
    let mut most = 0;
    let mut count = 0;
    for (x, y) in a.iter().zip(b) {
        let d = x.abs_diff(*y);
        most = most.max(d);
        count += usize::from(d > 0);
    }
    (most, count)
}

/// Removing a gradient from a layer drawn in tiles, with group opacity
/// (what the differential harness's seed 31 found), clears it: the removed
/// fill tells its layer its own region, with no application invalidation.
#[test]
fn a_removed_gradient_clears_its_region_in_tiles() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_tiles(false);
        }
    }
    let _reset = Reset;
    iced_texture_cache::testing::force_tiles(true);
    let cache = iced_texture_cache::TextureCache::new();
    let element = |with: bool| -> El<'static> {
        let inner: El<'static> = if with {
            gradient(Gradient::linear(Side::Right).stop(Color::BLACK))
                .width(20)
                .height(20)
                .into()
        } else {
            iced::widget::space().width(20).height(20).into()
        };
        iced_texture_cache::cached(
            cache.clone(),
            iced_texture_cache::container(inner).width(1400).padding(10),
        )
        .opacity(0.999)
        .into()
    };
    let size = Size::new(60.0, 40.0);
    let mut renderer = headless_tiny_skia();
    let mut cache_ui = Some(user_interface::Cache::default());
    let mut frame = |renderer: &mut Renderer, root: El<'static>| {
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, size, cache_ui.take().unwrap(), renderer);
        let now = Instant::now();
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache_ui = Some(ui.into_cache());
        let shot = crate::digest::note(renderer.screenshot(Size::new(60, 40), 1.0, Color::WHITE));
        shot[(20 * 60 + 20) * 4]
    };
    let _ = frame(&mut renderer, element(true));
    assert!(frame(&mut renderer, element(true)) < 5, "the fill is drawn");
    let _ = frame(&mut renderer, element(false));
    assert!(
        frame(&mut renderer, element(false)) > 250,
        "the fill is gone"
    );
}

/// What follows a move in `a_move_then`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum AfterMove {
    /// The fill goes.
    Remove,
    /// The fill, where it moved to, changes colour.
    Repaint,
    /// The fill moves again.
    Retarget,
    /// The fill moves outside the viewport.
    Offscreen,
}

/// Review finding 2 and its class: inside a tiled layer that does not
/// invalidate itself, a fill moves from x = 10 to x = 1100 and, on the very
/// next frame, goes, changes colour or moves again. What it tells its layer
/// must be where it was last drawn: the moved-to place, not the one before.
/// Returns the red channel at the old place, the moved-to place and the
/// place it moved on to (white is 255, the black fill 0, the red one 255
/// over a green of 0).
fn a_move_then(renderer: &mut Renderer, after: AfterMove) -> [[u8; 2]; 3] {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_tiles(false);
        }
    }
    let _reset = Reset;
    iced_texture_cache::testing::force_tiles(true);
    let cache = iced_texture_cache::TextureCache::new();
    let element = |x: Option<f32>, color: Color| -> El<'static> {
        let inner: El<'static> = match x {
            Some(_) => gradient(Gradient::linear(Side::Right).stop(color))
                .width(20)
                .height(20)
                .into(),
            None => iced::widget::space().width(20).height(20).into(),
        };
        let left = x.unwrap_or(10.0);
        iced_texture_cache::cached(
            cache.clone(),
            iced_texture_cache::container(inner)
                .width(1400)
                .padding(iced::Padding {
                    top: 10.0,
                    right: 0.0,
                    bottom: 10.0,
                    left,
                }),
        )
        .auto_invalidate(false)
        .into()
    };
    let size = Size::new(1300.0, 40.0);
    let mut cache_ui = Some(user_interface::Cache::default());
    let mut frame = |renderer: &mut Renderer, root: El<'static>| {
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, size, cache_ui.take().unwrap(), renderer);
        let _ = ui.update(
            &[Event::Window(
                window::Event::RedrawRequested(Instant::now()),
            )],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache_ui = Some(ui.into_cache());
        let shot = crate::digest::note(renderer.screenshot(Size::new(1300, 40), 1.0, Color::WHITE));
        [20_usize, 1110, 1210].map(|x| {
            let i = (20 * 1300 + x) * 4;
            [shot[i], shot[i + 1]]
        })
    };
    let black = Color::BLACK;
    let _ = frame(renderer, element(Some(10.0), black));
    let _ = frame(renderer, element(Some(10.0), black));
    let moved = frame(renderer, element(Some(1100.0), black));
    assert_eq!(
        moved[1],
        [0, 0],
        "the fill is drawn where it moved: {moved:?}"
    );
    let next = match after {
        AfterMove::Remove => element(None, black),
        AfterMove::Repaint => element(Some(1100.0), Color::from_rgb(1.0, 0.0, 0.0)),
        AfterMove::Retarget => element(Some(1200.0), black),
        AfterMove::Offscreen => element(Some(1350.0), black),
    };
    frame(renderer, next)
}

fn check_a_move_then(renderer: &mut Renderer) {
    let white = [255, 255];
    let black = [0, 0];
    let red = [255, 0];
    let mut wrong = Vec::new();
    for (after, expected) in [
        (AfterMove::Remove, [white, white, white]),
        (AfterMove::Repaint, [white, red, white]),
        (AfterMove::Retarget, [white, white, black]),
        (AfterMove::Offscreen, [white, white, white]),
    ] {
        let got = a_move_then(renderer, after);
        if got != expected {
            wrong.push(format!("{after:?}: {got:?}, expected {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_moved_fill_tells_its_layer_where_it_last_was() {
    check_a_move_then(&mut headless_tiny_skia());
}

fn mix_element(mix: GradientMix, dither: bool) -> El<'static> {
    gradient(mix)
        .border_radius(13.5)
        .dither(dither)
        .width(96.5)
        .height(61.25)
        .into()
}

fn two() -> (Gradient, Gradient) {
    let (_, a) = cases().swap_remove(0);
    let (_, b) = cases().swap_remove(6);
    (a, b)
}

/// A cross-fade (§7.1) is the per-pixel weighted average of its terms'
/// premultiplied colours: within a step of rounding of the average of the
/// terms drawn alone.
#[test]
fn a_cross_fade_is_the_weighted_average_of_its_terms() {
    let size = Size::new(100.0, 64.0);
    let (a, b) = two();
    let mut renderer = headless_tiny_skia();
    let alone_a = shot(
        &mut renderer,
        element(a.clone(), false),
        size,
        1.5,
        Color::BLACK,
    );
    let alone_b = shot(
        &mut renderer,
        element(b.clone(), false),
        size,
        1.5,
        Color::BLACK,
    );
    let mix = GradientMix::new([(0.25, a), (0.75, b)]);
    let mixed = shot(
        &mut renderer,
        mix_element(mix, false),
        size,
        1.5,
        Color::BLACK,
    );
    for ((m, x), y) in mixed.iter().zip(&alone_a).zip(&alone_b) {
        let expected = 0.25 * f32::from(*x) + 0.75 * f32::from(*y);
        assert!((f32::from(*m) - expected).abs() <= 1.0, "{m} vs {expected}");
    }
}

/// A snapshot (N3) draws as the cross-fade it froze, at the size it was
/// first drawn at (f16 texels sampled at their centres).
#[test]
fn a_snapshot_draws_as_the_cross_fade_it_froze() {
    let size = Size::new(100.0, 64.0);
    let (a, b) = two();
    let mut renderer = headless_tiny_skia();
    let live = shot(
        &mut renderer,
        mix_element(
            GradientMix::new([(0.5, a.clone()), (0.5, b.clone())]),
            false,
        ),
        size,
        1.0,
        Color::BLACK,
    );
    let frozen = GradientMix::frozen([(0.5, a), (0.5, b)]);
    let drawn = shot(
        &mut renderer,
        mix_element(frozen, false),
        size,
        1.0,
        Color::BLACK,
    );
    let most = live
        .iter()
        .zip(&drawn)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap();
    assert!(most <= 1, "{most}");
}

/// Review finding 8: a cross-fade of huge finite weights draws (as its
/// terms' average) instead of panicking in quantisation.
#[test]
fn huge_cross_fade_weights_draw() {
    let white = Gradient::linear(Side::Right).stop(Color::WHITE);
    let mix = GradientMix::new([(f32::MAX, white.clone()), (f32::MAX, white)]);
    let shot = shot(
        &mut headless_tiny_skia(),
        mix_element(mix, true),
        Size::new(100.0, 64.0),
        1.0,
        Color::BLACK,
    );
    assert_eq!(&shot[(30 * 100 + 50) * 4..][..4], &[255, 255, 255, 255]);
}

/// One-pixel stripes, black and white, repeating.
fn stripes() -> Gradient {
    Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::BLACK, LineOffset::amount(1.0))
        .stop_at(Color::WHITE, LineOffset::amount(1.0))
        .stop_at(Color::WHITE, LineOffset::amount(2.0))
        .with_repeating(true)
}

/// A hidden one-pixel box, or one only seen by update, must not become
/// the raster stretched across the first visible 64-pixel draw.
fn check_first_visible_snapshot(renderer: &mut Renderer) {
    use iced::advanced::{Layout, Shell, layout, widget::Tree};

    let size = Size::new(64.0, 2.0);
    let viewport = Rectangle::with_size(size);
    let physical = Size::new(64, 2);
    let fill = GradientMix::frozen([(1.0, stripes())]);
    let widget = |width, opacity| -> El<'static> {
        gradient(fill.clone())
            .dither(false)
            .opacity(opacity)
            .gradient_box(Rectangle::with_size(Size::new(width, size.height)))
            .into()
    };
    let clipped = Rectangle {
        x: 1.0,
        width: 63.0,
        ..viewport
    };
    let layout_node = layout::Node::new(size);
    let layout = Layout::new(&layout_node);
    let style = renderer::Style {
        text_color: Color::BLACK,
    };
    let target = iced_texture_cache::FrameTarget::new(physical, 1.0).unwrap();
    for (opacity, clip, draw_first) in [
        (0.0, viewport, true),
        (1.0, clipped, true),
        (1.0, viewport, false),
    ] {
        let mut small = widget(1.0, opacity);
        let mut tree = Tree::new(&small);
        small.as_widget_mut().update(
            &mut tree,
            &Event::Window(window::Event::RedrawRequested(Instant::now())),
            layout,
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Shell::new(&mut Vec::new()),
            &clip,
        );
        renderer.reset(viewport);
        iced_texture_cache::TextureRenderer::begin_frame(renderer, target).unwrap();
        if draw_first {
            small.as_widget().draw(
                &tree,
                renderer,
                &iced::Theme::Light,
                &style,
                layout,
                mouse::Cursor::Unavailable,
                &clip,
            );
        }
        let wide = widget(64.0, 1.0);
        wide.as_widget().draw(
            &tree,
            renderer,
            &iced::Theme::Light,
            &style,
            layout,
            mouse::Cursor::Unavailable,
            &viewport,
        );
        let pixels = renderer.screenshot(physical, 1.0, Color::BLACK);
        for (x, pixel) in pixels[..64 * 4].as_chunks::<4>().0.iter().enumerate() {
            let expected = if x % 2 == 0 { 0 } else { 255 };
            assert!(
                pixel[0].abs_diff(expected) <= 1,
                "x={x}, opacity={opacity}, clip={clip:?}, draw={draw_first}, pixel={pixel:?}"
            );
        }
    }
}

#[test]
fn a_snapshot_freezes_on_its_first_visible_draw() {
    check_first_visible_snapshot(&mut headless_tiny_skia());
}

/// A wide strip of `fill` in a scrollable `visible` wide, scrolled to
/// `offset`.
fn wide_strip(fill: GradientMix, width: f32, visible: f32) -> El<'static> {
    iced::widget::scrollable(gradient(fill).dither(false).width(width).height(2))
        .direction(iced::widget::scrollable::Direction::Horizontal(
            iced::widget::scrollable::Scrollbar::new()
                .width(0)
                .scroller_width(0),
        ))
        .width(visible)
        .height(2)
        .into()
}

/// Review finding 3: a snapshot keeps the device resolution however large
/// its gradient box: 4 096 px of one-pixel stripes freeze as stripes (the
/// 2 048 px control was always exact).
#[test]
fn a_wide_snapshot_keeps_its_resolution() {
    for width in [2048.0, 4096.0, 100_000.0] {
        let size = Size::new(64.0, 2.0);
        let mut renderer = headless_tiny_skia();
        let live = shot(
            &mut renderer,
            wide_strip(GradientMix::single(stripes()), width, 64.0),
            size,
            1.0,
            Color::BLACK,
        );
        let frozen = shot(
            &mut renderer,
            wide_strip(GradientMix::frozen([(1.0, stripes())]), width, 64.0),
            size,
            1.0,
            Color::BLACK,
        );
        let most = live
            .iter()
            .zip(&frozen)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(
            most <= 1,
            "width {width}: {most} ({:?} vs {:?})",
            &live[..16],
            &frozen[..16]
        );
    }
}

/// Snapshot tiles nothing sampled for a whole frame are freed at the frame
/// boundary after it (the `TextureCache` rule) while the snapshot lives,
/// and rasterised again, the same bytes, when sampled again.
#[test]
fn snapshot_tiles_unused_for_a_frame_are_freed() {
    let size = Size::new(64.0, 8.0);
    let mix = GradientMix::frozen([(1.0, stripes())]);
    // The opacity changes the paint, so its raster is made again (the
    // snapshot sampled again); the same opacity reuses the raster drawn,
    // sampling nothing.
    let view = |opacity: f32| -> El<'static> {
        gradient(mix.clone())
            .dither(false)
            .opacity(opacity)
            .width(64)
            .height(8)
            .into()
    };
    let mut renderer = headless_tiny_skia();
    let mut cache = Some(user_interface::Cache::default());
    let mut frame = |renderer: &mut Renderer, opacity: f32| -> Vec<u8> {
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(view(opacity), size, cache.take().unwrap(), renderer);
        let _ = ui.update(
            &[Event::Window(
                window::Event::RedrawRequested(Instant::now()),
            )],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = Some(ui.into_cache());
        crate::digest::note(renderer.screenshot(Size::new(64, 8), 1.0, Color::BLACK))
    };
    let first = frame(&mut renderer, 1.0);
    assert!(
        iced_texture_cache::testing::snapshot_tiles(&renderer) > 0,
        "rasterised when drawn"
    );
    // Drawn from the raster made already: the snapshot is not sampled.
    let _ = frame(&mut renderer, 1.0);
    let _ = frame(&mut renderer, 1.0);
    assert_eq!(
        iced_texture_cache::testing::snapshot_tiles(&renderer),
        0,
        "unused for a frame: freed"
    );
    // Sampled again (another raster, then the first one again).
    let _ = frame(&mut renderer, 0.5);
    assert!(
        iced_texture_cache::testing::snapshot_tiles(&renderer) > 0,
        "rasterised again"
    );
    let again = frame(&mut renderer, 1.0);
    assert_eq!(again, first, "the same bytes");
}

#[test]
fn the_software_backend_draws_every_case_deterministically() {
    for (name, g) in cases() {
        let size = Size::new(100.0, 64.0);
        let start = std::time::Instant::now();
        let a = shot(
            &mut headless_tiny_skia(),
            element(g.clone(), true),
            size,
            1.5,
            Color::BLACK,
        );
        let b = shot(
            &mut headless_tiny_skia(),
            element(g, true),
            size,
            1.5,
            Color::BLACK,
        );
        assert_eq!(a, b, "{name}");
        eprintln!("{name}: {:?}", start.elapsed());
    }
}

/// Fine repeating stripes: never flat, so a dithered fill draws noise.
fn fine_stripes() -> Gradient {
    Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::WHITE, LineOffset::amount(2.0))
        .with_repeating(true)
}

/// `g` over `shape` with gradient box `gradient_box`, as a paint, resolved
/// for the drawing renderer's storage `encoding`
/// (`GradientRenderer::gradient_encoding`: tiny-skia's is
/// `Encoding::Srgb`, `wgpu`'s `Encoding::Linear`).
fn extreme_paint(
    g: &Gradient,
    shape: Rectangle,
    gradient_box: Rectangle,
    dither: bool,
    encoding: Encoding,
) -> iced_texture_cache::GradientPaint {
    let resolved =
        std::sync::Arc::new(g.resolve_for(gradient_box.size(), encoding).expect("valid"));
    iced_texture_cache::GradientPaint::new(resolved, shape)
        .with_gradient_box(gradient_box)
        .with_dither(dither)
}

/// Five identical grey stops `[0, 19, 22, 25, 31]` past `t = offset·√½`
/// along a 45° line (after one more at 0 if `lead`: a long segment before
/// them), its box starting `offset` to the left of a 400×40 fill, so they
/// are in view (and the footprint, diagonal to the line, a trapezoid).
fn far_greys(offset: f32, lead: bool) -> El<'static> {
    // Not a dyadic fraction, so its integrals round.
    let grey = Color::from_rgba(0.3, 0.3, 0.3, 0.7);
    let mut g = Gradient::linear(Degrees(45.0));
    if lead {
        g = g.stop_at(grey, LineOffset::amount(0.0));
    }
    let base = (f64::from(offset) * std::f64::consts::FRAC_1_SQRT_2) as f32;
    for at in [0.0, 19.0, 22.0, 25.0, 31.0] {
        g = g.stop_at(grey, LineOffset::amount(base + at));
    }
    gradient(g)
        .gradient_box(Rectangle::new(
            iced::Point::new(-offset, 0.0),
            Size::new(2.0 * offset + 400.0, 40.0),
        ))
        .dither(false)
        .width(400)
        .height(40)
        .into()
}

/// Review round 6, finding 4, on screen: minified 12.5 and 20 times, so
/// a pixel's footprint takes whole segments, five identical greys 1e5 to
/// 1e9 along the line draw exactly as at its start (prefix sums from the
/// line's start, subtracted, made them brighter than their colour).
fn check_far_greys_minified(renderer: &mut Renderer) {
    let size = Size::new(400.0, 40.0);
    for scale in [0.08, 0.05] {
        let reference = shot(renderer, far_greys(0.0, false), size, scale, Color::BLACK);
        for offset in [1e5, 1e6, 1e7, 1e8, 1e9] {
            for lead in [false, true] {
                let got = shot(renderer, far_greys(offset, lead), size, scale, Color::BLACK);
                let (most, _) = worst(&reference, &got);
                assert!(
                    most <= 1,
                    "offset {offset} (lead {lead}), scale {scale}: {most}\n{reference:?}\n{got:?}"
                );
            }
        }
    }
}

#[test]
fn identical_stops_far_along_the_line_stay_their_colour_minified() {
    check_far_greys_minified(&mut headless_tiny_skia());
}

/// Review round 5 (findings 2 and 3): paints drawn directly, not into a
/// layer's texture, whose shapes or gradient boxes lie far past `i32`
/// device pixels, seen through a 4×2 viewport.
fn extreme_paints(encoding: Encoding) -> Vec<(&'static str, iced_texture_cache::GradientPaint)> {
    let r =
        |x: f32, y: f32, w: f32, h: f32| Rectangle::new(iced::Point::new(x, y), Size::new(w, h));
    let tiny = r(0.0, 0.0, 4.0, 2.0);
    let far_box = r(-3e9, -3e9, 6e9, 6e9);
    vec![
        (
            "a 4×2 fill, dithered, its box from -3e9",
            extreme_paint(&fine_stripes(), tiny, far_box, true, encoding),
        ),
        (
            "a 4×2 fill, plain, its box from -3e9",
            extreme_paint(&fine_stripes(), tiny, far_box, false, encoding),
        ),
        (
            "a 6e9 wide fill, dithered",
            extreme_paint(
                &fine_stripes(),
                r(-3e9, 0.0, 6e9, 2.0),
                r(-3e9, 0.0, 6e9, 2.0),
                true,
                encoding,
            ),
        ),
        (
            "a 6e9 square fill, dithered",
            extreme_paint(&fine_stripes(), far_box, far_box, true, encoding),
        ),
        (
            "a fill from the origin 6e9 wide and tall",
            extreme_paint(
                &fine_stripes(),
                r(0.0, 0.0, 6e9, 6e9),
                r(0.0, 0.0, 6e9, 6e9),
                true,
                encoding,
            ),
        ),
        (
            "a fill from -1e30 to 1e30",
            extreme_paint(
                &fine_stripes(),
                r(-1e30, -1e30, 2e30, 2e30),
                r(-1e30, -1e30, 2e30, 2e30),
                true,
                encoding,
            ),
        ),
    ]
}

/// Draws `paint` directly (no layer, no recording) into a renderer reset
/// to a `viewport` at 1×, read back over black.
fn direct(
    renderer: &mut Renderer,
    paint: &iced_texture_cache::GradientPaint,
    viewport: Size,
) -> Vec<u8> {
    use iced_texture_cache::GradientRenderer as _;
    let cache = iced_texture_cache::GradientCache::default();
    let physical = Size::new(viewport.width as u32, viewport.height as u32);
    let mut shot = Vec::new();
    // Twice, as `shot`: a screenshot sets the scale factor the next draw is at.
    for _ in 0..2 {
        renderer.reset(Rectangle::with_size(viewport));
        renderer.draw_gradient(paint, &cache);
        shot = crate::digest::note(renderer.screenshot(physical, 1.0, Color::BLACK));
    }
    shot
}

/// Review round 5, finding 2: a 4×2 fill whose gradient box starts at
/// −3e9 device pixels dithers (the anchor past `i32`) without overflow.
#[test]
fn a_far_gradient_box_dithers_without_overflow() {
    let size = Size::new(4.0, 2.0);
    for (name, paint) in &extreme_paints(Encoding::Srgb)[..2] {
        let pixels = direct(&mut headless_tiny_skia(), paint, size);
        assert_eq!(pixels.len(), 4 * 2 * 4, "{name}");
        assert!(pixels.chunks(4).all(|p| p[3] == 255), "{name}: {pixels:?}");
    }
}

/// Review round 5, finding 3: shapes billions of pixels across, drawn
/// directly into a 4×2 viewport, rasterise only what the viewport shows.
#[test]
fn a_huge_fill_drawn_directly_rasterises_only_the_viewport() {
    let size = Size::new(4.0, 2.0);
    for (name, paint) in &extreme_paints(Encoding::Srgb)[2..] {
        let before = iced_texture_cache::testing::gradient_raster_pixels();
        let pixels = direct(&mut headless_tiny_skia(), paint, size);
        let work = iced_texture_cache::testing::gradient_raster_pixels() - before;
        assert_eq!(pixels.len(), 4 * 2 * 4, "{name}");
        assert!(pixels.chunks(4).all(|p| p[3] == 255), "{name}: {pixels:?}");
        // Two frames of at most the viewport's 8 pixels each.
        assert!(work <= 2 * 8, "{name}: {work} pixels rasterised");
    }
}

/// The software raster drawn directly is bounded by the viewport: a
/// 4 096×64 fill shown through 4×2 pixels computes at most those pixels.
#[test]
fn direct_software_drawing_is_bounded_by_the_viewport() {
    let shape = Rectangle::with_size(Size::new(4096.0, 64.0));
    let paint = extreme_paint(&fine_stripes(), shape, shape, true, Encoding::Srgb);
    let before = iced_texture_cache::testing::gradient_raster_pixels();
    let _ = direct(&mut headless_tiny_skia(), &paint, Size::new(4.0, 2.0));
    let work = iced_texture_cache::testing::gradient_raster_pixels() - before;
    // The raster is retained between the two frames: one viewport's worth.
    assert!(work <= 8, "{work} pixels rasterised for a 4×2 viewport");
}

/// Draws `paint` with a green quad over its pixel (1, 0) after it (in a
/// layer of its own: within one, `iced_tiny_skia` draws images after
/// quads), into a renderer `reset` to 4×2 or, fresh, given the 4×2 target
/// by `begin_frame` (round 8: a renderer neither reset nor begun draws no
/// raster), and reads it back at 4×2 over black, with the gradient
/// raster's work.
fn unreset(
    renderer: &mut Renderer,
    paint: &iced_texture_cache::GradientPaint,
    reset: bool,
) -> (Vec<u8>, u64) {
    use iced_texture_cache::GradientRenderer as _;
    let cache = iced_texture_cache::GradientCache::default();
    let size = Size::new(4.0, 2.0);
    if reset {
        renderer.reset(Rectangle::with_size(size));
    } else {
        let target = iced_texture_cache::FrameTarget::new(Size::new(4, 2), 1.0).unwrap();
        iced_texture_cache::TextureRenderer::begin_frame(renderer, target).unwrap();
    }
    let before = iced_texture_cache::testing::gradient_raster_pixels();
    renderer.draw_gradient(paint, &cache);
    let quad = Rectangle::new(iced::Point::new(1.0, 0.0), Size::new(1.0, 1.0));
    renderer.with_layer(quad, |renderer| {
        renderer.fill_quad(
            renderer::Quad {
                bounds: quad,
                ..renderer::Quad::default()
            },
            Color::from_rgb(0.0, 1.0, 0.0),
        );
    });
    let shot = crate::digest::note(renderer.screenshot(Size::new(4, 2), 1.0, Color::BLACK));
    let work = iced_texture_cache::testing::gradient_raster_pixels() - before;
    (shot, work)
}

/// Fills too large for a frame, from a 4 096×64 one to the extreme ones.
fn unreset_paints(encoding: Encoding) -> Vec<(&'static str, iced_texture_cache::GradientPaint)> {
    let shape = Rectangle::with_size(Size::new(4096.0, 64.0));
    let mut paints = vec![(
        "a 4 096×64 fill, dithered",
        extreme_paint(&fine_stripes(), shape, shape, true, encoding),
    )];
    paints.extend(extreme_paints(encoding).into_iter().skip(2));
    paints
}

/// Round 5: a renderer never reset knows no viewport, and is not
/// recording; a huge gradient drawn into it is rasterised over what the
/// frame's target shows only (round 8: the target given by `begin_frame`,
/// not waited for until the screenshot), in order with what was drawn
/// after it, and as a reset renderer draws it.
#[test]
fn a_never_reset_renderer_rasterises_at_its_screenshot() {
    for (name, paint) in &unreset_paints(Encoding::Srgb) {
        let (expected, _) = unreset(&mut headless_tiny_skia(), paint, true);
        let (pixels, work) = unreset(&mut headless_tiny_skia(), paint, false);
        assert!(
            work <= 8,
            "{name}: {work} pixels rasterised for a 4×2 target"
        );
        assert_eq!(pixels, expected, "{name}");
        assert_eq!(
            &pixels[4..8],
            &[0, 255, 0, 255],
            "{name}: the quad after it"
        );
    }
}

/// Round 7: a canvas's geometry and a text editor's buffer drawn after a
/// raster that waits for the target (a gradient too large for a frame)
/// wait with it, and are drawn after it, in order: into a 32×16 target, a
/// green rectangle over its left quarter and a red "W" over its right
/// half, each in a layer of its own, over the gradient. Read back at 1×
/// over black, with the errors counted meanwhile.
#[cfg(feature = "canvas")]
fn unkeepables_after_a_raster(renderer: &mut Renderer, reset: bool) -> (Vec<u8>, u64) {
    use iced::advanced::graphics::geometry::Renderer as _;
    use iced::advanced::text::{Editor as _, Renderer as _};
    use iced_texture_cache::GradientRenderer as _;
    let size = Size::new(32.0, 16.0);
    let shape = Rectangle::with_size(Size::new(4096.0, 64.0));
    let paint = extreme_paint(
        &fine_stripes(),
        shape,
        shape,
        false,
        renderer.gradient_encoding(),
    );
    let mut editor = <Renderer as iced::advanced::text::Renderer>::Editor::with_text("W");
    editor.update(
        Size::new(16.0, 16.0),
        iced::Font::DEFAULT,
        iced::Pixels(14.0),
        iced::advanced::text::LineHeight::default(),
        iced::advanced::text::Wrapping::None,
        &mut iced::advanced::text::highlighter::PlainText,
    );
    let errors = iced_texture_cache::testing::unbounded_rasters();
    if reset {
        renderer.reset(Rectangle::with_size(size));
    } else {
        let target = iced_texture_cache::FrameTarget::new(Size::new(32, 16), 1.0).unwrap();
        iced_texture_cache::TextureRenderer::begin_frame(renderer, target).unwrap();
    }
    renderer.draw_gradient(&paint, &iced_texture_cache::GradientCache::default());
    let left = Rectangle::with_size(Size::new(8.0, 16.0));
    renderer.with_layer(left, |renderer| {
        let mut frame = iced::widget::canvas::Frame::new(&*renderer, left.size());
        frame.fill_rectangle(
            iced::Point::ORIGIN,
            left.size(),
            Color::from_rgb(0.0, 1.0, 0.0),
        );
        renderer.draw_geometry(frame.into_geometry());
    });
    let right = Rectangle::new(iced::Point::new(16.0, 0.0), Size::new(16.0, 16.0));
    renderer.with_layer(right, |renderer| {
        renderer.fill_editor(
            &editor,
            right.position(),
            Color::from_rgb(1.0, 0.0, 0.0),
            right,
        );
    });
    let pixels = renderer.screenshot(Size::new(32, 16), 1.0, Color::BLACK);
    (
        pixels,
        iced_texture_cache::testing::unbounded_rasters() - errors,
    )
}

/// What [`unkeepables_after_a_raster`] must read back: the rectangle, the
/// gradient between it and the text, and the text, in that order.
#[cfg(feature = "canvas")]
fn assert_unkeepables_in_order(name: &str, pixels: &[u8], errors: u64) {
    assert_eq!(errors, 0, "{name}: no raster is an error");
    let at = |x: usize, y: usize| &pixels[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4];
    for y in 0..16 {
        for x in 0..8 {
            assert_eq!(
                at(x, y),
                [0, 255, 0, 255],
                "{name}: the geometry at {x},{y}"
            );
        }
    }
    let gradient = (0..16).any(|y| (8..16).any(|x| at(x, y)[..3] != [0, 0, 0]));
    assert!(gradient, "{name}: the gradient is drawn");
    let text = (0..16).any(|y| {
        (16..32).any(|x| {
            let p = at(x, y);
            p[0] > p[1].saturating_add(64)
        })
    });
    assert!(text, "{name}: the editor's text is drawn over the gradient");
}

/// Round 7: a canvas's geometry and an editor's buffer after a raster
/// never force it out unbounded: everything is drawn, in order, with no
/// error, reset or (round 8) begun for its target.
#[cfg(feature = "canvas")]
#[test]
fn unkeepable_content_after_a_waiting_raster_is_drawn_in_order() {
    let (expected, errors) = unkeepables_after_a_raster(&mut headless_tiny_skia(), true);
    assert_unkeepables_in_order("reset", &expected, errors);
    let (pixels, errors) = unkeepables_after_a_raster(&mut headless_tiny_skia(), false);
    assert_unkeepables_in_order("never reset", &pixels, errors);
    assert_eq!(pixels, expected);
}

/// Fills with detail at every device pixel at the scales tested: a ramp
/// across the 4×2 target and stripes 1 px wide.
fn scaled_paints(encoding: Encoding) -> Vec<(&'static str, iced_texture_cache::GradientPaint)> {
    let shape = Rectangle::with_size(Size::new(4.0, 2.0));
    let ramp = Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::WHITE, LineOffset::amount(4.0));
    let stripes = Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::WHITE, LineOffset::amount(1.0))
        .with_repeating(true);
    vec![
        (
            "a ramp",
            extreme_paint(&ramp, shape, shape, false, encoding),
        ),
        (
            "1 px stripes",
            extreme_paint(&stripes, shape, shape, false, encoding),
        ),
    ]
}

/// Draws `paint` into a 4×2 target read back at `scale` over black: into a
/// fresh renderer given the target by `begin_frame` (round 8; it waited
/// for the screenshot before), or directly into one reset to it, twice so that the
/// second frame draws at `scale` (a screenshot adopts the scale the next
/// frame draws at).
fn at_scale(
    renderer: &mut Renderer,
    paint: &iced_texture_cache::GradientPaint,
    scale: f32,
    reset: bool,
) -> Vec<u8> {
    use iced_texture_cache::GradientRenderer as _;
    let cache = iced_texture_cache::GradientCache::default();
    let size = Size::new(4.0, 2.0);
    let physical = Size::new(
        (size.width * scale).round() as u32,
        (size.height * scale).round() as u32,
    );
    let mut shot = Vec::new();
    for _ in 0..if reset { 2 } else { 1 } {
        if reset {
            renderer.reset(Rectangle::with_size(size));
        } else {
            // Round 8: a fresh renderer is given its target first.
            let target = iced_texture_cache::FrameTarget::new(physical, scale).unwrap();
            iced_texture_cache::TextureRenderer::begin_frame(renderer, target).unwrap();
        }
        renderer.draw_gradient(paint, &cache);
        shot = crate::digest::note(renderer.screenshot(physical, scale, Color::BLACK));
    }
    shot
}

/// Review round 6: drawing deferred by a fresh renderer is replayed at the
/// scale of the target it waited for, not at the scale the renderer had
/// before (each device pixel its own value, never a low-resolution pixel
/// duplicated): as a reset renderer draws it directly, at 1×, 1.5× and 2×.
#[test]
fn deferred_drawing_adopts_the_target_scale() {
    for (name, paint) in &scaled_paints(Encoding::Srgb) {
        for scale in [1.0, 1.5, 2.0] {
            let expected = at_scale(&mut headless_tiny_skia(), paint, scale, true);
            let deferred = at_scale(&mut headless_tiny_skia(), paint, scale, false);
            assert_eq!(
                deferred, expected,
                "{name} @{scale}\ndeferred {deferred:?}\ndirect {expected:?}"
            );
        }
    }
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;
    use iced_texture_cache::iced_animate::gradient::MixTerm;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_snapshot_freezes_on_its_first_visible_draw() {
        check_first_visible_snapshot(&mut headless_wgpu());
    }

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    /// The GPU tests' per-backend reference (D62's contract tests, takeover
    /// 36): what `draw` draws on a `wgpu` renderer through the CPU's raster
    /// (a gradient store of no vectors: every draw takes the fallback) —
    /// the CPU model of the gradient (`Device::shade`, the arithmetic the
    /// shader mirrors operation for operation) in this backend's own
    /// storage (linear values, quantised as its sRGB targets store them,
    /// D68), blitted texel for pixel. Until D62 the tiny-skia renderer's
    /// raster was the GPU's reference; it is the same model in another
    /// storage now (sRGB-encoded values: up to 73 levels apart).
    fn on_the_cpu<T>(draw: impl FnOnce() -> T) -> T {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_gradient_store_limit(None);
            }
        }
        let _reset = Reset;
        iced_texture_cache::testing::simulate_gradient_store_limit(Some(0));
        draw()
    }

    /// Frames of `roots` in one user interface (widget state kept), each
    /// read back at `scale` over black.
    fn frames(
        renderer: &mut Renderer,
        roots: Vec<El<'static>>,
        size: Size,
        scale: f32,
    ) -> Vec<Vec<u8>> {
        let mut cache = Some(user_interface::Cache::default());
        roots
            .into_iter()
            .map(|root| {
                let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
                    UserInterface::build(root, size, cache.take().unwrap(), renderer);
                let _ = ui.update(
                    &[Event::Window(
                        window::Event::RedrawRequested(Instant::now()),
                    )],
                    mouse::Cursor::Unavailable,
                    renderer,
                    &mut clipboard::Null,
                    &mut Vec::new(),
                );
                // Twice, as `shot`: a screenshot sets the scale factor the
                // next draw is at.
                let physical = Size::new(
                    (size.width * scale).round() as u32,
                    (size.height * scale).round() as u32,
                );
                let mut shot = Vec::new();
                for _ in 0..2 {
                    renderer.reset(Rectangle::with_size(size));
                    ui.draw(
                        renderer,
                        &iced::Theme::Light,
                        &renderer::Style {
                            text_color: Color::BLACK,
                        },
                        mouse::Cursor::Unavailable,
                    );
                    shot = crate::digest::note(renderer.screenshot(physical, scale, Color::BLACK));
                }
                cache = Some(ui.into_cache());
                shot
            })
            .collect()
    }

    /// Review finding 1: a snapshot frozen at 100 000 px wide, its box then
    /// shrunk to 64 px with its state kept, samples its whole grid across
    /// the 64 px: more texels a side than a texture holds. It is drawn (as
    /// on the CPU), never uploaded past the device's limit.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_shrunk_snapshot_never_exceeds_the_texture_limit() {
        let mix = GradientMix::frozen([(1.0, stripes())]);
        let size = Size::new(64.0, 2.0);
        let roots = || {
            vec![
                wide_strip(mix.clone(), 100_000.0, 64.0),
                wide_strip(mix.clone(), 64.0, 64.0),
                wide_strip(mix.clone(), 64.0, 64.0),
            ]
        };
        let gpu = frames(&mut headless_wgpu(), roots(), size, 1.0);
        let cpu = on_the_cpu(|| frames(&mut headless_wgpu(), roots(), size, 1.0));
        for (i, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
            let (most, count) = worst(cpu, gpu);
            assert!(most <= 1, "frame {i}: {most}, {count} bytes");
        }
    }

    /// Review finding 6: the same at 5 000 000 000 px (past `u32` texels):
    /// no tile arithmetic overflows, and the 64 × 2 that shows draws as on
    /// the CPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_shrunk_snapshot_past_u32_texels_draws() {
        let mix = GradientMix::frozen([(1.0, stripes())]);
        let size = Size::new(64.0, 2.0);
        let roots = || {
            vec![
                wide_strip(mix.clone(), 5_000_000_000.0, 64.0),
                wide_strip(mix.clone(), 64.0, 64.0),
            ]
        };
        let gpu = frames(&mut headless_wgpu(), roots(), size, 1.0);
        let cpu = on_the_cpu(|| frames(&mut headless_wgpu(), roots(), size, 1.0));
        for (i, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
            let (most, count) = worst(cpu, gpu);
            assert!(most <= 1, "frame {i}: {most}, {count} bytes");
        }
    }

    /// Audit (1), as a property: gradients — live, cross-faded, frozen —
    /// in boxes of random sizes from 1 px to 200 000 px a side, resized
    /// with their state kept, seen through small viewports (scrolled both
    /// ways), at random scales, directly or in a cached layer (in tiles or
    /// not, under a simulated small texture limit or not): every GPU
    /// upload stays within the device's limits (a validation error would
    /// panic), and the GPU draws what the CPU does.
    ///
    /// By default six cases, one per scale and mix kind and directly and in
    /// a layer (tiles, the simulated small texture limit and the simulated
    /// snapshot side each in one), sizes still random; the first case is
    /// the review's: a frozen strip 100 000 px wide shrunk to 64.
    /// `GRADIENT_RESIZE_LONG=1` runs 40 random cases (some ten minutes in
    /// a debug build).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn random_resizes_stay_within_the_device_limits() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::force_tiles(false);
                iced_texture_cache::testing::simulate_max_texture_size(None);
                iced_texture_cache::testing::simulate_gradient_snapshot_side(None);
            }
        }
        let _reset = Reset;
        let mut seed = 0x9e37_79b9_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut largest, mut drawn) = (0_u8, 0);
        let long = std::env::var("GRADIENT_RESIZE_LONG").is_ok();
        for case in 0_u64..if long { 40 } else { 6 } {
            let mut pick = |n: u64| next() % n;
            let side = |pick: &mut dyn FnMut(u64) -> u64| {
                // Log-uniform from 1 to 200 000.
                (10f32.powf(pick(5300) as f32 / 1000.0)).round().max(1.0)
            };
            // The short run covers each mode once; the long one draws them.
            let mut mode = |short: u64, n: u64| if long { pick(n) } else { short };
            let scale = [1.0, 1.5, 2.0, 3.0][mode(case % 4, 4) as usize];
            let layer = mode(case % 2, 3);
            let tiles = mode(u64::from(case == 1), 2) == 1;
            let small = mode(u64::from(case == 3), 3) == 1;
            let limited = mode(u64::from(case == 5), 3) == 1;
            let snapshot_side = limited.then(|| 16 + pick(200) as u32);
            iced_texture_cache::testing::force_tiles(tiles);
            iced_texture_cache::testing::simulate_max_texture_size(small.then_some(512));
            iced_texture_cache::testing::simulate_gradient_snapshot_side(snapshot_side);
            let kind = if long {
                pick(3)
            } else {
                [2, 0, 1, 1, 0, 2][case as usize]
            };
            let mix = match kind {
                0 => GradientMix::single(stripes()),
                1 => {
                    let (a, b) = two();
                    GradientMix::new([(0.4, a), (0.6, b)])
                }
                _ => GradientMix::frozen([(0.5, stripes()), (0.5, two().0)]),
            };
            let mut viewport = Size::new(8.0 + pick(56) as f32, 4.0 + pick(28) as f32);
            let mut sizes: Vec<Size> = (0..2 + pick(3))
                .map(|_| Size::new(side(&mut pick), side(&mut pick)))
                .collect();
            if !long && case == 0 {
                viewport = Size::new(64.0, 2.0);
                sizes = vec![Size::new(100_000.0, 2.0), Size::new(64.0, 2.0)];
            }
            let root = |size: Size| -> El<'static> {
                let fill: El<'static> = gradient(mix.clone())
                    .dither(false)
                    .width(size.width)
                    .height(size.height)
                    .into();
                let scrolled: El<'static> = iced::widget::scrollable(fill)
                    .direction(iced::widget::scrollable::Direction::Both {
                        vertical: iced::widget::scrollable::Scrollbar::new()
                            .width(0)
                            .scroller_width(0),
                        horizontal: iced::widget::scrollable::Scrollbar::new()
                            .width(0)
                            .scroller_width(0),
                    })
                    .width(viewport.width)
                    .height(viewport.height)
                    .into();
                match layer {
                    0 => scrolled,
                    _ => iced_texture_cache::cached(
                        iced_texture_cache::TextureCache::new(),
                        scrolled,
                    )
                    .into(),
                }
            };
            let roots = || sizes.iter().map(|size| root(*size)).collect::<Vec<_>>();
            let gpu = frames(&mut headless_wgpu(), roots(), viewport, scale);
            let cpu = on_the_cpu(|| frames(&mut headless_wgpu(), roots(), viewport, scale));
            for (i, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
                let (most, count) = worst(cpu, gpu);
                largest = largest.max(most);
                drawn += 1;
                assert!(
                    most <= 2,
                    "case {case} frame {i}: sizes {sizes:?}, viewport {viewport:?}, scale {scale}, \
                     layer {layer}, tiles {tiles}, small {small}, snapshot side {snapshot_side:?}, \
                     kind {kind}: {most} ({count} bytes)"
                );
            }
        }
        eprintln!("random resizes: {drawn} frames, worst {largest}");
    }

    /// `a_moved_fill_tells_its_layer_where_it_last_was`, on the GPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_moved_fill_tells_its_layer_where_it_last_was_on_the_gpu() {
        check_a_move_then(&mut headless_wgpu());
    }

    /// Segments kept in a texture (the WebGL2 path) draw the same bytes as
    /// segments in a storage buffer, on one adapter: the same `f32`s, read in
    /// the same order.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn segments_in_a_texture_draw_as_in_a_buffer() {
        let mut buffer = headless_wgpu();
        let size = Size::new(100.0, 64.0);
        let from_buffer: Vec<Vec<u8>> = cases()
            .into_iter()
            .map(|(_, g)| shot(&mut buffer, element(g, true), size, 1.5, Color::BLACK))
            .collect();
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::force_gradient_texture(false);
            }
        }
        let _reset = Reset;
        let (_, textures) = iced_texture_cache::testing::gradient_store_allocations();
        iced_texture_cache::testing::force_gradient_texture(true);
        let mut texture = headless_wgpu();
        for ((name, g), expected) in cases().into_iter().zip(&from_buffer) {
            let drawn = shot(&mut texture, element(g, true), size, 1.5, Color::BLACK);
            assert_eq!(&drawn, expected, "{name}");
        }
        let (_, after) = iced_texture_cache::testing::gradient_store_allocations();
        assert!(after > textures, "the texture path ran");
    }

    /// A gradient whose segments do not fit what the GPU's segment store may
    /// hold this frame (simulated here with a tiny limit) is drawn from the
    /// CPU's raster instead: it never disappears, and it is the software
    /// path's bytes.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_oversized_gradient_falls_back_to_the_cpu_raster() {
        let size = Size::new(100.0, 64.0);
        let (_, g) = cases().swap_remove(3); // hard stops: 3 segments
        // The CPU's raster in this backend's storage: every draw given to
        // it from the start (a store of no vectors), where the case below
        // reaches it only once the store runs out partway.
        let cpu = on_the_cpu(|| {
            shot(
                &mut headless_wgpu(),
                element(g.clone(), true),
                size,
                1.5,
                Color::BLACK,
            )
        });
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_gradient_store_limit(None);
            }
        }
        let _reset = Reset;
        // Fewer vectors than one segment takes.
        iced_texture_cache::testing::simulate_gradient_store_limit(Some(3));
        let mut gpu = headless_wgpu();
        let drawn = shot(&mut gpu, element(g, true), size, 1.5, Color::BLACK);
        assert!(
            drawn.chunks(4).any(|p| p[..3] != [0, 0, 0]),
            "drawn, not skipped"
        );
        let (most, count) = worst(&cpu, &drawn);
        assert_eq!((most, count), (0, 0), "the CPU raster's bytes");
    }

    /// Review finding 2: a gradient far larger than any texture, mostly
    /// clipped away, falling back to the CPU's raster: only what shows is
    /// rasterised (in tiles if need be), and it draws, never stale or
    /// missing.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_huge_clipped_gradient_falls_back_to_what_shows() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_gradient_store_limit(None);
                iced_texture_cache::testing::simulate_gradient_fallback_tile(None);
            }
        }
        let _reset = Reset;
        let element = || -> El<'static> {
            iced::widget::scrollable(
                gradient(Gradient::linear(Side::Right).stop(Color::WHITE))
                    .width(100_000)
                    .height(2),
            )
            .direction(iced::widget::scrollable::Direction::Horizontal(
                iced::widget::scrollable::Scrollbar::new()
                    .width(0)
                    .scroller_width(0),
            ))
            .width(8)
            .height(2)
            .into()
        };
        let size = Size::new(8.0, 2.0);
        let normal = shot(&mut headless_wgpu(), element(), size, 1.0, Color::BLACK);
        assert!(
            normal.chunks(4).all(|p| p == [255, 255, 255, 255]),
            "{normal:?}"
        );
        iced_texture_cache::testing::simulate_gradient_store_limit(Some(3));
        let drawn = shot(&mut headless_wgpu(), element(), size, 1.0, Color::BLACK);
        assert_eq!(drawn, normal, "the fallback draws what shows");
        // In tiles of three texels.
        iced_texture_cache::testing::simulate_gradient_fallback_tile(Some(3));
        let tiled = shot(&mut headless_wgpu(), element(), size, 1.0, Color::BLACK);
        assert_eq!(tiled, normal, "the fallback in tiles");
    }

    /// Review finding 3 on the GPU: a snapshot of a box far wider than any
    /// texture uploads only the texels it samples, at full resolution, and
    /// draws the CPU's bytes.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_wide_snapshot_draws_as_on_the_cpu() {
        for width in [4096.0, 100_000.0] {
            let size = Size::new(64.0, 2.0);
            let element = || wide_strip(GradientMix::frozen([(1.0, stripes())]), width, 64.0);
            let cpu = on_the_cpu(|| shot(&mut headless_wgpu(), element(), size, 1.0, Color::BLACK));
            let gpu = shot(&mut headless_wgpu(), element(), size, 1.0, Color::BLACK);
            assert!(
                cpu.chunks(4).take(2).any(|p| p[0] == 0),
                "stripes: {:?}",
                &cpu[..16]
            );
            let (most, count) = worst(&cpu, &gpu);
            assert!(most <= 1, "width {width}: {most}, {count} bytes");
        }
    }

    /// The extreme-input property on the GPU: random gradients with
    /// positions, angles, radii, hints and gradient boxes at the edge of
    /// `f32` draw on the GPU as on the CPU (whose arithmetic is checked to
    /// stay finite in `iced_animate`): the shader's limits are the CPU's,
    /// by bit patterns rather than comparisons WGSL does not guarantee.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_inputs_draw_as_on_the_cpu() {
        use iced_texture_cache::iced_animate::gradient::EllipseSize;
        use iced_texture_cache::iced_animate::values::LengthPercentage as Lp;
        // Past f32's useful range (drawn from the CPU's raster), and large
        // but within the shader's (drawn by it, through its limits: a
        // footprint of millions of periods, centres far away).
        let extremes = [
            0.0_f32,
            1e-38,
            -1e-38,
            1e-30,
            1.0,
            -1.0,
            1e19,
            -1e19,
            1e30,
            -1e30,
            f32::MAX,
            -f32::MAX,
            1e-12,
            1e6,
            -1e6,
            1e12,
            -1e12,
            1e17,
            -1e17,
        ];
        let mut seed = 0x2545_f491_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let size = Size::new(16.0, 8.0);
        let mut on_cpu = 0;
        let (mut largest, mut drawn) = (0_u8, 0);
        let mut cpu_renderer = headless_wgpu();
        let mut gpu_renderer = headless_wgpu();
        for case in 0..400 {
            let mut pick = |n: usize| (next() % n as u64) as usize;
            let x = |pick: &mut dyn FnMut(usize) -> usize| extremes[pick(extremes.len())];
            let mut g = match pick(3) {
                0 => Gradient::linear(Degrees(x(&mut pick))),
                1 => Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
                    Lp::px(x(&mut pick).abs()),
                    Lp::fraction(x(&mut pick).abs()),
                ))),
                _ => Gradient::conic(
                    Degrees(x(&mut pick)),
                    Position::new(x(&mut pick), x(&mut pick)),
                ),
            };
            for i in 0..=pick(3) {
                let colour = Color::from_rgb(i as f32 / 3.0, 0.5, 1.0 - i as f32 / 4.0);
                g = if pick(2) == 0 {
                    g.stop_at(colour, x(&mut pick))
                } else {
                    g.stop_at(colour, LineOffset::fraction(x(&mut pick)))
                };
                if pick(3) == 0 {
                    g = g.hint(LineOffset::fraction(
                        [0.0, 1.0, 1e-30, 0.999_999, 2.0, -1.0][pick(6)],
                    ));
                }
            }
            g = g.with_repeating(pick(2) == 0);
            let gradient_box = Rectangle::new(
                iced::Point::new(x(&mut pick), x(&mut pick)),
                Size::new(x(&mut pick).abs(), x(&mut pick).abs()),
            );
            if g.resolve(gradient_box.size()).is_err() {
                continue;
            }
            let element = || -> El<'static> {
                gradient(g.clone())
                    .gradient_box(gradient_box)
                    .dither(false)
                    .width(16)
                    .height(8)
                    .into()
            };
            let cpu = on_the_cpu(|| shot(&mut cpu_renderer, element(), size, 1.0, Color::BLACK));
            let before = iced_texture_cache::testing::gradient_range_fallbacks();
            let gpu = shot(&mut gpu_renderer, element(), size, 1.0, Color::BLACK);
            on_cpu += iced_texture_cache::testing::gradient_range_fallbacks() - before;
            let (most, _) = worst(&cpu, &gpu);
            largest = largest.max(most);
            drawn += 1;
            assert!(
                most <= 2,
                "case {case}: {g:?} box {gradient_box:?}: {most}\ncpu {:?}\ngpu {:?}",
                &cpu[..32],
                &gpu[..32]
            );
        }
        eprintln!(
            "extreme inputs: {drawn} drawn ({on_cpu} draws past the shader's range), worst {largest}"
        );
    }

    /// Audit (5) on both backends, with expected values: a footprint far
    /// wider than the gradient's line — stops a vanishing distance apart,
    /// at device scales 1 to 3 — draws the limit, not merely something
    /// finite. A repeating black-to-white pair a tiny period long is its
    /// average, mid grey; a non-repeating one is black left of its line and
    /// white right of it, the pixel the line crosses the share of it on
    /// each side.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn vanishing_lines_draw_their_limits_on_both_backends() {
        let size = Size::new(16.0, 4.0);
        let mut cpu_renderer = headless_tiny_skia();
        let mut gpu_renderer = headless_wgpu();
        let mut checked = 0;
        for length in [1e-3_f32, 1e-8, 1e-15, 1e-20, 1e-25, 1e-30, 1e-37] {
            for scale in [1.0_f32, 2.0, 3.0] {
                // Repeating: the average.
                let repeating = Gradient::linear(Side::Right)
                    .stop_at(Color::BLACK, LineOffset::amount(0.0))
                    .stop_at(Color::WHITE, LineOffset::amount(length))
                    .with_repeating(true);
                // Non-repeating: the line at x = 5.25 (a quarter into the
                // sixth pixel at scale 1).
                let edge = Gradient::linear(Side::Right)
                    .stop_at(Color::BLACK, LineOffset::amount(5.25))
                    .stop_at(Color::WHITE, LineOffset::amount(5.25 + length));
                for (name, g) in [("repeating", repeating), ("edge", edge)] {
                    let element = || -> El<'static> {
                        gradient(g.clone()).dither(false).width(16).height(4).into()
                    };
                    for (backend, bytes) in [
                        (
                            "cpu",
                            shot(&mut cpu_renderer, element(), size, scale, Color::BLACK),
                        ),
                        (
                            "gpu",
                            shot(&mut gpu_renderer, element(), size, scale, Color::BLACK),
                        ),
                    ] {
                        // Each backend in its own storage (D62): the
                        // footprint averages in the space it stores.
                        let storage = if backend == "cpu" {
                            space::Space::Encoded
                        } else {
                            space::Space::Linear
                        };
                        let width = (16.0 * scale).round() as usize;
                        for x in 0..width {
                            let red = f32::from(bytes[x * 4]);
                            let expected = if name == "repeating" {
                                // The period's average of a ramp black to
                                // white interpolated in sRGB (encoded
                                // `t` at `t`), taken in the storage's space:
                                // mid grey 127.5 encoded; in linear light
                                // the mean of decode(t), encoded.
                                match storage {
                                    space::Space::Encoded => 127.5,
                                    space::Space::Linear => {
                                        let n = 100_000;
                                        let mean = (0..n)
                                            .map(|i| {
                                                space::decode((f64::from(i) + 0.5) / f64::from(n))
                                            })
                                            .sum::<f64>()
                                            / f64::from(n);
                                        (space::encode(mean) * 255.0) as f32
                                    }
                                }
                            } else {
                                let left = x as f32 / scale;
                                let right = (x + 1) as f32 / scale;
                                let white = ((right - 5.25) / (right - left)).clamp(0.0, 1.0);
                                (storage.to_encoded(f64::from(white)) * 255.0) as f32
                            };
                            assert!(
                                (red - expected).abs() <= 1.5,
                                "{name}, length {length}, scale {scale}, {backend}: pixel {x} \
                                 is {red}, expected {expected}"
                            );
                            assert_eq!(bytes[x * 4 + 3], 255, "opaque");
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 7 * 3 * 2 * 2);
    }

    /// Review round 4's filter changes on both backends: a decoded colour
    /// turn (HSL the longer way), conic and radial centres (integrated
    /// over the footprint's angles and radii), repeating rings about a
    /// centre, and a footprint ten million pixels along a line (pads and
    /// footprint-relative integration). The GPU draws what the CPU does.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn round_four_filter_cases_agree() {
        use iced_texture_cache::iced_animate::gradient::EllipseSize;
        use iced_texture_cache::iced_animate::values::LengthPercentage as Lp;
        let wedge = Gradient::conic(Degrees(0.0), Position::center())
            .stop_at(Color::WHITE, LineOffset::fraction(0.0))
            .stop_at(Color::WHITE, LineOffset::fraction(0.125))
            .stop_at(Color::BLACK, LineOffset::fraction(0.125))
            .stop_at(Color::BLACK, LineOffset::fraction(1.0));
        let turn = Gradient::linear(Side::Right)
            .with_interpolation(Interpolation::Polar(PolarSpace::Hsl, HueMethod::Longer))
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(Color::from_rgb(1.0, 0.0, 0.0));
        let rings = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
            Lp::px(7.0),
            Lp::px(2.0),
        )))
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::WHITE, LineOffset::amount(0.6))
        .with_repeating(true);
        let far = Gradient::linear(Side::Right)
            .stop_at(Color::BLACK, LineOffset::amount(0.0))
            .stop_at(
                Color::from_rgb(0.2, 0.6, 1.0),
                LineOffset::amount(20_000_000.0),
            );
        let size = Size::new(32.0, 16.0);
        let mut cpu = headless_wgpu();
        let mut gpu = headless_wgpu();
        for name in ["conic wedge", "hsl turn", "rings", "far along"] {
            for scale in [1.0, 1.5, 3.0] {
                let a = on_the_cpu(|| {
                    shot(
                        &mut cpu,
                        clone_case(name, &wedge, &turn, &rings, &far),
                        size,
                        scale,
                        Color::BLACK,
                    )
                });
                let b = shot(
                    &mut gpu,
                    clone_case(name, &wedge, &turn, &rings, &far),
                    size,
                    scale,
                    Color::BLACK,
                );
                let (most, count) = worst(&a, &b);
                assert!(most <= 1, "{name} @{scale}: {most}, {count} bytes");
            }
        }
    }

    /// Review round 5, findings 4 and 5, on both backends: zero-width
    /// radials (`t = |x − c|`, filtered exactly across the cusp from the
    /// footprint's x extent alone), thin ellipses near their centres, and
    /// hard-edged elliptic rings where the circles bow across the pixel (the
    /// disk-metric gate), at device scales 1 to 3. The GPU draws what the
    /// CPU does, and the reviewer's pixel is 0.98 white on both.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn degenerate_radials_agree() {
        use iced_texture_cache::iced_animate::gradient::EllipseSize;
        use iced_texture_cache::iced_animate::values::LengthPercentage as Lp;
        let ellipse = |rx: f32, ry: f32, x: f32, y: f32| {
            Gradient::radial(
                RadialShape::ellipse(EllipseSize::Radii(Lp::px(rx), Lp::px(ry)))
                    .with_center(Position::new(x, y)),
            )
        };
        // The reviewer's case: radii (0, 20), black and white both at
        // 0.01 px; the centre 0.03125 left of column 20's centre.
        let cusp = ellipse(0.0, 20.0, 20.468_75, 20.0)
            .stop_at(Color::BLACK, LineOffset::amount(0.01))
            .stop_at(Color::WHITE, LineOffset::amount(0.01));
        let stripes = ellipse(0.0, 10.0, 13.3, 20.0)
            .stop_at(Color::BLACK, LineOffset::amount(0.0))
            .stop_at(Color::WHITE, LineOffset::amount(1.7))
            .with_repeating(true);
        let rings = |rx: f32, ry: f32| {
            ellipse(rx, ry, 20.3, 19.7)
                .stop_at(Color::BLACK, LineOffset::amount(0.0))
                .stop_at(Color::BLACK, LineOffset::amount(0.4 * rx.max(ry)))
                .stop_at(
                    Color::from_rgb(1.0, 0.8, 0.2),
                    LineOffset::amount(0.4 * rx.max(ry)),
                )
                .stop_at(Color::WHITE, LineOffset::amount(0.9 * rx.max(ry)))
                .with_repeating(true)
        };
        let cases = [
            ("zero width, the reviewer's cusp", cusp),
            ("zero width, repeating", stripes),
            ("thin ellipse, wide", rings(20.0, 0.02)),
            ("thin ellipse, tall", rings(0.02, 20.0)),
            ("thin ellipse, 1e-4", rings(30.0, 0.003)),
            ("hard-edged elliptic rings", rings(6.4, 2.4)),
        ];
        let size = Size::new(40.0, 40.0);
        let mut tiny_skia = headless_tiny_skia();
        let mut cpu = headless_wgpu();
        let mut gpu = headless_wgpu();
        for (name, g) in &cases {
            for scale in [1.0, 1.5, 3.0] {
                let element = || -> El<'static> {
                    gradient(g.clone())
                        .dither(false)
                        .width(40)
                        .height(40)
                        .into()
                };
                let a = on_the_cpu(|| shot(&mut cpu, element(), size, scale, Color::BLACK));
                let b = shot(&mut gpu, element(), size, scale, Color::BLACK);
                let (most, count) = worst(&a, &b);
                let at = (0..a.len())
                    .find(|&i| a[i].abs_diff(b[i]) == most)
                    .unwrap_or(0);
                let (row, column) = (
                    at / 4 / (40.0 * scale) as usize,
                    at / 4 % (40.0 * scale) as usize,
                );
                assert!(
                    most <= 1,
                    "{name} @{scale}: {most}, {count} bytes; worst at row {row} column {column}: \
                     cpu {:?} gpu {:?}",
                    &a[at / 4 * 4..at / 4 * 4 + 4],
                    &b[at / 4 * 4..at / 4 * 4 + 4]
                );
                if scale == 1.0 && name.starts_with("zero width, the") {
                    // Row 20, column 20: 98% white, in each storage (D62):
                    // 250 of 255 encoded (tiny-skia), encode(0.98) = 252.7
                    // in linear light (wgpu, its CPU raster and shader).
                    let i = (20 * 40 + 20) * 4;
                    let encoded = shot(&mut tiny_skia, element(), size, scale, Color::BLACK);
                    assert!(
                        encoded[i].abs_diff(250) <= 1,
                        "{name}: {:?}",
                        &encoded[i..i + 4]
                    );
                    let linear = (space::encode(0.98) * 255.0).round() as u8;
                    for shot in [&a, &b] {
                        assert!(
                            shot[i].abs_diff(linear) <= 1,
                            "{name}: {:?}, expected {linear}",
                            &shot[i..i + 4]
                        );
                    }
                }
            }
        }
    }

    fn clone_case(
        name: &str,
        wedge: &Gradient,
        turn: &Gradient,
        rings: &Gradient,
        far: &Gradient,
    ) -> El<'static> {
        match name {
            "conic wedge" => gradient(wedge.clone())
                .dither(false)
                .width(32)
                .height(16)
                .into(),
            "hsl turn" => gradient(turn.clone())
                .dither(false)
                .width(3)
                .height(16)
                .into(),
            "rings" => gradient(rings.clone())
                .dither(false)
                .width(32)
                .height(16)
                .into(),
            _ => gradient(far.clone())
                .gradient_box(Rectangle::new(
                    iced::Point::new(-10_000_000.0, 0.0),
                    Size::new(20_000_000.0, 16.0),
                ))
                .dither(false)
                .width(32)
                .height(16)
                .into(),
        }
    }

    /// Cross-fades and snapshots: the shader's sum and bilinear rescale
    /// are the CPU's. A CONSISTENCY check only (round 36 follow-up): the
    /// oracle for cross-fades is `gradient_reference` as stored,
    /// `gradient_evidence.rs` `cross_fades_meet_the_stored_reference*`.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn cross_fades_and_snapshots_agree_on_both_backends() {
        let size = Size::new(100.0, 64.0);
        let (a, b) = two();
        let (_, c) = cases().swap_remove(7);
        let frozen = GradientMix::frozen([(0.3, a.clone()), (0.7, c)]);
        let with_snapshot = GradientMix::with_terms([
            (0.4, MixTerm::Gradient(b.clone())),
            (0.6, frozen.terms()[0].1.clone()),
        ]);
        for (name, mix) in [
            ("cross-fade", GradientMix::new([(0.25, a), (0.75, b)])),
            ("snapshot", with_snapshot),
        ] {
            for (scale, dither) in [(1.0, false), (1.5, true)] {
                let cpu = on_the_cpu(|| {
                    shot(
                        &mut headless_wgpu(),
                        mix_element(mix.clone(), dither),
                        size,
                        scale,
                        Color::BLACK,
                    )
                });
                let gpu = shot(
                    &mut headless_wgpu(),
                    mix_element(mix.clone(), dither),
                    size,
                    scale,
                    Color::BLACK,
                );
                let (most, count) = worst(&cpu, &gpu);
                eprintln!("{name} @{scale} dither {dither}: max {most}, {count} bytes differ");
                assert!(most <= 2, "{name} @{scale}: {most}");
            }
        }
    }

    /// Names the Vulkan adapters visible (what `VK_ICD_FILENAMES` and
    /// `WGPU_BACKEND` select), for the measurement record.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn adapters_in_use() {
        // Made while no headless renderer is: the Vulkan loader crashes on
        // concurrent instance creation.
        let adapters = iced_texture_cache::testing::probing_wgpu(|| {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
                ..Default::default()
            })
            .enumerate_adapters(wgpu::Backends::all())
        });
        for adapter in adapters {
            let info = adapter.get_info();
            eprintln!(
                "adapter: {} ({:?}, {:?})",
                info.name, info.backend, info.device_type
            );
        }
    }

    /// Review round 8 (the llvmpipe dither difference of 2): an opaque
    /// gradient, dithered and covering every pixel, stays opaque — over
    /// black and over white it draws the same bytes — on both backends.
    /// The shader's alpha for such a pixel, a sum of coverage-weighted
    /// opaque colours normalised by its own mass, can come out just under
    /// 1 (up to 5.1·10⁻⁵, on either backend); the dither, which kept only
    /// an exact 1, then rounded it to 254 at random, which over white shows
    /// as a level of every channel (and, with the colour's own dither a
    /// level apart, two).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_dithered_opaque_gradient_stays_opaque_on_both_backends() {
        let mut gpu = headless_wgpu();
        let size = Size::new(100.0, 64.0);
        let mut failures = Vec::new();
        for (name, g) in cases() {
            if name == "hard stops" {
                // Ends in a transparent stop.
                continue;
            }
            for scale in [1.0, 1.5] {
                let fill = || -> El<'static> {
                    gradient(g.clone())
                        .dither(true)
                        .width(100)
                        .height(64)
                        .into()
                };
                for (backend, renderer) in [("cpu", &mut headless_tiny_skia()), ("gpu", &mut gpu)] {
                    let black = shot(renderer, fill(), size, scale, Color::BLACK);
                    let white = shot(renderer, fill(), size, scale, Color::WHITE);
                    let (most, count) = worst(&black, &white);
                    if most > 0 {
                        failures.push(format!(
                            "{backend} {name} @{scale}: over black and white {most} apart, {count} bytes"
                        ));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// The shader against the CPU's raster in its own storage (until D62:
    /// `both_backends_agree`, against tiny-skia's), every case, at 1× and a
    /// fractional 1.5×, dithered and not, over black and over white.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_shader_draws_as_the_cpu_raster() {
        let mut gpu = headless_wgpu();
        let mut report = Vec::new();
        for (name, g) in cases() {
            for scale in [1.0, 1.5] {
                for dither in [false, true] {
                    for background in [Color::BLACK, Color::WHITE] {
                        let size = Size::new(100.0, 64.0);
                        let start = std::time::Instant::now();
                        let cpu = on_the_cpu(|| {
                            shot(
                                &mut headless_wgpu(),
                                element(g.clone(), dither),
                                size,
                                scale,
                                background,
                            )
                        });
                        let middle = start.elapsed();
                        let wgpu = shot(
                            &mut gpu,
                            element(g.clone(), dither),
                            size,
                            scale,
                            background,
                        );
                        eprintln!(
                            "{name}: cpu {middle:?} gpu {:?}",
                            start.elapsed().saturating_sub(middle)
                        );
                        let (most, count) = worst(&cpu, &wgpu);
                        report.push(format!(
                            "{name} @{scale} dither {dither} bg {:?}: max {most}, {count} bytes",
                            background.r
                        ));
                        assert!(most <= 2, "{}", report.last().unwrap());
                    }
                }
            }
        }
        eprintln!("{}", report.join("\n"));
    }

    /// Review round 6, finding 4, on the GPU: as on the CPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn identical_stops_far_along_the_line_stay_their_colour_minified_on_the_gpu() {
        check_far_greys_minified(&mut headless_wgpu());
    }

    /// Review round 7, item 6: a repeating radial gradient whose stops
    /// start 10⁸ px out, seen at its centre. Each piece of a centre pixel's
    /// exact disk integral is reduced into the period at 10⁸, where `f32`
    /// cannot resolve it (`piece`'s test: `((r + w) − r) − w`), so it is
    /// drawn from its midpoint's colour. A compiler that reassociates that
    /// test to `(r + w) − (r + w)` — 0: this machine's NVIDIA adapter does
    /// (`shader_algebra.rs`) — integrates the piece over its ends rounded
    /// at 10⁸ instead, which coincide: the piece adds nothing while its
    /// weight still counts, and centre pixels draw dark. (Round 8: with
    /// the test's `opaque`s removed, or the test written as its folded 0,
    /// this passes on the RTX 3050; why it no longer reproduces is not
    /// established. Kept as the regression it was.)
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_repeating_radial_far_from_its_stops_draws_its_centre_as_the_cpu() {
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        let far = || -> El<'static> {
            gradient(
                Gradient::radial(RadialShape::circle(CircleSize::Extent(
                    Extent::FarthestCorner,
                )))
                .stop_at(red, LineOffset::amount(100_000_000.0))
                .stop_at(blue, LineOffset::amount(100_001_024.0))
                .stop_at(red, LineOffset::amount(100_002_048.0))
                .with_repeating(true),
            )
            .width(24.0)
            .height(24.0)
            .into()
        };
        let size = Size::new(24.0, 24.0);
        let mut cpu = headless_wgpu();
        let mut gpu = headless_wgpu();
        for scale in [1.0, 1.5, 3.0] {
            let a = on_the_cpu(|| shot(&mut cpu, far(), size, scale, Color::BLACK));
            let b = shot(&mut gpu, far(), size, scale, Color::BLACK);
            let (most, count) = worst(&a, &b);
            assert!(most <= 1, "@{scale}: {most}, {count} bytes");
        }
    }

    /// Review round 5 (findings 2 and 3) on both backends: the extreme
    /// paints, drawn directly into a 4×2 viewport, draw the same bytes on
    /// the GPU as on the CPU, and whatever the GPU gives to the CPU's
    /// raster is bounded by the viewport too.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_direct_paints_draw_as_on_the_cpu() {
        let size = Size::new(4.0, 2.0);
        let mut cpu_renderer = headless_wgpu();
        let mut gpu_renderer = headless_wgpu();
        for (name, paint) in extreme_paints(Encoding::Linear) {
            let cpu = on_the_cpu(|| direct(&mut cpu_renderer, &paint, size));
            let before = iced_texture_cache::testing::gradient_raster_pixels();
            let gpu = direct(&mut gpu_renderer, &paint, size);
            let work = iced_texture_cache::testing::gradient_raster_pixels() - before;
            let (most, count) = worst(&cpu, &gpu);
            eprintln!("{name}: max {most}, {count} bytes, {work} pixels on the CPU");
            assert!(most <= 1, "{name}: {most}\ncpu {cpu:?}\ngpu {gpu:?}");
            assert!(work <= 2 * 8, "{name}: {work} pixels rasterised");
        }
    }

    /// `a_never_reset_renderer_rasterises_at_its_screenshot` on both
    /// backends: the GPU draws what the CPU draws, and whatever it gives to
    /// the CPU's raster is bounded by the target.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_never_reset_renderer_rasterises_at_its_screenshot_on_both_backends() {
        for (name, paint) in &unreset_paints(Encoding::Linear) {
            let (cpu, _) = on_the_cpu(|| unreset(&mut headless_wgpu(), paint, false));
            let (expected, _) = unreset(&mut headless_wgpu(), paint, true);
            let (gpu, work) = unreset(&mut headless_wgpu(), paint, false);
            let (most, count) = worst(&cpu, &gpu);
            eprintln!("{name}: max {most}, {count} bytes, {work} pixels on the CPU");
            assert!(most <= 1, "{name}: {most}\ncpu {cpu:?}\ngpu {gpu:?}");
            assert_eq!(gpu, expected, "{name}");
            assert!(
                work <= 8,
                "{name}: {work} pixels rasterised for a 4×2 target"
            );
        }
    }

    /// `deferred_drawing_adopts_the_target_scale` on the GPU, and the GPU
    /// draws what the CPU draws.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn deferred_drawing_adopts_the_target_scale_on_both_backends() {
        for (name, paint) in &scaled_paints(Encoding::Linear) {
            for scale in [1.0, 1.5, 2.0] {
                let cpu = on_the_cpu(|| at_scale(&mut headless_wgpu(), paint, scale, true));
                let expected = at_scale(&mut headless_wgpu(), paint, scale, true);
                let deferred = at_scale(&mut headless_wgpu(), paint, scale, false);
                assert_eq!(
                    deferred, expected,
                    "{name} @{scale}\ndeferred {deferred:?}\ndirect {expected:?}"
                );
                let (most, count) = worst(&cpu, &deferred);
                assert!(most <= 1, "{name} @{scale}: {most}, {count} bytes");
            }
        }
    }

    /// D17: period decisions far along the line. A repeating line of
    /// period `L` (hard stops at its half) whose box starts about 10⁹ px to
    /// the fill's left, so every pixel's `t` is near 10⁹ and `⌊t/L⌋` is
    /// where an inexact `/` (RADV's is up to 2 ulp off) picks the period
    /// before: both backends alike (≤ 2 steps, as `both_backends_agree`).
    /// Not a fail-first case: with the old `/` it was green on AMD too
    /// (takeover 12); `shader_algebra` is the red for D17.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn far_periods_draw_as_on_the_cpu() {
        let mut gpu = headless_wgpu();
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        let size = Size::new(400.0, 8.0);
        let mut off = Vec::new();
        let mut cases = 0;
        for length in [360.0_f32, 7.0, 1000.0] {
            for k in 0..96_u16 {
                let offset = 1.0e9_f32 + 64.0 * f32::from(k);
                let g = Gradient::linear(Side::Right)
                    .stop_at(red, LineOffset::amount(0.0))
                    .stop_at(red, LineOffset::amount(length / 2.0))
                    .stop_at(blue, LineOffset::amount(length / 2.0))
                    .stop_at(blue, LineOffset::amount(length))
                    .with_repeating(true);
                let root = || -> El<'static> {
                    gradient(g.clone())
                        .gradient_box(Rectangle::new(
                            iced::Point::new(-offset, 0.0),
                            Size::new(2.0 * offset + 400.0, 8.0),
                        ))
                        .dither(false)
                        .width(400)
                        .height(8)
                        .into()
                };
                let cpu =
                    on_the_cpu(|| shot(&mut headless_wgpu(), root(), size, 1.0, Color::BLACK));
                let wgpu = shot(&mut gpu, root(), size, 1.0, Color::BLACK);
                let (most, count) = worst(&cpu, &wgpu);
                cases += 1;
                if most > 2 {
                    off.push(format!(
                        "L {length}, offset {offset}: max {most}, {count} bytes"
                    ));
                }
            }
        }
        println!("far periods: {} of {cases} cases differ", off.len());
        assert!(off.is_empty(), "{}", off.join("\n"));
    }

    /// `unkeepable_content_after_a_waiting_raster_is_drawn_in_order` on
    /// the GPU: in order, as the CPU draws it.
    #[cfg(feature = "canvas")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn unkeepable_content_after_a_waiting_raster_is_drawn_in_order_on_the_gpu() {
        let (cpu, _) = on_the_cpu(|| unkeepables_after_a_raster(&mut headless_wgpu(), false));
        for reset in [true, false] {
            let (pixels, errors) = unkeepables_after_a_raster(&mut headless_wgpu(), reset);
            assert_unkeepables_in_order(&format!("reset {reset}"), &pixels, errors);
            // Text is rasterised by each backend's own glyph renderer:
            // only the geometry and the gradient are compared across.
            let row = |p: &[u8]| -> Vec<u8> {
                p.chunks(32 * 4)
                    .flat_map(|row| row[..16 * 4].to_vec())
                    .collect()
            };
            let (most, count) = worst(&row(&cpu), &row(&pixels));
            assert!(most <= 1, "reset {reset}: {most}, {count} bytes");
        }
    }
}
