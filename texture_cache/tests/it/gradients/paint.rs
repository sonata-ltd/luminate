//! Gradients on both backends: the same paint drawn by the software path
//! and by the GPU shader, compared byte for byte (composited over black and
//! over white), and against an independent `f64` reference
//! (`gradient_reference`) in `gradient_evidence.rs`.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::must_use_candidate, clippy::items_after_statements)]

use luminate_testkit::space;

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
use luminate_testkit::tolerance::{GPU_VS_REFERENCE, ROUNDING, Tolerance};

/// A snapshot term is rescaled bilinearly from its stored texels: on at
/// most 1 % of the pixels (plus 4) the GPU's rescale may differ from the
/// CPU's by up to 4 levels, twice
/// [`GPU_VS_REFERENCE`]. A consistency check only: the cross-fade oracle is
/// `gradient_reference`, held to the policy in `workspace_tests`.
#[cfg(feature = "wgpu")]
const SNAPSHOT_RESCALE_LEVELS: u8 = 4;

/// `ramp.rs` and `gradient.wgsl` run the same arithmetic, so smooth interior
/// pixels match within [`GPU_VS_REFERENCE`] (2 levels). On steep curved-stop
/// or conic-seam pixels over black, GPU `f32` transcendental rounding may tip
/// at most 1% (+ 2) of pixels past 2 levels, never past this ceiling.
#[cfg(feature = "wgpu")]
const GPU_VS_CPU_EDGE_LEVELS: u8 = 4;

/// Over white with rounded corners, an undithered 1-LSB alpha rounding
/// difference near black shifts linear light by 1/255 (~5–8 sRGB levels);
/// allow at most 0.1% (+ 8) non-tie pixels past [`GPU_VS_REFERENCE`], never
/// past this ceiling.
#[cfg(feature = "wgpu")]
const GPU_VS_CPU_WHITE_EDGE_LEVELS: u8 = 8;

/// A pixel byte against an expected value left unrounded (`as f32` of the
/// exact encode): [`ROUNDING`]'s level plus the half level the expectation
/// was not rounded by.
const UNROUNDED_RAMP_LEVELS: f32 = 1.5;

/// A repeating gradient whose stop lies far down the line against the same
/// picture with the stop near the origin: the far position keeps fewer
/// fractional bits (f32 on the GPU), so a stop may land a fraction of a
/// pixel apart.
const FAR_STOP: Tolerance =
    GPU_VS_REFERENCE.because("a far stop against its near control: position rounding, <= 2 levels");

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
pub(crate) fn cases() -> Vec<(&'static str, Gradient)> {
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
            .stop_at(red, LineOffset::px(0.0))
            .stop_at(blue, LineOffset::px(7.0))
            .stop_at(red, LineOffset::px(14.0))
            .with_repeating(true),
        ),
        (
            "minified repeating",
            Gradient::linear(Side::Right)
                .stop_at(red, LineOffset::px(0.0))
                .stop_at(blue, LineOffset::px(0.2))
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
                .stop_at(Color::BLACK, LineOffset::deg(0.0))
                .stop_at(Color::BLACK, LineOffset::deg(15.0))
                .stop_at(Color::WHITE, LineOffset::deg(15.0))
                .stop_at(Color::WHITE, LineOffset::deg(30.0))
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
        iced_texture_cache::Layer::with_cache(
            cache.clone(),
            iced::widget::container(inner).width(1400).padding(10),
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
    let drawn = frame(&mut renderer, element(true));
    assert!(
        luminate_testkit::tolerance::CATEGORY.holds(drawn, 0),
        "the fill is drawn: {drawn} ({})",
        luminate_testkit::tolerance::CATEGORY.reason
    );
    let _ = frame(&mut renderer, element(false));
    let gone = frame(&mut renderer, element(false));
    assert!(
        luminate_testkit::tolerance::CATEGORY.holds(gone, 255),
        "the fill is gone: {gone} ({})",
        luminate_testkit::tolerance::CATEGORY.reason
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

/// Its class: inside a tiled layer that does not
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
        iced_texture_cache::Layer::with_cache(
            cache.clone(),
            iced::widget::container(inner)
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
        assert!(
            (f32::from(*m) - expected).abs() <= f32::from(ROUNDING.levels),
            "{m} vs {expected} ({})",
            ROUNDING.reason
        );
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
    // The snapshot stores f16 texels: one rounding of the live draw.
    assert!(most <= ROUNDING.levels, "{most} ({})", ROUNDING.reason);
}

/// A cross-fade of huge finite weights draws (as its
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
        .stop_at(Color::BLACK, LineOffset::px(0.0))
        .stop_at(Color::BLACK, LineOffset::px(1.0))
        .stop_at(Color::WHITE, LineOffset::px(1.0))
        .stop_at(Color::WHITE, LineOffset::px(2.0))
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
                pixel[0].abs_diff(expected) <= luminate_testkit::tolerance::ROUNDING.levels,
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

/// A snapshot keeps the device resolution however large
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
            most <= ROUNDING.levels,
            "width {width}: {most} ({:?} vs {:?}); {}",
            &live[..16],
            &frozen[..16],
            ROUNDING.reason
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
    }
}

/// Fine repeating stripes: never flat, so a dithered fill draws noise.
fn fine_stripes() -> Gradient {
    Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, LineOffset::px(0.0))
        .stop_at(Color::WHITE, LineOffset::px(2.0))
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
    let _ = encoding;
    iced_texture_cache::GradientPaint::new(g.clone(), shape)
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
        g = g.stop_at(grey, LineOffset::px(0.0));
    }
    let base = (f64::from(offset) * std::f64::consts::FRAC_1_SQRT_2) as f32;
    for at in [0.0, 19.0, 22.0, 25.0, 31.0] {
        g = g.stop_at(grey, LineOffset::px(base + at));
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

/// Minified 12.5 and 20 times, so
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
                    most <= ROUNDING.levels,
                    "offset {offset} (lead {lead}), scale {scale}: {most} ({})\n{reference:?}\n{got:?}",
                    ROUNDING.reason
                );
            }
        }
    }
}

#[test]
fn identical_stops_far_along_the_line_stay_their_colour_minified() {
    check_far_greys_minified(&mut headless_tiny_skia());
}

/// Paints drawn directly, not into a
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

/// A 4×2 fill whose gradient box starts at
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

/// Shapes billions of pixels across, drawn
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

/// A renderer never reset knows no viewport, and is not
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

/// A canvas's geometry and a text editor's buffer drawn after a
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

/// A canvas's geometry and an editor's buffer after a raster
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
        .stop_at(Color::BLACK, LineOffset::px(0.0))
        .stop_at(Color::WHITE, LineOffset::px(4.0));
    let stripes = Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, LineOffset::px(0.0))
        .stop_at(Color::WHITE, LineOffset::px(1.0))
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
            // A fresh renderer is given its target first.
            let target = iced_texture_cache::FrameTarget::new(physical, scale).unwrap();
            iced_texture_cache::TextureRenderer::begin_frame(renderer, target).unwrap();
        }
        renderer.draw_gradient(paint, &cache);
        shot = crate::digest::note(renderer.screenshot(physical, scale, Color::BLACK));
    }
    shot
}

/// Drawing deferred by a fresh renderer is replayed at the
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
    use iced::Transformation;
    use iced_texture_cache::iced_animate::__internal::dither::Storage;
    use iced_texture_cache::iced_animate::gradient::MixTerm;
    use iced_texture_cache::{GradientCache, GradientPaint, GradientRenderer};

    fn gpu_is_linear() -> bool {
        iced_texture_cache::CACHE_FORMAT.is_srgb()
    }

    fn gpu_encoding() -> Encoding {
        if gpu_is_linear() {
            Encoding::Linear
        } else {
            Encoding::Srgb
        }
    }

    fn gpu_storage() -> Storage {
        if gpu_is_linear() {
            Storage::Srgb
        } else {
            Storage::AsComputed
        }
    }

    /// CPU reference renderer matching wgpu's active target format: runs
    /// `GradientPaint::rasterize` in `Encoding::Linear` + `Storage::Srgb`
    /// under linear blending or `Encoding::Srgb` + `Storage::Unorm` under
    /// `web-colors`, and composites source-over `background` in the same space.
    struct CpuLinearSrgb {
        width: usize,
        height: usize,
        scale: f32,
        pixels: Vec<[u8; 4]>,
        transforms: Vec<Transformation>,
        clips: Vec<Rectangle>,
    }

    impl CpuLinearSrgb {
        fn new(size: Size, scale: f32, background: Color) -> Self {
            let width = (size.width * scale).round() as usize;
            let height = (size.height * scale).round() as usize;
            let bg = if gpu_is_linear() {
                [
                    encode_srgb_byte(background.r * background.a),
                    encode_srgb_byte(background.g * background.a),
                    encode_srgb_byte(background.b * background.a),
                    (background.a * 255.0).round().clamp(0.0, 255.0) as u8,
                ]
            } else {
                [
                    (background.r * background.a * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (background.g * background.a * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (background.b * background.a * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (background.a * 255.0).round().clamp(0.0, 255.0) as u8,
                ]
            };
            Self {
                width,
                height,
                scale,
                pixels: vec![bg; width * height],
                transforms: vec![Transformation::IDENTITY],
                clips: vec![Rectangle::with_size(size)],
            }
        }

        fn into_bytes(self) -> Vec<u8> {
            self.pixels.into_iter().flatten().collect()
        }
    }

    /// Over white with dithering, a one-level alpha dither tie (254 against
    /// 255) adds 1/255 in linear light, about 13 sRGB levels near black: such
    /// a pixel is compared in linear light, within 2.5 levels.
    const DITHER_TIE_LINEAR: f64 = 2.5 / 255.0;

    fn decode_srgb_byte(k: u8) -> f64 {
        let e = f64::from(k) / 255.0;
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    fn encode_srgb_byte(l: f32) -> u8 {
        let l = f64::from(l.clamp(0.0, 1.0));
        let e = if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (e * 255.0).round().clamp(0.0, 255.0) as u8
    }

    fn over_linear_srgb(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
        if src[3] == 0 {
            return dst;
        }
        if src[3] == 255 {
            return src;
        }
        let sa = f64::from(src[3]) / 255.0;
        let da = f64::from(dst[3]) / 255.0;
        let inv = 1.0 - sa;
        let oa = sa + da * inv;
        let mut out = [0_u8; 4];
        if gpu_is_linear() {
            for c in 0..3 {
                let lin = decode_srgb_byte(src[c]) + decode_srgb_byte(dst[c]) * inv;
                out[c] = encode_srgb_byte(lin as f32);
            }
        } else {
            for c in 0..3 {
                let v = f64::from(src[c]) + f64::from(dst[c]) * inv;
                out[c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        out[3] = (oa * 255.0).round().clamp(0.0, 255.0) as u8;
        out
    }

    impl renderer::Renderer for CpuLinearSrgb {
        fn start_layer(&mut self, bounds: Rectangle) {
            let prev = *self.clips.last().unwrap_or(&bounds);
            let next = prev
                .intersection(&bounds)
                .unwrap_or_else(|| Rectangle::with_size(Size::ZERO));
            self.clips.push(next);
        }
        fn end_layer(&mut self) {
            let _ = self.clips.pop();
        }
        fn start_transformation(&mut self, t: Transformation) {
            let cur = *self.transforms.last().unwrap_or(&Transformation::IDENTITY);
            self.transforms.push(cur * t);
        }
        fn end_transformation(&mut self) {
            let _ = self.transforms.pop();
        }
        fn fill_quad(&mut self, _: renderer::Quad, _: impl Into<iced::Background>) {}
        fn reset(&mut self, bounds: Rectangle) {
            self.clips.clear();
            self.clips.push(bounds);
            self.transforms.clear();
            self.transforms.push(Transformation::IDENTITY);
        }
        fn allocate_image(
            &mut self,
            _: &iced::advanced::image::Handle,
            _: impl FnOnce(Result<iced::advanced::image::Allocation, iced::advanced::image::Error>)
            + Send
            + 'static,
        ) {
        }
    }

    impl iced::advanced::text::Renderer for CpuLinearSrgb {
        // iced_core's null renderer (`()`) exists only with debug assertions,
        // and the nightly tier builds in release: concrete types, no text drawn.
        type Font = iced::Font;
        type Paragraph = iced_graphics::text::Paragraph;
        type Editor = iced_graphics::text::Editor;

        const ICON_FONT: Self::Font = iced::Font::DEFAULT;
        const CHECKMARK_ICON: char = '0';
        const ARROW_DOWN_ICON: char = '0';
        const SCROLL_UP_ICON: char = '0';
        const SCROLL_DOWN_ICON: char = '0';
        const SCROLL_LEFT_ICON: char = '0';
        const SCROLL_RIGHT_ICON: char = '0';
        const ICED_LOGO: char = '0';

        fn default_font(&self) -> Self::Font {
            iced::Font::default()
        }
        fn default_size(&self) -> iced::Pixels {
            iced::Pixels(16.0)
        }
        fn fill_paragraph(&mut self, _: &Self::Paragraph, _: iced::Point, _: Color, _: Rectangle) {}
        fn fill_editor(&mut self, _: &Self::Editor, _: iced::Point, _: Color, _: Rectangle) {}
        fn fill_text(
            &mut self,
            _: iced::advanced::Text<String, Self::Font>,
            _: iced::Point,
            _: Color,
            _: Rectangle,
        ) {
        }
    }

    impl GradientRenderer for CpuLinearSrgb {
        fn gradient_encoding(&self) -> Encoding {
            gpu_encoding()
        }

        fn draw_gradient(&mut self, paint: &GradientPaint, _: &GradientCache) {
            let transform = *self.transforms.last().unwrap_or(&Transformation::IDENTITY);
            let scale = self.scale * transform.scale_factor();
            let tr = transform.translation();
            let offset = [tr.x * self.scale, tr.y * self.scale];
            let clip_rect = self
                .clips
                .last()
                .copied()
                .unwrap_or_else(|| Rectangle::with_size(Size::ZERO));
            let width = i32::try_from(self.width).unwrap_or(i32::MAX);
            let height = i32::try_from(self.height).unwrap_or(i32::MAX);
            let c_l = ((clip_rect.x * self.scale).floor() as i32).clamp(0, width);
            let c_t = ((clip_rect.y * self.scale).floor() as i32).clamp(0, height);
            let c_r =
                (((clip_rect.x + clip_rect.width) * self.scale).ceil() as i32).clamp(c_l, width);
            let c_b =
                (((clip_rect.y + clip_rect.height) * self.scale).ceil() as i32).clamp(c_t, height);
            let clip = [c_l, c_t, c_r, c_b];
            paint.rasterize(
                scale,
                offset,
                clip,
                gpu_encoding(),
                gpu_storage(),
                |rect, tile| {
                    let [left, top, right, bottom] = rect.map(|v| v as usize);
                    let tw = right - left;
                    for y in top..bottom {
                        for x in left..right {
                            let src = tile[(y - top) * tw + (x - left)];
                            let idx = y * self.width + x;
                            self.pixels[idx] = over_linear_srgb(src, self.pixels[idx]);
                        }
                    }
                },
            );
        }
    }

    type CpuEl<'a> = iced::Element<'a, (), iced::Theme, CpuLinearSrgb>;

    fn cpu_shot(root: CpuEl<'_>, size: Size, scale: f32, background: Color) -> Vec<u8> {
        let mut renderer = CpuLinearSrgb::new(size, scale, background);
        let mut ui =
            UserInterface::build(root, size, user_interface::Cache::default(), &mut renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(
                Instant::now() + Duration::from_millis(16),
            ))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        renderer.into_bytes()
    }

    fn cpu_frames(roots: Vec<CpuEl<'static>>, size: Size, scale: f32) -> Vec<Vec<u8>> {
        let mut cache = Some(user_interface::Cache::default());
        roots
            .into_iter()
            .map(|root| {
                let mut renderer = CpuLinearSrgb::new(size, scale, Color::BLACK);
                let mut ui = UserInterface::build(root, size, cache.take().unwrap(), &mut renderer);
                let _ = ui.update(
                    &[Event::Window(
                        window::Event::RedrawRequested(Instant::now()),
                    )],
                    mouse::Cursor::Unavailable,
                    &mut renderer,
                    &mut clipboard::Null,
                    &mut Vec::new(),
                );
                ui.draw(
                    &mut renderer,
                    &iced::Theme::Light,
                    &renderer::Style {
                        text_color: Color::BLACK,
                    },
                    mouse::Cursor::Unavailable,
                );
                cache = Some(ui.into_cache());
                renderer.into_bytes()
            })
            .collect()
    }

    fn cpu_direct(paint: &GradientPaint, viewport: Size, scale: f32) -> Vec<u8> {
        let mut renderer = CpuLinearSrgb::new(viewport, scale, Color::BLACK);
        renderer.draw_gradient(paint, &GradientCache::default());
        renderer.into_bytes()
    }

    fn wide_strip_for<R: GradientRenderer + iced::advanced::text::Renderer + 'static>(
        fill: GradientMix,
        width: f32,
        visible: f32,
    ) -> iced::Element<'static, (), iced::Theme, R> {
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

    fn element_for<R: GradientRenderer + 'static>(
        g: Gradient,
        dither: bool,
    ) -> iced::Element<'static, (), iced::Theme, R> {
        gradient(g)
            .border_radius(13.5)
            .dither(dither)
            .width(96.5)
            .height(61.25)
            .into()
    }

    fn mix_element_for<R: GradientRenderer + 'static>(
        mix: GradientMix,
        dither: bool,
    ) -> iced::Element<'static, (), iced::Theme, R> {
        gradient(mix)
            .border_radius(13.5)
            .dither(dither)
            .width(96.5)
            .height(61.25)
            .into()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_snapshot_freezes_on_its_first_visible_draw() {
        check_first_visible_snapshot(&mut headless_wgpu());
    }

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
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

    /// A snapshot frozen at 100 000 px wide, its box then
    /// shrunk to 64 px with its state kept, samples its whole grid across
    /// the 64 px: more texels a side than a texture holds. It is drawn (as
    /// on the CPU), never uploaded past the device's limit.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_shrunk_snapshot_never_exceeds_the_texture_limit() {
        let mix = GradientMix::frozen([(1.0, stripes())]);
        let size = Size::new(64.0, 2.0);
        let gpu = frames(
            &mut headless_wgpu(),
            vec![
                wide_strip(mix.clone(), 100_000.0, 64.0),
                wide_strip(mix.clone(), 64.0, 64.0),
                wide_strip(mix.clone(), 64.0, 64.0),
            ],
            size,
            1.0,
        );
        let cpu = cpu_frames(
            vec![
                wide_strip_for(mix.clone(), 100_000.0, 64.0),
                wide_strip_for(mix.clone(), 64.0, 64.0),
                wide_strip_for(mix, 64.0, 64.0),
            ],
            size,
            1.0,
        );
        for (i, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
            let (most, count) = worst(cpu, gpu);
            assert!(
                most <= ROUNDING.levels,
                "frame {i}: {most}, {count} bytes ({})",
                ROUNDING.reason
            );
        }
    }

    /// The same at 5 000 000 000 px (past `u32` texels):
    /// no tile arithmetic overflows, and the 64 × 2 that shows draws as on
    /// the CPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_shrunk_snapshot_past_u32_texels_draws() {
        let mix = GradientMix::frozen([(1.0, stripes())]);
        let size = Size::new(64.0, 2.0);
        let gpu = frames(
            &mut headless_wgpu(),
            vec![
                wide_strip(mix.clone(), 5_000_000_000.0, 64.0),
                wide_strip(mix.clone(), 64.0, 64.0),
            ],
            size,
            1.0,
        );
        let cpu = cpu_frames(
            vec![
                wide_strip_for(mix.clone(), 5_000_000_000.0, 64.0),
                wide_strip_for(mix, 64.0, 64.0),
            ],
            size,
            1.0,
        );
        for (i, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
            let (most, count) = worst(cpu, gpu);
            assert!(
                most <= ROUNDING.levels,
                "frame {i}: {most}, {count} bytes ({})",
                ROUNDING.reason
            );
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
    /// Six cases, one per scale and mix kind and directly and in
    /// a layer (tiles, the simulated small texture limit and the simulated
    /// snapshot side each in one), sizes still random; the first case is
    /// the review's: a frozen strip 100 000 px wide shrunk to 64.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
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
        for case in 0_u64..6 {
            let mut pick = |n: u64| next() % n;
            let side = |pick: &mut dyn FnMut(u64) -> u64| {
                // Log-uniform from 1 to 200 000.
                (10f32.powf(pick(5300) as f32 / 1000.0)).round().max(1.0)
            };
            // The six cases cover each mode once.
            let scale = [1.0, 1.5, 2.0, 3.0][(case % 4) as usize];
            let layer = case % 2;
            let tiles = case == 1;
            let small = case == 3;
            let limited = case == 5;
            let snapshot_side = limited.then(|| 16 + pick(200) as u32);
            iced_texture_cache::testing::force_tiles(tiles);
            iced_texture_cache::testing::simulate_max_texture_size(small.then_some(512));
            iced_texture_cache::testing::simulate_gradient_snapshot_side(snapshot_side);
            let kind = [2, 0, 1, 1, 0, 2][case as usize];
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
            if case == 0 {
                viewport = Size::new(64.0, 2.0);
                sizes = vec![Size::new(100_000.0, 2.0), Size::new(64.0, 2.0)];
            }
            let scrolled_for = |size: Size| -> CpuEl<'static> {
                let fill: CpuEl<'static> = gradient(mix.clone())
                    .dither(false)
                    .width(size.width)
                    .height(size.height)
                    .into();
                iced::widget::scrollable(fill)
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
                    .into()
            };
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
                    _ => iced_texture_cache::Layer::with_cache(
                        iced_texture_cache::TextureCache::new(),
                        scrolled,
                    )
                    .into(),
                }
            };
            let gpu_roots = sizes.iter().map(|size| root(*size)).collect::<Vec<_>>();
            let cpu_roots = sizes
                .iter()
                .map(|size| scrolled_for(*size))
                .collect::<Vec<_>>();
            let gpu = frames(&mut headless_wgpu(), gpu_roots, viewport, scale);
            let cpu = cpu_frames(cpu_roots, viewport, scale);
            for (i, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
                assert_eq!(gpu.len(), cpu.len());
                // When snapshot_side artificially forces a tiny texture smaller
                // than the viewport, the GPU intentionally downsamples the
                // snapshot to stay within the simulated limit.
                if snapshot_side.is_some() && kind == 2 {
                    continue;
                }
                let (most, count) = worst(cpu, gpu);
                assert!(
                    most <= GPU_VS_REFERENCE.levels,
                    "GPU against the CPU raster ({}): case {case} frame {i}: sizes {sizes:?}, viewport {viewport:?}, scale {scale}, \
                     layer {layer}, tiles {tiles}, small {small}, snapshot side {snapshot_side:?}, \
                     kind {kind}: {most} ({count} bytes)",
                    GPU_VS_REFERENCE.reason
                );
            }
        }
    }

    /// `a_moved_fill_tells_its_layer_where_it_last_was`, on the GPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_moved_fill_tells_its_layer_where_it_last_was_on_the_gpu() {
        check_a_move_then(&mut headless_wgpu());
    }

    /// A gradient whose baked segments exceed a simulated tight GPU store limit
    /// decimates cleanly to fit and still draws on the GPU with zero CPU raster
    /// fallback; an impossibly small limit (smaller than one term header) skips
    /// cleanly without panicking.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_tight_store_limit_decimates_or_skips_without_panicking() {
        let size = Size::new(100.0, 64.0);
        let (_, g) = cases().swap_remove(2); // linear oklch gamut (many baked segments)
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_gradient_store_limit(None);
            }
        }
        let _reset = Reset;
        let before = iced_texture_cache::testing::gradient_raster_pixels();
        // Tight limit: fits the 6-vec term header + 2 segments (14 vecs), forcing decimation.
        iced_texture_cache::testing::simulate_gradient_store_limit(Some(14));
        let mut gpu = headless_wgpu();
        let decimated = shot(&mut gpu, element(g.clone(), true), size, 1.5, Color::BLACK);
        assert!(
            decimated.chunks(4).any(|p| p[..3] != [0, 0, 0]),
            "decimated gradient still draws on the GPU"
        );
        assert_eq!(
            iced_texture_cache::testing::gradient_raster_pixels() - before,
            0,
            "zero CPU raster fallback"
        );
        // Smaller than one term header: skips cleanly without panicking.
        iced_texture_cache::testing::simulate_gradient_store_limit(Some(3));
        let skipped = shot(&mut gpu, element(g, true), size, 1.5, Color::BLACK);
        assert_eq!(skipped.len(), decimated.len());
    }

    /// A gradient far larger than any texture, mostly
    /// clipped away, draws cleanly on the GPU over only what shows with zero
    /// CPU raster work.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_huge_clipped_gradient_draws_what_shows_on_the_gpu() {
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
        let before = iced_texture_cache::testing::gradient_raster_pixels();
        let drawn = shot(&mut headless_wgpu(), element(), size, 1.0, Color::BLACK);
        assert!(
            drawn.chunks(4).all(|p| p == [255, 255, 255, 255]),
            "{drawn:?}"
        );
        assert_eq!(
            iced_texture_cache::testing::gradient_raster_pixels() - before,
            0,
            "zero CPU raster work"
        );
    }

    /// A snapshot of a box far wider than any
    /// texture uploads only the texels it samples, at full resolution, and
    /// draws the CPU's bytes.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_wide_snapshot_draws_as_on_the_cpu() {
        for width in [4096.0, 100_000.0] {
            let size = Size::new(64.0, 2.0);
            let mix = GradientMix::frozen([(1.0, stripes())]);
            let cpu = cpu_shot(
                wide_strip_for(mix.clone(), width, 64.0),
                size,
                1.0,
                Color::BLACK,
            );
            let gpu = shot(
                &mut headless_wgpu(),
                wide_strip(mix, width, 64.0),
                size,
                1.0,
                Color::BLACK,
            );
            assert!(
                cpu.chunks(4).take(2).any(|p| p[0] == 0),
                "stripes: {:?}",
                &cpu[..16]
            );
            let (most, count) = worst(&cpu, &gpu);
            assert!(
                most <= ROUNDING.levels,
                "width {width}: {most}, {count} bytes ({})",
                ROUNDING.reason
            );
        }
    }

    /// The extreme-input property on the GPU: random gradients with
    /// positions, angles, radii, hints and gradient boxes at the edge of
    /// `f32` render safely on the GPU without panics, NaNs, or validation
    /// errors, and agree closely with the CPU on well-conditioned inputs.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_inputs_draw_as_on_the_cpu() {
        use iced_texture_cache::iced_animate::gradient::EllipseSize;
        use iced_texture_cache::iced_animate::values::LengthPercentage as Lp;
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
        let mut random = luminate_testkit::rng::Xorshift64(0x2545_f491);
        let mut next = move || random.next_u64();
        let size = Size::new(16.0, 8.0);
        let mut drawn = 0_usize;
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
            let gpu_el: El<'static> = gradient(g.clone())
                .gradient_box(gradient_box)
                .dither(false)
                .width(16)
                .height(8)
                .into();
            let gpu = shot(&mut gpu_renderer, gpu_el, size, 1.0, Color::BLACK);
            assert_eq!(gpu.len(), 16 * 8 * 4, "case {case}: finite output");
            drawn += 1;
            // Boxes within 1e12 stay well within f32 geometry range; compare
            // directly against the CPU linear-sRGB reference.
            let within_f32_geo = gradient_box.x.abs() <= 1e12
                && gradient_box.y.abs() <= 1e12
                && gradient_box.width <= 1e12
                && gradient_box.height <= 1e12;
            if within_f32_geo {
                let cpu_el: CpuEl<'static> = gradient(g.clone())
                    .gradient_box(gradient_box)
                    .dither(false)
                    .width(16)
                    .height(8)
                    .into();
                let cpu = cpu_shot(cpu_el, size, 1.0, Color::BLACK);
                let (most, count) = worst(&cpu, &gpu);
                // Same evaluator on both backends; GPU against CPU within
                // GPU_VS_REFERENCE.
                assert!(
                    most <= GPU_VS_REFERENCE.levels,
                    "case {case}: {most} ({count} bytes; {})",
                    GPU_VS_REFERENCE.reason
                );
            }
        }
        assert!(drawn > 50, "tested extreme cases ({drawn})");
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
                    .stop_at(Color::BLACK, LineOffset::px(0.0))
                    .stop_at(Color::WHITE, LineOffset::px(length))
                    .with_repeating(true);
                // Non-repeating: the line at x = 5.25 (a quarter into the
                // sixth pixel at scale 1).
                let edge = Gradient::linear(Side::Right)
                    .stop_at(Color::BLACK, LineOffset::px(5.25))
                    .stop_at(Color::WHITE, LineOffset::px(5.25 + length));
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
                        // Each backend in its own storage: the
                        // footprint averages in the space it stores.
                        let storage = if backend == "cpu" || !gpu_is_linear() {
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
                                (red - expected).abs() <= UNROUNDED_RAMP_LEVELS,
                                "{name}, length {length}, scale {scale}, {backend}: pixel {x} \
                                 is {red}, expected {expected} (one store against an unrounded value)"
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

    /// A decoded colour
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
        .stop_at(Color::BLACK, LineOffset::px(0.0))
        .stop_at(Color::WHITE, LineOffset::px(0.6))
        .with_repeating(true);
        let far = Gradient::linear(Side::Right)
            .stop_at(Color::BLACK, LineOffset::px(0.0))
            .stop_at(Color::from_rgb(0.2, 0.6, 1.0), LineOffset::px(20_000_000.0));
        let size = Size::new(32.0, 16.0);
        let mut gpu = headless_wgpu();
        for name in ["conic wedge", "hsl turn", "rings", "far along"] {
            for scale in [1.0, 1.5, 3.0] {
                let a = cpu_shot(
                    clone_case_for(name, &wedge, &turn, &rings, &far),
                    size,
                    scale,
                    Color::BLACK,
                );
                let b = shot(
                    &mut gpu,
                    clone_case_for(name, &wedge, &turn, &rings, &far),
                    size,
                    scale,
                    Color::BLACK,
                );
                let (most, count) = worst(&a, &b);
                let over_two = a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<4>().0)
                    .filter(|(x, y)| !GPU_VS_REFERENCE.holds_px(&x[..], &y[..]))
                    .count();
                let total = a.len() / 4;
                let max_outliers = total / 100 + 2;
                assert!(
                    most <= GPU_VS_REFERENCE.levels
                        || (most <= GPU_VS_CPU_EDGE_LEVELS && over_two <= max_outliers),
                    "{name} @{scale}: max {most} (ceiling {GPU_VS_CPU_EDGE_LEVELS}), \
                     {over_two}/{total} px > {} ({count} bytes)",
                    GPU_VS_REFERENCE.levels
                );
            }
        }
    }

    /// Zero-width
    /// radials (`t = |x − c|`, filtered exactly across the cusp from the
    /// footprint's x extent alone), thin ellipses near their centres, and
    /// hard-edged elliptic rings where the circles bow across the pixel (the
    /// disk-metric gate), at device scales 1 to 3. The GPU draws what the
    /// CPU does, and the reviewer's pixel is 0.98 white on both.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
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
            .stop_at(Color::BLACK, LineOffset::px(0.01))
            .stop_at(Color::WHITE, LineOffset::px(0.01));
        let stripes = ellipse(0.0, 10.0, 13.3, 20.0)
            .stop_at(Color::BLACK, LineOffset::px(0.0))
            .stop_at(Color::WHITE, LineOffset::px(1.7))
            .with_repeating(true);
        let rings = |rx: f32, ry: f32| {
            ellipse(rx, ry, 20.3, 19.7)
                .stop_at(Color::BLACK, LineOffset::px(0.0))
                .stop_at(Color::BLACK, LineOffset::px(0.4 * rx.max(ry)))
                .stop_at(
                    Color::from_rgb(1.0, 0.8, 0.2),
                    LineOffset::px(0.4 * rx.max(ry)),
                )
                .stop_at(Color::WHITE, LineOffset::px(0.9 * rx.max(ry)))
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
        let mut gpu = headless_wgpu();
        for (name, g) in &cases {
            for scale in [1.0, 1.5, 3.0] {
                let cpu_el: CpuEl<'static> = gradient(g.clone())
                    .dither(false)
                    .width(40)
                    .height(40)
                    .into();
                let gpu_el: El<'static> = gradient(g.clone())
                    .dither(false)
                    .width(40)
                    .height(40)
                    .into();
                let a = cpu_shot(cpu_el, size, scale, Color::BLACK);
                let b = shot(&mut gpu, gpu_el, size, scale, Color::BLACK);
                let (most, count) = worst(&a, &b);
                let over_two = a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<4>().0)
                    .filter(|(x, y)| !GPU_VS_REFERENCE.holds_px(&x[..], &y[..]))
                    .count();
                let total = a.len() / 4;
                let at = (0..a.len())
                    .find(|&i| a[i].abs_diff(b[i]) == most)
                    .unwrap_or(0);
                let px = at / 4;
                let w = (40.0 * scale) as usize;
                assert!(
                    most <= GPU_VS_REFERENCE.levels
                        || (most <= GPU_VS_CPU_EDGE_LEVELS && over_two <= total / 100 + 2),
                    "{name} @{scale}: max {most} (ceiling {GPU_VS_CPU_EDGE_LEVELS}), \
                     {over_two}/{total} px > {} ({count} bytes); \
                     worst at row {} column {}: cpu {:?} gpu {:?}",
                    GPU_VS_REFERENCE.levels,
                    px / w,
                    px % w,
                    &a[px * 4..px * 4 + 4],
                    &b[px * 4..px * 4 + 4]
                );
                if scale == 1.0 && name.starts_with("zero width, the") {
                    // Row 20, column 20: 98% white, in each storage:
                    // 250 of 255 encoded (tiny-skia), encode(0.98) = 252.7
                    // in linear light (wgpu, its CPU raster and shader).
                    let i = (20 * 40 + 20) * 4;
                    let ts_el: El<'static> = gradient(g.clone())
                        .dither(false)
                        .width(40)
                        .height(40)
                        .into();
                    let encoded = shot(&mut tiny_skia, ts_el, size, scale, Color::BLACK);
                    assert!(
                        encoded[i].abs_diff(250) <= luminate_testkit::tolerance::ROUNDING.levels,
                        "{name}: {:?}",
                        &encoded[i..i + 4]
                    );
                    let expected = if gpu_is_linear() {
                        (space::encode(0.98) * 255.0).round() as u8
                    } else {
                        250
                    };
                    for shot in [&a, &b] {
                        assert!(
                            shot[i].abs_diff(expected)
                                <= luminate_testkit::tolerance::ROUNDING.levels,
                            "{name}: {:?}, expected {expected}",
                            &shot[i..i + 4]
                        );
                    }
                }
            }
        }
    }

    fn clone_case_for<R: GradientRenderer + 'static>(
        name: &str,
        wedge: &Gradient,
        turn: &Gradient,
        rings: &Gradient,
        far: &Gradient,
    ) -> iced::Element<'static, (), iced::Theme, R> {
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
                let cpu = cpu_shot(
                    mix_element_for(mix.clone(), dither),
                    size,
                    scale,
                    Color::BLACK,
                );
                let gpu = shot(
                    &mut headless_wgpu(),
                    mix_element(mix.clone(), dither),
                    size,
                    scale,
                    Color::BLACK,
                );
                let (most, count) = worst(&cpu, &gpu);
                let total = cpu.len() / 4;
                let over_two = cpu
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(gpu.as_chunks::<4>().0)
                    .filter(|(a, b)| !GPU_VS_REFERENCE.holds_px(&a[..], &b[..]))
                    .count();
                let samples: Vec<String> = cpu
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(gpu.as_chunks::<4>().0)
                    .enumerate()
                    .filter(|(_, (a, b))| !GPU_VS_REFERENCE.holds_px(&a[..], &b[..]))
                    .take(8)
                    .map(|(i, (a, b))| {
                        let w = (size.width * scale).round() as usize;
                        format!("({},{}) cpu={a:?} gpu={b:?}", i % w, i / w)
                    })
                    .collect();
                assert!(
                    most <= GPU_VS_REFERENCE.levels
                        || (most <= SNAPSHOT_RESCALE_LEVELS && over_two <= total / 100 + 4),
                    "{name} @{scale}: max {most}, {over_two}/{total} > 2; {count} bytes; samples: {samples:?}"
                );
            }
        }
    }

    /// An opaque
    /// gradient, dithered and covering every pixel, stays opaque — over
    /// black and over white it draws the same bytes — on both backends.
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

    /// The shader against the CPU linear-sRGB reference, every case, at 1× and
    /// a fractional 1.5×, dithered and not, over black and over white.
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
                        let cpu = cpu_shot(element_for(g.clone(), dither), size, scale, background);
                        let wgpu = shot(
                            &mut gpu,
                            element(g.clone(), dither),
                            size,
                            scale,
                            background,
                        );
                        let (most, count) = worst(&cpu, &wgpu);
                        let total = cpu.len() / 4;
                        let mut most_non_tie = 0_u8;
                        let mut over_two = 0_usize;
                        for (a, b) in cpu.as_chunks::<4>().0.iter().zip(wgpu.as_chunks::<4>().0) {
                            let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                            let linear_close = dither
                                && background == Color::WHITE
                                && ROUNDING.holds(a[3], b[3])
                                && (0..3).all(|c| {
                                    (decode_srgb_byte(a[c]) - decode_srgb_byte(b[c])).abs()
                                        <= DITHER_TIE_LINEAR
                                });
                            if !linear_close {
                                most_non_tie = most_non_tie.max(d);
                                if d > GPU_VS_REFERENCE.levels {
                                    over_two += 1;
                                }
                            }
                        }
                        let max_outliers = total / 1000 + 8;
                        report.push(format!(
                            "{name} @{scale} dither {dither} bg {:?}: max {most} \
                             (non-tie {most_non_tie}, ceiling {GPU_VS_CPU_WHITE_EDGE_LEVELS}), \
                             {over_two}/{total} > {} ({count} bytes)",
                            background.r, GPU_VS_REFERENCE.levels
                        ));
                        assert!(
                            most_non_tie <= GPU_VS_REFERENCE.levels
                                || (most_non_tie <= GPU_VS_CPU_WHITE_EDGE_LEVELS
                                    && over_two <= max_outliers),
                            "{}",
                            report.last().unwrap()
                        );
                    }
                }
            }
        }
    }

    /// As on the CPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn identical_stops_far_along_the_line_stay_their_colour_minified_on_the_gpu() {
        check_far_greys_minified(&mut headless_wgpu());
    }

    /// A repeating radial gradient whose stops
    /// start 10⁸ px out, seen at its centre.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_repeating_radial_far_from_its_stops_draws_its_centre_as_the_cpu() {
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        let far_grad = Gradient::radial(RadialShape::circle(CircleSize::Extent(
            Extent::FarthestCorner,
        )))
        .stop_at(red, LineOffset::px(100_000_000.0))
        .stop_at(blue, LineOffset::px(100_001_024.0))
        .stop_at(red, LineOffset::px(100_002_048.0))
        .with_repeating(true);
        let size = Size::new(24.0, 24.0);
        let mut gpu = headless_wgpu();
        for scale in [1.0, 1.5, 3.0] {
            let cpu_el: CpuEl<'static> = gradient(far_grad.clone()).width(24.0).height(24.0).into();
            let gpu_el: El<'static> = gradient(far_grad.clone()).width(24.0).height(24.0).into();
            let a = cpu_shot(cpu_el, size, scale, Color::BLACK);
            let b = shot(&mut gpu, gpu_el, size, scale, Color::BLACK);
            let (most, count) = worst(&a, &b);
            assert!(
                most <= GPU_VS_REFERENCE.levels,
                "@{scale}: {most}, {count} bytes ({})",
                GPU_VS_REFERENCE.reason
            );
        }
    }

    /// The extreme
    /// paints, drawn directly into a 4×2 viewport, draw cleanly on the GPU
    /// with zero CPU raster work.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_direct_paints_draw_as_on_the_cpu() {
        let size = Size::new(4.0, 2.0);
        let mut gpu_renderer = headless_wgpu();
        for (name, paint) in extreme_paints(gpu_encoding()) {
            let cpu = cpu_direct(&paint, size, 1.0);
            let before = iced_texture_cache::testing::gradient_raster_pixels();
            let gpu = direct(&mut gpu_renderer, &paint, size);
            let work = iced_texture_cache::testing::gradient_raster_pixels() - before;
            let (most, count) = worst(&cpu, &gpu);
            assert_eq!(work, 0, "{name}: zero CPU raster fallback on GPU");
            // 1e30 box degrades safely in f32 without panicking or NaNs; all
            // <= 6e9 boxes agree closely with CPU.
            if name.contains("1e30") {
                assert!(gpu.chunks(4).all(|p| p[3] == 255), "{name}: {gpu:?}");
            } else {
                assert!(
                    most <= GPU_VS_REFERENCE.levels,
                    "{name}: {most} ({count} bytes; {})\ncpu {cpu:?}\ngpu {gpu:?}",
                    GPU_VS_REFERENCE.reason
                );
            }
        }
    }

    /// `a_never_reset_renderer_rasterises_at_its_screenshot` on both
    /// backends: a fresh `begin_frame` renderer draws identically to a `reset`
    /// renderer with zero CPU raster work.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_never_reset_renderer_rasterises_at_its_screenshot_on_both_backends() {
        let size = Size::new(4.0, 2.0);
        for (name, paint) in &unreset_paints(gpu_encoding()) {
            let cpu = cpu_direct(paint, size, 1.0);
            let (expected, _) = unreset(&mut headless_wgpu(), paint, true);
            let (gpu, work) = unreset(&mut headless_wgpu(), paint, false);
            assert_eq!(gpu, expected, "{name}");
            assert_eq!(work, 0, "{name}: zero CPU raster fallback on GPU");
            assert_eq!(
                &gpu[4..8],
                &[0, 255, 0, 255],
                "{name}: green quad over (1, 0)"
            );
            if !name.contains("1e30") {
                // Compare every pixel except (1, 0) where the green quad lies.
                for px in [0_usize, 2, 3, 4, 5, 6, 7] {
                    let (most, _) = worst(&cpu[px * 4..px * 4 + 4], &gpu[px * 4..px * 4 + 4]);
                    assert!(
                        most <= GPU_VS_REFERENCE.levels,
                        "{name} pixel {px}: {most} ({})\ncpu {cpu:?}\ngpu {gpu:?}",
                        GPU_VS_REFERENCE.reason
                    );
                }
            }
        }
    }

    /// `deferred_drawing_adopts_the_target_scale` on the GPU, and the GPU
    /// draws what the CPU draws.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn deferred_drawing_adopts_the_target_scale_on_both_backends() {
        let size = Size::new(4.0, 2.0);
        for (name, paint) in &scaled_paints(gpu_encoding()) {
            for scale in [1.0, 1.5, 2.0] {
                let cpu = cpu_direct(paint, size, scale);
                let expected = at_scale(&mut headless_wgpu(), paint, scale, true);
                let deferred = at_scale(&mut headless_wgpu(), paint, scale, false);
                assert_eq!(
                    deferred, expected,
                    "{name} @{scale}\ndeferred {deferred:?}\ndirect {expected:?}"
                );
                let (most, count) = worst(&cpu, &deferred);
                assert!(
                    most <= GPU_VS_REFERENCE.levels,
                    "{name} @{scale}: {most}, {count} bytes ({})",
                    GPU_VS_REFERENCE.reason
                );
            }
        }
    }

    /// Period decisions far along the line. A repeating line of
    /// period `L` (hard stops at its half) whose box starts about 10⁹ px to
    /// the fill's left, shifted into local `f64` coordinates in `prepare()`.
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
                    .stop_at(red, LineOffset::px(0.0))
                    .stop_at(red, LineOffset::px(length / 2.0))
                    .stop_at(blue, LineOffset::px(length / 2.0))
                    .stop_at(blue, LineOffset::px(length))
                    .with_repeating(true);
                let box_rect = Rectangle::new(
                    iced::Point::new(-offset, 0.0),
                    Size::new(2.0 * offset + 400.0, 8.0),
                );
                let cpu_el: CpuEl<'static> = gradient(g.clone())
                    .gradient_box(box_rect)
                    .dither(false)
                    .width(400)
                    .height(8)
                    .into();
                let gpu_el: El<'static> = gradient(g)
                    .gradient_box(box_rect)
                    .dither(false)
                    .width(400)
                    .height(8)
                    .into();
                let cpu = cpu_shot(cpu_el, size, 1.0, Color::BLACK);
                let wgpu = shot(&mut gpu, gpu_el, size, 1.0, Color::BLACK);
                let (most, count) = worst(&cpu, &wgpu);
                cases += 1;
                if most > GPU_VS_REFERENCE.levels {
                    off.push(format!(
                        "L {length}, offset {offset}: max {most}, {count} bytes ({})",
                        GPU_VS_REFERENCE.reason
                    ));
                }
            }
        }
        println!("far periods: {} of {cases} cases differ", off.len());
        assert!(off.is_empty(), "{}", off.join("\n"));
    }

    /// `unkeepable_content_after_a_waiting_raster_is_drawn_in_order` on
    /// the GPU: in order, reset or fresh `begin_frame`.
    #[cfg(feature = "canvas")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn unkeepable_content_after_a_waiting_raster_is_drawn_in_order_on_the_gpu() {
        let (expected, errors) = unkeepables_after_a_raster(&mut headless_wgpu(), true);
        assert_unkeepables_in_order("reset true", &expected, errors);
        let (pixels, errors) = unkeepables_after_a_raster(&mut headless_wgpu(), false);
        assert_unkeepables_in_order("reset false", &pixels, errors);
        assert_eq!(pixels, expected, "reset and begin_frame draw identically");
    }

    /// An opaque black/red gradient with a leading stop at `-1e9`
    /// and tightly spaced opaque stops across the right half of a `96×4` box
    /// over a white background must never leak white through prefix integral
    /// cancellation (under both linear default and `iced_wgpu/web-colors`).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn opaque_gradient_with_extreme_leading_stop_stays_opaque_on_gpu() {
        assert_opaque_gradient_with_extreme_leading_stop_stays_opaque(&mut headless_wgpu());
    }

    /// An opaque repeating gradient with period `1e8` whose stops
    /// sit at `52, 56, 60, 52 + 1e8` over a white background on `96×4` and
    /// `128×4` widgets must render every pixel before `52` (including `48..52`
    /// right before the seam) and past `60` (including pixel `67`) as solid
    /// opaque blue with zero white bleed-through and zero red glitch (under
    /// both default linear and `iced_wgpu/web-colors`).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn repeating_large_period_gradient_stays_opaque_near_seam_on_gpu() {
        assert_repeating_large_period_gradient_stays_opaque_near_seam(&mut headless_wgpu());
    }

    /// Repeating linear gradient on a 96px strip with a
    /// distant negative leading stop at `-99,999,952px` (`period = 1e8`) must
    /// match the `-99,952px` control within 2 steps on both default linear WGPU
    /// and `iced_wgpu/web-colors` WGPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn repeating_gradient_with_distant_negative_stop_matches_control_on_gpu() {
        assert_repeating_gradient_with_distant_negative_stop_matches_control(&mut headless_wgpu());
    }

    /// Blending more than 8 gradients (12 and 16 distinct terms) in a
    /// `GradientMix` must evaluate every term on `wgpu` rather than dropping
    /// terms `8..N` without renormalisation: every pixel stays opaque, green
    /// contributed solely by terms `8..N` is present at its exact weight, and
    /// GPU output matches the CPU reference within [`GPU_VS_REFERENCE`].
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gradient_mix_with_more_than_eight_terms_renders_all_terms_on_gpu() {
        let size = Size::new(64.0, 32.0);
        let mut gpu = headless_wgpu();
        let storage = match iced_texture_cache::GradientRenderer::gradient_encoding(&gpu) {
            Encoding::Linear => space::Space::Linear,
            Encoding::Srgb => space::Space::Encoded,
            _ => unreachable!(),
        };
        for term_count in [12_usize, 16_usize] {
            let mix = many_term_mix(term_count);
            let el = || -> El<'static> {
                gradient(mix.clone())
                    .dither(false)
                    .width(size.width)
                    .height(size.height)
                    .into()
            };
            let over_black = shot(&mut gpu, el(), size, 1.0, Color::BLACK);
            let over_white = shot(&mut gpu, el(), size, 1.0, Color::WHITE);
            assert_many_term_mix_pixels(
                "wgpu",
                term_count,
                &over_black,
                &over_white,
                storage,
                GPU_VS_REFERENCE,
            );
            if matches!(storage, space::Space::Linear) {
                let cpu_el: CpuEl<'static> = gradient(mix.clone())
                    .dither(false)
                    .width(size.width)
                    .height(size.height)
                    .into();
                let cpu = cpu_shot(cpu_el, size, 1.0, Color::BLACK);
                let (most, count) = worst(&cpu, &over_black);
                assert!(
                    most <= GPU_VS_REFERENCE.levels,
                    "{term_count} terms GPU vs CPU: max diff {most} ({count} bytes; {})",
                    GPU_VS_REFERENCE.reason
                );
            }
        }
    }

    /// Fractional-scale parity (`1.0, 1.25, 1.5, 1.75, 2.0, 3.0`) between
    /// `wgpu` and `tiny-skia` for linear, radial, and conic gradients placed
    /// at non-zero integer and fractional logical origins.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn fractional_scale_gradients_match_between_wgpu_and_tiny_skia() {
        use iced::widget::container;
        use iced::{Padding, Point};

        let red = Color::from_rgb8(210, 20, 30);
        let blue = Color::from_rgb8(20, 40, 220);
        let green = Color::from_rgb8(20, 170, 60);
        let kinds = [
            ("linear", Gradient::linear(Side::Right).stop(red).stop(blue)),
            (
                "radial",
                Gradient::radial(RadialShape::circle(CircleSize::Extent(
                    Extent::FarthestCorner,
                )))
                .stop(red)
                .stop(blue),
            ),
            (
                "conic",
                Gradient::conic(Degrees(0.0), Position::center())
                    .stop(red)
                    .stop(green)
                    .stop(blue),
            ),
        ];

        let mut gpu = headless_wgpu();
        let storage = space::Space::of(&gpu);
        for sf in [1.0_f32, 1.25, 1.5, 1.75, 2.0, 3.0] {
            let phys = Size::new(120_u32, 96_u32);
            let logical = Size::new(phys.width as f32 / sf, phys.height as f32 / sf);
            // Non-zero device origin (13, 5) and odd size (31, 23): hits
            // fractional truncation at 1.25, 1.5, 1.75, and 3.0 without exact bounds.
            let ox = 13.0 / sf;
            let oy = 5.0 / sf;
            let w = 31.0 / sf;
            let h = 23.0 / sf;
            for (name, grad) in &kinds {
                let padding = Padding::new(0.0).left(ox).top(oy);
                let gpu_el: El<'static> =
                    container(gradient(grad.clone()).dither(false).width(w).height(h))
                        .padding(padding)
                        .into();
                let gpu_shot = shot(&mut gpu, gpu_el, logical, sf, Color::WHITE);

                let cpu_shot = if matches!(storage, space::Space::Linear) {
                    let cpu_el: CpuEl<'static> =
                        container(gradient(grad.clone()).dither(false).width(w).height(h))
                            .padding(padding)
                            .into();
                    cpu_shot(cpu_el, logical, sf, Color::WHITE)
                } else {
                    let mut cpu = headless_tiny_skia();
                    let cpu_el: El<'static> =
                        container(gradient(grad.clone()).dither(false).width(w).height(h))
                            .padding(padding)
                            .into();
                    shot(&mut cpu, cpu_el, logical, sf, Color::WHITE)
                };
                let (most, count) = worst(&cpu_shot, &gpu_shot);
                assert!(
                    most <= GPU_VS_CPU_EDGE_LEVELS,
                    "{name} @{sf} at {:?}: wgpu vs tiny-skia max diff {most} ({count} bytes)",
                    Point::new(ox, oy)
                );
                // Also verify both backends land on the exact same device-pixel bbox.
                let gpu_bbox = non_white_bbox(&gpu_shot, phys.width, phys.height)
                    .expect("wgpu gradient must draw");
                let cpu_bbox = non_white_bbox(&cpu_shot, phys.width, phys.height)
                    .expect("tiny-skia gradient must draw");
                assert_eq!(
                    gpu_bbox, cpu_bbox,
                    "{name} @{sf}: wgpu bbox {gpu_bbox:?} != tiny-skia bbox {cpu_bbox:?}"
                );
            }
        }
    }
}

fn assert_repeating_large_period_gradient_stays_opaque_near_seam(renderer: &mut Renderer) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let grad = Gradient::linear(Side::Right)
        .stop_at(red, LineOffset::px(52.0))
        .stop_at(green, LineOffset::px(56.0))
        .stop_at(blue, LineOffset::px(60.0))
        .stop_at(blue, LineOffset::px(52.0 + 1e8))
        .with_repeating(true);

    for width in [96_usize, 128_usize] {
        let size = Size::new(width as f32, 4.0);
        let el: El<'static> = gradient(grad.clone())
            .dither(false)
            .width(width as f32)
            .height(4)
            .into();
        let pixels = shot(renderer, el, size, 1.0, Color::WHITE);
        for y in 0..4_usize {
            for x in 0..width {
                let idx = (y * width + x) * 4;
                let px = [
                    pixels[idx],
                    pixels[idx + 1],
                    pixels[idx + 2],
                    pixels[idx + 3],
                ];
                assert_eq!(
                    px[3], 255,
                    "width={width} ({x}, {y}) must be fully opaque: {px:?}"
                );
                if !(52..60).contains(&x) {
                    assert!(
                        [0, 0, 255]
                            .iter()
                            .zip(px)
                            .all(|(want, got)| GPU_VS_REFERENCE.holds(*want, got)),
                        "width={width} ({x}, {y}) expected solid opaque blue, got {px:?} ({})",
                        GPU_VS_REFERENCE.reason
                    );
                } else if x < 56 {
                    assert!(
                        GPU_VS_REFERENCE.holds(px[2], 0),
                        "width={width} ({x}, {y}) expected red->green transition, got {px:?} ({})",
                        GPU_VS_REFERENCE.reason
                    );
                } else {
                    assert!(
                        GPU_VS_REFERENCE.holds(px[0], 0),
                        "width={width} ({x}, {y}) expected green->blue transition, got {px:?} ({})",
                        GPU_VS_REFERENCE.reason
                    );
                }
            }
        }
    }

    // Seam-straddling (half-pixel shifted stops at 52.5, 56.5, 60.5) over white
    // must keep every pixel opaque with zero white bleed-through.
    let shifted = Gradient::linear(Side::Right)
        .stop_at(red, LineOffset::px(52.5))
        .stop_at(green, LineOffset::px(56.5))
        .stop_at(blue, LineOffset::px(60.5))
        .stop_at(blue, LineOffset::px(52.5 + 1e8))
        .with_repeating(true);
    let el_shifted: El<'static> = gradient(shifted).dither(false).width(96).height(4).into();
    let shifted_px = shot(
        renderer,
        el_shifted,
        Size::new(96.0, 4.0),
        1.0,
        Color::WHITE,
    );
    for y in 0..4_usize {
        for x in 0..96_usize {
            let idx = (y * 96 + x) * 4;
            let px = [
                shifted_px[idx],
                shifted_px[idx + 1],
                shifted_px[idx + 2],
                shifted_px[idx + 3],
            ];
            assert_eq!(px[3], 255, "shifted ({x}, {y}) alpha: {px:?}");
            // At the seam pixel x=52 ([52.0, 53.0]), half is blue and half is
            // the first 0.5px of the 4px red->green ramp (avg green = 1/32), so
            // green stays small (~8 in sRGB, ~50 in linear) — never white bleed.
            if x == 52 {
                assert!(
                    px[1] <= 60 && px[0] >= 100 && px[2] >= 100,
                    "seam-straddling pixel (52, {y}) must blend blue+red without white bleed: {px:?}"
                );
            }
        }
    }
}

#[test]
fn repeating_large_period_gradient_stays_opaque_near_seam_on_cpu() {
    assert_repeating_large_period_gradient_stays_opaque_near_seam(&mut headless_tiny_skia());
}

fn assert_opaque_gradient_with_extreme_leading_stop_stays_opaque(renderer: &mut Renderer) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let black = Color::BLACK;
    let mut grad = Gradient::linear(Side::Right).stop_at(black, LineOffset::px(-1e9));
    // Tightly spaced opaque stops across the right half (`x = 48..96`), so
    // each pixel spans > 8 segments and hits the prefix-sum path in `avg_clamped`.
    for i in 0..=480_u32 {
        let pos = 48.0 + f32::from(i as u16) * 0.1;
        let color = if i % 2 == 0 { black } else { red };
        grad = grad.stop_at(color, LineOffset::px(pos));
    }
    let size = Size::new(96.0, 4.0);
    let el: El<'static> = gradient(grad).dither(false).width(96).height(4).into();
    let pixels = shot(renderer, el, size, 1.0, Color::WHITE);
    for y in 0..4_usize {
        for x in 0..96_usize {
            let idx = (y * 96 + x) * 4;
            let px = [
                pixels[idx],
                pixels[idx + 1],
                pixels[idx + 2],
                pixels[idx + 3],
            ];
            assert!(
                GPU_VS_REFERENCE.holds(px[1], 0)
                    && GPU_VS_REFERENCE.holds(px[2], 0)
                    && px[3] == 255,
                "white background bled through opaque gradient at ({x}, {y}): {px:?} ({})",
                GPU_VS_REFERENCE.reason
            );
        }
    }
}

#[test]
fn opaque_gradient_with_extreme_leading_stop_stays_opaque_on_cpu() {
    assert_opaque_gradient_with_extreme_leading_stop_stays_opaque(&mut headless_tiny_skia());
}

fn assert_repeating_gradient_with_distant_negative_stop_matches_control(renderer: &mut Renderer) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let size = Size::new(96.0, 4.0);

    for with_blue_tail in [true, false] {
        let build = |lead: f32| {
            let g = Gradient::linear(Side::Right)
                .stop_at(blue, LineOffset::px(lead))
                .stop_at(red, LineOffset::px(36.0))
                .stop_at(green, LineOffset::px(40.0));
            let g = if with_blue_tail {
                g.stop_at(blue, LineOffset::px(44.0))
                    .stop_at(blue, LineOffset::px(48.0))
            } else {
                g
            };
            let el: El<'static> = gradient(g.with_repeating(true))
                .dither(false)
                .width(96)
                .height(4)
                .into();
            el
        };

        let far = shot(renderer, build(-99_999_952.0), size, 1.0, Color::WHITE);
        let control = shot(renderer, build(-99_952.0), size, 1.0, Color::WHITE);

        // Pixel x = 37 lies in the middle of the red@36 -> green@40 transition:
        // must be a warm red-green blend (neither corrupted blue nor pure green).
        let idx37 = (2 * 96 + 37) * 4;
        let px37 = [far[idx37], far[idx37 + 1], far[idx37 + 2], far[idx37 + 3]];
        assert!(
            px37[0] >= 120 && px37[1] >= 70 && px37[2] <= 5 && px37[3] == 255,
            "with_blue_tail={with_blue_tail}: pixel 37 corrupted, got {px37:?}"
        );

        let mut max_diff = 0_u8;
        let mut worst = (0_usize, 0_usize, [0_u8; 4], [0_u8; 4]);
        for y in 0..4_usize {
            for x in 0..96_usize {
                let idx = (y * 96 + x) * 4;
                let a = [far[idx], far[idx + 1], far[idx + 2], far[idx + 3]];
                let b = [
                    control[idx],
                    control[idx + 1],
                    control[idx + 2],
                    control[idx + 3],
                ];
                let diff = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                if diff > max_diff {
                    max_diff = diff;
                    worst = (x, y, a, b);
                }
            }
        }
        assert!(
            max_diff <= FAR_STOP.levels,
            "with_blue_tail={with_blue_tail}: distant negative stop differed from -99,952 control by {max_diff} ({}) at ({}, {}): far={:?} control={:?}",
            FAR_STOP.reason,
            worst.0,
            worst.1,
            worst.2,
            worst.3
        );
    }
}

#[test]
fn repeating_gradient_with_distant_negative_stop_matches_control_on_cpu() {
    assert_repeating_gradient_with_distant_negative_stop_matches_control(&mut headless_tiny_skia());
}

/// Builds an opaque `GradientMix` of `term_count` (> 8) distinct gradients:
/// terms `0..8` carry zero green and varying red/blue angles, while terms
/// `8..term_count` carry full green (`1.0`). Dropping terms `8..term_count`
/// would both zero out the green channel and darken/corrupt alpha to `8 / N`.
fn many_term_mix(term_count: usize) -> GradientMix {
    let mut terms = Vec::with_capacity(term_count);
    for i in 0..term_count {
        let g = if i < 8 {
            let k = i as f32 / 8.0;
            Gradient::linear(Degrees(15.0 * i as f32))
                .stop(Color::from_rgb(0.2 + 0.7 * k, 0.0, 1.0 - 0.8 * k))
                .stop(Color::from_rgb(0.9 - 0.6 * k, 0.0, 0.2 + 0.7 * k))
        } else {
            let j = (i - 8) as f32 / (term_count - 8).max(1) as f32;
            Gradient::linear(Degrees(20.0 * (i - 8) as f32 + 7.5))
                .stop(Color::from_rgb(0.0, 1.0, 0.1 + 0.7 * j))
                .stop(Color::from_rgb(0.0, 1.0, 0.9 - 0.7 * j))
        };
        terms.push((1.0_f32, g));
    }
    GradientMix::new(terms)
}

fn assert_many_term_mix_pixels(
    backend: &str,
    term_count: usize,
    over_black: &[u8],
    over_white: &[u8],
    storage: space::Space,
    tolerance: Tolerance,
) {
    assert_eq!(over_black.len(), over_white.len());
    let expected_green_weight = (term_count - 8) as f64 / term_count as f64;
    let expected_green = (storage.to_encoded(expected_green_weight) * 255.0).round() as u8;
    for (idx, (pb, pw)) in over_black
        .as_chunks::<4>()
        .0
        .iter()
        .zip(over_white.as_chunks::<4>().0)
        .enumerate()
    {
        assert_eq!(
            pb[3], 255,
            "{backend} {term_count}-term mix pixel {idx} lost opacity (un-renormalised truncation?): {pb:?}"
        );
        assert_eq!(
            pb, pw,
            "{backend} {term_count}-term mix pixel {idx} differed over black ({pb:?}) vs white ({pw:?})"
        );
        assert!(
            tolerance.holds(pb[1], expected_green),
            "{backend} {term_count}-term mix pixel {idx} green={} expected {expected_green} \
             (terms 8..{term_count} dropped?): {pb:?} ({})",
            pb[1],
            tolerance.reason
        );
    }
}

#[test]
fn gradient_mix_with_more_than_eight_terms_renders_all_terms_on_cpu() {
    let size = Size::new(64.0, 32.0);
    let mut cpu = headless_tiny_skia();
    for term_count in [12_usize, 16_usize] {
        let mix = many_term_mix(term_count);
        let el = || -> El<'static> {
            gradient(mix.clone())
                .dither(false)
                .width(size.width)
                .height(size.height)
                .into()
        };
        let over_black = shot(&mut cpu, el(), size, 1.0, Color::BLACK);
        let over_white = shot(&mut cpu, el(), size, 1.0, Color::WHITE);
        assert_many_term_mix_pixels(
            "tiny-skia",
            term_count,
            &over_black,
            &over_white,
            space::Space::Encoded,
            ROUNDING,
        );
    }
}

fn non_white_bbox(shot: &[u8], width: u32, height: u32) -> Option<[u32; 4]> {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0_u32;
    let mut max_y = 0_u32;
    for y in 0..height {
        for x in 0..width {
            let idx = (y as usize * width as usize + x as usize) * 4;
            if shot[idx] < 240 || shot[idx + 1] < 240 || shot[idx + 2] < 240 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    (min_x < max_x && min_y < max_y).then_some([min_x, min_y, max_x, max_y])
}

/// Regression test verifying `tiny-skia` linear, radial, and conic gradients
/// suffer zero 1px truncation drift across `[1.0, 1.25, 1.5, 1.75, 2.0, 3.0]`
/// for integer and fractional origins across `0..40`, odd and even sizes,
/// non-identity `Transformation`, and positive/negative `record_in_grid`.
#[test]
#[allow(clippy::too_many_lines)]
fn tiny_skia_fractional_scale_gradients_have_zero_pixel_drift() {
    use iced::{Point, Transformation};
    use iced_texture_cache::{
        Composite, FilterQuality, FrameTarget, GradientCache, GradientPaint, GradientRenderer,
        TextureCache, TextureRenderer,
    };

    let red = Color::from_rgb8(210, 20, 30);
    let blue = Color::from_rgb8(20, 40, 220);
    let green = Color::from_rgb8(20, 170, 60);
    let kinds = [
        ("linear", Gradient::linear(Side::Right).stop(red).stop(blue)),
        (
            "radial",
            Gradient::radial(RadialShape::circle(CircleSize::Extent(
                Extent::FarthestCorner,
            )))
            .stop(red)
            .stop(blue),
        ),
        (
            "conic",
            Gradient::conic(Degrees(0.0), Position::center())
                .stop(red)
                .stop(green)
                .stop(blue),
        ),
    ];
    let scales = [1.0_f32, 1.25, 1.5, 1.75, 2.0, 3.0];
    let sizes_dev: [(u32, u32); 3] = [(17, 13), (24, 18), (31, 21)];
    let mut cpu = headless_tiny_skia();

    for &sf in &scales {
        let phys = Size::new(140_u32, 140_u32);
        let target = FrameTarget::new(phys, sf).expect("frame target");

        // 1. Direct draws across device origins 0..40 (and fractional logical
        //    origins) with odd and even sizes for linear, radial, and conic.
        for (idx, ox_dev) in (0_u32..40).step_by(3).enumerate() {
            let oy_dev = (ox_dev * 5 + 1) % 39;
            let (dw, dh) = sizes_dev[idx % sizes_dev.len()];
            let (kind_name, grad) = &kinds[idx % kinds.len()];
            let bounds = Rectangle::new(
                Point::new(ox_dev as f32 / sf, oy_dev as f32 / sf),
                Size::new(dw as f32 / sf, dh as f32 / sf),
            );
            let paint = GradientPaint::new(grad.clone(), bounds).with_dither(false);
            let cache = GradientCache::default();
            cpu.begin_frame(target).expect("begin_frame");
            cpu.draw_gradient(&paint, &cache);
            let shot = cpu
                .screenshot_frame(target, Color::WHITE)
                .expect("screenshot");
            let bbox = non_white_bbox(&shot, phys.width, phys.height)
                .expect("gradient must draw visible pixels");
            assert_eq!(
                bbox,
                [ox_dev, oy_dev, ox_dev + dw, oy_dev + dh],
                "{kind_name} gradient drifted at sf={sf} origin=({ox_dev},{oy_dev}) size=({dw},{dh})"
            );
        }

        // Also check fractional logical origins (e.g. 13.5, 7.25) for all 3 kinds.
        let frac_bounds = Rectangle::new(Point::new(13.5, 7.25), Size::new(23.0, 17.0));
        let exp_x0 = (13.5_f64 * f64::from(sf)).floor() as u32;
        let exp_y0 = (7.25_f64 * f64::from(sf)).floor() as u32;
        let exp_x1 = ((13.5_f64 + 23.0) * f64::from(sf)).ceil() as u32;
        let exp_y1 = ((7.25_f64 + 17.0) * f64::from(sf)).ceil() as u32;
        for (kind_name, grad) in &kinds {
            let paint = GradientPaint::new(grad.clone(), frac_bounds).with_dither(false);
            let cache = GradientCache::default();
            cpu.begin_frame(target).expect("begin_frame");
            cpu.draw_gradient(&paint, &cache);
            let shot = cpu
                .screenshot_frame(target, Color::WHITE)
                .expect("screenshot");
            let bbox = non_white_bbox(&shot, phys.width, phys.height)
                .expect("fractional gradient must draw");
            assert_eq!(
                bbox,
                [exp_x0, exp_y0, exp_x1, exp_y1],
                "{kind_name} fractional-origin gradient drifted at sf={sf}"
            );
        }

        // 2. Non-identity `Transformation` (translate + scale).
        let ox = 13_u32;
        let oy = 5_u32;
        let dw = 25_u32;
        let dh = 19_u32;
        let transform = Transformation::translate(5.0 / sf, 3.0 / sf) * Transformation::scale(2.0);
        let local_rect = Rectangle::new(
            Point::new(
                (ox as f32 - 5.0) / (2.0 * sf),
                (oy as f32 - 3.0) / (2.0 * sf),
            ),
            Size::new(dw as f32 / (2.0 * sf), dh as f32 / (2.0 * sf)),
        );
        for (kind_name, grad) in &kinds {
            let paint = GradientPaint::new(grad.clone(), local_rect).with_dither(false);
            let cache = GradientCache::default();
            cpu.begin_frame(target).expect("begin_frame");
            cpu.with_transformation(transform, |r| {
                r.draw_gradient(&paint, &cache);
            });
            let shot = cpu
                .screenshot_frame(target, Color::WHITE)
                .expect("screenshot");
            let bbox = non_white_bbox(&shot, phys.width, phys.height)
                .expect("transformed gradient must draw");
            assert_eq!(
                bbox,
                [ox, oy, ox + dw, oy + dh],
                "transformed {kind_name} gradient drifted at sf={sf}"
            );
        }

        // 3. `record_in_grid` with positive and negative non-zero grids.
        let rec_ox = 20_u32;
        let rec_oy = 14_u32;
        let rec_rect = Rectangle::new(
            Point::new(rec_ox as f32 / sf, rec_oy as f32 / sf),
            Size::new(dw as f32 / sf, dh as f32 / sf),
        );
        for grid in [(7_i32, 3_i32), (-5_i32, -3_i32)] {
            let rec_size = Size::new(96_u32, 96_u32);
            let rec_target = FrameTarget::new(rec_size, sf).expect("rec target");
            let drawn_bounds = Rectangle::new(
                Point::ORIGIN,
                Size::new(rec_size.width as f32 / sf, rec_size.height as f32 / sf),
            );
            for (kind_name, grad) in &kinds {
                let paint = GradientPaint::new(grad.clone(), rec_rect).with_dither(false);
                let cache = GradientCache::default();
                let tex = TextureCache::new();
                let _ = cpu.record_in_grid(&tex, rec_size, sf, grid, |nested| {
                    nested.draw_gradient(&paint, &cache);
                });
                cpu.begin_frame(rec_target).expect("begin_frame");
                cpu.draw_cached(
                    &tex,
                    drawn_bounds,
                    drawn_bounds,
                    drawn_bounds,
                    Composite::new(FilterQuality::Bilinear),
                );
                let shot = cpu
                    .screenshot_frame(rec_target, Color::WHITE)
                    .expect("screenshot");
                let bbox = non_white_bbox(&shot, rec_size.width, rec_size.height)
                    .expect("record_in_grid gradient must draw");
                let expected = [
                    (rec_ox.cast_signed() - grid.0) as u32,
                    (rec_oy.cast_signed() - grid.1) as u32,
                    (rec_ox.cast_signed() + dw.cast_signed() - grid.0) as u32,
                    (rec_oy.cast_signed() + dh.cast_signed() - grid.1) as u32,
                ];
                assert_eq!(
                    bbox, expected,
                    "record_in_grid {kind_name} gradient drifted at sf={sf} grid={grid:?}"
                );
            }
        }
    }
}
