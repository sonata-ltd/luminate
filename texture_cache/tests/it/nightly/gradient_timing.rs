//! What the gradient pass costs on the GPU, per frame,
//! for the paints whose period and turn decisions `gradient.wgsl` makes
//! (repeating lines and circles, conics), against a paint that makes none
//! (a plain linear) and a solid fill (the frame's fixed cost: the build,
//! the draw, the read-back). Wall time per frame, the read-back waited
//! for, after warm-up frames; printed, not asserted (a timing is no check).
//! The nightly tier runs it; one adapter at a time by hand:
//! `cargo nextest run -p iced_texture_cache --all-features --run-ignored all
//! --no-capture -E 'test(/^nightly::gradient_timing::/)'`.
#![cfg(all(feature = "tiny-skia", feature = "wgpu"))]

use std::time::{Duration, Instant};

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, Extent, Gradient, LineOffset, Position, RadialShape, Side,
};
use iced_texture_cache::{Renderer, gradient};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(1600.0, 1200.0);
const WARM: usize = 3;
const TIMED: usize = 21;

fn headless_wgpu() -> Renderer {
    luminate_testkit::gpu::wgpu(400)
}

/// One frame of `root`, read back: its wall time.
fn frame(renderer: &mut Renderer, root: El<'_>) -> Duration {
    let start = Instant::now();
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, SIZE, user_interface::Cache::default(), renderer);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(
            iced::time::Instant::now(),
        ))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    renderer.reset(Rectangle::with_size(SIZE));
    ui.draw(
        renderer,
        &iced::Theme::Light,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let shot = renderer.screenshot(
        Size::new(SIZE.width as u32, SIZE.height as u32),
        1.0,
        Color::BLACK,
    );
    assert_eq!(shot.len(), (SIZE.width * SIZE.height * 4.0) as usize);
    start.elapsed()
}

fn paints() -> Vec<(&'static str, Option<Gradient>)> {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    vec![
        ("solid fill (fixed cost)", None),
        (
            "linear, no period",
            Some(Gradient::linear(Degrees(30.0)).stop(red).stop(blue)),
        ),
        (
            "repeating linear, 7 px",
            Some(
                Gradient::linear(Side::Right)
                    .stop_at(red, LineOffset::px(0.0))
                    .stop_at(blue, LineOffset::px(7.0))
                    .with_repeating(true),
            ),
        ),
        (
            "repeating linear, minified 0.2 px",
            Some(
                Gradient::linear(Side::Right)
                    .stop_at(red, LineOffset::px(0.0))
                    .stop_at(blue, LineOffset::px(0.2))
                    .with_repeating(true),
            ),
        ),
        (
            "repeating radial, 14 px",
            Some(
                Gradient::radial(RadialShape::circle(CircleSize::Extent(
                    Extent::FarthestCorner,
                )))
                .stop_at(red, LineOffset::px(0.0))
                .stop_at(blue, LineOffset::px(7.0))
                .stop_at(red, LineOffset::px(14.0))
                .with_repeating(true),
            ),
        ),
        (
            "conic",
            Some(
                Gradient::conic(Degrees(20.0), Position::center())
                    .stop(red)
                    .stop(Color::from_rgb(1.0, 1.0, 0.0))
                    .stop(blue),
            ),
        ),
        (
            "repeating conic, 30 deg",
            Some(
                Gradient::conic(Degrees(0.0), Position::center())
                    .stop_at(Color::BLACK, LineOffset::deg(0.0))
                    .stop_at(Color::BLACK, LineOffset::deg(15.0))
                    .stop_at(Color::WHITE, LineOffset::deg(15.0))
                    .stop_at(Color::WHITE, LineOffset::deg(30.0))
                    .with_repeating(true),
            ),
        ),
    ]
}

fn root(paint: Option<&Gradient>) -> El<'static> {
    match paint {
        Some(g) => gradient(g.clone())
            .width(SIZE.width)
            .height(SIZE.height)
            .into(),
        None => shape()
            .width(SIZE.width)
            .height(SIZE.height)
            .fill(Color::from_rgb(0.2, 0.4, 0.6))
            .into(),
    }
}

mod gpu {
    use super::*;

    #[test]
    #[ignore = "nightly: a measurement"]
    fn gradient_pass_timing() {
        let mut renderer = headless_wgpu();
        println!(
            "{} x {} px, {WARM} warm-up frames, {TIMED} timed",
            SIZE.width, SIZE.height
        );
        for (name, paint) in paints() {
            for _ in 0..WARM {
                let _ = frame(&mut renderer, root(paint.as_ref()));
            }
            let mut times: Vec<Duration> = (0..TIMED)
                .map(|_| frame(&mut renderer, root(paint.as_ref())))
                .collect();
            times.sort();
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            println!(
                "timing {name}: median {:.2} ms, min {:.2} ms, max {:.2} ms",
                ms(times[TIMED / 2]),
                ms(times[0]),
                ms(times[TIMED - 1])
            );
        }
    }

    /// GRAD-11's measurement: a cross-fade frozen into a snapshot of `n`
    /// gradients over a 600×120 box, drawn by each backend, against the same
    /// box filled solid. `frame` builds fresh widget state, so every frame
    /// rasterises the snapshot again on the CPU: the difference is the cost of
    /// one freeze. A retarget past `MAX_TERMS` freezes the oldest two or three
    /// terms; 256 is the most a snapshot holds. Printed, not asserted.
    #[test]
    #[ignore = "nightly: a measurement"]
    fn snapshot_freeze_timing() {
        use iced_texture_cache::iced_animate::gradient::GradientMix;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let median = |renderer: &mut Renderer, root: &dyn Fn() -> El<'static>| {
            let mut times: Vec<Duration> = (0..TIMED).map(|_| frame(renderer, root())).collect();
            times.sort();
            ms(times[TIMED / 2])
        };
        for (name, mut renderer) in [
            (
                "tiny-skia",
                iced_texture_cache::testing::headless_tiny_skia(),
            ),
            ("wgpu", headless_wgpu()),
        ] {
            let solid = median(&mut renderer, &|| {
                shape()
                    .width(600.0)
                    .height(120.0)
                    .fill(Color::from_rgb(0.2, 0.4, 0.6))
                    .into()
            });
            println!("{name}: a solid 600×120 fill, median {solid:.2} ms per frame");
            for n in [2, 3, 256] {
                let mix = GradientMix::frozen((0..n).map(|i| {
                    let k = i as f32 / n as f32;
                    let g = Gradient::linear(Degrees(360.0 * k))
                        .stop(Color::from_rgb(k, 0.2, 1.0 - k))
                        .stop(Color::from_rgb(1.0 - k, k, 0.5));
                    (1.0, g)
                }));
                let frozen = median(&mut renderer, &|| {
                    gradient(mix.clone()).width(600.0).height(120.0).into()
                });
                println!(
                    "{name}: a snapshot of {n} gradients, median {frozen:.2} ms per frame \
                     (a freeze: {:.2} ms)",
                    frozen - solid
                );
            }
        }
    }
}

/// GRAD-9's measurement: how many segments the overview's Gradients page
/// bakes (its four samples at 600×120 in oklab), and what resolving and
/// baking them costs once. Printed, not asserted.
#[test]
#[ignore = "nightly: a measurement"]
fn baked_ramp_sizes() {
    use iced_texture_cache::iced_animate::gradient::{
        ColorSpace, Component, Encoding, Interpolation, RectangularSpace, StopColor,
    };
    use iced_texture_cache::iced_animate::values::LengthPercentage;
    let blue = StopColor::new(
        ColorSpace::Oklch,
        [
            Component::Value(0.55),
            Component::Value(0.2),
            Component::Value(260.0),
        ],
        Component::Value(1.0),
    )
    .expect("finite");
    let oklab = Interpolation::Rectangular(RectangularSpace::Oklab);
    let samples = [
        (
            "linear with a hint",
            Gradient::linear(Degrees(90.0))
                .stop(Color::from_rgb8(255, 0, 17))
                .hint(LineOffset::fraction(0.5))
                .stop(blue)
                .with_interpolation(oklab),
        ),
        (
            "radial",
            Gradient::radial(
                RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                    Position::new(
                        LengthPercentage::fraction(0.3),
                        LengthPercentage::fraction(0.3),
                    ),
                ),
            )
            .stop(Color::from_rgb8(7, 255, 7))
            .stop(Color::from_rgba8(7, 255, 102, 0.4))
            .stop(Color::TRANSPARENT),
        ),
        (
            "conic",
            Gradient::conic(Degrees(0.0), Position::center())
                .stop(Color::from_rgb(1.0, 0.0, 0.0))
                .stop(blue)
                .stop(Color::from_rgb(1.0, 0.0, 0.0))
                .with_interpolation(oklab),
        ),
        (
            "stripes",
            Gradient::linear(Side::Right)
                .stop_between(
                    Color::from_rgb8(30, 30, 30),
                    LineOffset::px(0.0),
                    LineOffset::px(12.0),
                )
                .stop_between(
                    Color::from_rgb8(240, 200, 40),
                    LineOffset::px(12.0),
                    LineOffset::px(24.0),
                )
                .with_repeating(true),
        ),
    ];
    for (name, g) in samples {
        let start = Instant::now();
        let resolved = g.resolve(Size::new(600.0, 120.0)).expect("valid");
        let segments = resolved.baked_ramp(Encoding::Linear).segments.len();
        println!(
            "ramp {name}: {segments} segments, resolved and baked in {:.3} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
}
