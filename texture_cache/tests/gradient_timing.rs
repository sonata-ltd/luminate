//! D17's measurement: what the gradient pass costs on the GPU, per frame,
//! for the paints whose period and turn decisions `gradient.wgsl` makes
//! (repeating lines and circles, conics), against a paint that makes none
//! (a plain linear) and a solid fill (the frame's fixed cost: the build,
//! the draw, the read-back). Wall time per frame, the read-back waited
//! for, after warm-up frames; printed, not asserted (a timing is no check).
//! Run on demand, one adapter at a time:
//! `cargo test -p iced_texture_cache --all-features --test gradient_timing
//! -- --ignored --nocapture`.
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
    iced_texture_cache::testing::gpu_permit::weighted(&[], 400, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
    })
    .expect("a GPU adapter is available")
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
                    .stop_at(red, LineOffset::amount(0.0))
                    .stop_at(blue, LineOffset::amount(7.0))
                    .with_repeating(true),
            ),
        ),
        (
            "repeating linear, minified 0.2 px",
            Some(
                Gradient::linear(Side::Right)
                    .stop_at(red, LineOffset::amount(0.0))
                    .stop_at(blue, LineOffset::amount(0.2))
                    .with_repeating(true),
            ),
        ),
        (
            "repeating radial, 14 px",
            Some(
                Gradient::radial(RadialShape::circle(CircleSize::Extent(
                    Extent::FarthestCorner,
                )))
                .stop_at(red, LineOffset::amount(0.0))
                .stop_at(blue, LineOffset::amount(7.0))
                .stop_at(red, LineOffset::amount(14.0))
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
                    .stop_at(Color::BLACK, LineOffset::amount(0.0))
                    .stop_at(Color::BLACK, LineOffset::amount(15.0))
                    .stop_at(Color::WHITE, LineOffset::amount(15.0))
                    .stop_at(Color::WHITE, LineOffset::amount(30.0))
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

#[test]
#[ignore = "a measurement (D17), run on demand"]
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
    // The gradient pass with a shader that computes nothing (a constant
    // colour, blended exactly as every gradient is): the pass's own cost —
    // the copy of the target, the exact blend — apart from the gradient's.
    let _reset = Reset;
    iced_texture_cache::testing::override_gradient_shader(Some(CONSTANT));
    let paint = Gradient::linear(Degrees(30.0))
        .stop(Color::from_rgb(1.0, 0.0, 0.0))
        .stop(Color::from_rgb(0.0, 0.0, 1.0));
    for _ in 0..WARM {
        let _ = frame(&mut renderer, root(Some(&paint)));
    }
    let mut times: Vec<Duration> = (0..TIMED)
        .map(|_| frame(&mut renderer, root(Some(&paint))))
        .collect();
    times.sort();
    println!(
        "timing the pass alone (a constant shader): median {:.2} ms",
        times[TIMED / 2].as_secs_f64() * 1e3
    );
}

/// Puts the gradient shader back when dropped.
struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        iced_texture_cache::testing::override_gradient_shader(None);
    }
}

/// A gradient shader that draws one colour (`gradient_pass_timing`).
const CONSTANT: &str = r"
struct Vertex {
    @builtin(position) position: vec4<f32>,
}
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> Vertex {
    let positions = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var out: Vertex;
    out.position = vec4(positions[index], 0.0, 1.0);
    return out;
}
@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {
    return vec4(0.25, 0.5, 0.75, 1.0);
}
";
