//! The split gradient shader (2026-12-01: one pipeline per
//! `gradient::gpu::Variant`, the features its draw's terms use) against
//! the shader as it was before the split — one pipeline for every draw,
//! `gradient.wgsl` with every feature on after the long division
//! (`tests/data/divide_long.wgsl`) — on the same adapter: every paint here
//! draws the same bytes both ways, over black and over white, at 1× and
//! 1.5×, dithered and not. Every field kind and colour space, repeating
//! and not, cross-fades whose terms differ in both (the variants that take
//! the union), snapshots alone and in a mix, and paints far out where the
//! shader's guards matter.
//!
//! `every_feature_is_the_shader_before_the_split` (`gradient/gpu.rs`) pins
//! the text the reference is built from; this pins what the split does
//! with it on a GPU, whose compiler sees a different program in each
//! variant and could, in principle, round differently.
#![cfg(all(feature = "wgpu", feature = "tiny-skia"))]
#![allow(clippy::too_many_lines)]

use std::sync::OnceLock;
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, ColorSpace, Component, EllipseSize, Extent, Gradient, GradientMix, HueMethod,
    Interpolation, LineOffset, MixTerm, PolarSpace, Position, RadialShape, RectangularSpace, Side,
    StopColor,
};
use iced_texture_cache::iced_animate::values::LengthPercentage as Lp;
use iced_texture_cache::{Renderer, gradient, testing};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// The shader before the split: the long division as `divide`, then
/// `gradient.wgsl` with every feature on.
fn reference() -> &'static str {
    static TEXT: OnceLock<&'static str> = OnceLock::new();
    TEXT.get_or_init(|| {
        let divide = include_str!("data/divide_long.wgsl").replace("fn divide_long(", "fn divide(");
        Box::leak((divide + &testing::gradient_shader_whole()).into_boxed_str())
    })
}

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory: none.
const GPU_MIB: &[(&str, u64)] = &[];

fn headless_wgpu() -> Renderer {
    testing::gpu_permit::weighted(GPU_MIB, 160, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
    })
    .expect("a GPU adapter is available")
}

/// Draws `root` at `scale` and reads it back over `background` (twice: a
/// screenshot sets the scale the next frame draws at).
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
        shot = renderer.screenshot(physical, scale, background);
    }
    shot
}

fn colour(space: ColorSpace, c: [f32; 3], alpha: f32) -> StopColor {
    StopColor::new(space, c.map(Component::Value), Component::Value(alpha)).expect("a valid colour")
}

/// Every interpolation space (each decoder kind at least once).
fn interpolations() -> Vec<(&'static str, Interpolation)> {
    use RectangularSpace as R;
    let polar = |space, hue| Interpolation::Polar(space, hue);
    vec![
        ("srgb", Interpolation::Rectangular(R::Srgb)),
        ("srgb-linear", Interpolation::Rectangular(R::SrgbLinear)),
        ("display-p3", Interpolation::Rectangular(R::DisplayP3)),
        (
            "display-p3-linear",
            Interpolation::Rectangular(R::DisplayP3Linear),
        ),
        ("a98", Interpolation::Rectangular(R::A98Rgb)),
        ("prophoto", Interpolation::Rectangular(R::ProphotoRgb)),
        ("rec2020", Interpolation::Rectangular(R::Rec2020)),
        ("lab", Interpolation::Rectangular(R::Lab)),
        ("oklab", Interpolation::Rectangular(R::Oklab)),
        ("xyz-d50", Interpolation::Rectangular(R::XyzD50)),
        ("xyz-d65", Interpolation::Rectangular(R::XyzD65)),
        ("hsl", polar(PolarSpace::Hsl, HueMethod::Shorter)),
        ("hwb", polar(PolarSpace::Hwb, HueMethod::Longer)),
        ("lch", polar(PolarSpace::Lch, HueMethod::Increasing)),
        ("oklch", polar(PolarSpace::Oklch, HueMethod::Longer)),
    ]
}

/// The field kinds, each `repeating` or not, stops every `step` px.
fn fields(repeating: bool) -> Vec<(&'static str, Gradient)> {
    let ellipse = |rx: f32, ry: f32| {
        Gradient::radial(
            RadialShape::ellipse(EllipseSize::Radii(Lp::px(rx), Lp::px(ry)))
                .with_center(Position::new(Lp::fraction(0.45), Lp::fraction(0.55))),
        )
    };
    vec![
        ("linear", Gradient::linear(Degrees(30.0))),
        ("linear side", Gradient::linear(Side::Right)),
        (
            "radial circle",
            Gradient::radial(RadialShape::circle(CircleSize::Extent(
                Extent::FarthestCorner,
            ))),
        ),
        ("radial ellipse", ellipse(40.0, 13.0)),
        ("zero width", ellipse(0.0, 20.0)),
        ("zero height (solid)", ellipse(30.0, 0.0)),
        (
            "conic",
            Gradient::conic(
                Degrees(20.0),
                Position::new(Lp::fraction(0.4), Lp::fraction(0.55)),
            ),
        ),
    ]
    .into_iter()
    .map(|(name, g)| (name, g.with_repeating(repeating)))
    .collect()
}

/// Stops in `space`'s gamut and past it, opaque and translucent, a hint.
fn stops(g: Gradient, repeating: bool) -> Gradient {
    let lengths = |a: f32| {
        if repeating {
            LineOffset::amount(a)
        } else {
            LineOffset::fraction(a / 40.0)
        }
    };
    g.stop_at(
        colour(ColorSpace::Oklch, [0.7, 0.3, 140.0], 1.0),
        lengths(0.0),
    )
    .stop_at(Color::from_rgba(1.0, 0.2, 0.1, 0.6), lengths(9.0))
    .hint(lengths(13.0))
    .stop_at(
        colour(ColorSpace::DisplayP3, [0.0, 0.9, 1.0], 1.0),
        lengths(21.0),
    )
    .stop_at(Color::from_rgb(0.1, 0.1, 0.4), lengths(21.0))
    .stop_at(
        colour(ColorSpace::Lab, [80.0, -60.0, 90.0], 0.9),
        lengths(40.0),
    )
}

/// The paints compared: a name and a mix.
fn cases() -> Vec<(String, GradientMix)> {
    let mut out = Vec::new();
    // Every space over a linear gradient.
    for (space, interpolation) in interpolations() {
        let g = stops(Gradient::linear(Degrees(30.0)), false).with_interpolation(interpolation);
        out.push((format!("linear in {space}"), GradientMix::single(g)));
    }
    // Every field kind, repeating and not, in oklab (the default) and in
    // hsl (a polar space with its own decoding).
    for repeating in [false, true] {
        for (kind, g) in fields(repeating) {
            for (space, interpolation) in [
                ("oklab", Interpolation::Rectangular(RectangularSpace::Oklab)),
                (
                    "hsl",
                    Interpolation::Polar(PolarSpace::Hsl, HueMethod::Shorter),
                ),
            ] {
                let g = stops(g.clone(), repeating).with_interpolation(interpolation);
                out.push((
                    format!(
                        "{kind} in {space}{}",
                        if repeating { ", repeating" } else { "" }
                    ),
                    GradientMix::single(g),
                ));
            }
        }
    }
    // Cross-fades whose terms differ in kind, period and space: the
    // variants that take the union.
    let term = |kind: usize, repeating: bool, space: usize| {
        let (_, g) = fields(repeating).swap_remove(kind);
        let (_, interpolation) = interpolations().swap_remove(space);
        stops(g, repeating).with_interpolation(interpolation)
    };
    out.push((
        "cross-fade: linear srgb, conic oklch".to_owned(),
        GradientMix::new([(0.3, term(0, false, 0)), (0.7, term(6, false, 14))]),
    ));
    out.push((
        "cross-fade: repeating radial, zero width, same space".to_owned(),
        GradientMix::new([(0.5, term(2, true, 8)), (0.5, term(4, false, 8))]),
    ));
    out.push((
        "cross-fade: every kind, five spaces".to_owned(),
        GradientMix::new([
            (0.2, term(0, true, 0)),
            (0.2, term(3, false, 11)),
            (0.2, term(4, true, 12)),
            (0.2, term(5, false, 13)),
            (0.2, term(6, true, 5)),
        ]),
    ));
    // Snapshots: alone, and with a live gradient.
    let frozen = GradientMix::frozen([(0.5, term(0, false, 8)), (0.5, term(6, true, 14))]);
    let snapshot = frozen.terms()[0].1.clone();
    out.push(("a snapshot alone".to_owned(), frozen));
    out.push((
        "a snapshot and a live radial".to_owned(),
        GradientMix::with_terms([(0.4, snapshot), (0.6, MixTerm::Gradient(term(2, false, 7)))]),
    ));
    // Far along the line and far from the centre: where `opaque`, the
    // exact division and the limits decide.
    let far = |g: Gradient| {
        g.stop_at(Color::from_rgb(0.9, 0.2, 0.2), LineOffset::amount(1e8))
            .stop_at(
                Color::from_rgb(0.2, 0.2, 0.9),
                LineOffset::amount(1e8 + 7.0),
            )
            .with_repeating(true)
    };
    out.push((
        "repeating radial, stops 1e8 out".to_owned(),
        GradientMix::single(far(Gradient::radial(RadialShape::circle(
            CircleSize::Extent(Extent::ClosestSide),
        )))),
    ));
    out.push((
        "repeating linear, stops 1e8 along".to_owned(),
        GradientMix::single(far(Gradient::linear(Degrees(45.0)))),
    ));
    out.push((
        "repeating conic, 15° stripes".to_owned(),
        GradientMix::single(
            Gradient::conic(Degrees(0.0), Position::center())
                .stop_at(Color::BLACK, LineOffset::amount(0.0))
                .stop_at(Color::BLACK, LineOffset::amount(15.0))
                .stop_at(Color::WHITE, LineOffset::amount(15.0))
                .stop_at(Color::WHITE, LineOffset::amount(30.0))
                .with_repeating(true),
        ),
    ));
    out
}

fn element(mix: GradientMix, dither: bool) -> El<'static> {
    gradient(mix)
        .border_radius(13.5)
        .dither(dither)
        .width(96.5)
        .height(61.25)
        .into()
}

/// A measurement, not a check (2026-12-01): how the CPU's raster of each
/// paint (`software.rs`'s bytes, blitted texel for pixel: the fallback a
/// draw takes when its segments do not fit the store, forced here with a
/// store of no vectors) differs from the shader's on this adapter — the
/// step a draw would show when a pipeline built in the background replaces
/// the CPU's raster. Prints, per paint, the bytes that differ and the
/// largest difference; asserts nothing.
#[test]
#[ignore = "a measurement: needs a GPU adapter"]
fn measure_the_cpu_raster_against_the_shader() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            testing::simulate_gradient_store_limit(None);
        }
    }
    let _reset = Reset;
    let size = Size::new(100.0, 64.0);
    let mut gpu = headless_wgpu();
    let (mut identical, mut total, mut worst) = (0, 0, 0_u8);
    for (name, mix) in cases() {
        for scale in [1.0, 1.5] {
            for dither in [false, true] {
                testing::simulate_gradient_store_limit(None);
                let shader = shot(
                    &mut gpu,
                    element(mix.clone(), dither),
                    size,
                    scale,
                    Color::BLACK,
                );
                testing::simulate_gradient_store_limit(Some(0));
                let cpu = shot(
                    &mut gpu,
                    element(mix.clone(), dither),
                    size,
                    scale,
                    Color::BLACK,
                );
                let bytes = shader.iter().zip(&cpu).filter(|(a, b)| a != b).count();
                let most = shader
                    .iter()
                    .zip(&cpu)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                total += 1;
                identical += usize::from(bytes == 0);
                worst = worst.max(most);
                eprintln!(
                    "cpu raster vs shader: {name} @{scale} dither {dither}: {bytes} of {} bytes differ, by at most {most}",
                    shader.len()
                );
            }
        }
    }
    testing::simulate_gradient_store_limit(None);
    eprintln!(
        "cpu raster vs shader: {identical} of {total} draws byte-identical; largest difference {worst}"
    );
}

/// D89's cost: each variant's first draw on a fresh renderer (headless:
/// its pipeline compiled synchronously, so this is the compile plus one
/// draw), against a second draw of the same paint. A measurement, not a
/// check (skipped by the gate's `--skip measure`); run with
/// `MESA_SHADER_CACHE_DISABLE=true` for the driver's cold compile.
#[test]
#[ignore = "a measurement: needs a GPU adapter"]
fn measure_pipeline_compile_times() {
    use RectangularSpace as R;
    let size = Size::new(40.0, 30.0);
    let hwb = Interpolation::Polar(PolarSpace::Hwb, HueMethod::Longer);
    let rgb = |r, g, b| Color::from_rgb(r, g, b);
    let paints: Vec<(&str, Gradient)> = vec![
        (
            "linear/srgb_curve",
            Gradient::linear(Side::Right)
                .stop(Color::BLACK)
                .stop(Color::WHITE)
                .with_interpolation(Interpolation::Rectangular(R::Srgb)),
        ),
        (
            "conic/srgb_curve",
            Gradient::conic(Degrees(10.0), Position::center())
                .stop(rgb(1.0, 0.0, 0.0))
                .stop(rgb(0.0, 0.0, 1.0)),
        ),
        (
            "conic+period/hwb",
            Gradient::conic(Degrees(10.0), Position::center())
                .stop_at(rgb(1.0, 0.0, 0.0), LineOffset::amount(0.0))
                .stop_at(rgb(0.0, 0.0, 1.0), LineOffset::amount(30.0))
                .with_repeating(true)
                .with_interpolation(hwb),
        ),
        (
            "radial+period/hwb",
            Gradient::radial(RadialShape::circle(CircleSize::Extent(
                Extent::FarthestCorner,
            )))
            .stop_at(rgb(1.0, 0.0, 0.0), LineOffset::amount(0.0))
            .stop_at(rgb(0.0, 0.0, 1.0), LineOffset::amount(7.0))
            .with_repeating(true)
            .with_interpolation(hwb),
        ),
    ];
    // Round 36's set (its `shaderprobe` compile times: linear/oklab 2.6 s,
    // radial/oklab 8.4 s, conic/oklch 14.2 s, conic+period/oklab 11.4 s,
    // radial+period/oklab 8.3 s on Intel ANV, cache off).
    let oklab = Interpolation::Rectangular(R::Oklab);
    let oklch = Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter);
    let two = |g: Gradient, i: Interpolation| {
        g.stop(rgb(1.0, 0.0, 0.0))
            .stop(rgb(0.0, 0.0, 1.0))
            .with_interpolation(i)
    };
    let circle = || {
        Gradient::radial(RadialShape::circle(CircleSize::Extent(
            Extent::FarthestCorner,
        )))
    };
    let paints = paints
        .into_iter()
        .chain([
            ("linear/oklab", two(Gradient::linear(Side::Right), oklab)),
            ("radial/oklab", two(circle(), oklab)),
            (
                "conic/oklch",
                two(Gradient::conic(Degrees(10.0), Position::center()), oklch),
            ),
            (
                "conic+period/oklab",
                two(Gradient::conic(Degrees(10.0), Position::center()), oklab).with_repeating(true),
            ),
            (
                "radial+period/oklab",
                two(circle(), oklab).with_repeating(true),
            ),
        ])
        .collect::<Vec<_>>();
    for (name, paint) in paints {
        let mut gpu = headless_wgpu();
        let mix = GradientMix::from(paint);
        let start = std::time::Instant::now();
        let _ = shot(
            &mut gpu,
            element(mix.clone(), true),
            size,
            1.0,
            Color::BLACK,
        );
        let first = start.elapsed();
        let start = std::time::Instant::now();
        let _ = shot(&mut gpu, element(mix, true), size, 1.0, Color::BLACK);
        // The pipeline's own compile (the driver's), apart from the first
        // draw's other work (the renderer's own pipelines, the CPU share).
        let built = testing::gradient_pipeline_builds();
        eprintln!(
            "compile: {name}: pipeline {:?}, first draw {first:?}, second {:?}",
            built.last(),
            start.elapsed(),
        );
    }
}

/// Every paint draws the same bytes through its variant's pipeline as
/// through the shader before the split, on this adapter.
#[test]
#[ignore = "needs a GPU adapter"]
fn every_variant_draws_as_the_shader_before_the_split() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            testing::override_gradient_shader(None);
        }
    }
    let _reset = Reset;
    let size = Size::new(100.0, 64.0);
    let mut gpu = headless_wgpu();
    let mut differ = Vec::new();
    let mut compared = 0_usize;
    let start = std::time::Instant::now();
    for (name, mix) in cases() {
        for scale in [1.0, 1.5] {
            for dither in [false, true] {
                for background in [Color::BLACK, Color::WHITE] {
                    testing::override_gradient_shader(None);
                    let split = shot(
                        &mut gpu,
                        element(mix.clone(), dither),
                        size,
                        scale,
                        background,
                    );
                    testing::override_gradient_shader(Some(reference()));
                    let whole = shot(
                        &mut gpu,
                        element(mix.clone(), dither),
                        size,
                        scale,
                        background,
                    );
                    compared += split.len();
                    let bytes = split.iter().zip(&whole).filter(|(a, b)| a != b).count();
                    if bytes > 0 || split.len() != whole.len() {
                        differ.push(format!(
                            "{name} @{scale} dither {dither} bg {}: {bytes} bytes differ",
                            background.r
                        ));
                    }
                }
            }
        }
    }
    testing::override_gradient_shader(None);
    let drawn = testing::gradient_variants_drawn();
    eprintln!(
        "{compared} bytes compared in {:?}; variants drawn: {drawn:?}",
        start.elapsed()
    );
    assert!(differ.is_empty(), "{}", differ.join("\n"));
    // The corpus reaches each kind, period, snapshots, single spaces and
    // unions, and the variant with every feature.
    for expected in [
        "linear/srgb_curve",
        "linear/hwb",
        "radial/oklab",
        "zero_width/hsl",
        "conic+period/oklab",
        "radial+period/oklab",
        "snapshot/none",
        "conic/any",
        "radial+zero_width+period/oklab",
        "radial+snapshot/lab",
        "radial+conic+zero_width+period/any",
    ] {
        assert!(
            drawn.iter().any(|v| v == expected),
            "{expected} not drawn: {drawn:?}"
        );
    }
}
