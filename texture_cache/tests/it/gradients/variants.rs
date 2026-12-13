//! Single static GPU gradient shader coverage across all 15 CSS Color 4
//! interpolation spaces, every field kind (linear, radial circle/ellipse,
//! zero-width, solid, conic), repeating and non-repeating, hints, rounded
//! corners, cross-fades, frozen snapshots, and far stops — verified against the
//! CPU reference (`GradientPaint::rasterize` in `Encoding::Linear` /
//! `Storage::Srgb`) on the real GPU adapter.
#![cfg(all(feature = "wgpu", feature = "tiny-skia"))]
#![allow(clippy::too_many_lines)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, Transformation, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::__internal::dither::Storage;
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, ColorSpace, Component, EllipseSize, Encoding, Extent, Gradient, GradientMix,
    HueMethod, Interpolation, LineOffset, MixTerm, PolarSpace, Position, RadialShape,
    RectangularSpace, Side, StopColor,
};
use iced_texture_cache::iced_animate::values::LengthPercentage as Lp;
use iced_texture_cache::{GradientCache, GradientPaint, GradientRenderer, Renderer, gradient};
use luminate_testkit::tolerance::{GPU_VS_REFERENCE, ROUNDING};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const GPU_MIB: &[(&str, u64)] = &[];

fn headless_wgpu() -> Renderer {
    luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
}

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

/// CPU reference renderer matching wgpu's active target format.
struct CpuLinearSrgb {
    width: usize,
    height: usize,
    scale: f32,
    pixels: Vec<[u8; 4]>,
    transforms: Vec<Transformation>,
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
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.pixels.into_iter().flatten().collect()
    }
}

/// Over white with dithering, a one-level alpha dither tie (254 against
/// 255) adds 1/255 in linear light, about 13 sRGB levels near black: such a
/// pixel is compared in linear light, within 2.5 levels.
const DITHER_TIE_LINEAR: f64 = 2.5 / 255.0;

/// `ramp.rs` and `gradient.wgsl` run the same arithmetic, so smooth interior
/// pixels match within [`GPU_VS_REFERENCE`] (2 levels). On a handful of
/// rounded-corner or sharp-stop pixels (e.g. an undithered 1-LSB alpha
/// rounding difference composited over white), GPU `f32` rounding can widen an
/// sRGB byte by up to this ceiling on at most `0.1% + 8` pixels.
const GPU_VS_CPU_EDGE_LEVELS: u8 = 8;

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
    fn start_layer(&mut self, _: Rectangle) {}
    fn end_layer(&mut self) {}
    fn start_transformation(&mut self, t: Transformation) {
        let cur = *self.transforms.last().unwrap_or(&Transformation::IDENTITY);
        self.transforms.push(cur * t);
    }
    fn end_transformation(&mut self) {
        let _ = self.transforms.pop();
    }
    fn fill_quad(&mut self, _: renderer::Quad, _: impl Into<iced::Background>) {}
    fn reset(&mut self, _: Rectangle) {}
    fn allocate_image(
        &mut self,
        _: &iced::advanced::image::Handle,
        _: impl FnOnce(Result<iced::advanced::image::Allocation, iced::advanced::image::Error>)
        + Send
        + 'static,
    ) {
    }
}

impl GradientRenderer for CpuLinearSrgb {
    fn gradient_encoding(&self) -> Encoding {
        gpu_encoding()
    }

    fn draw_gradient(&mut self, paint: &GradientPaint, _: &GradientCache) {
        let t = *self.transforms.last().unwrap_or(&Transformation::IDENTITY);
        let scale = self.scale * t.scale_factor();
        let tr = t.translation();
        let offset = [tr.x * self.scale, tr.y * self.scale];
        let clip = [
            0,
            0,
            i32::try_from(self.width).unwrap_or(i32::MAX),
            i32::try_from(self.height).unwrap_or(i32::MAX),
        ];
        paint.rasterize(
            scale,
            offset,
            clip,
            gpu_encoding(),
            gpu_storage(),
            |rect, tile| {
                let [l, top, r, b] = rect.map(|v| v as usize);
                let tw = r - l;
                for y in top..b {
                    for x in l..r {
                        let src = tile[(y - top) * tw + (x - l)];
                        let idx = y * self.width + x;
                        self.pixels[idx] = over_linear_srgb(src, self.pixels[idx]);
                    }
                }
            },
        );
    }
}

fn cpu_shot(mix: GradientMix, dither: bool, size: Size, scale: f32, background: Color) -> Vec<u8> {
    let mut renderer = CpuLinearSrgb::new(size, scale, background);
    let el: iced::Element<'_, (), iced::Theme, CpuLinearSrgb> = gradient(mix)
        .border_radius(13.5)
        .dither(dither)
        .width(96.5)
        .height(61.25)
        .into();
    let mut ui = UserInterface::build(el, size, user_interface::Cache::default(), &mut renderer);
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

fn gpu_shot(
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

fn stops(g: Gradient, repeating: bool) -> Gradient {
    let conic = matches!(
        g.shape(),
        iced_texture_cache::iced_animate::gradient::Shape::Conic { .. }
    );
    let lengths = |a: f32| {
        if repeating && conic {
            LineOffset::deg(a)
        } else if repeating {
            LineOffset::px(a)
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

fn cases() -> Vec<(String, GradientMix)> {
    let mut out = Vec::new();
    for (space, interpolation) in interpolations() {
        let g = stops(Gradient::linear(Degrees(30.0)), false).with_interpolation(interpolation);
        out.push((format!("linear in {space}"), GradientMix::single(g)));
    }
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
        "cross-fade: every kind, five spaces".to_owned(),
        GradientMix::new([
            (0.2, term(0, true, 0)),
            (0.2, term(3, false, 11)),
            (0.2, term(4, true, 12)),
            (0.2, term(5, false, 13)),
            (0.2, term(6, true, 5)),
        ]),
    ));
    let frozen = GradientMix::frozen([(0.5, term(0, false, 8)), (0.5, term(6, true, 14))]);
    let snapshot = frozen.terms()[0].1.clone();
    out.push(("a snapshot alone".to_owned(), frozen));
    out.push((
        "a snapshot and a live radial".to_owned(),
        GradientMix::with_terms([(0.4, snapshot), (0.6, MixTerm::Gradient(term(2, false, 7)))]),
    ));
    let far = |g: Gradient| {
        g.stop_at(Color::from_rgb(0.9, 0.2, 0.2), LineOffset::px(1e8))
            .stop_at(Color::from_rgb(0.2, 0.2, 0.9), LineOffset::px(1e8 + 7.0))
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
                .stop_at(Color::BLACK, LineOffset::deg(0.0))
                .stop_at(Color::BLACK, LineOffset::deg(15.0))
                .stop_at(Color::WHITE, LineOffset::deg(15.0))
                .stop_at(Color::WHITE, LineOffset::deg(30.0))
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

/// Every CSS Color 4 space, every shape, repeating/non-repeating, cross-fades,
/// snapshots, and far stops draw accurately through the single static GPU
/// shader and match the CPU linear-sRGB reference cleanly.
#[test]
#[ignore = "needs a GPU adapter"]
fn static_shader_covers_all_15_spaces_and_shapes_matching_cpu() {
    let size = Size::new(100.0, 64.0);
    let mut gpu = headless_wgpu();
    let mut failures = Vec::new();

    for (name, mix) in cases() {
        for scale in [1.0_f32, 1.5] {
            for dither in [false, true] {
                for background in [Color::BLACK, Color::WHITE] {
                    let got = gpu_shot(
                        &mut gpu,
                        element(mix.clone(), dither),
                        size,
                        scale,
                        background,
                    );
                    let want = cpu_shot(mix.clone(), dither, size, scale, background);
                    assert_eq!(got.len(), want.len());
                    let mut most = 0_u8;
                    let mut most_non_tie = 0_u8;
                    let mut over_two = 0_usize;
                    let total_pixels = got.len() / 4;
                    for (a, b) in got.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0) {
                        let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                        most = most.max(d);
                        // Over white with dithering, a 1-LSB alpha dither tie
                        // (e.g. 254 vs 255) adds 1/255 in linear light, which
                        // is ~13 sRGB steps near black even though both alpha
                        // and linear-light RGB are within 1.5/255.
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
                    // `ramp.rs` and `gradient.wgsl` run the same algorithm:
                    // interior pixels match within `GPU_VS_REFERENCE` (2
                    // levels). On rounded-corner or sharp-stop pixels (e.g. an
                    // undithered 1-LSB alpha rounding difference over white),
                    // allow at most 0.1% + 8 pixels past 2 levels and strictly
                    // cap every non-tie pixel at `GPU_VS_CPU_EDGE_LEVELS`.
                    let max_edge_outliers = total_pixels / 1000 + 8;
                    if most_non_tie > GPU_VS_CPU_EDGE_LEVELS || over_two > max_edge_outliers {
                        failures.push(format!(
                            "{name} @{scale} dither {dither} bg {}: {over_two}/{total_pixels} px past {} \
                             (max {most}, non-tie {most_non_tie}, ceiling {GPU_VS_CPU_EDGE_LEVELS})",
                            background.r, GPU_VS_REFERENCE.reason
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
