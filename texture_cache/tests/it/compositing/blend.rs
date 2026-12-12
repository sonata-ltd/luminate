//! CSS `mix-blend-mode` and `isolation` tests (CPU `tiny-skia` + shared
//! assertions reused by `compositing::gpu`).

use std::time::Duration;

use iced::widget::space;
use iced::{Color, Degrees, Size, Vector};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::shadow::{BoxShadow, TextShadow};
use iced_animate::transform::TransformList;
use iced_animate::transform::scene::TransformStyle;
use iced_animate::values::Length;
use iced_animate::{Curve, Motion, TimingFunction, key};
use iced_texture_cache::{
    BlendMode, Frosted, GenieShape, Isolation, Layer, Renderer, TextureCache, layer, stack,
};
use luminate_testkit::space::Space;
use luminate_testkit::tolerance::pixel;

use super::{
    RestoreForceSurfaceTiles, RestoreForceTiles, RestoreMaxTextureSize, Window, assert_pixel_near,
    at, expected_isolated_over_opaque, expected_rgba8, expected_rgba8_in, solid,
};

// ---------------------------------------------------------------------------
// 1. All 16 BlendModes vs W3C f64 reference (opaque, extreme, opacity 0.5,
//    and translucent backdrop inside an isolated group)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_all_16_blend_modes(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let cases: &[(&str, Color, Color, f32)] = &[
        (
            "midtones-opaque",
            Color::from_rgb(0.75, 0.35, 0.20),
            Color::from_rgb(0.25, 0.65, 0.85),
            1.0,
        ),
        (
            "extremes-dodge-burn-0-1",
            Color::from_rgb(0.0, 1.0, 0.20),
            Color::from_rgb(1.0, 0.0, 0.70),
            1.0,
        ),
        (
            "extremes-dodge-burn-1-0",
            Color::from_rgb(1.0, 0.0, 0.80),
            Color::from_rgb(0.0, 1.0, 0.30),
            1.0,
        ),
        (
            "midtones-opacity-half",
            Color::from_rgb(0.80, 0.25, 0.40),
            Color::from_rgb(0.20, 0.75, 0.60),
            0.5,
        ),
        (
            "translucent-fill-opacity",
            Color::from_rgb(0.30, 0.55, 0.80),
            Color::from_rgba(0.90, 0.40, 0.15, 0.60),
            0.5,
        ),
    ];

    let size = Size::new(40.0, 40.0);

    for &(case_name, bg, fg, opacity) in cases {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let space = Space::of(&win.renderer);
        for mode in BlendMode::ALL {
            let root = stack![
                solid(bg, 40.0, 40.0),
                at(
                    layer(solid(fg, 24.0, 24.0))
                        .mix_blend_mode(mode)
                        .opacity(opacity),
                    8.0,
                    8.0,
                ),
            ];
            let shot = win.frame(root);
            let got = pixel(&shot, 40, 20, 20);
            let want = expected_rgba8_in(mode, bg, fg, opacity, space);
            assert_pixel_near(got, want, 2, &format!("{backend} {case_name} {mode:?}"));
            // Outside the blended box must remain untouched background.
            let outside = pixel(&shot, 40, 2, 2);
            let bg_px = expected_rgba8(BlendMode::Normal, bg, Color::TRANSPARENT, 1.0);
            assert_pixel_near(
                outside,
                bg_px,
                1,
                &format!("{backend} {case_name} {mode:?} outside"),
            );
        }
    }

    // Translucent backdrop (a_b = 0.6) inside an isolated group over a white
    // window background, exercising the `(1 - a_b) * C_s + (1 - a_s) * C_b + a_b * a_s * B(c_b, c_s)`
    // Porter-Duff non-opaque backdrop formula for all 16 blend modes.
    {
        let outer_bg = Color::WHITE;
        let trans_bg = Color::from_rgba(0.25, 0.65, 0.85, 0.60);
        let fg = Color::from_rgba(0.85, 0.30, 0.20, 0.70);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let space = Space::of(&win.renderer);
        for mode in BlendMode::ALL {
            let root = stack![
                solid(outer_bg, 40.0, 40.0),
                layer(stack![
                    solid(trans_bg, 40.0, 40.0),
                    at(layer(solid(fg, 24.0, 24.0)).mix_blend_mode(mode), 8.0, 8.0,),
                ])
                .isolation(Isolation::Isolate),
            ];
            let shot = win.frame(root);
            let got = pixel(&shot, 40, 20, 20);

            // Compute expected result via the independent W3C oracle: first
            // composite `fg` onto translucent `trans_bg` inside the isolated
            // surface, then composite that surface onto opaque white in the
            // backend's native source-over space.
            let group = expected_isolated_over_opaque(mode, outer_bg, trans_bg, fg, space);
            assert_pixel_near(
                got,
                group,
                2,
                &format!("{backend} translucent-backdrop {mode:?}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. Hand-computed W3C Compositing 1 §9–10 golden edge-case vectors
// ---------------------------------------------------------------------------

/// Verifies explicit, hand-computed W3C Compositing and Blending Level 1
/// (§9 & §10) golden test vectors against BOTH the independent
/// [`super::reference`] oracle (exact equality) and the rendered pipeline
/// (within `<= 2/255`).
///
/// Covers:
/// - `Cb ∈ {0, 1}` and `Cs ∈ {0, 1}` endpoints across separable modes;
/// - `ColorDodge` `(Cb = 0, Cs = 1) -> 0` precedence and `(Cb > 0, Cs = 1) -> 1`;
/// - `ColorBurn` `(Cb = 1, Cs = 0) -> 1` precedence and `(Cb < 1, Cs = 0) -> 0`;
/// - `SoftLight` `D(Cb)` discontinuity boundary (`Cs <= 0.5`, `Cb <= 0.25`, and
///   `Cb > 0.25`, including low `Cb = 10/255` where polynomial `D(Cb)` diverges
///   from `sqrt(Cb)` by 14 levels);
/// - `ClipColor` out-of-gamut clamping for both `min(C) < 0` and `max(C) > 1`
///   across all four non-separable HSL modes (`Color`, `Luminosity`, `Hue`,
///   `Saturation`);
/// - partial alpha (`ab = 0.5, as = 0.5`) for both backdrop and source;
/// - `Space::Linear` (`wgpu` default) vs `Space::Encoded` (`tiny-skia` and
///   `wgpu` with `web-colors`) for `Normal` versus encoded-sRGB non-normal
///   modes.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_w3c_blend_golden_edge_cases(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(40.0, 40.0);
    let mut win = Window::new(make_renderer(), size, Color::BLACK);
    let space = Space::of(&win.renderer);

    // Opaque encoded-sRGB golden vectors (identical across Space::Encoded and
    // Space::Linear because non-normal W3C blend modes always blend in sRGB).
    let opaque_vectors: &[(&str, BlendMode, Color, Color, [u8; 4])] = &[
        // W3C §10.1.7 ColorDodge: Cb == 0 wins over Cs == 1; Cb > 0 with Cs == 1 -> 1;
        // midtone 0.2 / (1 - 0.6) = 0.5 -> 128.
        (
            "ColorDodge (Cb=0,Cs=1)->0, (Cb>0,Cs=1)->1, (0.2,0.6)->0.5",
            BlendMode::ColorDodge,
            Color::from_rgb(0.0, 0.2, 0.2),
            Color::from_rgb(1.0, 1.0, 0.6),
            [0, 255, 128, 255],
        ),
        (
            "ColorDodge Cs=0 preserves Cb",
            BlendMode::ColorDodge,
            Color::from_rgb(0.0, 0.4, 1.0),
            Color::from_rgb(0.0, 0.0, 0.0),
            [0, 102, 255, 255],
        ),
        // W3C §10.1.8 ColorBurn: Cb == 1 wins over Cs == 0; Cb < 1 with Cs == 0 -> 0;
        // midtone 1 - (1 - 0.6) / 0.8 = 0.5 -> 128.
        (
            "ColorBurn (Cb=1,Cs=0)->1, (Cb<1,Cs=0)->0, (0.6,0.8)->0.5",
            BlendMode::ColorBurn,
            Color::from_rgb(1.0, 0.8, 0.6),
            Color::from_rgb(0.0, 0.0, 0.8),
            [255, 0, 128, 255],
        ),
        (
            "ColorBurn Cs=1 preserves Cb",
            BlendMode::ColorBurn,
            Color::from_rgb(0.0, 0.4, 1.0),
            Color::from_rgb(1.0, 1.0, 1.0),
            [0, 102, 255, 255],
        ),
        // Endpoint extremes (Cb in {0, 1}, Cs in {0, 1}) across separable modes.
        (
            "Multiply endpoints (0,1,0.4) x (1,0,0.8)",
            BlendMode::Multiply,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [0, 0, 82, 255],
        ),
        (
            "Screen endpoints (0,1,0.4) + (1,0,0.8)",
            BlendMode::Screen,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [255, 255, 224, 255],
        ),
        (
            "Overlay endpoints (0,1,0.4) / (1,0,0.8)",
            BlendMode::Overlay,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [0, 255, 163, 255],
        ),
        (
            "HardLight endpoints (0,1,0.4) / (1,0,0.8)",
            BlendMode::HardLight,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [255, 0, 194, 255],
        ),
        (
            "Darken endpoints (0,1,0.4) / (1,0,0.8)",
            BlendMode::Darken,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [0, 0, 102, 255],
        ),
        (
            "Lighten endpoints (0,1,0.4) / (1,0,0.8)",
            BlendMode::Lighten,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [255, 255, 204, 255],
        ),
        (
            "Difference endpoints (0,1,0.4) / (1,0,0.8)",
            BlendMode::Difference,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [255, 255, 102, 255],
        ),
        (
            "Exclusion endpoints (0,1,0.4) / (1,0,0.8)",
            BlendMode::Exclusion,
            Color::from_rgb(0.0, 1.0, 0.4),
            Color::from_rgb(1.0, 0.0, 0.8),
            [255, 255, 143, 255],
        ),
        // W3C §10.1.10 SoftLight D(Cb) split:
        // - R: Cb=0.20 (<= 0.25), Cs=0.80 (> 0.5) => D=0.448, B=0.3488 -> 89
        // - G: Cb=0.60 (> 0.25),  Cs=0.80 (> 0.5) => D=sqrt(0.60), B=0.704758 -> 180
        // - B: Cb=10/255 (<= 0.25), Cs=1.0 (> 0.5) => D=0.139377 -> 36 (vs sqrt -> 50)
        (
            "SoftLight Cs>0.5 across D(Cb) split (Cb<=0.25 & Cb>0.25)",
            BlendMode::SoftLight,
            Color::from_rgb(0.20, 0.60, 10.0 / 255.0),
            Color::from_rgb(0.80, 0.80, 1.0),
            [89, 180, 36, 255],
        ),
        // SoftLight Cs <= 0.5 branch:
        // - R: 0.40 - 0.60 * 0.40 * 0.60 = 0.256 -> 65
        // - G: 0.20 - 1.00 * 0.20 * 0.80 = 0.040 -> 10
        // - B: 0.80 - 0.20 * 0.80 * 0.20 = 0.768 -> 196
        (
            "SoftLight Cs<=0.5 darkening branch",
            BlendMode::SoftLight,
            Color::from_rgb(0.40, 0.20, 0.80),
            Color::from_rgb(0.20, 0.0, 0.40),
            [65, 10, 196, 255],
        ),
        // W3C §10.2 ClipColor out-of-gamut clamping in all 4 HSL modes:
        // - Color underflow (min(C) < 0): Lum(bg)=0.2, fg=(1,1,0) Lum=0.89,
        //   d=-0.69 => C'=(0.31,0.31,-0.69) => ClipColor=(0.2247, 0.2247, 0) -> [57, 57, 0].
        (
            "Color ClipColor underflow min(C)<0",
            BlendMode::Color,
            Color::from_rgb(0.2, 0.2, 0.2),
            Color::from_rgb(1.0, 1.0, 0.0),
            [57, 57, 0, 255],
        ),
        // - Color overflow (max(C) > 1): Lum(bg)=0.8, fg=(0,0,1) Lum=0.11,
        //   d=+0.69 => C'=(0.69,0.69,1.69) => ClipColor=(0.7753, 0.7753, 1) -> [198, 198, 255].
        (
            "Color ClipColor overflow max(C)>1",
            BlendMode::Color,
            Color::from_rgb(0.8, 0.8, 0.8),
            Color::from_rgb(0.0, 0.0, 1.0),
            [198, 198, 255, 255],
        ),
        // - Luminosity underflow (min(C) < 0): bg=(1,0.8,0) Lum=0.772, fg Lum=0.2,
        //   d=-0.572 => C'=(0.428,0.228,-0.572) => ClipColor=(0.2591, 0.2073, 0) -> [66, 53, 0].
        (
            "Luminosity ClipColor underflow min(C)<0",
            BlendMode::Luminosity,
            Color::from_rgb(1.0, 0.8, 0.0),
            Color::from_rgb(0.2, 0.2, 0.2),
            [66, 53, 0, 255],
        ),
        // - Luminosity overflow (max(C) > 1): bg=(0,0,1) Lum=0.11, fg Lum=0.8,
        //   d=+0.69 => C'=(0.69,0.69,1.69) => ClipColor=(0.7753, 0.7753, 1) -> [198, 198, 255].
        (
            "Luminosity ClipColor overflow max(C)>1",
            BlendMode::Luminosity,
            Color::from_rgb(0.0, 0.0, 1.0),
            Color::from_rgb(0.8, 0.8, 0.8),
            [198, 198, 255, 255],
        ),
        // - Hue overflow (max(C) > 1) + SetSat: bg=(0.8,0.8,0.2) Sat=0.6 Lum=0.734,
        //   fg=(0,0.2,1) => SetSat=(0,0.12,0.6) Lum=0.1368 => C'=(0.5972,0.7172,1.1972)
        //   => ClipColor=(0.6554, 0.7244, 1) -> [167, 185, 255].
        (
            "Hue SetSat + ClipColor overflow max(C)>1",
            BlendMode::Hue,
            Color::from_rgb(0.8, 0.8, 0.2),
            Color::from_rgb(0.0, 0.2, 1.0),
            [167, 185, 255, 255],
        ),
        // - Saturation underflow (min(C) < 0) + SetSat: bg=(0.6,0.4,0.2) Lum=0.438,
        //   fg=(1,0,0) Sat=1 => SetSat=(1,0.5,0) Lum=0.595 => C'=(0.843,0.343,-0.157)
        //   => ClipColor=(0.7361, 0.3681, 0) -> [188, 94, 0].
        (
            "Saturation SetSat + ClipColor underflow min(C)<0",
            BlendMode::Saturation,
            Color::from_rgb(0.6, 0.4, 0.2),
            Color::from_rgb(1.0, 0.0, 0.0),
            [188, 94, 0, 255],
        ),
        // Non-Normal blend modes MUST blend in encoded sRGB even on default linear wgpu:
        // Screen(0.6, 0.6) = 0.84 -> 214 (linear light would yield 193, 21 levels off).
        (
            "Screen blends in encoded sRGB regardless of backend space",
            BlendMode::Screen,
            Color::from_rgb(0.6, 0.6, 0.6),
            Color::from_rgb(0.6, 0.6, 0.6),
            [214, 214, 214, 255],
        ),
        (
            "Multiply blends in encoded sRGB regardless of backend space",
            BlendMode::Multiply,
            Color::from_rgb(0.6, 0.4, 0.8),
            Color::from_rgb(0.6, 0.8, 0.4),
            [92, 82, 82, 255],
        ),
    ];

    for &(label, mode, bg, fg, golden) in opaque_vectors {
        let oracle = expected_rgba8_in(mode, bg, fg, 1.0, space);
        assert_eq!(
            oracle, golden,
            "{backend} oracle disagreed with hand-computed golden for {label}"
        );
        let shot = win.frame(stack![
            solid(bg, 40.0, 40.0),
            at(layer(solid(fg, 24.0, 24.0)).mix_blend_mode(mode), 8.0, 8.0,),
        ]);
        assert_pixel_near(
            pixel(&shot, 40, 20, 20),
            golden,
            2,
            &format!("{backend} golden {label}"),
        );
    }

    // BlendMode::Normal follows the backend's compositing space:
    // 50% green over opaque red -> [128, 128, 0, 255] in Space::Encoded
    // (tiny-skia & wgpu web-colors) vs [188, 188, 0, 255] in Space::Linear
    // (wgpu default: linear_to_srgb(0.5) * 255 = 187.52 -> 188).
    {
        let bg = Color::from_rgb(1.0, 0.0, 0.0);
        let fg = Color::from_rgba(0.0, 1.0, 0.0, 0.5);
        let golden = match space {
            Space::Linear => [188, 188, 0, 255],
            Space::Encoded => [128, 128, 0, 255],
        };
        assert_eq!(
            expected_rgba8_in(BlendMode::Normal, bg, fg, 1.0, space),
            golden,
            "{backend} oracle disagreed with hand-computed Normal ({space:?}) golden"
        );
        let shot = win.frame(stack![
            solid(bg, 40.0, 40.0),
            at(
                layer(solid(fg, 24.0, 24.0)).mix_blend_mode(BlendMode::Normal),
                8.0,
                8.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 40, 20, 20),
            golden,
            2,
            &format!("{backend} golden Normal follows compositing space ({space:?})"),
        );
    }

    // Partial alpha (ab = 0.5, as = 0.5) for BOTH backdrop and source inside
    // an isolated group over opaque black, exercising W3C §9.1:
    //   ao = 0.5 + 0.5 * 0.5 = 0.75
    //   co_premul = 0.25 * (cs + cb + B(cb, cs))
    //
    // Backdrop (0.8, 0.2, 0.4, 0.5), Source (0.2, 0.8, 0.6, 0.5):
    // - Multiply: B=(0.16,0.16,0.24) => co_premul=(0.29,0.29,0.31)
    //   -> Encoded over black: [74, 74, 79, 255]
    //   -> Linear over black:  [86, 86, 92, 255]
    // - Screen:   B=(0.84,0.84,0.76) => co_premul=(0.46,0.46,0.44)
    //   -> Encoded over black: [117, 117, 112, 255]
    //   -> Linear over black:  [137, 137, 131, 255]
    {
        let outer_bg = Color::BLACK;
        let trans_bg = Color::from_rgba(0.8, 0.2, 0.4, 0.5);
        let fg = Color::from_rgba(0.2, 0.8, 0.6, 0.5);
        let partial_cases = [
            (
                "partial-alpha (ab=0.5,as=0.5) Multiply",
                BlendMode::Multiply,
                [74, 74, 79, 255],
                [86, 86, 92, 255],
            ),
            (
                "partial-alpha (ab=0.5,as=0.5) Screen",
                BlendMode::Screen,
                [117, 117, 112, 255],
                [137, 137, 131, 255],
            ),
        ];
        for (label, mode, encoded_golden, linear_golden) in partial_cases {
            let golden = match space {
                Space::Linear => linear_golden,
                Space::Encoded => encoded_golden,
            };
            assert_eq!(
                expected_isolated_over_opaque(mode, outer_bg, trans_bg, fg, space),
                golden,
                "{backend} oracle disagreed with hand-computed {label} ({space:?})"
            );
            let shot = win.frame(stack![
                solid(outer_bg, 40.0, 40.0),
                layer(stack![
                    solid(trans_bg, 40.0, 40.0),
                    at(layer(solid(fg, 24.0, 24.0)).mix_blend_mode(mode), 8.0, 8.0,),
                ])
                .isolation(Isolation::Isolate),
            ]);
            assert_pixel_near(
                pixel(&shot, 40, 20, 20),
                golden,
                2,
                &format!("{backend} golden {label} ({space:?})"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Isolation::Auto vs Isolation::Isolate (nested, root-level, backdrop root)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_isolation_semantics(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(60.0, 60.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);

    // 2a. Nested: Parent Layer with Isolation::Auto vs Isolation::Isolate over
    //     a red Layer backdrop.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let auto_shot = win.frame(stack![
            layer(solid(red, 60.0, 60.0)),
            layer(at(
                layer(solid(blue, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                15.0,
                15.0,
            ))
            .isolation(Isolation::Auto),
        ]);
        assert_pixel_near(
            pixel(&auto_shot, 60, 30, 30),
            [255, 0, 255, 255],
            2,
            &format!("{backend} nested Isolation::Auto blends through parent"),
        );

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let iso_shot = win.frame(stack![
            layer(solid(red, 60.0, 60.0)),
            layer(at(
                layer(solid(blue, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                15.0,
                15.0,
            ))
            .isolation(Isolation::Isolate),
        ]);
        assert_pixel_near(
            pixel(&iso_shot, 60, 30, 30),
            [0, 0, 255, 255],
            2,
            &format!("{backend} nested Isolation::Isolate blocks blending with backdrop"),
        );
    }

    // 2b. Root-level Layer::isolation(Isolation::Isolate) directly over a stock
    //     iced quad (no enclosing Layer).
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let auto_shot = win.frame(stack![
            solid(red, 60.0, 60.0),
            layer(at(
                layer(solid(blue, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                15.0,
                15.0,
            ))
            .isolation(Isolation::Auto),
        ]);
        assert_pixel_near(
            pixel(&auto_shot, 60, 30, 30),
            [255, 0, 255, 255],
            2,
            &format!("{backend} root Isolation::Auto blends with stock iced quad"),
        );

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let iso_shot = win.frame(stack![
            solid(red, 60.0, 60.0),
            layer(at(
                layer(solid(blue, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                15.0,
                15.0,
            ))
            .isolation(Isolation::Isolate),
        ]);
        assert_pixel_near(
            pixel(&iso_shot, 60, 30, 30),
            [0, 0, 255, 255],
            2,
            &format!("{backend} root Isolation::Isolate isolates child from stock iced quad"),
        );
    }

    // 2c. Siblings inside an isolated parent still blend with each other, while
    //     staying isolated from the outer red background.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 60.0, 60.0),
            layer(stack![
                space().width(60.0).height(60.0),
                at(solid(green, 20.0, 40.0), 10.0, 10.0),
                at(
                    layer(solid(blue, 30.0, 40.0)).mix_blend_mode(BlendMode::Screen),
                    20.0,
                    10.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        assert_pixel_near(
            pixel(&shot, 60, 25, 30),
            [0, 255, 255, 255],
            2,
            &format!("{backend} isolated siblings blend with each other"),
        );
        assert_pixel_near(
            pixel(&shot, 60, 35, 30),
            [0, 0, 255, 255],
            2,
            &format!("{backend} isolated sibling does not blend with outer backdrop"),
        );
    }

    // 2d. `isolation: isolate` does NOT establish a Backdrop Root (Filter
    //     Effects 2 §3), so a descendant `Backdrop::root()` still sees the red
    //     background outside the isolated parent.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 60.0, 60.0),
            layer(at(
                layer(space().width(30.0).height(30.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                15.0,
                15.0,
            ))
            .isolation(Isolation::Isolate),
        ]);
        assert_pixel_near(
            pixel(&shot, 60, 30, 30),
            [0, 255, 255, 255],
            2,
            &format!("{backend} Isolation::Isolate does not block Backdrop::root()"),
        );
    }

    // 2e. Non-normal `mix-blend-mode` DOES establish a Backdrop Root, so a
    //     descendant `Backdrop::root()` sees only the parent's own surface
    //     (green), not the outer red background.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 60.0, 60.0),
            layer(stack![
                solid(green, 60.0, 60.0),
                at(
                    layer(space().width(30.0).height(30.0))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                    15.0,
                    15.0,
                ),
            ])
            .mix_blend_mode(BlendMode::Screen),
        ]);
        assert_pixel_near(
            pixel(&shot, 60, 30, 30),
            [255, 0, 255, 255],
            2,
            &format!("{backend} mix-blend-mode establishes Backdrop Root"),
        );
        assert_pixel_near(
            pixel(&shot, 60, 5, 5),
            [255, 255, 0, 255],
            2,
            &format!("{backend} mix-blend-mode parent outside child"),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Animated Anim<BlendMode> discrete switch at t = 0.5 (Motion::transition)
// ---------------------------------------------------------------------------

pub(super) fn assert_animated_blend_mode_discrete_switch(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(40.0, 40.0);
    let bg = Color::from_rgb(0.8, 0.3, 0.2);
    let fg = Color::from_rgb(0.3, 0.7, 0.9);
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

    let motion = Motion::new();
    let track = key!("blend-mode-test");
    let mut win = Window::new(make_renderer(), size, Color::BLACK);
    let t0 = win.now;

    // Seed the track at Multiply.
    iced_animate::testing::declare_at(&motion, Some(t0));
    let _ = win.frame_at(
        t0,
        motion.host(stack![
            solid(bg, 40.0, 40.0),
            layer(solid(fg, 40.0, 40.0)).mix_blend_mode(motion.transition(
                track,
                curve.clone(),
                BlendMode::Multiply,
            )),
        ]),
    );

    // Retarget to Screen at t0.
    iced_animate::testing::declare_at(&motion, Some(t0));
    let build = || {
        let mode = motion.transition(track, curve.clone(), BlendMode::Screen);
        motion.host(stack![
            solid(bg, 40.0, 40.0),
            layer(solid(fg, 40.0, 40.0)).mix_blend_mode(mode),
        ])
    };

    // At t = 25 ms (0.25 < 0.5): still Multiply.
    let before = win.frame_at(t0 + Duration::from_millis(25), build());
    let want_mul = expected_rgba8(BlendMode::Multiply, bg, fg, 1.0);
    assert_pixel_near(
        pixel(&before, 40, 20, 20),
        want_mul,
        2,
        &format!("{backend} animated BlendMode at t=0.25 stays Multiply"),
    );

    // At t = 55 ms (0.55 >= 0.5): discretely switched to Screen.
    let after = win.frame_at(t0 + Duration::from_millis(55), build());
    let want_scr = expected_rgba8(BlendMode::Screen, bg, fg, 1.0);
    assert_pixel_near(
        pixel(&after, 40, 20, 20),
        want_scr,
        2,
        &format!("{backend} animated BlendMode at t=0.55 switches to Screen"),
    );

    iced_animate::testing::declare_at(&motion, None);
}

// ---------------------------------------------------------------------------
// 4. Interactions: border_radius, transform, box_shadow, text_shadow, filter,
//    backdrop_filter (same layer & above), genie, Preserve3d, tiled/chunked
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_blend_interactions(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);

    // 4a. `border_radius` + `mix_blend_mode`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            at(
                layer(solid(blue, 40.0, 40.0))
                    .border_radius(20.0)
                    .mix_blend_mode(BlendMode::Difference),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            [255, 0, 255, 255],
            2,
            &format!("{backend} border_radius + mix_blend_mode centre"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 21, 21),
            [255, 0, 0, 255],
            2,
            &format!("{backend} border_radius + mix_blend_mode clipped corner"),
        );
    }

    // 4b. 2D `transform` + `mix_blend_mode`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            at(
                layer(solid(blue, 30.0, 30.0))
                    .transform(
                        TransformList::new()
                            .translate(Length::px(20.0), Length::px(10.0))
                            .rotate(Degrees(45.0)),
                    )
                    .mix_blend_mode(BlendMode::Difference),
                10.0,
                10.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 45, 35),
            [255, 0, 255, 255],
            2,
            &format!("{backend} transform + mix_blend_mode transformed centre"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 5, 5),
            [255, 0, 0, 255],
            2,
            &format!("{backend} transform + mix_blend_mode outside"),
        );
    }

    // 4c. `box_shadow` + `mix_blend_mode`
    {
        let bg = Color::from_rgb(0.8, 0.2, 0.2);
        let shadow_colour = Color::from_rgb(0.0, 0.0, 1.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(green, 20.0, 20.0))
                    .box_shadow(BoxShadow::new(Vector::new(20.0, 0.0), shadow_colour))
                    .mix_blend_mode(BlendMode::Difference),
                10.0,
                30.0,
            ),
        ]);
        let want_shadow = expected_rgba8(BlendMode::Difference, bg, shadow_colour, 1.0);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            want_shadow,
            3,
            &format!("{backend} box_shadow blends with mix_blend_mode"),
        );
    }

    // 4d. `text_shadow` + `mix_blend_mode`: text shadow bakes into the layer
    //     group and blends WITH the layer against the backdrop!
    {
        let bg = Color::from_rgb(0.8, 0.2, 0.2);
        let shadow_colour = Color::from_rgb(0.0, 0.0, 1.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(green, 20.0, 20.0))
                    .text_shadow(TextShadow::new(Vector::new(22.0, 0.0), shadow_colour))
                    .mix_blend_mode(BlendMode::Difference),
                10.0,
                30.0,
            ),
        ]);
        let want_shadow = expected_rgba8(BlendMode::Difference, bg, shadow_colour, 1.0);
        assert_pixel_near(
            pixel(&shot, 80, 42, 40),
            want_shadow,
            3,
            &format!("{backend} text_shadow blends with mix_blend_mode"),
        );
    }

    // 4e. `filter` + `mix_blend_mode`
    {
        let bg = Color::from_rgb(0.5, 0.75, 1.0);
        let raw_fg = Color::from_rgb(0.2, 0.4, 0.8);
        let inverted_fg = Color::from_rgb(0.8, 0.6, 0.2);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(raw_fg, 40.0, 40.0))
                    .filter(Filter::Invert(1.0))
                    .mix_blend_mode(BlendMode::Multiply),
                20.0,
                20.0,
            ),
        ]);
        let want = expected_rgba8(BlendMode::Multiply, bg, inverted_fg, 1.0);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            want,
            2,
            &format!("{backend} filter + mix_blend_mode"),
        );
    }

    // 4f. `backdrop_filter` + `mix_blend_mode` on the SAME layer
    {
        let bg = Color::from_rgb(0.8, 0.4, 0.2);
        let inverted_bg = Color::from_rgb(0.2, 0.6, 0.8);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(space().width(40.0).height(40.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .mix_blend_mode(BlendMode::Screen),
                20.0,
                20.0,
            ),
        ]);
        let want = expected_rgba8(BlendMode::Screen, bg, inverted_bg, 1.0);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            want,
            2,
            &format!("{backend} backdrop_filter + mix_blend_mode on same layer"),
        );
    }

    // 4g. `backdrop_filter` ABOVE a blended layer
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            at(
                layer(solid(blue, 50.0, 50.0)).mix_blend_mode(BlendMode::Difference),
                15.0,
                15.0,
            ),
            at(
                layer(space().width(24.0).height(24.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                28.0,
                28.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            [0, 255, 0, 255],
            2,
            &format!("{backend} backdrop_filter above blended layer sees blended result"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 20, 20),
            [255, 0, 255, 255],
            2,
            &format!("{backend} blended layer around upper backdrop_filter"),
        );
    }

    // 4h. `genie` + `mix_blend_mode`: warped interior blends via Difference
    //     (red ^ blue = magenta), outside the collapsed genie stays pure red.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            layer(solid(blue, 80.0, 80.0))
                .genie(0.5, GenieShape::default())
                .mix_blend_mode(BlendMode::Difference),
        ]);
        // Near the default anchor corner (top-left) inside the collapsed shape:
        assert_pixel_near(
            pixel(&shot, 80, 12, 12),
            [255, 0, 255, 255],
            3,
            &format!("{backend} genie + mix_blend_mode inside collapsed shape"),
        );
        // Far bottom-right corner is outside the collapsed genie -> untouched red.
        assert_pixel_near(
            pixel(&shot, 80, 76, 76),
            [255, 0, 0, 255],
            2,
            &format!("{backend} genie + mix_blend_mode outside collapsed shape"),
        );
    }

    // 4i. `Preserve3d` + 3D child with `mix_blend_mode`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            layer(at(
                layer(solid(blue, 40.0, 40.0))
                    .transform(TransformList::new().rotate_y(Degrees(20.0)))
                    .mix_blend_mode(BlendMode::Difference),
                20.0,
                20.0,
            ))
            .perspective(400.0)
            .transform_style(TransformStyle::Preserve3d),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            [255, 0, 255, 255],
            2,
            &format!("{backend} 3D child with mix_blend_mode"),
        );
    }

    // 4j. `Preserve3d` flattening under `isolation: Isolate` AND non-normal `mix_blend_mode`
    {
        let make_scene = |iso: Isolation, blend: BlendMode| {
            layer(stack![
                layer(at(
                    layer(solid(blue, 40.0, 40.0))
                        .transform(TransformList::new().translate_z(Length::px(80.0))),
                    20.0,
                    20.0,
                ))
                .transform_style(TransformStyle::Preserve3d)
                .isolation(iso)
                .mix_blend_mode(blend),
                at(layer(solid(green, 40.0, 40.0)), 20.0, 20.0),
            ])
            .perspective(400.0)
            .transform_style(TransformStyle::Preserve3d)
        };

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let preserved = win.frame(make_scene(Isolation::Auto, BlendMode::Normal));
        assert_pixel_near(
            pixel(&preserved, 80, 40, 40),
            [0, 0, 255, 255],
            2,
            &format!("{backend} Preserve3d without isolation keeps 3D depth order"),
        );

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let flattened_iso = win.frame(make_scene(Isolation::Isolate, BlendMode::Normal));
        assert_pixel_near(
            pixel(&flattened_iso, 80, 40, 40),
            [0, 255, 0, 255],
            2,
            &format!("{backend} isolation: Isolate flattens Preserve3d"),
        );

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let flattened_blend = win.frame(make_scene(Isolation::Auto, BlendMode::Screen));
        assert_pixel_near(
            pixel(&flattened_blend, 80, 40, 40),
            [0, 255, 0, 255],
            2,
            &format!("{backend} non-normal mix_blend_mode flattens Preserve3d"),
        );
    }

    // 4k. Tiled/chunked blended layer (`force_tiles(true)` + small `max_texture_size`):
    //     seam-free parity with non-tiled render!
    {
        let tile_win = Size::new(160.0, 160.0);
        let bg = Color::from_rgb(0.75, 0.35, 0.20);
        let fg = Color::from_rgb(0.25, 0.65, 0.85);
        let scene = || {
            stack![
                solid(bg, 160.0, 160.0),
                at(
                    layer(solid(fg, 128.0, 128.0))
                        .mix_blend_mode(BlendMode::Overlay)
                        .opacity(0.8),
                    16.0,
                    16.0,
                ),
            ]
        };

        let unchunked = {
            let _t = RestoreForceTiles::set(false);
            let _m = RestoreMaxTextureSize::set(None);
            let mut win = Window::new(make_renderer(), tile_win, Color::BLACK);
            win.frame(scene())
        };
        let chunked = {
            let _t = RestoreForceTiles::set(true);
            let _m = RestoreMaxTextureSize::set(Some(64));
            let mut win = Window::new(make_renderer(), tile_win, Color::BLACK);
            win.frame(scene())
        };

        let max_diff = unchunked
            .iter()
            .zip(&chunked)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "{backend} tiled/chunked blended layer diverged from unchunked by {max_diff} levels"
        );
        let want = expected_rgba8(BlendMode::Overlay, bg, fg, 0.8);
        // Check right across the 64px tile boundary (x=64, 65, 80).
        for &(x, y) in &[(40_u32, 40_u32), (64, 64), (65, 80), (120, 120)] {
            assert_pixel_near(
                pixel(&chunked, 160, x, y),
                want,
                2,
                &format!("{backend} tiled blended pixel ({x}, {y})"),
            );
        }
    }
}

/// Regression tests for B1: `isolation: Isolation::Isolate` isolates descendant
/// `mix-blend-mode` without acting as a CSS Backdrop Root (Filter Effects 2 §3).
#[allow(clippy::too_many_lines)]
pub(super) fn assert_isolation_with_blend_and_root_backdrop(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let yellow = Color::from_rgb(1.0, 1.0, 0.0);

    // Case 2: `isolation: Isolate` parent (transparent own content) over red
    // with sibling Child A (`mix_blend_mode: Multiply`, green) AND sibling
    // Child B (`backdrop_filter: Invert(1.0)`).
    {
        let size = Size::new(160.0, 100.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 160.0, 100.0),
            layer(stack![
                space().width(160.0).height(100.0),
                at(
                    layer(solid(green, 40.0, 40.0)).mix_blend_mode(BlendMode::Multiply),
                    10.0,
                    20.0,
                ),
                at(
                    layer(space().width(60.0).height(60.0))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                    80.0,
                    20.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        // Child A is isolated from red behind parent -> stays green, not black.
        assert_pixel_near(
            pixel(&shot, 160, 30, 40),
            [0, 255, 0, 255],
            2,
            &format!("{backend} B1 case 2: isolated Multiply sibling stays green"),
        );
        // Child B reads red through non-backdrop-root Isolate parent -> cyan.
        assert_pixel_near(
            pixel(&shot, 160, 110, 50),
            [0, 255, 255, 255],
            2,
            &format!("{backend} B1 case 2: Backdrop::root sibling reads red -> cyan"),
        );
    }

    // Case 3: `isolation: Isolate` parent with own opaque blue content on [0..60]
    // overlapping Child A (`Multiply`, yellow on [30..90]) AND Child B
    // (`backdrop_filter: Invert(1.0)` on [10..120, 50..110]) over red.
    {
        let size = Size::new(140.0, 120.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 140.0, 120.0),
            layer(stack![
                space().width(140.0).height(120.0),
                solid(blue, 60.0, 120.0),
                at(
                    layer(solid(yellow, 60.0, 100.0)).mix_blend_mode(BlendMode::Multiply),
                    30.0,
                    10.0,
                ),
                at(
                    layer(space().width(110.0).height(60.0))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                    10.0,
                    50.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        // Above Child B: [30..60] yellow * blue = black; [60..90] isolated yellow.
        assert_pixel_near(
            pixel(&shot, 140, 45, 25),
            [0, 0, 0, 255],
            2,
            &format!("{backend} B1 case 3: Child A multiplies against parent blue -> black"),
        );
        assert_pixel_near(
            pixel(&shot, 140, 75, 25),
            [255, 255, 0, 255],
            2,
            &format!("{backend} B1 case 3: Child A isolated from outer red -> yellow"),
        );
        // Inside Child B (`Invert(1.0)`):
        // - [10..30]: invert(blue) = yellow
        // - [30..60]: invert(black) = white
        // - [60..90]: invert(yellow) = blue
        // - [90..120]: invert(red behind parent) = cyan
        assert_pixel_near(
            pixel(&shot, 140, 20, 80),
            [255, 255, 0, 255],
            2,
            &format!("{backend} B1 case 3: Child B over parent blue -> yellow"),
        );
        assert_pixel_near(
            pixel(&shot, 140, 45, 80),
            [255, 255, 255, 255],
            2,
            &format!("{backend} B1 case 3: Child B over blue*yellow -> white"),
        );
        assert_pixel_near(
            pixel(&shot, 140, 75, 80),
            [0, 0, 255, 255],
            2,
            &format!("{backend} B1 case 3: Child B over isolated yellow -> blue"),
        );
        assert_pixel_near(
            pixel(&shot, 140, 105, 80),
            [0, 255, 255, 255],
            2,
            &format!("{backend} B1 case 3: Child B over outer red -> cyan"),
        );
    }

    // Case 4a: single child C inside `isolation: Isolate` (transparent parent)
    // with BOTH `backdrop_filter(Invert(1.0))` AND `mix_blend_mode(Multiply)`.
    {
        let size = Size::new(100.0, 100.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            layer(stack![
                space().width(100.0).height(100.0),
                at(
                    layer(space().width(60.0).height(60.0))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                        .mix_blend_mode(BlendMode::Multiply),
                    20.0,
                    20.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        // F = invert(red) = cyan; blended Multiply against isolated transparent -> cyan.
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            [0, 255, 255, 255],
            2,
            &format!("{backend} B1 case 4a: single child backdrop+Multiply inside Isolate -> cyan"),
        );
    }

    // Case 4b: single child C inside `isolation: Isolate` with parent own blue
    // on [0..60] and transparent on [60..120], where C has BOTH
    // `backdrop_filter(Invert(1.0))` AND `mix_blend_mode(Screen)`.
    {
        let size = Size::new(120.0, 100.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 120.0, 100.0),
            layer(stack![
                space().width(120.0).height(100.0),
                solid(blue, 60.0, 100.0),
                at(
                    layer(space().width(80.0).height(60.0))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                        .mix_blend_mode(BlendMode::Screen),
                    20.0,
                    20.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        // Left half [20..60]: B=blue -> F=yellow -> Screen(blue, yellow) = white.
        assert_pixel_near(
            pixel(&shot, 120, 40, 50),
            [255, 255, 255, 255],
            2,
            &format!("{backend} B1 case 4b: C over parent blue with Screen -> white"),
        );
        // Right half [60..100]: B=red -> F=cyan -> Screen(transparent, cyan) = cyan.
        assert_pixel_near(
            pixel(&shot, 120, 80, 50),
            [0, 255, 255, 255],
            2,
            &format!("{backend} B1 case 4b: C over outer red isolated Screen -> cyan"),
        );
    }

    // Nested `isolation: Isolate` inside `isolation: Isolate`:
    // Outer Isolate has own opaque blue on [0..80] + blended yellow Multiply on [0..40];
    // Inner Isolate (transparent) has green Multiply on [40..80] (isolated from outer blue!)
    // + Backdrop::root Invert(1.0) on [60..120] (sees outer blue on [60..80] and outer red on [80..120]!).
    {
        let size = Size::new(140.0, 100.0);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 140.0, 100.0),
            layer(stack![
                space().width(140.0).height(100.0),
                solid(blue, 80.0, 100.0),
                at(
                    layer(solid(yellow, 30.0, 80.0)).mix_blend_mode(BlendMode::Multiply),
                    5.0,
                    10.0,
                ),
                layer(stack![
                    space().width(140.0).height(100.0),
                    at(
                        layer(solid(green, 30.0, 40.0)).mix_blend_mode(BlendMode::Multiply),
                        40.0,
                        10.0,
                    ),
                    at(
                        layer(space().width(60.0).height(40.0))
                            .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                        60.0,
                        50.0,
                    ),
                ])
                .isolation(Isolation::Isolate),
            ])
            .isolation(Isolation::Isolate),
        ]);
        // Outer Multiply (yellow * blue) -> black.
        assert_pixel_near(
            pixel(&shot, 140, 20, 50),
            [0, 0, 0, 255],
            2,
            &format!("{backend} B1 nested: outer yellow*blue -> black"),
        );
        // Inner Multiply green over outer blue is isolated from outer blue -> green!
        assert_pixel_near(
            pixel(&shot, 140, 55, 30),
            [0, 255, 0, 255],
            2,
            &format!("{backend} B1 nested: inner green isolated from outer blue -> green"),
        );
        // Inner Backdrop::root over outer blue -> yellow; over outer red -> cyan.
        assert_pixel_near(
            pixel(&shot, 140, 70, 70),
            [255, 255, 0, 255],
            2,
            &format!("{backend} B1 nested: inner Backdrop::root reads outer blue -> yellow"),
        );
        assert_pixel_near(
            pixel(&shot, 140, 100, 70),
            [0, 255, 255, 255],
            2,
            &format!("{backend} B1 nested: inner Backdrop::root reads outer red -> cyan"),
        );
    }
}

/// Regression tests for B2: blended grouped layers with overflowing members
/// produce multi-rect `Cut`s whose internal boundaries must render with zero
/// seam under subpixel translation and rotation while keeping outer edges AA.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_blended_overflow_cut_no_seam(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let white = Color::from_rgb(1.0, 1.0, 1.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let size = Size::new(220.0, 220.0);

    for (mode, bg, want, label) in [
        (BlendMode::Multiply, white, [255_u8, 0, 0, 255], "Multiply"),
        (
            BlendMode::Difference,
            blue,
            [255_u8, 0, 255, 255],
            "Difference",
        ),
    ] {
        // Subcase A: subpixel translation (0.0, 0.5).
        {
            let mut win = Window::new(make_renderer(), size, Color::BLACK);
            let shot = win.frame(stack![
                solid(bg, 220.0, 220.0),
                at(
                    layer(stack![
                        solid(red, 100.0, 100.0),
                        layer(solid(red, 100.0, 100.0)).translate(Vector::new(50.0, 50.0)),
                    ])
                    .filter_quality(iced_texture_cache::FilterQuality::Bilinear)
                    .mix_blend_mode(mode)
                    .translate(Vector::new(0.0, 0.5)),
                    30.0,
                    30.0,
                ),
            ]);

            // Every interior pixel across the entire painted union
            // ([32..128, 32..128] U [82..178, 82..178]) — including the padded
            // Cut boundaries at y=78, y=132, x=78, x=132 — must have 0 seam error.
            for y in 32..128_u32 {
                for x in 32..128_u32 {
                    assert_pixel_near(
                        pixel(&shot, 220, x, y),
                        want,
                        1,
                        &format!("{backend} B2 {label} subpixel parent interior seam at ({x},{y})"),
                    );
                }
            }
            for y in 82..178_u32 {
                for x in 82..178_u32 {
                    assert_pixel_near(
                        pixel(&shot, 220, x, y),
                        want,
                        1,
                        &format!("{backend} B2 {label} subpixel child interior seam at ({x},{y})"),
                    );
                }
            }
            // Outer edge [100..150] at y_local = 50 -> device y = 80.5 -> pixel row y = 80
            // must remain antialiased (strictly between bg and want).
            let outer_px = pixel(&shot, 220, 155, 80);
            let bg_px = expected_rgba8(BlendMode::Normal, bg, Color::TRANSPARENT, 1.0);
            assert!(
                outer_px != bg_px && outer_px != want,
                "{backend} B2 {label} outer edge at (155, 80) lost anti-aliasing: got {outer_px:?}, bg={bg_px:?}, want={want:?}"
            );
        }

        // Subcase B: 15-degree rotation.
        {
            let mut win = Window::new(make_renderer(), size, Color::BLACK);
            let shot = win.frame(stack![
                solid(bg, 220.0, 220.0),
                at(
                    layer(stack![
                        solid(red, 100.0, 100.0),
                        layer(solid(red, 100.0, 100.0)).translate(Vector::new(50.0, 50.0)),
                    ])
                    .mix_blend_mode(mode)
                    .transform(TransformList::new().rotate(Degrees(15.0))),
                    35.0,
                    35.0,
                ),
            ]);
            // Layer origin is (35, 35) with centre of 100×100 layout box at (85, 85).
            // Rotate a point in layer-local space around (50, 50) by 15 degrees.
            let angle = 15.0_f32.to_radians();
            let (s, c) = angle.sin_cos();
            let map_local = |lx: f32, ly: f32| -> (u32, u32) {
                let dx = lx - 50.0;
                let dy = ly - 50.0;
                let rx = 85.0 + dx * c - dy * s;
                let ry = 85.0 + dx * s + dy * c;
                (rx.floor() as u32, ry.floor() as u32)
            };
            // Scan the entire rotated interior of both parent [4..96, 4..96] and
            // overflowing child [54..146, 54..146], crossing every padded Cut seam
            // (y_local = 48, 102 and x_local = 48, 102).
            for ly in (4..=96_u32).step_by(2) {
                for lx in (4..=96_u32).step_by(2) {
                    let (px, py) = map_local(lx as f32, ly as f32);
                    assert_pixel_near(
                        pixel(&shot, 220, px, py),
                        want,
                        2,
                        &format!(
                            "{backend} B2 {label} rot15 parent interior seam at local ({lx},{ly}) -> ({px},{py})"
                        ),
                    );
                }
            }
            for ly in (54..=146_u32).step_by(2) {
                for lx in (54..=146_u32).step_by(2) {
                    let (px, py) = map_local(lx as f32, ly as f32);
                    assert_pixel_near(
                        pixel(&shot, 220, px, py),
                        want,
                        2,
                        &format!(
                            "{backend} B2 {label} rot15 child interior seam at local ({lx},{ly}) -> ({px},{py})"
                        ),
                    );
                }
            }
        }
    }
}

/// Regression tests for I1: `iso_stack` preserves W3C Filter Effects Level 2
/// §2.1 Step 7 `source-over` semantics for `Backdrop::root()` glass panes
/// inside an in-run isolation scope without punching holes or leaking clear
/// colour (Trigger A: `Filter::Opacity(0.0)` / `Filter::Opacity(0.5)` over
/// opaque red + white/black clear both keep solid red; Trigger B:
/// `Filter::Blur(4.0)` over translucent 50%-alpha blue inside a transparent
/// recording target composites `source-over` onto the destination, matching
/// the non-isolated control with alpha ~189 per W3C CSSWG #14720).
#[allow(clippy::too_many_lines)]
pub(super) fn assert_i1_iso_stack_backdrop_root_knockout_and_clear(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let half_blue = Color::from_rgba(0.0, 0.0, 1.0, 0.5);
    let red_px = [255_u8, 0, 0, 255];
    let size = Size::new(120.0, 120.0);

    // Trigger A1: Filter::Opacity(0.0) over opaque red + WHITE clear, and BLACK clear.
    for (clear, clear_name) in [(Color::WHITE, "white"), (Color::BLACK, "black")] {
        let mut win = Window::new(make_renderer(), size, clear);
        let shot = win.frame(stack![
            solid(red, 120.0, 120.0),
            layer(stack![
                space().width(120.0).height(120.0),
                at(
                    layer(solid(red, 40.0, 40.0)).mix_blend_mode(BlendMode::Difference),
                    10.0,
                    10.0,
                ),
                at(
                    layer(space().width(50.0).height(50.0))
                        .backdrop_filter(FilterList::from(Filter::Opacity(0.0))),
                    60.0,
                    10.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        // Difference child stays isolated -> solid red.
        assert_pixel_near(
            pixel(&shot, 120, 30, 30),
            red_px,
            2,
            &format!("{backend} I1 Trigger A1 ({clear_name}): Difference child stays isolated"),
        );
        // W3C Filter Effects 2 §2.1 Step 7: transparent filtered backdrop composites
        // source-over and leaves the red background untouched (zero clear-colour hole).
        assert_pixel_near(
            pixel(&shot, 120, 85, 35),
            red_px,
            2,
            &format!(
                "{backend} I1 Trigger A1 ({clear_name}): Filter::Opacity(0.0) inside iso_stack must preserve outer red"
            ),
        );
    }

    // Trigger A2: Filter::Opacity(0.5) over opaque red + WHITE clear and BLACK clear.
    for (clear, clear_name) in [(Color::WHITE, "white"), (Color::BLACK, "black")] {
        let mut win_ctrl = Window::new(make_renderer(), size, clear);
        let ctrl = win_ctrl.frame(stack![
            solid(red, 120.0, 120.0),
            at(
                layer(space().width(50.0).height(50.0))
                    .backdrop_filter(FilterList::from(Filter::Opacity(0.5))),
                60.0,
                10.0,
            ),
        ]);
        let mut win_iso = Window::new(make_renderer(), size, clear);
        let iso = win_iso.frame(stack![
            solid(red, 120.0, 120.0),
            layer(stack![
                space().width(120.0).height(120.0),
                at(
                    layer(solid(red, 40.0, 40.0)).mix_blend_mode(BlendMode::Difference),
                    10.0,
                    10.0,
                ),
                at(
                    layer(space().width(50.0).height(50.0))
                        .backdrop_filter(FilterList::from(Filter::Opacity(0.5))),
                    60.0,
                    10.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        let want = pixel(&ctrl, 120, 85, 35);
        let got = pixel(&iso, 120, 85, 35);
        assert_pixel_near(
            got,
            want,
            2,
            &format!(
                "{backend} I1 Trigger A2 ({clear_name}): Filter::Opacity(0.5) inside iso_stack must match non-isolated control"
            ),
        );
        // 50% red source-over opaque red = opaque red regardless of clear colour.
        assert_pixel_near(
            got,
            red_px,
            2,
            &format!(
                "{backend} I1 Trigger A2 ({clear_name}): 50% red source-over opaque red stays red with zero clear bleed"
            ),
        );
    }

    // Trigger B: Transparent recording target (outer Layer with opacity 0.99)
    // containing 50%-alpha blue + Isolation::Isolate with Difference child +
    // overlapping Backdrop::root() Filter::Blur(4.0). Per W3C Filter Effects 2
    // §2.1 Step 7 (CSSWG #14720), F (50% blue) composites source-over the
    // destination (50% blue) yielding alpha 0.75 * 0.99 * 255 ~= 189, matching
    // the non-isolated control.
    {
        let mut win_ctrl = Window::new(make_renderer(), size, Color::TRANSPARENT);
        let ctrl = win_ctrl.frame(
            layer(stack![
                solid(half_blue, 120.0, 120.0),
                at(
                    layer(space().width(60.0).height(60.0))
                        .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0)))),
                    30.0,
                    30.0,
                ),
            ])
            .opacity(0.99),
        );
        let mut win_iso = Window::new(make_renderer(), size, Color::TRANSPARENT);
        let iso = win_iso.frame(
            layer(stack![
                solid(half_blue, 120.0, 120.0),
                layer(stack![
                    space().width(120.0).height(120.0),
                    at(
                        layer(solid(green, 20.0, 20.0)).mix_blend_mode(BlendMode::Difference),
                        5.0,
                        5.0,
                    ),
                    at(
                        layer(space().width(60.0).height(60.0))
                            .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0)))),
                        30.0,
                        30.0,
                    ),
                ])
                .isolation(Isolation::Isolate),
            ])
            .opacity(0.99),
        );
        let want = pixel(&ctrl, 120, 60, 60);
        let got = pixel(&iso, 120, 60, 60);
        assert!(
            got[3].abs_diff(189) <= 4,
            "{backend} I1 Trigger B: blur over 50%-alpha blue inside opacity(0.99) + iso_stack \
             must composite source-over (alpha ~189 per W3C Filter Effects 2 §2.1 Step 7); \
             got={got:?}, ctrl={want:?}"
        );
        assert_pixel_near(
            got,
            want,
            2,
            &format!(
                "{backend} I1 Trigger B: iso_stack blur over translucent backdrop must match control"
            ),
        );
    }
}

/// Permanent regression suite for W3C Filter Effects Module Level 2 §2.1
/// Step 7 (`source-over` backdrop-filter compositing, W3C CSSWG #14720 & FXTF
/// #53) across all 8 canonical scenarios on both `tiny-skia` and real `wgpu`
/// (linear and `web-colors`).
#[allow(clippy::too_many_lines)]
pub(super) fn assert_w3c_backdrop_filter_source_over_semantics(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    use iced_animate::compositing::{ClipPath, Position, ShapeRadius};

    let size = Size::new(100.0, 100.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let cyan = Color::from_rgb(0.0, 1.0, 1.0);
    let half_blue = Color::from_rgba(0.0, 0.0, 1.0, 0.5);
    let red_px = [255_u8, 0, 0, 255];
    let cyan_px = [0_u8, 255, 255, 255];

    // 1. `backdrop-filter: opacity(0)` over opaque red (white & black clear) -> solid red.
    for (clear, clear_name) in [(Color::WHITE, "white"), (Color::BLACK, "black")] {
        let mut win = Window::new(make_renderer(), size, clear);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .backdrop_filter(FilterList::from(Filter::Opacity(0.0))),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!("{backend} W3C #1 ({clear_name}): backdrop-filter opacity(0) preserves red"),
        );
    }

    // 2. `backdrop-filter: opacity(0.5)` over opaque red (white & black clear) -> solid red.
    for (clear, clear_name) in [(Color::WHITE, "white"), (Color::BLACK, "black")] {
        let mut win = Window::new(make_renderer(), size, clear);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .backdrop_filter(FilterList::from(Filter::Opacity(0.5))),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!("{backend} W3C #2 ({clear_name}): backdrop-filter opacity(0.5) preserves red"),
        );
    }

    // 3. `backdrop-filter: invert(1) opacity(0.5)` over opaque red -> 50% cyan source-over red
    //    (medium grey in the renderer's blending space, invariant to white/black clear).
    {
        let probe_renderer = make_renderer();
        let blend_space = Space::of(&probe_renderer);
        drop(probe_renderer);
        let want_grey = expected_rgba8_in(BlendMode::Normal, red, cyan, 0.5, blend_space);
        let mut white_px = [0_u8; 4];
        for (clear, clear_name) in [(Color::WHITE, "white"), (Color::BLACK, "black")] {
            let mut win = Window::new(make_renderer(), size, clear);
            let shot = win.frame(stack![
                solid(red, 100.0, 100.0),
                at(
                    layer(space().width(60.0).height(60.0)).backdrop_filter(FilterList::new([
                        Filter::Invert(1.0),
                        Filter::Opacity(0.5),
                    ])),
                    20.0,
                    20.0,
                ),
            ]);
            let got = pixel(&shot, 100, 50, 50);
            assert_pixel_near(
                got,
                want_grey,
                2,
                &format!(
                    "{backend} W3C #3 ({clear_name}): invert(1) opacity(0.5) = 50% cyan source-over red"
                ),
            );
            if clear == Color::WHITE {
                white_px = got;
            } else {
                assert_pixel_near(
                    got,
                    white_px,
                    1,
                    &format!(
                        "{backend} W3C #3: white vs black clear must produce identical pixels"
                    ),
                );
            }
        }
    }

    // 4. `backdrop-filter: opacity(0)` + `mix-blend-mode: difference` over red (white clear) -> red.
    {
        let mut win = Window::new(make_renderer(), size, Color::WHITE);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .backdrop_filter(FilterList::from(Filter::Opacity(0.0)))
                    .mix_blend_mode(BlendMode::Difference),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!(
                "{backend} W3C #4: backdrop-filter opacity(0) + mix-blend-mode difference preserves red"
            ),
        );
    }

    // 5. `backdrop-filter: blur(4)` + `filter: opacity(0)` + `clip_path(circle)` -> red outside AND inside.
    {
        let mut win = Window::new(make_renderer(), size, Color::WHITE);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            layer(space().width(100.0).height(100.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .filter(FilterList::from(Filter::Opacity(0.0)))
                .clip_path(ClipPath::circle(ShapeRadius::px(25.0), Position::center())),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 5, 5),
            red_px,
            2,
            &format!("{backend} W3C #5: outside clip_path stays red under filter opacity(0)"),
        );
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!("{backend} W3C #5: inside clip_path stays red under filter opacity(0)"),
        );
    }

    // 6. Element `opacity(0.5)` + `backdrop-filter: opacity(0)` over red -> red.
    {
        let mut win = Window::new(make_renderer(), size, Color::WHITE);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .opacity(0.5)
                    .backdrop_filter(FilterList::from(Filter::Opacity(0.0))),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!(
                "{backend} W3C #6: element opacity(0.5) + backdrop-filter opacity(0) stays red"
            ),
        );
    }

    // 7. Stacked glass panes (`invert(1)` below, `opacity(0)` above) over red -> cyan preserved.
    {
        let mut win = Window::new(make_renderer(), size, Color::WHITE);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            at(
                layer(space().width(80.0).height(80.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                10.0,
                10.0,
            ),
            at(
                layer(space().width(40.0).height(40.0))
                    .backdrop_filter(FilterList::from(Filter::Opacity(0.0))),
                30.0,
                30.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            cyan_px,
            2,
            &format!(
                "{backend} W3C #7: stacked glass invert(1) below + opacity(0) above preserves cyan"
            ),
        );
    }

    // 8. Translucent backdrop (50% blue) inside `opacity(0.99)` transparent target -> source-over alpha ~189.
    {
        let mut win = Window::new(make_renderer(), size, Color::TRANSPARENT);
        let shot = win.frame(
            layer(stack![
                solid(half_blue, 100.0, 100.0),
                at(
                    layer(space().width(60.0).height(60.0))
                        .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0)))),
                    20.0,
                    20.0,
                ),
            ])
            .opacity(0.99),
        );
        let got = pixel(&shot, 100, 50, 50);
        assert!(
            got[3].abs_diff(189) <= 4,
            "{backend} W3C #8: translucent 50% blue backdrop inside opacity(0.99) must have \
             source-over alpha ~189 (0.75 * 0.99 * 255); got {got:?}"
        );
    }
}

/// Regression test for I2: mid-scope `Frosted` children (and child layers
/// triggering `record_in_grid` / `build_surface`) placed BEFORE a
/// `BlendMode::Difference` child inside a `run_isolated` `Layer` must NOT
/// flush or clear `isolation_stack`.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_i2_mid_scope_frosted_preserves_isolation(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let size = Size::new(160.0, 120.0);

    // Subcase 2A (widget tree): child layer with `box_shadow` + `opacity(0.99)`
    // (recording its surface via `record_in_grid` mid-isolation) placed BEFORE
    // a `BlendMode::Difference` child and a `Backdrop::root()` child inside a
    // `run_isolated` `Layer`.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let colour_space = Space::of(&win.renderer);
        let shot = win.frame(stack![
            solid(red, 160.0, 120.0),
            layer(stack![
                space().width(160.0).height(120.0),
                at(
                    layer(solid(green, 24.0, 24.0))
                        .opacity(0.99)
                        .box_shadow(BoxShadow::new(Vector::new(10.0, 0.0), blue)),
                    10.0,
                    10.0,
                ),
                at(
                    layer(solid(red, 40.0, 40.0)).mix_blend_mode(BlendMode::Difference),
                    60.0,
                    10.0,
                ),
                at(
                    layer(space().width(40.0).height(40.0))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                    110.0,
                    10.0,
                ),
            ])
            .isolation(Isolation::Isolate),
        ]);
        assert_pixel_near(
            pixel(&shot, 160, 22, 22),
            expected_rgba8_in(BlendMode::Normal, red, green, 0.99, colour_space),
            3,
            &format!("{backend} I2-2A: grouped shadowed child must render green"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 39, 22),
            expected_rgba8_in(BlendMode::Normal, red, blue, 0.99, colour_space),
            3,
            &format!("{backend} I2-2A: grouped shadowed child's blue box_shadow must render"),
        );
        // Difference child AFTER mid-scope record_in_grid must STILL stay isolated -> red (NOT black!).
        assert_pixel_near(
            pixel(&shot, 160, 80, 30),
            [255, 0, 0, 255],
            2,
            &format!(
                "{backend} I2-2A: Difference child after mid-scope record_in_grid must stay isolated -> red, not black"
            ),
        );
        // Backdrop::root() Invert child still reads outer red -> cyan.
        assert_pixel_near(
            pixel(&shot, 160, 130, 30),
            [0, 255, 255, 255],
            2,
            &format!("{backend} I2-2A: Backdrop::root() child must see outer red -> cyan"),
        );
    }

    // Subcase 2B (widget tree): Frosted child inside a `run_isolated` `Layer`
    // (both normal and tiled) placed BEFORE a `BlendMode::Difference` child and
    // a `Backdrop::root()` child.
    for tiled in [false, true] {
        let _guard = RestoreForceTiles::set(tiled);
        let label = if tiled { "tiled" } else { "untiled" };
        let src = TextureCache::new();
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let view = || {
            stack![
                Layer::with_cache(src.clone(), solid(blue, 160.0, 120.0)),
                solid(red, 160.0, 120.0),
                layer(stack![
                    space().width(160.0).height(120.0),
                    at(
                        Frosted::new(src.clone())
                            .radius(4.0)
                            .width(40.0)
                            .height(40.0),
                        10.0,
                        10.0,
                    ),
                    at(
                        layer(solid(red, 40.0, 40.0)).mix_blend_mode(BlendMode::Difference),
                        60.0,
                        10.0,
                    ),
                    at(
                        layer(space().width(40.0).height(40.0))
                            .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                        110.0,
                        10.0,
                    ),
                ])
                .isolation(Isolation::Isolate),
            ]
        };
        let _ = win.frame(view());
        let shot = win.frame(view());
        assert_pixel_near(
            pixel(&shot, 160, 30, 30),
            [0, 0, 255, 255],
            3,
            &format!("{backend} I2-2B ({label}): Frosted child must render blurred blue source"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 80, 30),
            [255, 0, 0, 255],
            2,
            &format!(
                "{backend} I2-2B ({label}): Difference child after Frosted must remain isolated -> red, not black"
            ),
        );
        assert_pixel_near(
            pixel(&shot, 160, 130, 30),
            [0, 255, 255, 255],
            2,
            &format!(
                "{backend} I2-2B ({label}): Backdrop::root() child must see outer red -> cyan"
            ),
        );
    }
}

/// Regression tests for I3 (3A, 3B, 3C): `run_isolated` layers with
/// `box_shadow` / `text_shadow`, under `Strategy::Tiled`, and inside
/// `Preserve3d` must never flatten members into `node.surface()`, never drop
/// shadows, and never double-paint members.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_i3_run_isolated_with_shadows_tiled_and_3d(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let size = Size::new(160.0, 140.0);

    // 3A: 2D non-tiled Isolation::Isolate + box_shadow + text_shadow (so direct_shadow == false)
    //     + Difference child + Backdrop::root() child.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 160.0, 140.0),
            at(
                layer(stack![
                    space().width(100.0).height(80.0),
                    at(
                        layer(solid(red, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                        10.0,
                        10.0,
                    ),
                    at(
                        layer(space().width(30.0).height(30.0))
                            .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                        55.0,
                        10.0,
                    ),
                ])
                .isolation(Isolation::Isolate)
                .box_shadow(BoxShadow::new(Vector::new(15.0, 0.0), blue))
                .text_shadow(TextShadow::new(Vector::new(4.0, 4.0), Color::BLACK)),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 160, 128, 60),
            [0, 0, 255, 255],
            2,
            &format!("{backend} I3-3A: outer blue box_shadow must render"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 45, 45),
            [255, 0, 0, 255],
            2,
            &format!("{backend} I3-3A: Difference child must stay isolated -> red"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 90, 45),
            [0, 255, 255, 255],
            2,
            &format!("{backend} I3-3A: Backdrop::root() child must see outer red -> cyan"),
        );
    }

    // 3B: 2D Strategy::Tiled (force_tiles(true)) + Isolation::Isolate + box_shadow
    //     + Difference child + Backdrop::root() child.
    {
        let _guard = RestoreForceTiles::set(true);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 160.0, 140.0),
            at(
                layer(stack![
                    space().width(100.0).height(80.0),
                    at(
                        layer(solid(red, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                        10.0,
                        10.0,
                    ),
                    at(
                        layer(space().width(30.0).height(30.0))
                            .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                        55.0,
                        10.0,
                    ),
                ])
                .isolation(Isolation::Isolate)
                .box_shadow(BoxShadow::new(Vector::new(15.0, 0.0), blue)),
                20.0,
                20.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 160, 128, 60),
            [0, 0, 255, 255],
            2,
            &format!("{backend} I3-3B (tiled): outer blue box_shadow must NOT be dropped"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 45, 45),
            [255, 0, 0, 255],
            2,
            &format!("{backend} I3-3B (tiled): Difference child must stay isolated -> red"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 90, 45),
            [0, 255, 255, 255],
            2,
            &format!("{backend} I3-3B (tiled): Backdrop::root() child must see outer red -> cyan"),
        );
    }

    // 3C: Inside Preserve3d, child Iso with Isolation::Isolate + box_shadow
    //     + Difference grandchild + Backdrop::root() grandchild.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 160.0, 140.0),
            layer(at(
                layer(stack![
                    space().width(100.0).height(80.0),
                    at(
                        layer(solid(red, 30.0, 30.0)).mix_blend_mode(BlendMode::Difference),
                        10.0,
                        10.0,
                    ),
                    at(
                        layer(space().width(30.0).height(30.0))
                            .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                        55.0,
                        10.0,
                    ),
                ])
                .isolation(Isolation::Isolate)
                .box_shadow(BoxShadow::new(Vector::new(15.0, 0.0), blue)),
                20.0,
                20.0,
            ))
            .transform_style(TransformStyle::Preserve3d),
        ]);
        assert_pixel_near(
            pixel(&shot, 160, 128, 60),
            [0, 0, 255, 255],
            2,
            &format!("{backend} I3-3C (3D): outer blue box_shadow must render"),
        );
        assert_pixel_near(
            pixel(&shot, 160, 45, 45),
            [255, 0, 0, 255],
            2,
            &format!(
                "{backend} I3-3C (3D): Difference grandchild must NOT be double-painted (must stay red, not black)"
            ),
        );
        assert_pixel_near(
            pixel(&shot, 160, 90, 45),
            [0, 255, 255, 255],
            2,
            &format!(
                "{backend} I3-3C (3D): Backdrop::root() grandchild must see outer red -> cyan"
            ),
        );
    }
}

/// Regression test for I5: toggling `run_isolated` (`keeps: true -> false ->
/// true` and `false -> true`) on a tiled `Isolation::Isolate` layer with
/// `box_shadow` must invalidate every cached surface tile — including tiles
/// whose own bounds were NOT damaged by the toggling sibling — so untouched
/// siblings in other tiles neither disappear nor double-blend.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_i5_tiled_isolate_keeps_toggle_invalidates_tiles(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let _tiles_guard = RestoreForceTiles::set(true);
    let _surface_guard = RestoreForceSurfaceTiles::set(Some(256));

    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let half_blue = Color::from_rgba(0.0, 0.0, 1.0, 0.5);
    let shadow_green = Color::from_rgb(0.0, 1.0, 0.0);
    let size = Size::new(640.0, 200.0);

    let view = |with_backdrop: bool| {
        let child_b = if with_backdrop {
            layer(space().width(40.0).height(40.0))
                .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        } else {
            layer(space().width(40.0).height(40.0))
        };
        stack![
            solid(red, 640.0, 200.0),
            layer(stack![
                space().width(600.0).height(200.0),
                at(
                    layer(solid(half_blue, 40.0, 40.0)).mix_blend_mode(BlendMode::Multiply),
                    10.0,
                    10.0,
                ),
                at(child_b, 520.0, 10.0),
            ])
            .isolation(Isolation::Isolate)
            .box_shadow(BoxShadow::new(Vector::new(12.0, 0.0), shadow_green)),
        ]
    };

    // Sequence 1: keeps = true -> false -> true (checks disappearance on F2 AND double-blend on F3).
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let colour_space = Space::of(&win.renderer);
        // Child A is 50%-alpha blue with BlendMode::Multiply isolated from outer red:
        // inside the isolated group it stays 50%-alpha blue, then composites Normal over outer red.
        let want_a = expected_rgba8_in(BlendMode::Normal, red, half_blue, 1.0, colour_space);

        let f1 = win.frame(view(true));
        assert_pixel_near(
            pixel(&f1, 640, 30, 30),
            want_a,
            3,
            &format!("{backend} I5 seq1 F1 (keeps=true): Child A isolated single-blend"),
        );
        assert_pixel_near(
            pixel(&f1, 640, 540, 30),
            [0, 255, 255, 255],
            2,
            &format!("{backend} I5 seq1 F1 (keeps=true): Child B invert(red) -> cyan"),
        );

        let f2 = win.frame(view(false));
        assert_pixel_near(
            pixel(&f2, 640, 30, 30),
            want_a,
            3,
            &format!(
                "{backend} I5 seq1 F2 (keeps=false): Child A must NOT disappear from stale tile 0"
            ),
        );
        assert_pixel_near(
            pixel(&f2, 640, 540, 30),
            [255, 0, 0, 255],
            2,
            &format!("{backend} I5 seq1 F2 (keeps=false): Child B transparent -> red"),
        );

        let f3 = win.frame(view(true));
        assert_pixel_near(
            pixel(&f3, 640, 30, 30),
            want_a,
            3,
            &format!(
                "{backend} I5 seq1 F3 (keeps=true): Child A must NOT double-blend from stale member-baked tile 0"
            ),
        );
        assert_pixel_near(
            pixel(&f3, 640, 540, 30),
            [0, 255, 255, 255],
            2,
            &format!("{backend} I5 seq1 F3 (keeps=true): Child B invert(red) -> cyan"),
        );
    }

    // Sequence 2: keeps = false -> true (directly tests stale member-baked tile double-blending).
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let colour_space = Space::of(&win.renderer);
        let want_a = expected_rgba8_in(BlendMode::Normal, red, half_blue, 1.0, colour_space);

        let f1 = win.frame(view(false));
        assert_pixel_near(
            pixel(&f1, 640, 30, 30),
            want_a,
            3,
            &format!("{backend} I5 seq2 F1 (keeps=false): Child A single-blend"),
        );

        let f2 = win.frame(view(true));
        assert_pixel_near(
            pixel(&f2, 640, 30, 30),
            want_a,
            3,
            &format!(
                "{backend} I5 seq2 F2 (keeps=true): Child A must NOT double-blend from stale member-baked tile 0"
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// Fast tier (tiny-skia)
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_all_16_blend_modes_match_w3c_reference() {
    assert_all_16_blend_modes(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_w3c_blend_golden_edge_cases() {
    assert_w3c_blend_golden_edge_cases(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_isolation_auto_vs_isolate_and_backdrop_root() {
    assert_isolation_semantics(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_animated_blend_mode_discrete_switch() {
    assert_animated_blend_mode_discrete_switch(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_blend_interactions() {
    assert_blend_interactions(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_isolation_with_blend_and_root_backdrop() {
    assert_isolation_with_blend_and_root_backdrop(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_blended_overflow_cut_no_seam() {
    assert_blended_overflow_cut_no_seam(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_i1_iso_stack_backdrop_root_knockout_and_clear() {
    assert_i1_iso_stack_backdrop_root_knockout_and_clear(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_i2_mid_scope_frosted_preserves_isolation() {
    assert_i2_mid_scope_frosted_preserves_isolation(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_i3_run_isolated_with_shadows_tiled_and_3d() {
    assert_i3_run_isolated_with_shadows_tiled_and_3d(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_i5_tiled_isolate_keeps_toggle_invalidates_tiles() {
    assert_i5_tiled_isolate_keeps_toggle_invalidates_tiles(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_w3c_backdrop_filter_source_over_semantics() {
    assert_w3c_backdrop_filter_source_over_semantics(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}
