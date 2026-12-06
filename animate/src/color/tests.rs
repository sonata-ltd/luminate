use super::*;

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn srgb(r: f32, g: f32, b: f32) -> StopColor {
    StopColor::from(iced_core::Color::from_rgb(r, g, b))
}

/// CSS Color 4 / Images 4 §3.5.2: red is oklch(0.628 0.2577 29.234),
/// green (#008000) oklch(0.5198 0.1769 142.5) — as the spec rounds them.
#[test]
fn spec_vectors_for_red_and_green_in_oklch() {
    let red = convert(&srgb(1.0, 0.0, 0.0), ColorSpace::Oklch);
    let [l, c, h] = red.components.map(Option::unwrap);
    assert!(
        close(l, 0.628, 5e-4) && close(c, 0.2577, 5e-5) && close(h, 29.234, 5e-4),
        "{l} {c} {h}"
    );
    let green = convert(&srgb(0.0, 128.0 / 255.0, 0.0), ColorSpace::Oklch);
    let [l, c, h] = green.components.map(Option::unwrap);
    assert!(
        close(l, 0.5198, 5e-5) && close(c, 0.1769, 5e-5) && close(h, 142.5, 0.05),
        "{l} {c} {h}"
    );
}

/// Images 4 §3.5.2: #888 in oklch has a missing (powerless) hue, and its
/// chroma is set to zero.
#[test]
fn a_grey_has_a_missing_hue_in_oklch() {
    let grey = convert(
        &srgb(136.0 / 255.0, 136.0 / 255.0, 136.0 / 255.0),
        ColorSpace::Oklch,
    );
    assert_eq!(grey.components[2], None);
    assert_eq!(grey.components[1], Some(0.0));
    assert!(close(grey.components[0].unwrap(), 0.6268, 5e-4));
}

/// §13.6 worked numbers: 30° → 90° at 50%.
#[test]
fn hue_methods_follow_the_worked_examples() {
    let mid = |m, a, b| {
        let (a, b) = fix_hues(a, b, m);
        f64::midpoint(a, b).rem_euclid(360.0)
    };
    assert!(close(mid(HueMethod::Shorter, 30.0, 90.0), 60.0, 1e-9));
    assert!(close(mid(HueMethod::Longer, 30.0, 90.0), 240.0, 1e-9));
    assert!(close(mid(HueMethod::Increasing, 30.0, 190.0), 110.0, 1e-9));
    assert!(close(mid(HueMethod::Decreasing, 30.0, 190.0), 290.0, 1e-9));
    // Equal hues under `longer` make a whole turn.
    let (a, b) = fix_hues(40.0, 40.0, HueMethod::Longer);
    assert!(close(b - a, 360.0, 1e-9));
    // The `shorter` tie at exactly 180 is left alone.
    let (a, b) = fix_hues(0.0, 180.0, HueMethod::Shorter);
    assert_eq!((a, b), (0.0, 180.0));
}

/// §13.4: an analogous missing component is carried forward; a missing
/// RGB triple becomes a missing Oklab triple (the analogous set).
#[test]
fn missing_components_are_carried_forward() {
    let c = StopColor::new(
        ColorSpace::Lch,
        [
            Component::Value(50.0),
            Component::Value(0.02),
            Component::Missing,
        ],
        Component::Value(1.0),
    )
    .unwrap();
    assert_eq!(convert(&c, ColorSpace::Oklch).components[2], None);
    let none = StopColor::new(
        ColorSpace::Srgb,
        [Component::Missing; 3],
        Component::Value(0.5),
    )
    .unwrap();
    let ok = convert(&none, ColorSpace::Oklab);
    assert_eq!(ok.components, [None; 3]);
    assert_eq!(ok.alpha, Some(0.5));
    // A missing blue does not carry into Oklch (no analogue).
    let p3 = StopColor::new(
        ColorSpace::DisplayP3,
        [
            Component::Value(0.7),
            Component::Value(0.5),
            Component::Missing,
        ],
        Component::Value(1.0),
    )
    .unwrap();
    assert!(
        convert(&p3, ColorSpace::Oklch)
            .components
            .iter()
            .all(Option::is_some)
    );
}

/// §13.4/§13.5 examples: oklch(78.3% 0.108 326.5) with oklch(39.2% 0.4
/// none) interpolates with the hue 326.5 on both; premultiplication leaves
/// the hue alone.
#[test]
fn a_missing_hue_takes_the_other_colours_and_is_not_premultiplied() {
    let a = StopColor::new(
        ColorSpace::Oklch,
        [
            Component::Value(0.783),
            Component::Value(0.108),
            Component::Value(326.5),
        ],
        Component::Value(0.5),
    )
    .unwrap();
    let b = StopColor::new(
        ColorSpace::Oklch,
        [
            Component::Value(0.392),
            Component::Value(0.4),
            Component::Missing,
        ],
        Component::Value(1.0),
    )
    .unwrap();
    let (pa, pb) = pair(
        &convert(&a, ColorSpace::Oklch),
        &convert(&b, ColorSpace::Oklch),
        ColorSpace::Oklch,
        HueMethod::Shorter,
    );
    assert!(close(pa[0], 0.3915, 1e-6) && close(pa[1], 0.054, 1e-6));
    assert!(close(pa[2], 326.5, 1e-4) && close(pb[2], 326.5, 1e-4));
}

#[test]
fn parse_time_clamping_follows_css_color_4() {
    let c = StopColor::new(
        ColorSpace::Oklch,
        [
            Component::Value(1.5),
            Component::Value(-0.2),
            Component::Value(400.0),
        ],
        Component::Value(2.0),
    )
    .unwrap();
    assert_eq!(
        c.components(),
        [
            Component::Value(1.0),
            Component::Value(0.0),
            Component::Value(400.0)
        ]
    );
    assert_eq!(c.alpha(), Component::Value(1.0));
    // color(srgb …) keeps out-of-range values; legacy rgb() clamps.
    let wide = StopColor::new(
        ColorSpace::Srgb,
        [
            Component::Value(1.2),
            Component::Value(-0.1),
            Component::Value(0.5),
        ],
        Component::Value(1.0),
    )
    .unwrap();
    assert_eq!(wide.components()[0], Component::Value(1.2));
    assert_eq!(
        StopColor::from(iced_core::Color {
            r: 1.2,
            g: 0.0,
            b: 0.0,
            a: 1.0
        })
        .components()[0],
        Component::Value(1.0)
    );
    assert!(
        StopColor::new(
            ColorSpace::Srgb,
            [Component::Value(f32::NAN); 3],
            Component::Value(1.0)
        )
        .is_err()
    );
    assert_eq!(
        StopColor::legacy(
            ColorSpace::Oklab,
            [Component::Value(0.5); 3],
            Component::Value(1.0)
        ),
        Err(Invalid::NotLegacy)
    );
}

/// Every space round-trips through XYZ.
#[test]
fn every_space_round_trips() {
    let spaces = [
        ColorSpace::Srgb,
        ColorSpace::SrgbLinear,
        ColorSpace::DisplayP3,
        ColorSpace::DisplayP3Linear,
        ColorSpace::A98Rgb,
        ColorSpace::ProphotoRgb,
        ColorSpace::Rec2020,
        ColorSpace::Lab,
        ColorSpace::Lch,
        ColorSpace::Oklab,
        ColorSpace::Oklch,
        ColorSpace::Hsl,
        ColorSpace::Hwb,
        ColorSpace::XyzD50,
        ColorSpace::XyzD65,
    ];
    let xyz = to_xyz(ColorSpace::Srgb, [0.8, 0.3, 0.6]);
    for space in spaces {
        let there = from_xyz(space, xyz);
        let back = to_xyz(space, there);
        for i in 0..3 {
            assert!(
                close(back[i], xyz[i], 1e-9),
                "{space:?}: {back:?} vs {xyz:?}"
            );
        }
    }
}

/// The f32 per-sample decoder agrees with the f64 conversion, for every
/// interpolation space, to well under a byte.
#[test]
fn the_f32_decoder_agrees_with_the_f64_conversion() {
    let spaces = [
        ColorSpace::Srgb,
        ColorSpace::SrgbLinear,
        ColorSpace::DisplayP3,
        ColorSpace::DisplayP3Linear,
        ColorSpace::A98Rgb,
        ColorSpace::ProphotoRgb,
        ColorSpace::Rec2020,
        ColorSpace::Lab,
        ColorSpace::Lch,
        ColorSpace::Oklab,
        ColorSpace::Oklch,
        ColorSpace::Hsl,
        ColorSpace::Hwb,
        ColorSpace::XyzD50,
        ColorSpace::XyzD65,
    ];
    let rgb = [0.8, 0.3, 0.6];
    let xyz = to_xyz(ColorSpace::Srgb, rgb);
    for space in spaces {
        let c = from_xyz(space, xyz).map(|v| v as f32);
        let linear = Decoder::new(space, false).to_linear(c);
        for i in 0..3 {
            assert!(
                close(f64::from(linear[i]), srgb_to_linear(rgb[i]), 2e-5),
                "{space:?} {linear:?}"
            );
        }
    }
}

#[test]
fn polynomial_atan2_is_accurate_in_every_octant() {
    let mut worst = 0.0_f64;
    for i in 0..3600 {
        let a = f64::from(i) * 0.1_f64.to_radians() - std::f64::consts::PI;
        for r in [1e-3, 1.0, 1e4] {
            let (y, x) = ((a.sin() * r) as f32, (a.cos() * r) as f32);
            let exact = f64::from(y).atan2(f64::from(x)).to_degrees();
            let got = f64::from(atan2_degrees(y, x));
            let mut d = (got - exact).abs();
            if d > 180.0 {
                d = 360.0 - d;
            }
            worst = worst.max(d);
        }
    }
    // 1e-6 rad: a thousandth of a pixel at a radius of 1000 px.
    assert!(worst < 5.8e-5, "{worst} degrees");
}

#[test]
fn gamut_mapping_leaves_in_gamut_colours_alone_and_maps_others_into_the_cube() {
    assert_eq!(gamut_map([0.2, 0.5, 0.9]), [0.2, 0.5, 0.9]);
    let mapped = gamut_map([-0.3, 0.6, 0.9]);
    assert!(mapped.iter().all(|v| (0.0..=1.0).contains(v)), "{mapped:?}");
    // Constant lightness and hue, within the method's accuracy.
    let before = linear_srgb_to_oklab_f32([-0.3, 0.6, 0.9]);
    let after = linear_srgb_to_oklab_f32(mapped);
    assert!((before[0] - after[0]).abs() < 2e-3, "{before:?} {after:?}");
    let hue = |l: [f32; 3]| l[2].atan2(l[1]);
    assert!((hue(before) - hue(after)).abs() < 5e-3);
    assert_eq!(gamut_map([2.0, 2.0, 2.0]), [1.0; 3]);
    assert_eq!(gamut_map([-1.0, -1.0, -1.0]), [0.0; 3]);
}

#[test]
fn hwb_is_modern_not_legacy_and_uses_oklab_by_default() {
    assert_eq!(
        StopColor::legacy(
            ColorSpace::Hwb,
            [
                Component::Value(120.0),
                Component::Value(10.0),
                Component::Value(10.0),
            ],
            Component::Value(1.0),
        ),
        Err(Invalid::NotLegacy)
    );
    let hwb = StopColor::new(
        ColorSpace::Hwb,
        [
            Component::Value(120.0),
            Component::Value(10.0),
            Component::Value(10.0),
        ],
        Component::Value(1.0),
    )
    .unwrap();
    assert!(!hwb.is_legacy());
    let g = crate::gradient::Gradient::linear(crate::gradient::Side::Right)
        .stop(hwb)
        .stop(iced_core::Color::WHITE);
    assert_eq!(
        g.used_interpolation(),
        (ColorSpace::Oklab, HueMethod::Shorter)
    );
}

#[test]
fn is_powerless_matches_polar_scales() {
    // HWB components are on 0..=100: vivid colour has w + b = 20 < 100.
    assert!(!is_powerless(ColorSpace::Hwb, [120.0, 10.0, 10.0]));
    assert!(!is_powerless(ColorSpace::Hwb, [120.0, 40.0, 40.0]));
    assert!(is_powerless(ColorSpace::Hwb, [120.0, 50.0, 50.0]));
    assert!(is_powerless(ColorSpace::Hwb, [120.0, 60.0, 50.0]));

    // HSL saturation and lightness are on 0..=100.
    assert!(!is_powerless(ColorSpace::Hsl, [120.0, 50.0, 50.0]));
    assert!(is_powerless(ColorSpace::Hsl, [120.0, 0.0, 50.0]));
    assert!(is_powerless(ColorSpace::Hsl, [120.0, 100.0, 0.0]));
    assert!(is_powerless(ColorSpace::Hsl, [120.0, 100.0, 100.0]));
}

#[test]
fn typed_constructors_build_modern_stop_colors() {
    let srgb = StopColor::srgb(0.25, 0.5, 0.75);
    assert_eq!(srgb.space(), ColorSpace::Srgb);
    assert!(!srgb.is_legacy());
    assert_eq!(
        srgb.components(),
        [
            Component::Value(0.25),
            Component::Value(0.5),
            Component::Value(0.75),
        ]
    );
    assert_eq!(srgb.alpha(), Component::Value(1.0));

    let srgba = StopColor::srgba(0.25, 0.5, 0.75, 0.4);
    assert_eq!(srgba.alpha(), Component::Value(0.4));
    assert_eq!(srgb.with_alpha(0.4), srgba);

    let oklch = StopColor::oklch(0.7, 0.15, 210.0);
    assert_eq!(oklch.space(), ColorSpace::Oklch);
    assert!(!oklch.is_legacy());
    assert_eq!(
        oklch.components(),
        [
            Component::Value(0.7),
            Component::Value(0.15),
            Component::Value(210.0),
        ]
    );
    // Out-of-range lightness & negative chroma are clamped; NaN becomes 0.0.
    let clamped_oklch = StopColor::oklch(1.5, -0.2, f32::NAN).with_alpha(2.0);
    assert_eq!(
        clamped_oklch.components(),
        [
            Component::Value(1.0),
            Component::Value(0.0),
            Component::Value(0.0),
        ]
    );
    assert_eq!(clamped_oklch.alpha(), Component::Value(1.0));

    let oklab = StopColor::oklab(0.6, -0.1, 0.12);
    assert_eq!(oklab.space(), ColorSpace::Oklab);
    assert_eq!(
        oklab.components(),
        [
            Component::Value(0.6),
            Component::Value(-0.1),
            Component::Value(0.12),
        ]
    );

    let hsl = StopColor::hsl(180.0, 60.0, 45.0);
    assert_eq!(hsl.space(), ColorSpace::Hsl);
    assert!(!hsl.is_legacy());
    assert_eq!(
        hsl.components(),
        [
            Component::Value(180.0),
            Component::Value(60.0),
            Component::Value(45.0),
        ]
    );

    let p3 = StopColor::display_p3(1.0, 0.2, 0.0);
    assert_eq!(p3.space(), ColorSpace::DisplayP3);
    assert!(!p3.is_legacy());
    assert_eq!(
        p3.components(),
        [
            Component::Value(1.0),
            Component::Value(0.2),
            Component::Value(0.0),
        ]
    );
}
