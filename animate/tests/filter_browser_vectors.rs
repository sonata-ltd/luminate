//! Luminate's filter arithmetic against what Chromium 158.0.8127.36
//! (`--headless=new --disable-gpu --force-color-profile=srgb`) and
//! Firefox 160.0.1 (headless) computed for the same CSS, recorded once on
//! 2026-11-25 by the probe pages of the item-4 plan (the gitignored
//! harness, `tools/browser-harness/`). Browsers are an interoperability
//! check, not ground truth: where they depart from the pinned texts — 8-bit
//! storage between steps, ties rounded their way — the difference is
//! asserted and explained, not hidden.
//!
//! Pixels: a 40×40 box of one colour, filtered, composited over white;
//! compared with luminate's `f32` value, so a browser byte "agrees" when
//! it is one of that value's two neighbouring roundings at a tie, or its
//! rounding otherwise.
//!
//! Interpolation: `getComputedStyle(...).filter` of a paused Web Animation
//! at the given progress (an overshooting `linear()` easing for the
//! negative ones).

// The recorded vectors are tables, one case per entry; `close` compares
// shadows component by component (x, y, colours).
#![allow(clippy::too_many_lines, clippy::many_single_char_names)]

use iced_animate::filter::{DropShadow, Filter, FilterList, Pass};
use iced_animate::transform::Interpolate;
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Vector};

/// The filtered box over white, as luminate computes it before rounding,
/// in 8-bit units.
fn over_white(list: &FilterList, rgba: [u8; 3], alpha: f32) -> [f32; 3] {
    let c = rgba.map(|v| f32::from(v) / 255.0 * alpha);
    let texel =
        list.plan(1.0)
            .passes()
            .iter()
            .fold([c[0], c[1], c[2], alpha], |t, pass| match pass {
                Pass::Matrix(m) => m.apply(t),
                other => panic!("not pointwise: {other:?}"),
            });
    [0, 1, 2].map(|i| (texel[i] + (1.0 - texel[3])) * 255.0)
}

/// How far a browser byte is from luminate's value, beyond the half step
/// rounding allows.
fn excess(ours: [f32; 3], browser: [u8; 3]) -> f32 {
    (0..3)
        .map(|i| ((ours[i] - f32::from(browser[i])).abs() - 0.5).max(0.0))
        .fold(0.0, f32::max)
}

struct Case {
    name: &'static str,
    color: [u8; 3],
    alpha: f32,
    filters: Vec<Filter>,
    chromium: [u8; 3],
    firefox: [u8; 3],
    /// Allowed excess beyond rounding, and why.
    chromium_excess: f32,
    firefox_excess: f32,
}

fn cases() -> Vec<Case> {
    let c = |name, color, filters: Vec<Filter>, chromium, firefox| Case {
        name,
        color,
        alpha: 1.0,
        filters,
        chromium,
        firefox,
        chromium_excess: 0.0,
        firefox_excess: 0.0,
    };
    let orange = [200, 100, 50];
    let green = [30, 220, 90];
    vec![
        c(
            "hue-rotate(90deg)",
            orange,
            vec![Filter::HueRotate(Degrees(90.0))],
            [50, 146, 35],
            [50, 146, 34],
        ),
        c(
            "saturate(2)",
            orange,
            vec![Filter::Saturate(2.0)],
            [255, 82, 0],
            [255, 82, 0],
        ),
        // The clamp between functions: fusing would give (204, 102, 51).
        c(
            "brightness(2) brightness(0.5)",
            [204, 102, 51],
            vec![Filter::Brightness(2.0), Filter::Brightness(0.5)],
            [128, 102, 51],
            [128, 102, 51],
        ),
        // Fusing would give (172, 153, 119).
        c(
            "sepia(1) brightness(0.5) on white",
            [255, 255, 255],
            vec![Filter::Sepia(1.0), Filter::Brightness(0.5)],
            [128, 128, 119],
            [128, 128, 120],
        ),
        c(
            "contrast(2) a",
            [64, 128, 192],
            vec![Filter::Contrast(2.0)],
            [1, 129, 255],
            [1, 129, 255],
        ),
        c(
            "contrast(2) b",
            [128, 128, 128],
            vec![Filter::Contrast(2.0)],
            [129, 129, 129],
            [129, 129, 129],
        ),
        c(
            "contrast(2) c",
            [192, 64, 32],
            vec![Filter::Contrast(2.0)],
            [255, 1, 0],
            [255, 1, 0],
        ),
        c(
            "grayscale(1.5)",
            orange,
            vec![Filter::Grayscale(1.5)],
            [118, 118, 118],
            [118, 118, 118],
        ),
        c(
            "grayscale(1)",
            orange,
            vec![Filter::Grayscale(1.0)],
            [118, 118, 118],
            [118, 118, 118],
        ),
        c(
            "hue-rotate(90deg) saturate(3)",
            orange,
            vec![Filter::HueRotate(Degrees(90.0)), Filter::Saturate(3.0)],
            [0, 203, 0],
            [0, 203, 0],
        ),
        c(
            "sepia(0.5)",
            [10, 200, 240],
            vec![Filter::Sepia(0.5)],
            [107, 191, 190],
            [106, 191, 189],
        ),
        c(
            "saturate(0.3)",
            green,
            vec![Filter::Saturate(0.3)],
            [128, 185, 146],
            [128, 184, 146],
        ),
        c(
            "hue-rotate(200deg)",
            green,
            vec![Filter::HueRotate(Degrees(200.0))],
            [255, 120, 198],
            [255, 120, 197],
        ),
        c(
            "contrast(0.5)",
            green,
            vec![Filter::Contrast(0.5)],
            [79, 174, 109],
            [79, 174, 109],
        ),
        // Firefox's 148 is unexplained: 8-bit rounding between the steps
        // gives 146 too (the plan's "not verified" list).
        Case {
            firefox_excess: 1.6,
            ..c(
                "saturate(3) hue-rotate(90deg)",
                orange,
                vec![Filter::Saturate(3.0), Filter::HueRotate(Degrees(90.0))],
                [0, 146, 0],
                [0, 148, 0],
            )
        },
        Case {
            alpha: 0.5,
            ..c(
                "invert(1) of rgba(255,0,0,.5)",
                [255, 0, 0],
                vec![Filter::Invert(1.0)],
                [127, 255, 255],
                [127, 255, 255],
            )
        },
        Case {
            alpha: 1.0,
            ..c(
                "opacity(0.5) of red",
                [255, 0, 0],
                vec![Filter::Opacity(0.5)],
                [255, 128, 128],
                [255, 128, 128],
            )
        },
        // Both browsers store rgba(100,50,200,.5) premultiplied in 8 bits
        // before the filter: green 50·0.5 = 25 unpremultiplies to 49.8,
        // brightened to 74.7 and drawn 164.4 (Chromium's 164); luminate
        // filters the exact colour, 165.0.
        Case {
            alpha: 0.5,
            chromium_excess: 0.6,
            ..c(
                "brightness(1.5) of rgba(100,50,200,.5)",
                [100, 50, 200],
                vec![Filter::Brightness(1.5)],
                [202, 164, 255],
                [202, 165, 255],
            )
        },
    ]
}

#[test]
fn pointwise_pixels_agree_with_browsers() {
    for case in cases() {
        let list = FilterList::new(case.filters.iter().copied());
        let ours = over_white(&list, case.color, case.alpha);
        let chromium = excess(ours, case.chromium);
        let firefox = excess(ours, case.firefox);
        assert!(
            chromium <= case.chromium_excess + 1e-3,
            "{}: ours {ours:?}, Chromium {:?}",
            case.name,
            case.chromium
        );
        // Firefox departs from the spec's arithmetic by up to one step past
        // rounding, UNEXPLAINED (amendment A1, C7): hue-rotate(90deg) 34
        // against 35.40; sepia(0.5) 106/191/189 against 106.55/190.51/
        // 190.48; saturate(0.3) 184 against 185.12; hue-rotate(200deg) 197
        // against 197.56 (and by two on saturate(3) hue-rotate(90deg),
        // above). Investigated and not reproduced by any of: exact
        // rounding, truncation, 8-bit intermediates rounded or truncated,
        // coefficients quantised to 1/64 … 1/65536 rounded or truncated
        // (best: 5 of the 7 recorded cases, 1/128 rounded).
        assert!(
            firefox <= case.firefox_excess.max(1.0) + 1e-3,
            "{}: ours {ours:?}, Firefox {:?}",
            case.name,
            case.firefox
        );
    }
}

fn blur(px: f32) -> Filter {
    Filter::Blur(Length::px(px))
}

fn shadow(x: f32, y: f32, sigma: f32, color: Color) -> Filter {
    Filter::DropShadow(DropShadow::new(Vector::new(x, y), color).with_blur(Length::px(sigma)))
}

fn list<const N: usize>(filters: [Filter; N]) -> FilterList {
    FilterList::new(filters)
}

/// The computed values both browsers gave (identical except where noted).
#[test]
fn interpolation_agrees_with_browsers() {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let cases: Vec<(FilterList, FilterList, f32, FilterList)> = vec![
        (
            list([blur(0.0)]),
            list([blur(10.0)]),
            0.5,
            list([blur(5.0)]),
        ),
        (
            list([blur(4.0)]),
            list([blur(8.0), Filter::Grayscale(1.0)]),
            0.5,
            list([blur(6.0), Filter::Grayscale(0.5)]),
        ),
        (
            FilterList::none(),
            list([Filter::Grayscale(1.0), Filter::Invert(1.0)]),
            0.5,
            list([Filter::Grayscale(0.5), Filter::Invert(0.5)]),
        ),
        (
            list([Filter::Grayscale(1.0)]),
            list([Filter::Invert(1.0)]),
            0.3,
            list([Filter::Grayscale(1.0)]),
        ),
        (
            list([Filter::Grayscale(1.0)]),
            list([Filter::Invert(1.0)]),
            0.6,
            list([Filter::Invert(1.0)]),
        ),
        (
            FilterList::none(),
            list([shadow(4.0, 4.0, 2.0, red)]),
            0.5,
            list([shadow(2.0, 2.0, 1.0, Color::from_rgba(1.0, 0.0, 0.0, 0.5))]),
        ),
        // rgb(128, 0, 128): 127.5 serialised.
        (
            list([shadow(0.0, 0.0, 0.0, red)]),
            list([shadow(0.0, 0.0, 0.0, blue)]),
            0.5,
            list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.5, 0.0, 0.5))]),
        ),
        (
            list([Filter::HueRotate(Degrees(0.0))]),
            list([Filter::HueRotate(Degrees(720.0))]),
            0.25,
            list([Filter::HueRotate(Degrees(180.0))]),
        ),
        (
            list([Filter::Invert(1.0), blur(4.0)]),
            list([Filter::Invert(0.0)]),
            0.5,
            list([Filter::Invert(0.5), blur(2.0)]),
        ),
        (
            list([blur(4.0), Filter::Invert(1.0)]),
            list([Filter::Invert(0.0)]),
            0.5,
            list([Filter::Invert(0.0)]),
        ),
        (
            list([Filter::Grayscale(0.5)]),
            list([Filter::Grayscale(2.0)]),
            0.5,
            list([Filter::Grayscale(0.75)]),
        ),
        (
            list([Filter::Opacity(0.2)]),
            FilterList::none(),
            0.5,
            list([Filter::Opacity(0.6)]),
        ),
        (
            list([Filter::Brightness(0.0)]),
            list([Filter::Brightness(1.0)]),
            -0.5,
            list([Filter::Brightness(0.0)]),
        ),
        (
            list([blur(4.0)]),
            list([blur(8.0)]),
            -1.0,
            list([blur(0.0)]),
        ),
        // rgba(85, 0, 170, 0.753) (Chromium) / 0.75 (Firefox):
        // premultiplied (0.5, 0, 0, 0.5) → (0, 0, 1, 1) is (0.25, 0, 0.5,
        // 0.75), unpremultiplied (1/3, 0, 2/3).
        (
            list([shadow(2.0, 2.0, 0.0, Color::from_rgba(1.0, 0.0, 0.0, 0.5))]),
            list([shadow(2.0, 2.0, 0.0, blue)]),
            0.5,
            list([shadow(
                2.0,
                2.0,
                0.0,
                Color::from_rgba(1.0 / 3.0, 0.0, 2.0 / 3.0, 0.75),
            )]),
        ),
        (
            list([Filter::Grayscale(1.0), blur(2.0)]),
            list([Filter::Grayscale(0.0), blur(4.0), blur(6.0)]),
            0.5,
            list([Filter::Grayscale(0.5), blur(3.0), blur(3.0)]),
        ),
        (
            list([Filter::HueRotate(Degrees(10.0))]),
            list([Filter::HueRotate(Degrees(360.0))]),
            0.5,
            list([Filter::HueRotate(Degrees(185.0))]),
        ),
    ];
    for (a, b, t, want) in cases {
        let got = a.interpolate(&b, t);
        assert_eq!(
            got.filters().len(),
            want.filters().len(),
            "{a:?} → {b:?} at {t}"
        );
        for (g, w) in got.filters().iter().zip(want.filters()) {
            assert!(close(g, w), "{a:?} → {b:?} at {t}: {got:?}, want {want:?}");
        }
    }
}

fn close(a: &Filter, b: &Filter) -> bool {
    let near = |x: f32, y: f32| (x - y).abs() < 1e-5;
    match (a, b) {
        (Filter::Blur(x), Filter::Blur(y)) => near(x.to_px(), y.to_px()),
        (Filter::HueRotate(x), Filter::HueRotate(y)) => near(x.0, y.0),
        (Filter::DropShadow(x), Filter::DropShadow(y)) => {
            let (cx, cy) = (x.color(), y.color());
            near(x.offset().x, y.offset().x)
                && near(x.offset().y, y.offset().y)
                && near(x.blur().to_px(), y.blur().to_px())
                && near(cx.r, cy.r)
                && near(cx.g, cy.g)
                && near(cx.b, cy.b)
                && near(cx.a, cy.a)
        }
        (x, y) if x.kind() == y.kind() => {
            let amount = |f: &Filter| match *f {
                Filter::Brightness(v)
                | Filter::Contrast(v)
                | Filter::Grayscale(v)
                | Filter::Invert(v)
                | Filter::Opacity(v)
                | Filter::Saturate(v)
                | Filter::Sepia(v) => v,
                _ => unreachable!(),
            };
            near(amount(x), amount(y))
        }
        _ => false,
    }
}
