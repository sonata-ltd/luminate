//! Luminate's gradients against what Chromium 158 and Firefox 160 drew for
//! the same CSS, recorded once by the gitignored harness
//! (`tools/browser-harness/`; the vectors and their provenance are in
//! `texture_cache/tests/data/browser_vectors.json`). Browsers are an
//! interoperability check, not ground truth: where they depart from the
//! pinned CSS texts (gamut mapping, the zero-period average) the
//! difference is asserted and documented, not hidden.

use iced_animate::gradient::{
    ColorSpace, Component, Encoding, Gradient, HueMethod, Interpolation, LineOffset, PolarSpace,
    Position, RectangularSpace, Side, StopColor,
};
use iced_animate::values::LengthPercentage;
use iced_core::{Color, Size};

/// One 8-bit store of our value against a browser's byte: either neighbour
/// of a value near a half-level (the testkit's `ROUNDING`; `iced_animate`'s
/// tests cannot use `luminate_testkit`, which depends on this crate).
const ROUNDING_LEVELS: u8 = 1;

/// Our gradient against Chromium's 8-bit output where both stay in gamut:
/// Chromium converts in its own `f32` pipeline and stores once, so up to
/// two levels apart (the testkit's `GPU_VS_REFERENCE`).
const BROWSER_LEVELS: u8 = 2;

const XS: [usize; 9] = [0, 32, 64, 96, 128, 160, 192, 224, 255];

/// Chromium's samples (Firefox's are within 1–2 of them, recorded beside).
const CHROMIUM: [(&str, [[u8; 3]; 9]); 4] = [
    (
        "g1",
        [
            [11, 170, 18],
            [0, 170, 78],
            [0, 168, 118],
            [0, 161, 153],
            [0, 150, 186],
            [0, 134, 215],
            [0, 112, 237],
            [0, 85, 251],
            [33, 52, 255],
        ],
    ),
    ("z1", [[0, 0, 255]; 9]),
    ("z2", [[0, 0, 255]; 9]),
    ("h0", [[0, 0, 255]; 9]),
];

fn row(g: &Gradient) -> Vec<[u8; 3]> {
    let r = g.resolve(Size::new(256.0, 16.0)).unwrap();
    XS.iter()
        .map(|&x| {
            let c = r.sample_at([x as f64 + 0.5, 8.0], Encoding::Srgb);
            // Over white.
            [0, 1, 2].map(|i| ((c[i] + (1.0 - c[3])) * 255.0).round() as u8)
        })
        .collect()
}

fn hex(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb8(r, g, b)
}

fn worst(a: &[[u8; 3]], b: &[[u8; 3]]) -> u8 {
    a.iter()
        .zip(b)
        .flat_map(|(p, q)| (0..3).map(move |i| p[i].abs_diff(q[i])))
        .max()
        .unwrap()
}

/// `linear-gradient(to right, red, 0%, blue)`: a hint on the first stop is
/// the limit C = 1: blue from the start. Browsers agree.
#[test]
fn a_hint_on_a_stop_matches_browsers() {
    let g = Gradient::linear(Side::Right)
        .stop(hex(255, 0, 0))
        .hint(LineOffset::fraction(0.0))
        .stop(hex(0, 0, 255));
    let ours = row(&g);
    assert_eq!(worst(&ours[1..], &CHROMIUM[3].1[1..]), 0, "{ours:?}");
}

/// `conic-gradient(at 50% 100%, red -50%, yellow 150%)` 2 px either side of
/// straight up: browsers draw (255, 67, 0) and (255, 189, 0), the stop
/// rules' values near #f40 and #fb0, not the draft example's #f50/#fa0.
#[test]
fn the_conic_example_matches_browsers_not_the_drafts_numbers() {
    let g = Gradient::conic(
        iced_core::Degrees(0.0),
        Position::new(
            LengthPercentage::fraction(0.5),
            LengthPercentage::fraction(1.0),
        ),
    )
    .stop_at(hex(255, 0, 0), LineOffset::fraction(-0.5))
    .stop_at(hex(255, 255, 0), LineOffset::fraction(1.5));
    let r = g.resolve(Size::new(256.0, 16.0)).unwrap();
    let at = |x: f64| {
        let c = r.sample_at([x + 0.5, 1.5], Encoding::Srgb);
        [0, 1, 2].map(|i| (c[i] * 255.0).round() as u8)
    };
    let (right, left) = (at(130.0), at(126.0));
    assert!(
        right[1].abs_diff(67) <= ROUNDING_LEVELS && left[1].abs_diff(189) <= ROUNDING_LEVELS,
        "{right:?} {left:?} (one store against the browser's byte)"
    );
}

/// Zero-period repeating gradients: the texts say the evenly-spaced
/// average (rgb(75%, 50%, 75%) for red, white, blue); both browsers draw the
/// last stop. Luminate follows the texts, and this documents the gap.
#[test]
fn zero_period_repeating_gradients_follow_the_texts_not_browsers() {
    let g = Gradient::linear(Side::Right)
        .stop_at(hex(255, 0, 0), 0.0)
        .stop_at(hex(255, 255, 255), 0.0)
        .stop_at(hex(0, 0, 255), 0.0)
        .with_repeating(true);
    let ours = row(&g);
    assert_eq!(ours[0], [191, 128, 191]);
    assert_eq!(CHROMIUM[1].1[0], [0, 0, 255]);
}

/// `in oklch` from #1A1 to #23F: out of sRGB mid-way. Browsers clip; the
/// texts gamut map (Ray Trace). Where the line stays in gamut the two agree
/// closely; the measured gap elsewhere is the difference between clipping
/// and mapping, recorded here.
#[test]
fn an_out_of_gamut_oklch_line_maps_where_browsers_clip() {
    let g = Gradient::linear(Side::Right)
        .stop(hex(0x11, 0xaa, 0x11))
        .stop(hex(0x22, 0x33, 0xff))
        .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter));
    let ours = row(&g);
    let browser = CHROMIUM[0].1;
    // The ends are in gamut.
    assert!(
        worst(&ours[..1], &browser[..1]) <= BROWSER_LEVELS,
        "{ours:?} (Chromium's f32 pipeline: <= {BROWSER_LEVELS} levels)"
    );
    assert!(
        worst(&ours[8..], &browser[8..]) <= BROWSER_LEVELS,
        "{ours:?} (Chromium's f32 pipeline: <= {BROWSER_LEVELS} levels)"
    );
    // In between, mapping lowers chroma where clipping does not.
    let gap = worst(&ours, &browser);
    assert!(gap > 2, "mapping and clipping differ here: {ours:?}");
}

#[test]
fn unused_spaces_compile() {
    let _ = StopColor::new(
        ColorSpace::Oklab,
        [Component::Value(0.5); 3],
        Component::Value(1.0),
    );
    let _ = Interpolation::Rectangular(RectangularSpace::Oklab);
}
