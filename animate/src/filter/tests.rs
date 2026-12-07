//! The filter arithmetic: used values, the §13.1 and §9.6–9.7 matrices,
//! exact fusion, the kernel's limits, plans and their regions, and §14.1
//! interpolation (the browser-measured cases are in
//! `tests/filter_browser_vectors.rs`; the comparisons with the independent
//! reference in `tests/filter_reference.rs`).

use iced_core::{Color, Degrees, Rectangle, Vector};

use super::chain::{IntermediatePrecision, Pass, TexelRect};
use super::kernel::{self, Accuracy, Axis};
use super::matrix::{self, ColorMatrix, FUSION_SLACK, MatrixPass};
use super::{DropShadow, Filter, FilterKind, FilterList};
use crate::transform::Interpolate;
use crate::values::Length;

/// A small deterministic generator for the property tests.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random pointwise function, amounts over CSS's usual range and past it.
pub(super) fn random_pointwise(rng: &mut Rng) -> Filter {
    let amount = |rng: &mut Rng| (rng.unit() * 3.0) as f32;
    match rng.below(8) {
        0 => Filter::Brightness(amount(rng)),
        1 => Filter::Contrast(amount(rng)),
        2 => Filter::Grayscale(amount(rng)),
        3 => Filter::HueRotate(Degrees(((rng.unit() - 0.5) * 1440.0) as f32)),
        4 => Filter::Invert(amount(rng)),
        5 => Filter::Opacity(amount(rng)),
        6 => Filter::Saturate(amount(rng)),
        _ => Filter::Sepia(amount(rng)),
    }
}

fn blur(px: f32) -> Filter {
    Filter::Blur(Length::px(px))
}

fn shadow(x: f32, y: f32, sigma: f32, color: Color) -> Filter {
    Filter::DropShadow(DropShadow::new(Vector::new(x, y), color).with_blur(Length::px(sigma)))
}

// ---- used values ----------------------------------------------------

/// F8: the four "UAs must clamp" amounts clamp to 1 when a list is made
/// (before any interpolation); the others keep any non-negative amount.
#[test]
fn amounts_over_one_clamp_where_css_says() {
    let list = FilterList::new([
        Filter::Grayscale(2.0),
        Filter::Invert(1.5),
        Filter::Opacity(7.0),
        Filter::Sepia(1.0001),
        Filter::Brightness(3.0),
        Filter::Contrast(4.0),
        Filter::Saturate(5.0),
        Filter::HueRotate(Degrees(1000.0)),
        blur(1e6),
    ]);
    assert_eq!(
        list.filters(),
        &[
            Filter::Grayscale(1.0),
            Filter::Invert(1.0),
            Filter::Opacity(1.0),
            Filter::Sepia(1.0),
            Filter::Brightness(3.0),
            Filter::Contrast(4.0),
            Filter::Saturate(5.0),
            // Never normalised (F7).
            Filter::HueRotate(Degrees(1000.0)),
            blur(1e6),
        ]
    );
}

/// A shadow's colour is a used colour: components clamp to `0..=1`.
#[test]
fn shadow_colours_clamp() {
    let list = FilterList::new([shadow(
        1.0,
        2.0,
        3.0,
        Color {
            r: 1.5,
            g: -0.25,
            b: 0.5,
            a: 2.0,
        },
    )]);
    assert_eq!(
        list.filters(),
        &[shadow(1.0, 2.0, 3.0, Color::from_rgba(1.0, 0.0, 0.5, 1.0))]
    );
}

/// A negative amount is a programming error (CSS rejects it).
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "negative")]
fn negative_amounts_assert_in_debug() {
    let _ = FilterList::new([Filter::Brightness(-0.5)]);
}

/// A non-finite number is a programming error.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "non-finite")]
fn non_finite_numbers_assert_in_debug() {
    let _ = FilterList::new([Filter::HueRotate(Degrees(f32::NAN))]);
}

/// In release, the documented degradations: negatives clamp to 0, a
/// function with a non-finite number is its identity.
#[cfg(not(debug_assertions))]
#[test]
fn programming_errors_degrade_in_release() {
    let list = FilterList::new([
        Filter::Brightness(-0.5),
        blur(-3.0),
        Filter::Sepia(f32::NAN),
        Filter::HueRotate(Degrees(f32::INFINITY)),
        shadow(f32::NAN, 0.0, 0.0, Color::BLACK),
        shadow(1.0, 1.0, -2.0, Color::BLACK),
        Filter::Contrast(f32::NEG_INFINITY),
    ]);
    assert_eq!(
        list.filters(),
        &[
            Filter::Brightness(0.0),
            blur(0.0),
            Filter::Sepia(0.0),
            Filter::HueRotate(Degrees(0.0)),
            FilterKind::DropShadow.identity(),
            shadow(1.0, 1.0, 0.0, Color::BLACK),
            Filter::Contrast(1.0),
        ]
    );
}

/// §6.1: omitted arguments and initial values for interpolation.
#[test]
fn omitted_values_and_identities_follow_section_6() {
    use FilterKind as K;
    assert_eq!(K::Blur.omitted(), Some(blur(0.0)));
    assert_eq!(K::Grayscale.omitted(), Some(Filter::Grayscale(1.0)));
    assert_eq!(K::Invert.omitted(), Some(Filter::Invert(1.0)));
    assert_eq!(K::Sepia.omitted(), Some(Filter::Sepia(1.0)));
    assert_eq!(K::Opacity.omitted(), Some(Filter::Opacity(1.0)));
    assert_eq!(K::Brightness.omitted(), Some(Filter::Brightness(1.0)));
    assert_eq!(
        K::HueRotate.omitted(),
        Some(Filter::HueRotate(Degrees(0.0)))
    );
    assert_eq!(K::DropShadow.omitted(), None);
    assert_eq!(K::Grayscale.identity(), Filter::Grayscale(0.0));
    assert_eq!(K::Opacity.identity(), Filter::Opacity(1.0));
    assert_eq!(
        K::DropShadow.identity(),
        shadow(0.0, 0.0, 0.0, Color::TRANSPARENT)
    );
    for kind in [
        K::Blur,
        K::Brightness,
        K::Contrast,
        K::DropShadow,
        K::Grayscale,
        K::HueRotate,
        K::Invert,
        K::Opacity,
        K::Saturate,
        K::Sepia,
    ] {
        assert!(kind.identity().is_identity(), "{kind:?}");
        assert_eq!(kind.identity().kind(), kind);
    }
    assert!(Filter::HueRotate(Degrees(720.0)).is_identity());
    assert!(!Filter::HueRotate(Degrees(360.5)).is_identity());
    assert!(shadow(30.0, 0.0, 4.0, Color::TRANSPARENT).is_identity());
    assert!(!shadow(0.0, 0.0, 0.0, Color::BLACK).is_identity());
    assert!(FilterList::none().is_identity());
    assert!(FilterList::new([Filter::Grayscale(0.0), blur(0.0)]).is_identity());
}

#[test]
fn fluent_builders_chain_filters_in_order() {
    let ds = DropShadow::new(Vector::new(2.0, 4.0), Color::BLACK).with_blur(Length::px(6.0));
    let built = FilterList::none()
        .blur(12.0)
        .brightness(1.1)
        .contrast(0.9)
        .grayscale(0.5)
        .hue_rotate(Degrees(45.0))
        .invert(0.25)
        .opacity(0.8)
        .saturate(1.5)
        .sepia(0.2)
        .drop_shadow(ds);

    let expected = FilterList::new([
        blur(12.0),
        Filter::Brightness(1.1),
        Filter::Contrast(0.9),
        Filter::Grayscale(0.5),
        Filter::HueRotate(Degrees(45.0)),
        Filter::Invert(0.25),
        Filter::Opacity(0.8),
        Filter::Saturate(1.5),
        Filter::Sepia(0.2),
        Filter::DropShadow(ds),
    ]);

    assert_eq!(built, expected);
}

// ---- matrices -------------------------------------------------------

fn rows(filter: Filter) -> [[f64; 5]; 4] {
    *ColorMatrix::of(&filter)
        .expect("a pointwise function")
        .rows()
}

fn close(a: [[f64; 5]; 4], b: [[f64; 5]; 4]) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() < 1e-12)
}

/// §13.1.1 and §13.1.2 at amounts 0, ½ and 1, typed from the text.
#[test]
fn grayscale_and_sepia_follow_section_13() {
    for amount in [0.0_f32, 0.5, 1.0] {
        let k = 1.0 - f64::from(amount);
        let gray = [
            [
                0.2126 + 0.7874 * k,
                0.7152 - 0.7152 * k,
                0.0722 - 0.0722 * k,
                0.0,
                0.0,
            ],
            [
                0.2126 - 0.2126 * k,
                0.7152 + 0.2848 * k,
                0.0722 - 0.0722 * k,
                0.0,
                0.0,
            ],
            [
                0.2126 - 0.2126 * k,
                0.7152 - 0.7152 * k,
                0.0722 + 0.9278 * k,
                0.0,
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ];
        assert!(
            close(rows(Filter::Grayscale(amount)), gray),
            "grayscale {amount}"
        );
        let sepia = [
            [
                0.393 + 0.607 * k,
                0.769 - 0.769 * k,
                0.189 - 0.189 * k,
                0.0,
                0.0,
            ],
            [
                0.349 - 0.349 * k,
                0.686 + 0.314 * k,
                0.168 - 0.168 * k,
                0.0,
                0.0,
            ],
            [
                0.272 - 0.272 * k,
                0.534 - 0.534 * k,
                0.131 + 0.869 * k,
                0.0,
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ];
        assert!(close(rows(Filter::Sepia(amount)), sepia), "sepia {amount}");
    }
}

/// §9.6 saturate, and the transfer functions reduced to affine form:
/// invert's table `[a, 1 − a]`, opacity's `[0, a]`, brightness's and
/// contrast's linear functions.
#[test]
fn saturate_and_transfer_functions_follow_section_9() {
    let s = f64::from(0.3_f32);
    assert!(close(
        rows(Filter::Saturate(0.3)),
        [
            [
                0.213 + 0.787 * s,
                0.715 - 0.715 * s,
                0.072 - 0.072 * s,
                0.0,
                0.0
            ],
            [
                0.213 - 0.213 * s,
                0.715 + 0.285 * s,
                0.072 - 0.072 * s,
                0.0,
                0.0
            ],
            [
                0.213 - 0.213 * s,
                0.715 - 0.715 * s,
                0.072 + 0.928 * s,
                0.0,
                0.0
            ],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ]
    ));
    let a = 0.25;
    assert!(close(
        rows(Filter::Invert(0.25)),
        [
            [1.0 - 2.0 * a, 0.0, 0.0, 0.0, a],
            [0.0, 1.0 - 2.0 * a, 0.0, 0.0, a],
            [0.0, 0.0, 1.0 - 2.0 * a, 0.0, a],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ]
    ));
    assert!(close(
        rows(Filter::Opacity(0.25)),
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.25, 0.0],
        ]
    ));
    assert!(close(
        rows(Filter::Brightness(1.5)),
        [
            [1.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ]
    ));
    assert!(close(
        rows(Filter::Contrast(2.0)),
        [
            [2.0, 0.0, 0.0, 0.0, -0.5],
            [0.0, 2.0, 0.0, 0.0, -0.5],
            [0.0, 0.0, 2.0, 0.0, -0.5],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ]
    ));
    // Used values: invert(1.5) is invert(1).
    assert!(close(rows(Filter::Invert(1.5)), rows(Filter::Invert(1.0))));
}

/// F4: hue-rotate follows §9.6's 3-decimal matrix, not the prose's worked
/// a00 (0.2127 + cos·0.7873 − sin·0.2127), which contradicts it.
#[test]
fn hue_rotate_follows_the_matrix_not_the_prose() {
    let theta = 45.0_f64.to_radians();
    let (sin, cos) = theta.sin_cos();
    let matrix_a00 = 0.213 + cos * 0.787 - sin * 0.213;
    let prose_a00 = 0.2127 + cos * 0.7873 - sin * 0.2127;
    let got = rows(Filter::HueRotate(Degrees(45.0)))[0][0];
    assert!((got - matrix_a00).abs() < 1e-12, "{got} vs {matrix_a00}");
    assert!(
        (got - prose_a00).abs() > 1e-4,
        "the prose's value: {prose_a00}"
    );
    // The whole §9.6 matrix at 90°: base + 0·cos + 1·sin.
    let want = [
        [0.213 - 0.213, 0.715 - 0.715, 0.072 + 0.928, 0.0, 0.0],
        [0.213 + 0.143, 0.715 + 0.140, 0.072 - 0.283, 0.0, 0.0],
        [0.213 - 0.787, 0.715 + 0.715, 0.072 + 0.072, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
    ];
    let got = rows(Filter::HueRotate(Degrees(90.0)));
    assert!(
        got.iter()
            .flatten()
            .zip(want.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 1e-12),
        "{got:?}"
    );
    // Huge angles reduce mod 360 in f64 before the trigonometry.
    assert!(close(
        rows(Filter::HueRotate(Degrees(90.0 + 360.0 * 1000.0))),
        rows(Filter::HueRotate(Degrees(90.0)))
    ));
}

/// grayscale(1) is not saturate(0): the text's two luminance sets.
#[test]
fn grayscale_one_differs_from_saturate_zero() {
    let g = rows(Filter::Grayscale(1.0));
    let s = rows(Filter::Saturate(0.0));
    assert!((g[0][0] - 0.2126).abs() < 1e-15);
    assert!((s[0][0] - 0.213).abs() < 1e-15);
}

/// No function moves alpha off 0: every alpha row is `(0, 0, 0, a, 0)`.
#[test]
fn alpha_rows_have_no_constant_or_colour_terms() {
    let mut rng = Rng::new(7);
    for _ in 0..500 {
        let f = super::used(random_pointwise(&mut rng));
        let alpha = rows(f)[3];
        assert_eq!(&alpha[..3], &[0.0; 3], "{f:?}");
        assert_eq!(alpha[4], 0.0, "{f:?}");
        assert!((0.0..=1.0).contains(&alpha[3]), "{f:?}");
    }
}

/// The range test: exact over the cube's vertices.
#[test]
fn overshoot_is_exact_over_the_cube() {
    // Range-preserving whatever the amount.
    for f in [
        Filter::Grayscale(0.7),
        Filter::Invert(0.3),
        Filter::Opacity(0.4),
        Filter::Saturate(1.0),
        Filter::Brightness(0.6),
        Filter::Contrast(0.9),
    ] {
        assert!(ColorMatrix::of(&f).unwrap().overshoot() <= 1e-15, "{f:?}");
    }
    // sepia(1) maps white to (1.351, 1.203, 0.937).
    let sepia = ColorMatrix::of(&Filter::Sepia(1.0)).unwrap();
    assert!(
        (sepia.overshoot() - 0.351).abs() < 1e-12,
        "{}",
        sepia.overshoot()
    );
    let bright = ColorMatrix::of(&Filter::Brightness(1.5)).unwrap();
    assert!((bright.overshoot() - 0.5).abs() < 1e-15);
    // contrast(2): 0 maps to −0.5.
    let contrast = ColorMatrix::of(&Filter::Contrast(2.0)).unwrap();
    assert!((contrast.overshoot() - 0.5).abs() < 1e-15);
    // A brute-force check over a grid of the cube agrees from below.
    let mut rng = Rng::new(11);
    for _ in 0..200 {
        let m = ColorMatrix::of(&super::used(random_pointwise(&mut rng))).unwrap();
        let mut seen = 0.0_f64;
        for i in 0..16 {
            let v = [i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1].map(f64::from);
            for c in m.apply(v) {
                seen = seen.max(-c).max(c - 1.0);
            }
        }
        assert!((m.overshoot() - seen).abs() < 1e-12, "{m:?}");
    }
}

/// F3/F5: clamps between functions are kept (browsers measured
/// `brightness(2) brightness(0.5)` and `sepia(1) brightness(0.5)` clamping
/// in between) and dropped only where they are identities.
#[test]
fn fusion_keeps_every_clamp_that_matters() {
    let m = |f: Filter| ColorMatrix::of(&f).unwrap();
    // Range-preserving runs fuse into one stage.
    assert_eq!(
        matrix::fuse(&[
            m(Filter::Grayscale(1.0)),
            m(Filter::Invert(0.5)),
            m(Filter::Opacity(0.5)),
            m(Filter::Saturate(0.3))
        ])
        .len(),
        1
    );
    // A clamp after an expanding step stays.
    assert_eq!(
        matrix::fuse(&[m(Filter::Brightness(2.0)), m(Filter::Brightness(0.5))]).len(),
        2
    );
    assert_eq!(
        matrix::fuse(&[m(Filter::Sepia(1.0)), m(Filter::Brightness(0.5))]).len(),
        2
    );
    // An expanding step last fuses onto a preserving run before it.
    assert_eq!(
        matrix::fuse(&[m(Filter::Grayscale(1.0)), m(Filter::Brightness(2.0))]).len(),
        1
    );
    // Identities vanish, alone or fused.
    assert_eq!(matrix::fuse(&[m(Filter::Grayscale(0.0))]), []);
    assert_eq!(matrix::fuse(&[m(Filter::HueRotate(Degrees(360.0)))]), []);
    assert!(
        matrix::fuse(&[m(Filter::Brightness(0.5)), m(Filter::Brightness(2.0))]).is_empty(),
        "x·0.5·2, no clamp between (0.5 preserves range): the identity"
    );
}

/// Fusion is exact: random chains, fused, against the clamped sequence,
/// both in `f64`, at the cube's vertices, its centre and random points.
#[test]
fn fused_stages_equal_the_clamped_sequence() {
    let clamp = |v: [f64; 4]| v.map(|c| c.clamp(0.0, 1.0));
    let mut rng = Rng::new(3);
    let mut worst = 0.0_f64;
    for _ in 0..3000 {
        let n = 1 + rng.below(6) as usize;
        let chain: Vec<ColorMatrix> = (0..n)
            .map(|_| ColorMatrix::of(&super::used(random_pointwise(&mut rng))).unwrap())
            .collect();
        let stages = matrix::fuse(&chain);
        for k in 0..20 {
            let c: [f64; 4] = if k < 16 {
                [k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1].map(f64::from)
            } else {
                std::array::from_fn(|_| rng.unit())
            };
            let sequential = chain.iter().fold(c, |v, m| clamp(m.apply(v)));
            let fused = stages.iter().fold(c, |v, m| clamp(m.apply(v)));
            for i in 0..4 {
                worst = worst.max((sequential[i] - fused[i]).abs());
            }
        }
    }
    assert!(worst <= FUSION_SLACK, "worst {worst:e}");
}

/// The pass on premultiplied texels: transparent stays transparent, and
/// colour is unpremultiplied before the matrices (§9.6).
#[test]
fn matrix_pass_works_on_unpremultiplied_colour() {
    let plan = FilterList::new([Filter::Invert(1.0)]).plan(1.0);
    let Pass::Matrix(pass) = &plan.passes()[0] else {
        panic!("{plan:?}")
    };
    // rgba(255, 0, 0, 0.5) premultiplied: inverted to (0, 1, 1) at 0.5.
    assert_eq!(pass.apply([0.5, 0.0, 0.0, 0.5]), [0.0, 0.5, 0.5, 0.5]);
    assert_eq!(pass.apply([0.0; 4]), [0.0; 4]);
    // A stored colour past its alpha (rounding) unpremultiplies clamped.
    let out = pass.apply([0.3, 0.0, 0.0, 0.2]);
    assert_eq!(out, [0.0, 0.2, 0.2, 0.2]);
    let _ = MatrixPass::new(Vec::new());
}

// ---- the kernel -----------------------------------------------------

/// σ = 0 is the identity; a fractional offset is linear interpolation
/// (the area shift of square texels); an integer offset a pure shift.
#[test]
fn the_kernel_at_zero_sigma_is_the_tent() {
    for level in Accuracy::ALL {
        assert!(Axis::new(0.0, 0.0, level).is_identity());
        let quarter = Axis::new(0.0, 0.25, level);
        // out[x] = 0.75·in[x] + 0.25·in[x − 1]
        assert_eq!(quarter.taps().first(), -1);
        assert_eq!(quarter.taps().weights(), &[0.25, 0.75]);
        let three = Axis::new(0.0, 3.0, level);
        assert_eq!(three.taps().first(), -3);
        assert_eq!(three.taps().weights(), &[1.0]);
    }
    assert_eq!(kernel::weight(0.0, 0.25), 0.75);
    assert_eq!(kernel::weight(0.0, 1.5), 0.0);
}

/// Continuity at σ → 0: the taps approach the identity's, with no floor.
/// The centre tap leaves 1 linearly, as `1 − 2σφ(0)` (the mass a square
/// texel's Gaussian spreads into its neighbours' squares).
#[test]
fn the_kernel_is_continuous_as_sigma_leaves_zero() {
    let two_phi0 = 2.0 / (2.0 * std::f64::consts::PI).sqrt();
    for sigma in [0.1, 0.03, 0.01, 0.001] {
        let axis = Axis::new(sigma, 0.0, Accuracy::Standard);
        let taps = axis.taps();
        let centre = taps.weights()[usize::try_from(-taps.first()).unwrap()];
        let off = 1.0 - f64::from(centre);
        assert!((off - two_phi0 * sigma).abs() < 1e-6, "σ {sigma}: {off}");
    }
    // σ = 0.01 still blurs a little: no quantisation to a floor.
    assert!(!Axis::new(0.01, 0.0, Accuracy::Standard).is_identity());
}

/// Taps sum to 1 in `f32` (renormalised after truncation), and the
/// truncation keeps all but the bounded tail.
#[test]
fn taps_are_normalised_and_truncated_where_documented() {
    for level in Accuracy::ALL {
        for sigma in [0.5, 1.0, 2.7, 5.9, 6.0, 13.0, 40.0, 300.0, 1e5] {
            for shift in [0.0, 0.5, -2.3, 17.75] {
                let axis = Axis::new(sigma, shift, level);
                if level == Accuracy::Exact && sigma > 1e3 {
                    continue;
                }
                let taps = axis.taps();
                let sum: f64 = taps.weights().iter().map(|w| f64::from(*w)).sum();
                assert!(
                    (sum - 1.0).abs() < 1e-6,
                    "{level:?} σ {sigma} shift {shift}: {sum}"
                );
                assert!(taps.weights().iter().all(|w| *w > 0.0));
            }
        }
    }
    // Before renormalisation the kept mass is at least 1 − 2·(1 − Φ(T)).
    for (level, tail) in [(Accuracy::Standard, 4.66e-4), (Accuracy::Fine, 6.8e-6)] {
        for sigma in [0.7, 3.0, 5.5] {
            let reach = level.truncation() * sigma + 1.0;
            let kept: f64 = (-200..=200)
                .map(f64::from)
                .filter(|t| t.abs() <= reach)
                .map(|t| kernel::weight(sigma, t))
                .sum();
            assert!(kept >= 1.0 - tail, "{level:?} σ {sigma}: {kept}");
        }
    }
}

/// Reconstruction (C2): the cubic B-spline's weights sum to 1, their mean
/// is the read point exactly and their variance exactly 1/3 at every
/// phase — so no phase blurs more than another.
#[test]
fn reconstruction_moments_are_the_same_at_every_phase() {
    for shift in [0.0, 0.37, -5.5] {
        let axis = Axis::new(40.0, shift, Accuracy::Standard);
        let d = i64::try_from(axis.downscale()).expect("8");
        assert_eq!(d, 8);
        for x in -20..20 {
            let (m, w) = axis.reconstruction(x).expect("reduced");
            let w = w.map(f64::from);
            let u = (x as f64 - shift - (d as f64 - 1.0) / 2.0) / d as f64;
            let sum: f64 = w.iter().sum();
            let mean: f64 = (0..4).map(|i| (m + i) as f64 * w[i as usize]).sum();
            let var: f64 = (0..4)
                .map(|i| ((m + i) as f64 - u).powi(2) * w[i as usize])
                .sum();
            assert!((sum - 1.0).abs() < 1e-6, "{sum}");
            assert!((mean - u).abs() < 1e-6, "x {x}: {mean} vs {u}");
            assert!((var - 1.0 / 3.0).abs() < 1e-6, "x {x}: {var}");
        }
    }
}

/// The reduction grows with σ, without a cap below i64's: the reduced σ
/// stays at the level's ratio, and the tap table stays bounded, at any σ.
#[test]
fn any_sigma_runs_with_bounded_taps() {
    for (sigma, halvings) in [
        (5.99, 0),
        (6.0, 1),
        (11.9, 1),
        (12.0, 2),
        (24.0, 3),
        (1e9, 28),
    ] {
        assert_eq!(
            kernel::halvings_for(sigma, Accuracy::Standard),
            halvings,
            "σ {sigma}"
        );
    }
    for sigma in [1e3, 1e6, 1e12, 1e18, 1e25, 1e38] {
        for level in [Accuracy::Standard, Accuracy::Finest] {
            let axis = Axis::new(sigma, 0.0, level);
            // At most 2·(T·2r + 2) + 1 reduced taps: 317 for the finest.
            assert!(
                axis.taps().weights().len() <= 317,
                "{sigma}: {}",
                axis.work()
            );
            assert!(axis.halvings() <= kernel::MAX_HALVINGS);
            let (lo, hi) = axis.window();
            assert!(lo < 0 && hi > 0);
        }
    }
    // Past 2⁶² halvings the table ends where no i64 positions can reach,
    // unnormalised: an extreme blur attenuates, it is not renormalised.
    let extreme = Axis::new(1e38, 0.0, Accuracy::Standard);
    assert_eq!(extreme.halvings(), kernel::MAX_HALVINGS);
    let mass: f64 = extreme.taps().weights().iter().map(|w| f64::from(*w)).sum();
    assert!(mass < 1e-15, "{mass}");
}

/// The prefilter's composed `[1, 3, 3, 1]/8` halvings: moments.
#[test]
fn downscale_and_prefilter() {
    assert_eq!(
        kernel::prefilter(2),
        vec![(-1, 0.125), (0, 0.375), (1, 0.375), (2, 0.125)]
    );
    for d in [1_u32, 2, 4, 8] {
        let taps = kernel::prefilter(d);
        let sum: f64 = taps.iter().map(|t| t.1).sum();
        let mean: f64 = taps.iter().map(|&(o, w)| o as f64 * w).sum();
        let var: f64 = taps
            .iter()
            .map(|&(o, w)| (o as f64 - mean).powi(2) * w)
            .sum();
        let d = f64::from(d);
        assert!((sum - 1.0).abs() < 1e-15);
        assert!((mean - (d - 1.0) / 2.0).abs() < 1e-12);
        assert!((var - (d * d - 1.0) / 4.0).abs() < 1e-12);
    }
}

/// C5: a blur followed by a high gain is planned more exactly; default
/// `plan` caps escalation at `DEFAULT_MAX_WORK` so ordinary UI vibrancy
/// filters never hit a tap-count cliff, while `plan_exact` escalates up to
/// `MAX_EXACT_WORK` to meet `ERROR_BUDGET`.
#[test]
fn gains_after_a_blur_choose_its_accuracy() {
    let level_default = |list: &FilterList| match &list.plan(1.0).passes()[0] {
        Pass::Blur(b) => (b.accuracy(), b.x().work().max(b.y().work())),
        other => panic!("{other:?}"),
    };
    let level_exact = |list: &FilterList| match &list.plan_exact(1.0).passes()[0] {
        Pass::Blur(b) => b.accuracy(),
        other => panic!("{other:?}"),
    };
    assert_eq!(
        level_default(&FilterList::new([blur(20.0)])).0,
        Accuracy::Standard
    );
    // Ordinary UI vibrancy filter (`blur(20px) contrast(3) saturate(2)`):
    // stays within DEFAULT_MAX_WORK instead of escalating to Finest (263 taps).
    let vibrancy = FilterList::new([blur(20.0), Filter::Contrast(3.0), Filter::Saturate(2.0)]);
    let (vib_level, vib_work) = level_default(&vibrancy);
    assert!(vib_level > Accuracy::Standard);
    assert!(vib_level < Accuracy::Finest, "{vib_level:?}");
    assert!(vib_work <= super::chain::DEFAULT_MAX_WORK, "{vib_work}");

    let high = FilterList::new([blur(20.0), Filter::Contrast(10.0)]);
    assert!(level_default(&high).0 > Accuracy::Standard);
    assert!(level_default(&high).1 <= super::chain::DEFAULT_MAX_WORK);
    assert!(high.plan_exact(1.0).meets_budget());

    // Explicit `plan_exact` escalates `blur(20) brightness(30) contrast(10)`
    // to `Accuracy::Exact` and meets `ERROR_BUDGET`; default `plan` stays
    // bounded at `<= DEFAULT_MAX_WORK`.
    let higher = FilterList::new([blur(20.0), Filter::Brightness(30.0), Filter::Contrast(10.0)]);
    assert!(level_default(&higher).1 <= super::chain::DEFAULT_MAX_WORK);
    assert_eq!(level_exact(&higher), Accuracy::Exact);
    let higher_exact = higher.plan_exact(1.0);
    if std::env::var_os("FILTER_EVIDENCE").is_some() {
        println!(
            "gain 601: bound {:.4} steps; blur 13, brightness 30: {:.4} steps",
            higher_exact.error_bound() * 255.0,
            FilterList::new([blur(13.0), Filter::Brightness(30.0)])
                .plan_exact(1.0)
                .error_bound()
                * 255.0
        );
    }
    assert!(higher_exact.meets_budget());

    // An extreme σ before an extreme gain: no bounded level meets it, and
    // the plan rejects the guarantee (`meets_budget` false) rather than
    // claiming the budget.
    let extreme = FilterList::new([blur(1e6), Filter::Brightness(1e6)]).plan_exact(1.0);
    assert!(extreme.error_bound() > super::chain::ERROR_BUDGET);
    assert!(!extreme.meets_budget());
}

/// D1: the executor's `Pairwise` is the bottom-up adjacent-pairs tree (an
/// odd term at a level's end carried up), bit for bit, computed here
/// literally, level by level; and no term passes through more than
/// `Pairwise::depth(n) = ⌈log₂ n⌉` additions (counted in the literal tree).
#[test]
fn pairwise_sums_are_the_balanced_tree() {
    // The literal tree: (value, the most additions any term in it passed).
    fn literal(terms: &[[f32; 4]]) -> ([f32; 4], u32) {
        let mut level: Vec<([f32; 4], u32)> = terms.iter().map(|&t| (t, 0)).collect();
        if level.is_empty() {
            return ([0.0; 4], 0);
        }
        while level.len() > 1 {
            level = level
                .chunks(2)
                .map(|pair| match pair {
                    [(a, da), (b, db)] => {
                        (std::array::from_fn(|c| a[c] + b[c]), (*da).max(*db) + 1)
                    }
                    [one] => *one,
                    _ => unreachable!(),
                })
                .collect();
        }
        level[0]
    }
    let mut rng = Rng::new(0xD1);
    let mut counts: Vec<usize> = (0..=70).collect();
    counts.extend([127, 128, 129, 171, 255, 256, 257, 1000, 2049, 4097, 65_537]);
    for n in counts {
        // Magnitudes over many binades, so the grouping shows in the bits.
        let terms: Vec<[f32; 4]> = (0..n)
            .map(|_| {
                std::array::from_fn(|_| {
                    let e = rng.below(40) as i32 - 20;
                    (rng.unit() * 2f64.powi(e)) as f32
                })
            })
            .collect();
        let mut sum = super::run::Pairwise::new();
        for &t in &terms {
            sum.push(t);
        }
        let (want, depth) = literal(&terms);
        let got = sum.total();
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "n {n}: {got:?} vs the literal tree's {want:?}"
        );
        assert_eq!(super::run::Pairwise::depth(n as u64), depth, "n {n}");
    }
    // And it is not the sequential sum (the test can tell them apart).
    // Sequentially each 4e-8 is below half an ulp of 1 and lost; pairwise
    // two of them meet first and 8e-8 is not.
    let terms = [[1.0_f32; 4], [4e-8; 4], [4e-8; 4], [4e-8; 4]];
    let mut sum = super::run::Pairwise::new();
    for t in terms {
        sum.push(t);
    }
    let sequential = terms.iter().fold(0.0_f32, |s, t| s + t[0]);
    assert_ne!(sum.total()[0].to_bits(), sequential.to_bits());
}

/// D1, class audit of C5: a drop shadow magnifies an error in its input up
/// to three times, not two — `out = in + c·s·(1 − a)` moves with the
/// content (`1 + c·s`) and with the blurred alpha (`c·(1 − a)`), each up to
/// one error when the content is nearly transparent where the shadow is
/// nearly opaque. Measured on the executor: 2.98 (so C5's 2 undercounted).
#[test]
fn a_shadow_magnifies_its_input_error_three_times() {
    use super::chain::SHADOW_GAIN;
    use super::run::Image;
    let plan = FilterList::new([Filter::DropShadow(DropShadow::new(
        Vector::new(3.0, 0.0),
        Color::WHITE,
    ))])
    .plan(1.0);
    let rect = TexelRect::new(0, 0, 10, 1);
    let eps = 0.004_f32;
    let image = |perturbed: bool| {
        let mut image = Image::new(rect);
        let d = if perturbed { eps } else { 0.0 };
        // Where the shadow lands: nearly transparent content.
        image.set(5, 0, [0.005 + d, 0.005 + d, 0.005 + d, 0.01 - d]);
        // What casts it, three texels before: nearly opaque.
        image.set(2, 0, [0.5, 0.5, 0.5, 0.99 + d]);
        image
    };
    let (base, moved) = (plan.run(&image(false), rect), plan.run(&image(true), rect));
    let ratio = (0..4)
        .map(|c| f64::from((moved.at(5, 0)[c] - base.at(5, 0)[c]).abs() / eps))
        .fold(0.0, f64::max);
    assert!(ratio > 2.9, "{ratio}");
    assert!(ratio <= SHADOW_GAIN, "{ratio}");
}

/// D1, class audit of C5: a matrix pass's own rounding grows with its
/// rows' magnitudes and with the gains of the stages after it. Three
/// `contrast(10)` stages (clamps kept): the first stage's rounding of
/// `10·c ≈ 5` (up to 4u) is magnified 100 times. The old term,
/// `(5·stages + 4)·u·3`, is passed by the measurement; `matrix_error`
/// holds it.
#[test]
fn matrix_rounding_grows_with_row_magnitudes() {
    let filters = [
        Filter::Contrast(10.0),
        Filter::Contrast(10.0),
        Filter::Contrast(10.0),
    ];
    let plan = FilterList::new(filters).plan(1.0);
    let [Pass::Matrix(matrix)] = plan.passes() else {
        panic!("one matrix pass: {:?}", plan.passes());
    };
    assert_eq!(matrix.stages().len(), 3, "the clamps between are kept");
    let exact = filters.map(|f| ColorMatrix::of(&f).expect("pointwise"));
    let unit = 2f64.powi(-24);
    let old = (5.0 * 3.0 + 4.0) * unit * 3.0;
    let new = super::chain::matrix_error(matrix.stages(), 0.0, 0.0, IntermediatePrecision::Float32);
    let mut rng = Rng::new(0x3c);
    let mut worst = 0.0_f64;
    for _ in 0..4000 {
        let v = (0.5 + (rng.unit() - 0.5) * 8e-4) as f32;
        let got = matrix.apply([v, v, v, 1.0]);
        let mut c = [f64::from(v), f64::from(v), f64::from(v), 1.0];
        for m in &exact {
            c = m.apply(c).map(|x| x.clamp(0.0, 1.0));
        }
        for k in 0..3 {
            worst = worst.max((f64::from(got[k]) - c[k]).abs());
        }
    }
    assert!(worst > old, "worst {worst:e} within the old {old:e}");
    assert!(worst <= new, "worst {worst:e} past {new:e}");
}

/// D1: the cubic B-spline's four weights, rounded to `f32`, sum to at most
/// `RECONSTRUCTION_MASS` at every phase (the mass the bound carries errors
/// through), over reductions and offsets.
#[test]
fn reconstruction_weights_sum_within_their_mass() {
    let mut worst = 0.0_f64;
    for halvings in [1_u32, 2, 3, 4, 10, 20] {
        let d = f64::from(1u32 << halvings.min(20));
        for shift in [0.0, 0.37, 0.5, -3.25, 17.75] {
            let axis = Axis::new(3.5 * d, shift, Accuracy::Standard);
            assert!(axis.halvings() > 0);
            let period = i64::try_from(axis.downscale()).unwrap().min(4096);
            for x in -period..period {
                let (_, w) = axis.reconstruction(x).expect("reduced");
                let mass: f64 = w.iter().map(|&w| f64::from(w)).sum();
                worst = worst.max(mass);
            }
        }
    }
    assert!(worst <= super::chain::RECONSTRUCTION_MASS, "{worst}");
}

/// D1: `mirrored_mean_limit` bounds the boxes the mirrored mean is taken
/// over (so the bound counts that sum's terms), and closely.
#[test]
fn the_mirrored_mean_limit_bounds_its_boxes() {
    for level in Accuracy::ALL {
        for sigma in [0.5, 1.5, 4.0, 9.0, 30.0, 300.0, 1e4] {
            let axis = Axis::new(sigma, 0.0, level);
            let Some(limit) = axis.mirrored_mean_limit() else {
                assert!(!axis.mirrored_mean(1), "σ {sigma} {level:?}");
                continue;
            };
            for n in limit + 1..limit + 4 {
                assert!(!axis.mirrored_mean(n), "σ {sigma} {level:?}: {n} > {limit}");
            }
            if limit > 2 {
                assert!(
                    axis.mirrored_mean(limit - 2),
                    "σ {sigma} {level:?}: {limit}"
                );
            }
        }
    }
    // Shifting a periodic signal preserves the DC mean and cannot amplify
    // any Fourier mode, so `mirrored_mean_limit` matches regardless of shift.
    assert_eq!(
        Axis::new(9.0, 0.5, Accuracy::Fine).mirrored_mean_limit(),
        Axis::new(9.0, 0.0, Accuracy::Fine).mirrored_mean_limit(),
    );
    assert_eq!(
        Axis::new(0.0, 0.5, Accuracy::Fine).mirrored_mean_limit(),
        None
    );
}

// ---- plans and regions ----------------------------------------------

/// Matrix runs, blurs and shadows each their own passes; identities gone;
/// adjacent blurs not merged.
#[test]
fn plans_group_functions_into_passes() {
    let list = FilterList::new([
        Filter::Grayscale(1.0),
        Filter::Invert(1.0),
        blur(2.0),
        Filter::Sepia(1.0),
        Filter::Brightness(0.5),
        Filter::Opacity(1.0),
        shadow(1.0, 2.0, 0.0, Color::BLACK),
        blur(0.0),
        blur(1.0),
        blur(1.0),
    ]);
    let plan = list.plan(1.0);
    let kinds: Vec<&str> = plan
        .passes()
        .iter()
        .map(|p| match p {
            Pass::Matrix(m) => match m.stages().len() {
                1 => "matrix1",
                2 => "matrix2",
                _ => "matrix?",
            },
            Pass::Blur(_) => "blur",
            Pass::Shadow(_) => "shadow",
        })
        .collect();
    assert_eq!(
        kinds,
        ["matrix1", "blur", "matrix2", "shadow", "blur", "blur"]
    );
    assert!(FilterList::none().plan(1.0).is_identity());
    assert!(
        FilterList::new([
            Filter::Grayscale(0.0),
            blur(0.0),
            shadow(5.0, 5.0, 1.0, Color::TRANSPARENT)
        ])
        .plan(2.0)
        .is_identity()
    );
}

/// Lengths are local pixels times the grid's scale; shadow colours are
/// premultiplied.
#[test]
fn plans_scale_lengths_and_premultiply_shadow_colours() {
    let plan =
        FilterList::new([shadow(3.0, -1.0, 0.0, Color::from_rgba(1.0, 0.5, 0.0, 0.5))]).plan(2.0);
    let Pass::Shadow(pass) = &plan.passes()[0] else {
        panic!("{plan:?}")
    };
    assert_eq!(pass.color(), [0.5, 0.25, 0.0, 0.5]);
    // Offset (6, −2) texels: out[x] reads x − 6.
    assert_eq!(pass.x().taps().first(), -6);
    assert_eq!(pass.y().taps().first(), 2);
    let plan = FilterList::new([blur(2.0)]).plan(2.0);
    let Pass::Blur(pass) = &plan.passes()[0] else {
        panic!("{plan:?}")
    };
    assert_eq!(pass.x(), &Axis::new(4.0, 0.0, pass.accuracy()));
}

/// Extents, inputs and damage: a blur grows by its window, a far shadow
/// draws, reads and damages two separate areas.
#[test]
fn regions_follow_each_pass() {
    let content = [TexelRect::new(0, 0, 10, 10)];
    let plan = FilterList::new([blur(2.0)]).plan(1.0);
    let Pass::Blur(pass) = &plan.passes()[0] else {
        unreachable!()
    };
    let (lo, hi) = pass.x().window();
    assert!(lo < 0 && hi > 0 && lo == -hi, "{lo} {hi}");
    assert_eq!(
        plan.extent(&content),
        vec![TexelRect::new(-hi, -hi, 10 + hi, 10 + hi)]
    );
    assert_eq!(plan.input_for(&content), plan.extent(&content));
    let far = FilterList::new([shadow(1000.0, 0.0, 0.0, Color::BLACK)]).plan(1.0);
    let mut extent = far.extent(&content);
    extent.sort_by_key(|r| r.x0);
    assert_eq!(
        extent,
        vec![
            TexelRect::new(0, 0, 10, 10),
            TexelRect::new(1000, 0, 1010, 10)
        ]
    );
    // To draw at 1000..1010 the shadow reads 0..10 (and the content there).
    let mut input = far.input_for(&[TexelRect::new(1000, 0, 1010, 10)]);
    input.sort_by_key(|r| r.x0);
    assert_eq!(
        input,
        vec![
            TexelRect::new(0, 0, 10, 10),
            TexelRect::new(1000, 0, 1010, 10)
        ]
    );
    assert_eq!(far.damage(&content), far.extent(&content));
    // Huge offsets stay exact and finite.
    let huge = FilterList::new([shadow(1e8, -1e8, 3.0, Color::BLACK)]).plan(1.0);
    let extent = huge.extent(&content);
    assert_eq!(extent.len(), 2);
    assert!(
        extent
            .iter()
            .any(|r| r.x0 > 99_999_000 && r.y1 < -99_999_000)
    );
}

/// The layout-space extent contains the texel extent, conservatively.
#[test]
fn layout_extents_are_conservative() {
    let list = FilterList::new([blur(3.0), shadow(10.0, 5.0, 2.0, Color::BLACK)]);
    let bounds = Rectangle::new(
        iced_core::Point::new(1.3, 2.7),
        iced_core::Size::new(20.0, 10.0),
    );
    for scale in [0.5_f32, 1.0, 1.5, 3.0] {
        let grown = list.extent(bounds, scale);
        let texels = list.plan(scale).extent(&[TexelRect::new(
            (bounds.x * scale).floor() as i64,
            (bounds.y * scale).floor() as i64,
            ((bounds.x + bounds.width) * scale).ceil() as i64,
            ((bounds.y + bounds.height) * scale).ceil() as i64,
        )]);
        for r in texels {
            assert!(grown.x * scale <= r.x0 as f32 && grown.y * scale <= r.y0 as f32);
            assert!((grown.x + grown.width) * scale >= r.x1 as f32);
            assert!((grown.y + grown.height) * scale >= r.y1 as f32);
        }
    }
    assert_eq!(FilterList::none().extent(bounds, 1.0), bounds);
}

/// What a list reads to draw a region lies the other way from where it
/// draws: an unblurred shadow 20 px right of the content reads 20 px to the
/// left (review r1 finding 5), and covers every texel `input_for` does.
#[test]
fn layout_inputs_are_conservative_and_opposite_to_the_extent() {
    let bounds = Rectangle::new(
        iced_core::Point::new(40.0, 0.0),
        iced_core::Size::new(40.0, 60.0),
    );
    let right = FilterList::new([shadow(20.0, 0.0, 0.0, Color::BLACK)]);
    let input = right.input_for(bounds, 1.0);
    let extent = right.extent(bounds, 1.0);
    // One texel more each side for the grid's phase.
    assert_eq!((input.x, input.x + input.width), (19.0, 81.0));
    assert_eq!((extent.x, extent.x + extent.width), (39.0, 101.0));
    let list = FilterList::new([blur(3.0), shadow(-10.0, 5.0, 2.0, Color::BLACK)]);
    let bounds = Rectangle::new(
        iced_core::Point::new(1.3, 2.7),
        iced_core::Size::new(20.0, 10.0),
    );
    for scale in [0.5_f32, 1.0, 1.5, 3.0] {
        let read = list.input_for(bounds, scale);
        let texels = list.plan(scale).input_for(&[TexelRect::new(
            (bounds.x * scale).floor() as i64,
            (bounds.y * scale).floor() as i64,
            ((bounds.x + bounds.width) * scale).ceil() as i64,
            ((bounds.y + bounds.height) * scale).ceil() as i64,
        )]);
        for r in texels {
            assert!(read.x * scale <= r.x0 as f32 && read.y * scale <= r.y0 as f32);
            assert!((read.x + read.width) * scale >= r.x1 as f32);
            assert!((read.y + read.height) * scale >= r.y1 as f32);
        }
    }
    assert_eq!(FilterList::none().input_for(bounds, 1.0), bounds);
}

// ---- interpolation (§14.1) ------------------------------------------

fn lerp_list(a: &FilterList, b: &FilterList, t: f32) -> FilterList {
    a.interpolate(b, t)
}

/// Same kinds: function by function; a prefix: padded with identities;
/// `none`: all identities; otherwise discrete at ½.
#[test]
fn interpolation_follows_section_14() {
    let a = FilterList::new([blur(4.0)]);
    let b = FilterList::new([blur(8.0), Filter::Grayscale(1.0)]);
    assert_eq!(
        lerp_list(&a, &b, 0.5).filters(),
        &[blur(6.0), Filter::Grayscale(0.5)]
    );
    assert_eq!(
        lerp_list(&b, &a, 0.5).filters(),
        &[blur(6.0), Filter::Grayscale(0.5)]
    );
    let none = FilterList::none();
    assert_eq!(
        lerp_list(&none, &FilterList::new([Filter::Opacity(0.2)]), 0.5).filters(),
        &[Filter::Opacity(0.6)]
    );
    let gray = FilterList::new([Filter::Grayscale(1.0)]);
    let invert = FilterList::new([Filter::Invert(1.0)]);
    assert_eq!(lerp_list(&gray, &invert, 0.49), gray);
    assert_eq!(lerp_list(&gray, &invert, 0.5), invert);
    // Ends exactly.
    assert_eq!(lerp_list(&a, &b, 1.0), b);
    assert_eq!(lerp_list(&a, &b, 0.0), a);
    // Overshoot clamps to used values.
    assert_eq!(
        lerp_list(
            &FilterList::new([Filter::Brightness(0.0)]),
            &FilterList::new([Filter::Brightness(1.0)]),
            -0.5
        )
        .filters(),
        &[Filter::Brightness(0.0)]
    );
    // Shadows: offsets, σ and premultiplied colour.
    let red = FilterList::new([shadow(4.0, 4.0, 2.0, Color::from_rgb(1.0, 0.0, 0.0))]);
    let half = lerp_list(&none, &red, 0.5);
    assert_eq!(
        half.filters(),
        &[shadow(2.0, 2.0, 1.0, Color::from_rgba(1.0, 0.0, 0.0, 0.5))]
    );
}

// ---- review round 1: bounded work ------------------------------------

/// Review r1 #3: `blur(1e20px) brightness(1000)`. No reduced level meets
/// the budget after a gain of 3000, and the exact level's taps would number
/// about 1.4e21: the plan must decide that from σ before making any, and
/// run the most exact reduced level (its bound reported, the budget not
/// met). One white texel spread over (1e20)² texels leaves far less than
/// the bound anywhere.
#[test]
fn a_huge_blur_before_a_gain_plans_within_bounded_work() {
    let plan = FilterList::new(vec![blur(1e20), Filter::Brightness(1000.0)]).plan(1.0);
    let Pass::Blur(pass) = &plan.passes()[0] else {
        panic!("a blur first: {:?}", plan.passes());
    };
    assert_ne!(pass.accuracy(), Accuracy::Exact);
    assert!(pass.x().work() <= super::chain::MAX_EXACT_WORK);
    assert!(plan.error_bound().is_finite() && !plan.meets_budget());
    let mut input = super::Image::new(TexelRect::new(0, 0, 1, 1));
    input.set(0, 0, [1.0; 4]);
    let out = plan.run(&input, TexelRect::new(-3, -3, 4, 4));
    for texel in out.texels() {
        for c in texel {
            // The exact chain: at most (1/(σ√(2π)))² ≈ 1.6e-41 of alpha.
            assert!(
                (0.0..=plan.error_bound()).contains(&f64::from(*c)),
                "{texel:?}"
            );
        }
    }
}

/// Review r1 #3, the pre-check: the exact level's tap count as the plan
/// computes it from σ before making any taps equals the count of the taps
/// made, around the work bound (σ 140–150) and at several shifts, so the
/// check never changes which level a plan takes.
#[test]
fn the_exact_work_is_known_before_the_taps_are_made() {
    for step in 0..=1000 {
        let sigma = 140.0 + f64::from(step) * 0.01;
        for shift in [0.0, 0.25, 0.5, -3.7, 1e6 + 0.3] {
            let made = Axis::new(sigma, shift, Accuracy::Exact).work();
            let known = Axis::exact_work(sigma, shift);
            assert_eq!(
                u128::try_from(made).unwrap(),
                known,
                "σ {sigma}, shift {shift}"
            );
        }
    }
    // Far past it: known, never made.
    assert!(Axis::exact_work(1e20, 0.0) > 1e21 as u128);
}

/// Review r1 #10: a chain of shadows on one texel evaluates each pass once
/// over the region the rest of the chain reads, not every earlier pass
/// again for each later shadow's two inputs (exponential). The texels
/// computed are bounded by the sum, over the passes, of the bounding box
/// of what the passes after it read of it.
#[test]
fn shadow_chains_evaluate_each_pass_once() {
    use super::chain::Plan;
    let color = Color::from_rgba(0.2, 0.4, 0.6, 0.5);
    let mut input = super::Image::new(TexelRect::new(0, 0, 1, 1));
    input.set(0, 0, [0.5, 0.25, 0.125, 0.5]);
    let output = TexelRect::new(0, 0, 1, 1);
    for n in [8_usize, 16, 20] {
        let plan = FilterList::new(
            (0..n)
                .map(|_| shadow(0.0, 0.0, 1.0, color))
                .collect::<Vec<_>>(),
        )
        .plan(1.0);
        let passes = plan.passes();
        let mut bound = 0_u64;
        for k in 1..=passes.len() {
            let read = Plan::from_passes(passes[k..].to_vec()).input_for(&[output]);
            let support = plan.extent_after(k, &[input.rect()]);
            let (Some(read), Some(support)) = (bounding(&read), bounding(&support)) else {
                continue;
            };
            let r = TexelRect::new(
                read.x0.max(support.x0),
                read.y0.max(support.y0),
                read.x1.min(support.x1),
                read.y1.min(support.y1),
            );
            if !r.is_empty() {
                bound += u64::try_from((r.x1 - r.x0) * (r.y1 - r.y0)).unwrap();
            }
        }
        super::run::EVALUATED.with(|e| e.set(0));
        let _ = plan.run(&input, output);
        let evaluated = super::run::EVALUATED.with(std::cell::Cell::get);
        eprintln!("{n} shadows: {evaluated} texels evaluated, bound {bound}");
        assert!(evaluated <= bound, "{n} shadows: {evaluated} > {bound}");
    }
}

/// Review r1 #10: evaluating each pass once gives the executor's result as
/// it was (each pass afresh for every reader), bit for bit, on random
/// chains of blurs (taps and reduced), shadows (offsets either way,
/// fractional, far past the content) and colour matrices, over outputs
/// that cut the content and reach past it.
#[test]
fn evaluating_each_pass_once_changes_no_bit() {
    let mut rng = Rng::new(0x10);
    for case in 0..60 {
        let mut list = Vec::new();
        for _ in 0..=rng.below(5) {
            list.push(match rng.below(3) {
                0 => blur([0.6, 2.5, 7.0, 30.0][rng.below(4) as usize]),
                1 => shadow(
                    ((rng.unit() - 0.5) * 31.0) as f32,
                    ((rng.unit() - 0.5) * 31.0) as f32,
                    [0.0, 1.3, 9.0][rng.below(3) as usize],
                    Color::from_rgba(0.9, 0.3, 0.1, 0.4 + 0.6 * rng.unit() as f32),
                ),
                _ => random_pointwise(&mut rng),
            });
        }
        let plan = FilterList::new(list.clone()).plan(1.0);
        let rect = TexelRect::new(3, -2, 15, 7);
        let mut input = super::Image::new(rect);
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let a = rng.unit() as f32;
                let c = [
                    rng.unit() as f32 * a,
                    rng.unit() as f32 * a,
                    rng.unit() as f32 * a,
                    a,
                ];
                input.set(x, y, c);
            }
        }
        let output = if case % 2 == 0 {
            TexelRect::new(-30, -30, 45, 40)
        } else {
            TexelRect::new(6, 1, 11, 5)
        };
        let now = plan.run(&input, output);
        let before = super::run::run_recursive(&plan, &input, output);
        let bits = |image: &super::Image| -> Vec<u32> {
            image
                .texels()
                .iter()
                .flatten()
                .map(|c| c.to_bits())
                .collect()
        };
        assert!(bits(&now) == bits(&before), "case {case}: {list:?}");
    }
}

/// D4: the streamed executor is the same arithmetic as the cached
/// image executor, including reduced blur grids, shadows and a pointwise
/// stage. It reads through a callback so a caller can supply disjoint storage
/// windows without assembling their bounding rectangle.
#[test]
fn streamed_filter_input_changes_no_bit() {
    let rect = TexelRect::new(-7, 3, 14, 16);
    let mut input = super::Image::new(rect);
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let alpha = ((x * 17 + y * 29).rem_euclid(251) as f32 + 1.0) / 252.0;
            input.set(
                x,
                y,
                [
                    alpha * ((x - rect.x0) as f32 / (rect.x1 - rect.x0) as f32),
                    alpha * ((y - rect.y0) as f32 / (rect.y1 - rect.y0) as f32),
                    alpha * 0.37,
                    alpha,
                ],
            );
        }
    }
    let lists = [
        FilterList::new([blur(30.0)]),
        FilterList::new([
            shadow(2.25, -1.5, 9.0, Color::from_rgba(0.8, 0.2, 0.1, 0.6)),
            Filter::Brightness(0.73),
        ]),
    ];
    for list in lists {
        let plan = list.plan(1.0);
        let output = TexelRect::new(-3, 6, 5, 11);
        let whole = plan.run(&input, output);
        let streamed = plan.run_streamed(rect, output, |x, y| input.at(x, y));
        let bits = |image: &super::Image| -> Vec<u32> {
            image
                .texels()
                .iter()
                .flatten()
                .map(|channel| channel.to_bits())
                .collect()
        };
        assert_eq!(bits(&streamed), bits(&whole), "{list:?}");
    }
}

/// A cell in this oversized source reads two small patches 16,384 texels
/// apart. Both the shadow and the visible content read three preceding blurs.
#[test]
fn streamed_blurs_share_taps_across_a_distant_shadow_cell() {
    let input_rect = TexelRect::new(0, 0, 64, 17_000);
    let mut input = super::Image::new(input_rect);
    for y in (0..64).chain(16_384..16_448) {
        for x in 0..64 {
            let alpha = ((19 * x + 47 * y) % 251) as f32 / 251.0;
            input.set(x, y, [alpha * 0.7, alpha * 0.3, 0.0, alpha]);
        }
    }
    let plan = FilterList::new([
        blur(1.0),
        blur(1.0),
        blur(1.0),
        shadow(0.0, 16_384.0, 0.0, Color::BLACK),
    ])
    .plan(1.0);
    let cell = TexelRect::new(24, 16_408, 40, 16_424);
    let reads = std::cell::RefCell::new(std::collections::HashSet::new());
    let actual = plan.run_streamed(input_rect, cell, |x, y| {
        assert!(
            (0..64).contains(&y) || (16_384..16_448).contains(&y),
            "sampled gap at {y}"
        );
        assert!(
            reads.borrow_mut().insert((x, y)),
            "repeated source read at ({x}, {y})"
        );
        input.at(x, y)
    });
    assert_eq!(actual, plan.run(&input, cell));
}

/// Reflected taps, means and intermediate reduced grids share source texels
/// across both passes and output tiles on a lattice with a negative origin.
#[test]
fn streamed_mirrored_blurs_share_taps_across_tiles() {
    let rect = TexelRect::new(-15, -7, 26, 24);
    let mut input = super::Image::new(rect);
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let alpha = (x * 31 + y * 17).rem_euclid(251) as f32 / 251.0;
            input.set(x, y, [0.0, alpha * 0.5, alpha * 0.2, alpha]);
        }
    }
    for radius in [1.0, 20.0, 100.0] {
        let plan = FilterList::new([blur(1.0), blur(radius)]).plan(1.0);
        let reads = std::cell::RefCell::new(std::collections::HashSet::new());
        let actual = plan.run_mirrored_streamed(rect, rect, |x, y| {
            assert!(
                reads.borrow_mut().insert((x, y)),
                "repeated mirrored source read"
            );
            input.at(x, y)
        });
        assert_eq!(actual, plan.run_mirrored(&input, rect));
    }
}

/// D4: mirror is one logical backdrop operation even when its retained F is
/// emitted in bounded windows. Each window uses the whole authored mirror
/// box and the same absolute reduction lattice.
#[test]
fn streamed_mirrored_filter_windows_change_no_bit() {
    let bounds = TexelRect::new(-5, 2, 12, 11);
    let mut input = super::Image::new(bounds);
    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let alpha = ((x * 31 + y * 19).rem_euclid(239) as f32 + 1.0) / 240.0;
            input.set(
                x,
                y,
                [
                    alpha * 0.17,
                    alpha * ((x - bounds.x0) as f32 / (bounds.x1 - bounds.x0) as f32),
                    alpha * ((y - bounds.y0) as f32 / (bounds.y1 - bounds.y0) as f32),
                    alpha,
                ],
            );
        }
    }
    let lists = [
        FilterList::new([blur(18.0)]),
        FilterList::new([
            Filter::Brightness(0.71),
            blur(5.5),
            shadow(-1.25, 2.5, 3.0, Color::from_rgba(0.2, 0.7, 0.3, 0.6)),
        ]),
    ];
    let bits = |image: &super::Image| -> Vec<u32> {
        image
            .texels()
            .iter()
            .flatten()
            .map(|channel| channel.to_bits())
            .collect()
    };
    for list in lists {
        let plan = list.plan(1.0);
        let whole = plan.run_mirrored(&input, bounds);
        for window in [
            TexelRect::new(bounds.x0, bounds.y0, 3, bounds.y1),
            TexelRect::new(3, bounds.y0, bounds.x1, bounds.y1),
            TexelRect::new(0, 4, 7, 9),
        ] {
            let streamed = plan.run_mirrored_streamed(bounds, window, |x, y| input.at(x, y));
            let mut expected = super::Image::new(window);
            for y in window.y0..window.y1 {
                for x in window.x0..window.x1 {
                    expected.set(x, y, whole.at(x, y));
                }
            }
            assert_eq!(bits(&streamed), bits(&expected), "{list:?}, {window:?}");
        }
    }
}

/// Issue #7: `mirrored_line` with huge σ and non-zero `shift` stays bounded,
/// does not OOM, and converges to the exact mirrored mean; `reflect()` handles
/// `i64::MIN`/`i64::MAX` and empty ranges without overflow; `axis` with
/// `count == 0` returns empty cleanly; `Image::try_new` rejects huge rects.
#[test]
fn mirrored_line_huge_sigma_and_edge_safety() {
    let line = [
        [0.1_f32, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 0.4, 0.2, 1.0],
        [0.3, 0.7, 0.5, 0.6],
    ];
    let mut expected_mean = super::run::Pairwise::new();
    let w = (1.0 / line.len() as f64) as f32;
    for v in line {
        expected_mean.push(v.map(|c| c * w));
    }
    let expected = expected_mean.total();

    for shift in [0.0, 0.5, -17.25, 1e6] {
        let axis = Axis::new(1e30, shift, Accuracy::Standard);
        assert!(axis.mirrored_mean(line.len() as u64), "shift {shift}");
        let out = super::run::mirrored_line(&axis, &line, -2, 2);
        assert_eq!(out.len(), line.len());
        for texel in out {
            assert_eq!(texel.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }

    // Periodic mirrored_line on moderate σ with shift != 0 where mirrored_mean is false.
    let shifted = Axis::new(8.0, 1.25, Accuracy::Standard);
    assert!(!shifted.mirrored_mean(64));
    let long: Vec<[f32; 4]> = (0..64).map(|i| [i as f32 / 64.0; 4]).collect();
    let out = super::run::mirrored_line(&shifted, &long, -10, 54);
    assert_eq!(out.len(), 64);
    assert!(out.iter().flatten().all(|c| c.is_finite()));

    // `reflect()` with extreme i64 coordinates and degenerate lo >= hi.
    for i in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX] {
        let r = super::run::reflect_for_test(i, -5, 7);
        assert!((-5..7).contains(&r), "i {i} -> {r}");
        let hi_range = super::run::reflect_for_test(i, i64::MAX - 10, i64::MAX);
        assert!((i64::MAX - 10..i64::MAX).contains(&hi_range));
        let lo_range = super::run::reflect_for_test(i, i64::MIN, i64::MIN + 10);
        assert!((i64::MIN..i64::MIN + 10).contains(&lo_range));
    }
    assert_eq!(super::run::reflect_for_test(5, 10, 10), 10);
    assert_eq!(super::run::reflect_for_test(5, 12, 10), 12);

    // `axis` with `count == 0`, including reduced axes and extreme `out_first`.
    for sigma in [0.0, 2.0, 20.0] {
        let axis = Axis::new(sigma, 0.0, Accuracy::Standard);
        assert_eq!(
            super::run::axis_for_test(&axis, &line, 0, 0, 0),
            Vec::<[f32; 4]>::new()
        );
        assert_eq!(
            super::run::axis_for_test(&axis, &line, 0, i64::MIN, 0),
            Vec::<[f32; 4]>::new()
        );
        assert_eq!(
            super::run::axis_for_test(&axis, &[], 0, 0, 0),
            Vec::<[f32; 4]>::new()
        );
    }

    // `Image::try_new` and `AlphaImage::try_new` fail cleanly on unallocatable rects.
    assert!(super::Image::try_new(TexelRect::new(0, 0, i64::MAX, i64::MAX)).is_none());
    assert!(
        super::Image::try_new(TexelRect::new(i64::MIN, i64::MIN, i64::MAX, i64::MAX)).is_none()
    );
    assert!(super::AlphaImage::try_new(TexelRect::new(0, 0, i64::MAX, i64::MAX)).is_none());
    assert!(super::Image::try_new(TexelRect::new(5, 5, 5, 5)).is_some());
}

/// Issue #7: `Pass::Shadow` and `blur_alpha` blur only the single alpha
/// channel and match 4-channel alpha blur bit for bit.
#[test]
fn shadow_single_channel_alpha_blur_matches_four_channel_bit_for_bit() {
    let rect = TexelRect::new(-4, -3, 20, 17);
    let mut input = super::Image::new(rect);
    let mut rng = Rng::new(0xA1FA);
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let a = rng.unit() as f32;
            // Deliberately fill RGB with distinct values to prove alpha blur
            // ignores RGB completely.
            input.set(
                x,
                y,
                [
                    rng.unit() as f32 * a,
                    rng.unit() as f32 * a,
                    rng.unit() as f32 * a,
                    a,
                ],
            );
        }
    }
    let output = TexelRect::new(-12, -10, 28, 25);
    for sigma in [0.0_f32, 1.7, 9.5, 25.0] {
        let color = Color::from_rgba(0.25, 0.5, 0.75, 0.8);
        let plan = FilterList::new([shadow(4.25, -2.5, sigma, color)]).plan(1.0);
        let fast = plan.run(&input, output);
        let reference = super::run::run_recursive(&plan, &input, output);
        let fast_bits: Vec<u32> = fast
            .texels()
            .iter()
            .flatten()
            .map(|c| c.to_bits())
            .collect();
        let ref_bits: Vec<u32> = reference
            .texels()
            .iter()
            .flatten()
            .map(|c| c.to_bits())
            .collect();
        assert_eq!(fast_bits, ref_bits, "shadow σ {sigma}");

        // Direct `blur_alpha` API matches a 4-channel `Pass::Blur` on channel 3.
        let blur_plan = FilterList::new([blur(sigma)]).plan(1.0);
        let rgba_blurred = blur_plan.run(&input, output);
        let alpha_in = super::AlphaImage::from_alpha(&input);
        let axis = Axis::new(f64::from(sigma), 0.0, Accuracy::Standard);
        let alpha_blurred = super::blur_alpha(&alpha_in, &axis, &axis, output);
        for y in output.y0..output.y1 {
            for x in output.x0..output.x1 {
                assert_eq!(
                    alpha_blurred.at(x, y).to_bits(),
                    rgba_blurred.at(x, y)[3].to_bits(),
                    "blur_alpha σ {sigma} at ({x}, {y})"
                );
            }
        }
    }
}

/// Issue #7: `stream.rs` sizes per-stage caches dynamically so wide blurs
/// (>1,024 taps) and wide mirrored means (>1,024 texels) run without LRU
/// thrashing (each source texel read at most once for an output tile).
#[test]
fn streamed_wide_blur_and_wide_mean_do_not_thrash() {
    // 1) Wide unreduced blur: σ = 80 at Exact has 2 * floor(7*80 + 1) + 1 = 1123 taps (> 1024).
    let plan = FilterList::new([blur(80.0), Filter::Brightness(30.0), Filter::Contrast(10.0)])
        .plan_exact(1.0);
    let Pass::Blur(b) = &plan.passes()[0] else {
        panic!("expected blur");
    };
    assert_eq!(b.accuracy(), Accuracy::Exact);
    assert!(
        b.x().taps().weights().len() > 1024,
        "expected > 1024 taps, got {}",
        b.x().taps().weights().len()
    );

    let input_rect = TexelRect::new(0, 0, 1400, 16);
    let output = TexelRect::new(600, 0, 616, 4);
    let reads = std::cell::RefCell::new(std::collections::HashSet::new());
    let streamed = plan.run_streamed(input_rect, output, |x, y| {
        assert!(
            reads.borrow_mut().insert((x, y)),
            "LRU thrash: repeated source read at ({x}, {y})"
        );
        let v = ((x + y) % 17) as f32 / 1000.0;
        [v, v, v, 1.0]
    });
    assert!(streamed.texels().iter().flatten().all(|c| c.is_finite()));

    // 2) Wide mirrored mean (> 1024 texels across): 1,500 texels wide.
    let mean_bounds = TexelRect::new(0, 0, 1500, 4);
    let mean_plan = FilterList::new([blur(5000.0)]).plan(1.0);
    let Pass::Blur(mb) = &mean_plan.passes()[0] else {
        panic!("expected blur");
    };
    assert!(mb.x().mirrored_mean(1500));
    let mean_reads = std::cell::RefCell::new(std::collections::HashSet::new());
    let mean_out =
        mean_plan.run_mirrored_streamed(mean_bounds, TexelRect::new(0, 0, 32, 4), |x, y| {
            assert!(
                mean_reads.borrow_mut().insert((x, y)),
                "LRU thrash on wide mean at ({x}, {y})"
            );
            [(x % 29) as f32 / 29.0, 0.5, 0.25, 1.0]
        });
    assert_eq!(mean_reads.borrow().len(), 1500 * 4);
    assert!(mean_out.texels().iter().flatten().all(|c| c.is_finite()));
}

/// Issue #7: a blur-free high-gain chain must not emit a blur warning, while
/// a chain with a blur past the budget does; `extent_after` matches
/// incremental `stage_extents` without cloning passes.
#[test]
fn blur_free_high_gain_emits_no_blur_warning_and_extents_match() {
    use std::cell::RefCell;
    use std::sync::Once;

    thread_local! {
        static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    struct Capture;
    impl log::Log for Capture {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.level() <= log::Level::Warn
        }
        fn log(&self, record: &log::Record<'_>) {
            if record.level() == log::Level::Warn {
                WARNINGS.with(|w| w.borrow_mut().push(record.args().to_string()));
            }
        }
        fn flush(&self) {}
    }

    static LOGGER: Capture = Capture;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let _ = log::set_logger(&LOGGER);
        log::set_max_level(log::LevelFilter::Warn);
    });

    WARNINGS.with(|w| w.borrow_mut().clear());
    let no_blur = FilterList::new([Filter::Brightness(1000.0), Filter::Contrast(1000.0)]).plan(1.0);
    assert!(!no_blur.meets_budget());
    WARNINGS.with(|w| {
        assert!(
            w.borrow().is_empty(),
            "blur-free chain logged unexpected warnings: {:?}",
            *w.borrow()
        );
    });

    WARNINGS.with(|w| w.borrow_mut().clear());
    let with_blur = FilterList::new([blur(1e6), Filter::Brightness(1e6)]).plan(1.0);
    assert!(!with_blur.meets_budget());
    WARNINGS.with(|w| {
        assert!(
            w.borrow().iter().any(|msg| msg.contains("blur")),
            "expected blur warning, got {:?}",
            *w.borrow()
        );
    });

    // `extent_after` matches single-pass incremental `stage_extents`.
    let chain = FilterList::new([
        blur(3.0),
        shadow(12.0, -5.0, 2.0, Color::BLACK),
        Filter::Brightness(1.2),
        blur(6.0),
        shadow(-8.0, 10.0, 1.5, Color::WHITE),
    ])
    .plan(1.0);
    let input = [TexelRect::new(10, 20, 30, 45)];
    let incremental = chain.stage_extents(&input);
    assert_eq!(incremental.len(), chain.passes().len() + 1);
    for (k, expected) in incremental.iter().enumerate() {
        assert_eq!(&chain.extent_after(k, &input), expected, "stage {k}");
    }
}

/// Disconnected distant-shadow stages keep their per-stage supports separate
/// in `Plan::run`: an empty-gap target evaluates zero texels, and a pane or
/// shadow tile in a multi-pass distant-shadow chain evaluates only the tight
/// non-empty regions while matching `run_recursive` bit for bit.
#[test]
fn distant_shadow_chain_keeps_disconnected_stage_supports_tight() {
    let source_rect = TexelRect::new(0, 0, 8, 8);
    let mut input = super::Image::new(source_rect);
    for y in 0..8 {
        for x in 0..8 {
            let a = ((x * 29 + y * 53 + 17) % 255) as f32 / 255.0;
            input.set(x, y, [0.9 * a, 0.2 * a, 0.1 * a, a]);
        }
    }
    let chain = FilterList::new([
        shadow(
            16_384.0,
            16_384.0,
            0.0,
            Color::from_rgba(0.0, 1.0, 0.0, 1.0),
        ),
        shadow(
            -8_192.0,
            -8_192.0,
            0.0,
            Color::from_rgba(0.0, 0.0, 1.0, 0.5),
        ),
    ])
    .plan(1.0);

    // Empty gap: zero evaluated texels!
    super::run::EVALUATED.with(|e| e.set(0));
    let gap = chain.run(&input, TexelRect::new(500, 500, 520, 520));
    assert_eq!(super::run::EVALUATED.with(std::cell::Cell::get), 0);
    assert!(gap.texels().iter().all(|&t| t == [0.0; 4]));

    // Pane tile: only 8x8 at each stage (64 + 64 = 128 texels), never inflating
    // across the 8,192-texel empty gap!
    super::run::EVALUATED.with(|e| e.set(0));
    let pane = chain.run(&input, source_rect);
    let evaluated = super::run::EVALUATED.with(std::cell::Cell::get);
    assert_eq!(evaluated, 128, "evaluated {evaluated} texels for 8x8 pane");
    assert_eq!(pane, super::run::run_recursive(&chain, &input, source_rect));

    // Distant shadow followed by blur: exact on both pane and shadow tiles.
    let blurred_shadow = FilterList::new([
        shadow(192.0, 192.0, 0.0, Color::from_rgba(0.0, 0.8, 0.2, 0.75)),
        blur(4.0),
    ])
    .plan(1.0);
    for target in [
        TexelRect::new(0, 0, 8, 8),
        TexelRect::new(192, 192, 200, 200),
        TexelRect::new(80, 80, 96, 96),
    ] {
        assert_eq!(
            blurred_shadow.run(&input, target),
            super::run::run_recursive(&blurred_shadow, &input, target),
            "target {target:?}"
        );
    }
}

fn bounding(region: &[TexelRect]) -> Option<TexelRect> {
    region
        .iter()
        .copied()
        .filter(|r| !r.is_empty())
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
}

/// IEEE-754 binary16 round-to-nearest-even roundtrip, optionally flushing
/// subnormals (`|v| < 2⁻¹⁴`) to zero to model FTZ GPU hardware.
fn round_f16(value: f32, flush_subnormals: bool) -> f32 {
    if flush_subnormals && value.abs() < 2.0_f32.powi(-14) {
        return 0.0;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed();
    let frac = bits & 0x007f_ffff;
    let half = if exp == 255 {
        if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        }
    } else {
        let unbiased = exp - 127;
        if unbiased > 15 {
            sign | 0x7c00
        } else if unbiased >= -14 {
            let h_exp = ((unbiased + 15) as u32) << 10;
            let h_frac = frac >> 13;
            let rem = frac & 0x1fff;
            let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0));
            sign | ((h_exp + h_frac + round) as u16)
        } else if unbiased < -25 {
            sign
        } else {
            let mant = frac | 0x0080_0000;
            let shift = (-14 - unbiased) as u32 + 13;
            let h_frac = mant >> shift;
            let mid = 1_u32 << (shift - 1);
            let rem = mant & ((1_u32 << shift) - 1);
            let round = u32::from(rem > mid || (rem == mid && (h_frac & 1) != 0));
            sign | ((h_frac + round) as u16)
        }
    };
    let h_sign = u32::from(half & 0x8000) << 16;
    let h_exp = u32::from((half >> 10) & 0x1f);
    let h_frac = u32::from(half & 0x03ff);
    if h_exp == 0 {
        if h_frac == 0 {
            return f32::from_bits(h_sign);
        }
        let mut m = h_frac;
        let mut e = 127_u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        f32::from_bits(h_sign | (e << 23) | (m << 13))
    } else if h_exp == 31 {
        let f_frac = if h_frac == 0 {
            0
        } else {
            (h_frac << 13) | 0x0040_0000
        };
        f32::from_bits(h_sign | 0x7f80_0000 | f_frac)
    } else {
        f32::from_bits(h_sign | ((h_exp + 112) << 23) | (h_frac << 13))
    }
}

fn round_texel_f16(texel: [f32; 4], flush_subnormals: bool) -> [f32; 4] {
    texel.map(|c| round_f16(c, flush_subnormals))
}

/// Issue #8: `brightness(0.625).contrast(200)` on opaque gray `204/255 = 0.8`.
/// On `Float32` intermediates the result is `0.5` within `error_bound()`; on
/// `Float16` intermediates `fs_load` rounds `0.8` to `1638/2048 = 0.7998046875`,
/// giving `0.4755859375` (error `0.0244140625`, > 6 8-bit steps).
#[test]
fn high_gain_matrix_float16_bound_captures_half_float_quantisation() {
    let plan = FilterList::none()
        .brightness(0.625)
        .contrast(200.0)
        .plan(1.0);

    // Float32 bound matches `error_bound()` and meets ERROR_BUDGET.
    assert_eq!(
        plan.error_bound_for(IntermediatePrecision::Float32),
        plan.error_bound()
    );
    assert!(plan.meets_budget());
    assert!(plan.meets_budget_for(IntermediatePrecision::Float32));
    assert!(
        (plan.error_bound() - 0.000_265_3).abs() < 1e-5,
        "unexpected f32 bound: {}",
        plan.error_bound()
    );

    // Exact measured half-float GPU error on gray 204/255 = 0.8.
    let loaded_f16 = round_f16(204.0 / 255.0, false);
    assert_eq!(loaded_f16, 1638.0 / 2048.0);
    let [Pass::Matrix(matrix)] = plan.passes() else {
        panic!("expected a single fused matrix pass: {:?}", plan.passes());
    };
    let cpu = matrix.apply([204.0 / 255.0, 204.0 / 255.0, 204.0 / 255.0, 1.0]);
    let gpu_sim = round_texel_f16(
        matrix.apply([loaded_f16, loaded_f16, loaded_f16, 1.0]),
        false,
    );
    assert!((f64::from(cpu[0]) - 0.5).abs() < 1e-6, "cpu={cpu:?}");
    let measured = (f64::from(gpu_sim[0]) - 0.5).abs();
    assert!(
        (measured - 0.024_414_062_5).abs() < 1e-9,
        "measured={measured}"
    );

    // Float16 bound strictly bounds the measured error and honestly rejects
    // `ERROR_BUDGET`.
    let f16_bound = plan.error_bound_for(IntermediatePrecision::Float16);
    assert!(
        f16_bound >= measured,
        "Float16 bound {f16_bound} must cover measured GPU error {measured}"
    );
    assert!(!plan.meets_budget_for(IntermediatePrecision::Float16));

    // Identity / default plans match and meet budget on both precisions.
    let identity = FilterList::none().plan(1.0);
    assert_eq!(super::Plan::default(), identity);
    assert!(identity.meets_budget_for(IntermediatePrecision::Float32));
    assert!(identity.meets_budget_for(IntermediatePrecision::Float16));
    assert!(
        identity.error_bound_for(IntermediatePrecision::Float16)
            > identity.error_bound_for(IntermediatePrecision::Float32)
    );
}

/// Simulates the `wgpu` `Rgba16Float` / `R16Float` pipeline (`effect/gpu.rs`
/// and `shader/effect.wgsl`) on a small finite image over `0..w` × `0..h`:
/// half-float quantisation at `fs_load` and after every intermediate write
/// (matrix, halving, sequential taps, analytic B-spline reconstruction,
/// sequential line mean, R16 shadow blur, and shadow merge).
#[allow(clippy::too_many_lines)]
fn simulate_gpu_f16(
    plan: &super::Plan,
    input: &super::Image,
    output: TexelRect,
    mirrored: bool,
    flush_subnormals: bool,
) -> super::Image {
    let quant = |v: f32| round_f16(v, flush_subnormals);
    let quant4 = |texel: [f32; 4]| round_texel_f16(texel, flush_subnormals);
    let to_i64 = |index: usize| i64::try_from(index).unwrap();

    // `fs_load` writes decoded working values into Rgba16Float.
    let mut current = super::Image::new(input.rect());
    for y in input.rect().y0..input.rect().y1 {
        for x in input.rect().x0..input.rect().x1 {
            current.set(x, y, quant4(input.at(x, y)));
        }
    }

    let blur_axis_rgba = |src: &super::Image,
                          along: u32,
                          axis: &Axis,
                          out: TexelRect,
                          clamp: bool|
     -> super::Image {
        let get = |img: &super::Image, x: i64, y: i64| -> [f32; 4] { img.at(x, y) };
        let finish = |texel: [f32; 4]| {
            let clamped = if clamp {
                texel.map(|c| c.clamp(0.0, 1.0))
            } else {
                texel
            };
            quant4(clamped)
        };
        let bounds = src.rect();
        if mirrored {
            let len = if along == 0 {
                bounds.x1 - bounds.x0
            } else {
                bounds.y1 - bounds.y0
            };
            if axis.mirrored_mean(len.unsigned_abs()) {
                let mut dst = super::Image::new(bounds);
                let inv_len = (1.0 / len as f64) as f32;
                if along == 0 {
                    for y in bounds.y0..bounds.y1 {
                        let mut sum = [0.0_f32; 4];
                        for x in bounds.x0..bounds.x1 {
                            let texel = get(src, x, y);
                            for ch in 0..4 {
                                sum[ch] += texel[ch];
                            }
                        }
                        let val = finish(sum.map(|s| s * inv_len));
                        for x in bounds.x0..bounds.x1 {
                            dst.set(x, y, val);
                        }
                    }
                } else {
                    for x in bounds.x0..bounds.x1 {
                        let mut sum = [0.0_f32; 4];
                        for y in bounds.y0..bounds.y1 {
                            let texel = get(src, x, y);
                            for ch in 0..4 {
                                sum[ch] += texel[ch];
                            }
                        }
                        let val = finish(sum.map(|s| s * inv_len));
                        for y in bounds.y0..bounds.y1 {
                            dst.set(x, y, val);
                        }
                    }
                }
                return dst;
            }
        }

        let mirror_idx = |pos: i64, lo: i64, hi: i64| -> i64 {
            let span = hi - lo;
            let rem = (pos - lo).rem_euclid(2 * span);
            if rem < span {
                lo + rem
            } else {
                lo + 2 * span - 1 - rem
            }
        };
        let sample_src = |img: &super::Image, x: i64, y: i64| -> [f32; 4] {
            if mirrored {
                let rect = img.rect();
                let sx = if along == 0 {
                    mirror_idx(x, rect.x0, rect.x1)
                } else {
                    x
                };
                let sy = if along == 1 {
                    mirror_idx(y, rect.y0, rect.y1)
                } else {
                    y
                };
                img.at(sx, sy)
            } else {
                img.at(x, y)
            }
        };

        let taps = axis.taps();
        if axis.halvings() == 0 {
            let mut dst = super::Image::new(out);
            for y in out.y0..out.y1 {
                for x in out.x0..out.x1 {
                    let mut sum = [0.0_f32; 4];
                    for (tap_idx, &weight) in taps.weights().iter().enumerate() {
                        let off = taps.first() + to_i64(tap_idx);
                        let texel = if along == 0 {
                            sample_src(src, x + off, y)
                        } else {
                            sample_src(src, x, y + off)
                        };
                        for ch in 0..4 {
                            sum[ch] += weight * texel[ch];
                        }
                    }
                    dst.set(x, y, finish(sum));
                }
            }
            return dst;
        }

        // Reduced axis: halvings -> taps -> analytic B-spline reconstruction.
        let span = |rect: TexelRect| {
            if along == 0 {
                (rect.x0, rect.x1)
            } else {
                (rect.y0, rect.y1)
            }
        };
        let with = |rect: TexelRect, lo: i64, hi: i64| {
            if along == 0 {
                TexelRect::new(lo, rect.y0, hi, rect.y1)
            } else {
                TexelRect::new(rect.x0, lo, rect.x1, hi)
            }
        };
        let mut level = src.clone();
        let (mut start, mut end) = span(level.rect());
        let mut periodic = false;
        let mut period = end - start;
        for step in 0..axis.halvings() {
            let (next_lo, next_hi, next_period) = if mirrored {
                let next_p = if step == 0 {
                    period
                } else if period % 2 == 0 {
                    period / 2
                } else {
                    period
                };
                (0, next_p, next_p)
            } else {
                let last = end - 1;
                let lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
                let hi = (last + 1).div_euclid(2) + 1;
                (lo, hi, 0)
            };
            let rect = with(level.rect(), next_lo, next_hi);
            let mut next = super::Image::new(rect);
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let idx = if along == 0 { x } else { y };
                    let mut sum = [0.0_f32; 4];
                    for (tap_idx, &weight) in kernel::HALVING.iter().enumerate() {
                        let s_idx = 2 * idx - 1 + to_i64(tap_idx);
                        let resolved = if !mirrored {
                            s_idx
                        } else if !periodic {
                            mirror_idx(s_idx, start, end)
                        } else {
                            s_idx.rem_euclid(period)
                        };
                        let texel = if along == 0 {
                            level.at(resolved, y)
                        } else {
                            level.at(x, resolved)
                        };
                        for ch in 0..4 {
                            sum[ch] += weight * texel[ch];
                        }
                    }
                    next.set(x, y, quant4(sum));
                }
            }
            level = next;
            start = next_lo;
            end = next_hi;
            if mirrored {
                periodic = true;
                period = next_period;
            }
        }
        let (out_lo, out_hi) = span(out);
        let (m_lo, _) = axis.reconstruction(out_lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(out_hi - 1).expect("reduced");
        let b_rect = with(level.rect(), m_lo, m_hi + 4);
        let mut blurred = super::Image::new(b_rect);
        for y in b_rect.y0..b_rect.y1 {
            for x in b_rect.x0..b_rect.x1 {
                let idx = if along == 0 { x } else { y };
                let mut sum = [0.0_f32; 4];
                for (tap_idx, &weight) in taps.weights().iter().enumerate() {
                    let raw = idx + taps.first() + to_i64(tap_idx);
                    let s_idx = if mirrored {
                        raw.rem_euclid(period)
                    } else {
                        raw
                    };
                    let texel = if along == 0 {
                        level.at(s_idx, y)
                    } else {
                        level.at(x, s_idx)
                    };
                    for ch in 0..4 {
                        sum[ch] += weight * texel[ch];
                    }
                }
                blurred.set(x, y, quant4(sum));
            }
        }
        let mut dst = super::Image::new(out);
        for y in out.y0..out.y1 {
            for x in out.x0..out.x1 {
                let idx = if along == 0 { x } else { y };
                let (base, weights) = axis.reconstruction(idx).expect("reduced");
                let mut sum = [0.0_f32; 4];
                for (tap_idx, &weight) in weights.iter().enumerate() {
                    let texel = if along == 0 {
                        blurred.at(base + to_i64(tap_idx), y)
                    } else {
                        blurred.at(x, base + to_i64(tap_idx))
                    };
                    for ch in 0..4 {
                        sum[ch] += weight * texel[ch];
                    }
                }
                dst.set(x, y, finish(sum));
            }
        }
        dst
    };

    let blur_axis_r16 = |src: &super::AlphaImage,
                         along: u32,
                         axis: &Axis,
                         out: TexelRect,
                         clamp: bool|
     -> super::AlphaImage {
        let finish = |val: f32| quant(if clamp { val.clamp(0.0, 1.0) } else { val });
        let taps = axis.taps();
        if axis.halvings() == 0 {
            let mut dst = super::AlphaImage::new(out);
            for y in out.y0..out.y1 {
                for x in out.x0..out.x1 {
                    let mut sum = 0.0_f32;
                    for (tap_idx, &weight) in taps.weights().iter().enumerate() {
                        let off = taps.first() + to_i64(tap_idx);
                        let sample = if along == 0 {
                            src.at(x + off, y)
                        } else {
                            src.at(x, y + off)
                        };
                        sum += weight * sample;
                    }
                    dst.set(x, y, finish(sum));
                }
            }
            return dst;
        }
        let span = |rect: TexelRect| {
            if along == 0 {
                (rect.x0, rect.x1)
            } else {
                (rect.y0, rect.y1)
            }
        };
        let with = |rect: TexelRect, lo: i64, hi: i64| {
            if along == 0 {
                TexelRect::new(lo, rect.y0, hi, rect.y1)
            } else {
                TexelRect::new(rect.x0, lo, rect.x1, hi)
            }
        };
        let mut level = src.clone();
        let (mut start, mut end) = span(level.rect());
        for _ in 0..axis.halvings() {
            let last = end - 1;
            let lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
            let hi = (last + 1).div_euclid(2) + 1;
            let rect = with(level.rect(), lo, hi);
            let mut next = super::AlphaImage::new(rect);
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let idx = if along == 0 { x } else { y };
                    let mut sum = 0.0_f32;
                    for (tap_idx, &weight) in kernel::HALVING.iter().enumerate() {
                        let sample = if along == 0 {
                            level.at(2 * idx - 1 + to_i64(tap_idx), y)
                        } else {
                            level.at(x, 2 * idx - 1 + to_i64(tap_idx))
                        };
                        sum += weight * sample;
                    }
                    next.set(x, y, quant(sum));
                }
            }
            level = next;
            start = lo;
            end = hi;
        }
        let (out_lo, out_hi) = span(out);
        let (m_lo, _) = axis.reconstruction(out_lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(out_hi - 1).expect("reduced");
        let b_rect = with(level.rect(), m_lo, m_hi + 4);
        let mut blurred = super::AlphaImage::new(b_rect);
        for y in b_rect.y0..b_rect.y1 {
            for x in b_rect.x0..b_rect.x1 {
                let idx = if along == 0 { x } else { y };
                let mut sum = 0.0_f32;
                for (tap_idx, &weight) in taps.weights().iter().enumerate() {
                    let sample = if along == 0 {
                        level.at(idx + taps.first() + to_i64(tap_idx), y)
                    } else {
                        level.at(x, idx + taps.first() + to_i64(tap_idx))
                    };
                    sum += weight * sample;
                }
                blurred.set(x, y, quant(sum));
            }
        }
        let mut dst = super::AlphaImage::new(out);
        for y in out.y0..out.y1 {
            for x in out.x0..out.x1 {
                let idx = if along == 0 { x } else { y };
                let (base, weights) = axis.reconstruction(idx).expect("reduced");
                let mut sum = 0.0_f32;
                for (tap_idx, &weight) in weights.iter().enumerate() {
                    let sample = if along == 0 {
                        blurred.at(base + to_i64(tap_idx), y)
                    } else {
                        blurred.at(x, base + to_i64(tap_idx))
                    };
                    sum += weight * sample;
                }
                dst.set(x, y, finish(sum));
            }
        }
        dst
    };

    let stage_rects = if mirrored {
        vec![input.rect(); plan.passes().len() + 1]
    } else {
        let mut rects = Vec::with_capacity(plan.passes().len() + 1);
        rects.push(input.rect());
        for pass_idx in 1..=plan.passes().len() {
            let ext = bounding(&plan.extent_after(pass_idx, &[input.rect()]))
                .unwrap_or(TexelRect::new(0, 0, 0, 0));
            rects.push(TexelRect::new(
                ext.x0.max(output.x0 - 40),
                ext.y0.max(output.y0 - 40),
                ext.x1.min(output.x1 + 40),
                ext.y1.min(output.y1 + 40),
            ));
        }
        let last = rects.len() - 1;
        rects[last] = output;
        rects
    };

    for (pass_idx, pass) in plan.passes().iter().enumerate() {
        let rect = stage_rects[pass_idx + 1];
        current = match pass {
            Pass::Matrix(matrix) => {
                let mut out = super::Image::new(rect);
                for y in rect.y0..rect.y1 {
                    for x in rect.x0..rect.x1 {
                        out.set(x, y, quant4(matrix.apply(current.at(x, y))));
                    }
                }
                out
            }
            Pass::Blur(blur) => {
                let src_rect = current.rect();
                let h_rect = if mirrored {
                    src_rect
                } else {
                    TexelRect::new(rect.x0, src_rect.y0, rect.x1, src_rect.y1)
                };
                let horiz = blur_axis_rgba(&current, 0, blur.x(), h_rect, false);
                blur_axis_rgba(&horiz, 1, blur.y(), rect, true)
            }
            Pass::Shadow(shadow) => {
                let alpha = super::AlphaImage::from_alpha(&current);
                let src_rect = alpha.rect();
                let h_rect = TexelRect::new(rect.x0, src_rect.y0, rect.x1, src_rect.y1);
                let horiz = blur_axis_r16(&alpha, 0, shadow.x(), h_rect, false);
                let blurred = blur_axis_r16(&horiz, 1, shadow.y(), rect, true);
                let mut out = super::Image::new(rect);
                let col = shadow.color();
                for y in rect.y0..rect.y1 {
                    for x in rect.x0..rect.x1 {
                        let content = current.at(x, y);
                        let sh = blurred.at(x, y);
                        let merged = std::array::from_fn(|ch| {
                            (content[ch] + col[ch] * (sh * (1.0 - content[3]))).clamp(0.0, 1.0)
                        });
                        out.set(x, y, quant4(merged));
                    }
                }
                out
            }
        };
    }

    let mut out = super::Image::new(output);
    for y in output.y0..output.y1 {
        for x in output.x0..output.x1 {
            out.set(x, y, current.at(x, y));
        }
    }
    out
}

/// Exact `f64` reference evaluator for finite test images (untruncated
/// box-texel Gaussian via `kernel::weight`, unclamped intermediates only where
/// CSS does not clamp, clamped after every filter function).
#[allow(clippy::too_many_lines)]
fn run_exact_f64(
    filters: &[Filter],
    input: &super::Image,
    output: TexelRect,
    mirrored: bool,
) -> Vec<[f64; 4]> {
    let rect = if mirrored {
        input.rect()
    } else {
        TexelRect::new(
            input.rect().x0.min(output.x0) - 32,
            input.rect().y0.min(output.y0) - 32,
            input.rect().x1.max(output.x1) + 32,
            input.rect().y1.max(output.y1) + 32,
        )
    };
    let w = usize::try_from(rect.x1 - rect.x0).unwrap();
    let h = usize::try_from(rect.y1 - rect.y0).unwrap();
    let idx = |x: i64, y: i64| -> usize {
        usize::try_from(y - rect.y0).unwrap() * w + usize::try_from(x - rect.x0).unwrap()
    };
    let mut cur = vec![[0.0_f64; 4]; w * h];
    for y in input.rect().y0..input.rect().y1 {
        for x in input.rect().x0..input.rect().x1 {
            cur[idx(x, y)] = input.at(x, y).map(f64::from);
        }
    }

    let blur_f64 =
        |src: &[[f64; 4]], sigma: f64, dx: f64, dy: f64, mirror: bool| -> Vec<[f64; 4]> {
            let mut horiz = vec![[0.0_f64; 4]; w * h];
            let reach = if sigma > 0.0 {
                (10.0 * sigma + 4.0).ceil() as i64
            } else {
                2
            };
            let mirror_i = |i: i64, lo: i64, hi: i64| -> i64 {
                let n = hi - lo;
                let m = (i - lo).rem_euclid(2 * n);
                if m < n { lo + m } else { lo + 2 * n - 1 - m }
            };
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let mut sum = [0.0_f64; 4];
                    if mirror && sigma >= 200.0 {
                        let n = (rect.x1 - rect.x0) as f64;
                        for sx in rect.x0..rect.x1 {
                            let p = src[idx(sx, y)];
                            for c in 0..4 {
                                sum[c] += p[c] / n;
                            }
                        }
                    } else {
                        let centre = (x as f64 - dx).round() as i64;
                        for sx in (centre - reach)..=(centre + reach) {
                            let weight = kernel::weight(sigma, sx as f64 - (x as f64 - dx));
                            if weight == 0.0 {
                                continue;
                            }
                            let p = if mirror {
                                src[idx(mirror_i(sx, rect.x0, rect.x1), y)]
                            } else if sx >= rect.x0 && sx < rect.x1 {
                                src[idx(sx, y)]
                            } else {
                                [0.0; 4]
                            };
                            for c in 0..4 {
                                sum[c] += weight * p[c];
                            }
                        }
                    }
                    horiz[idx(x, y)] = sum;
                }
            }
            let mut out = vec![[0.0_f64; 4]; w * h];
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let mut sum = [0.0_f64; 4];
                    if mirror && sigma >= 200.0 {
                        let n = (rect.y1 - rect.y0) as f64;
                        for sy in rect.y0..rect.y1 {
                            let p = horiz[idx(x, sy)];
                            for c in 0..4 {
                                sum[c] += p[c] / n;
                            }
                        }
                    } else {
                        let centre = (y as f64 - dy).round() as i64;
                        for sy in (centre - reach)..=(centre + reach) {
                            let weight = kernel::weight(sigma, sy as f64 - (y as f64 - dy));
                            if weight == 0.0 {
                                continue;
                            }
                            let p = if mirror {
                                horiz[idx(x, mirror_i(sy, rect.y0, rect.y1))]
                            } else if sy >= rect.y0 && sy < rect.y1 {
                                horiz[idx(x, sy)]
                            } else {
                                [0.0; 4]
                            };
                            for c in 0..4 {
                                sum[c] += weight * p[c];
                            }
                        }
                    }
                    out[idx(x, y)] = sum.map(|v| v.clamp(0.0, 1.0));
                }
            }
            out
        };

    for filter in filters {
        if filter.is_identity() {
            continue;
        }
        cur = match filter {
            Filter::Blur(len) => blur_f64(&cur, f64::from(len.to_px()), 0.0, 0.0, mirrored),
            Filter::DropShadow(sh) => {
                let off = sh.offset();
                let blurred = blur_f64(
                    &cur,
                    f64::from(sh.blur().to_px()),
                    f64::from(off.x),
                    f64::from(off.y),
                    false,
                );
                let col = sh.color();
                let premul = [
                    f64::from(col.r) * f64::from(col.a),
                    f64::from(col.g) * f64::from(col.a),
                    f64::from(col.b) * f64::from(col.a),
                    f64::from(col.a),
                ];
                cur.iter()
                    .zip(&blurred)
                    .map(|(p, b)| {
                        std::array::from_fn(|c| {
                            (p[c] + premul[c] * b[3] * (1.0 - p[3])).clamp(0.0, 1.0)
                        })
                    })
                    .collect()
            }
            pointwise => {
                let m = ColorMatrix::of(pointwise).expect("pointwise");
                cur.iter()
                    .map(|p| {
                        let a = p[3].clamp(0.0, 1.0);
                        let unpremul = if a > 0.0 {
                            [
                                (p[0] / a).clamp(0.0, 1.0),
                                (p[1] / a).clamp(0.0, 1.0),
                                (p[2] / a).clamp(0.0, 1.0),
                                a,
                            ]
                        } else {
                            [0.0; 4]
                        };
                        let next = m.apply(unpremul).map(|v| v.clamp(0.0, 1.0));
                        [
                            next[0] * next[3],
                            next[1] * next[3],
                            next[2] * next[3],
                            next[3],
                        ]
                    })
                    .collect()
            }
        };
    }

    let out_w = usize::try_from(output.x1 - output.x0).unwrap();
    let out_h = usize::try_from(output.y1 - output.y0).unwrap();
    let mut out = Vec::with_capacity(out_w * out_h);
    for y in output.y0..output.y1 {
        for x in output.x0..output.x1 {
            out.push(cur[idx(x, y)]);
        }
    }
    out
}

/// Issue #8: Across matrix, blur (unreduced, reduced, mirrored, mean), shadow,
/// and multi-pass chains, `Plan::error_bound_for(IntermediatePrecision::Float16)`
/// strictly bounds simulated half-float GPU execution against exact `f64`
/// reference values (under both IEEE-754 subnormals and flush-to-zero).
#[test]
#[allow(clippy::too_many_lines)]
fn float16_bound_holds_across_simulated_f16_chains() {
    let rect = TexelRect::new(0, 0, 12, 10);
    let mut input = super::Image::new(rect);
    let mut rng = Rng::new(0xF16_0008);
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            if x == 0 && y == 0 {
                // Exact reproducer pixel: opaque 204/255 = 0.8.
                input.set(x, y, [204.0 / 255.0, 204.0 / 255.0, 204.0 / 255.0, 1.0]);
            } else if x == 1 && y == 0 {
                // Near-subnormal pixel to stress FTZ.
                input.set(x, y, [3e-5, 5e-5, 1e-5, 1.0 / 255.0]);
            } else {
                let a = (rng.below(255) as f32 + 1.0) / 255.0;
                let r = (rng.below(256) as f32 / 255.0) * a;
                let g = (rng.below(256) as f32 / 255.0) * a;
                let b = (rng.below(256) as f32 / 255.0) * a;
                input.set(x, y, [r, g, b, a]);
            }
        }
    }

    let cases: [(&str, Vec<Filter>, bool); 14] = [
        (
            "brightness 0.625, contrast 200",
            vec![Filter::Brightness(0.625), Filter::Contrast(200.0)],
            false,
        ),
        (
            "contrast 10 x3",
            vec![
                Filter::Contrast(10.0),
                Filter::Contrast(10.0),
                Filter::Contrast(10.0),
            ],
            false,
        ),
        (
            "hue-rotate 90, saturate 3",
            vec![Filter::HueRotate(Degrees(90.0)), Filter::Saturate(3.0)],
            false,
        ),
        (
            "sepia 1, brightness 0.5",
            vec![Filter::Sepia(1.0), Filter::Brightness(0.5)],
            false,
        ),
        (
            "invert 1, opacity 0.5",
            vec![Filter::Invert(1.0), Filter::Opacity(0.5)],
            false,
        ),
        ("blur 1.5 (unreduced)", vec![blur(1.5)], false),
        ("blur 7.0 (reduced 1)", vec![blur(7.0)], false),
        ("blur 15.0 (reduced 2)", vec![blur(15.0)], false),
        ("mirrored blur 2.5", vec![blur(2.5)], true),
        ("mirrored blur 8.0 (reduced)", vec![blur(8.0)], true),
        ("mirrored blur 300.0 (mean)", vec![blur(300.0)], true),
        (
            "shadow sharp",
            vec![shadow(2.5, -1.5, 0.0, Color::from_rgba(0.1, 0.2, 0.9, 0.7))],
            false,
        ),
        (
            "shadow blurred + contrast",
            vec![
                shadow(3.0, 2.0, 6.5, Color::from_rgba(0.8, 0.1, 0.2, 0.6)),
                Filter::Contrast(4.0),
            ],
            false,
        ),
        (
            "multi-pass blur + shadow + matrix",
            vec![
                Filter::Brightness(0.8),
                blur(2.0),
                shadow(-2.0, 1.0, 2.5, Color::from_rgba(0.0, 0.5, 1.0, 0.8)),
                Filter::Saturate(2.5),
            ],
            false,
        ),
    ];

    for (name, filters, mirrored) in cases {
        let plan = FilterList::new(filters.clone()).plan(1.0);
        let f32_bound = plan.error_bound_for(IntermediatePrecision::Float32);
        let f16_bound = plan.error_bound_for(IntermediatePrecision::Float16);
        assert_eq!(f32_bound, plan.error_bound(), "{name}");
        assert!(
            f16_bound >= f32_bound,
            "{name}: Float16 bound {f16_bound} < Float32 bound {f32_bound}"
        );
        assert_eq!(
            plan.meets_budget_for(IntermediatePrecision::Float16),
            f16_bound <= super::chain::ERROR_BUDGET,
            "{name}"
        );

        let output = if mirrored {
            rect
        } else {
            TexelRect::new(-4, -4, 16, 14)
        };
        let exact = run_exact_f64(&filters, &input, output, mirrored);

        for flush in [false, true] {
            let sim = simulate_gpu_f16(&plan, &input, output, mirrored, flush);
            let mut worst = 0.0_f64;
            let mut i = 0;
            for y in output.y0..output.y1 {
                for x in output.x0..output.x1 {
                    let got = sim.at(x, y);
                    let want = exact[i];
                    i += 1;
                    for c in 0..4 {
                        worst = worst.max((f64::from(got[c]) - want[c]).abs());
                    }
                }
            }
            assert!(
                worst <= f16_bound,
                "{name} (flush={flush}): measured f16 error {worst:e} ({:.4} steps) > Float16 bound {f16_bound:e} ({:.4} steps)",
                worst * 255.0,
                f16_bound * 255.0
            );
        }
    }

    // Extreme blur + gain keeps a finite Float16 bound that rejects budget.
    let extreme = FilterList::new([blur(1e20), Filter::Brightness(1000.0)]).plan(1.0);
    let extreme_f16 = extreme.error_bound_for(IntermediatePrecision::Float16);
    assert!(extreme_f16.is_finite(), "extreme_f16={extreme_f16}");
    assert!(!extreme.meets_budget_for(IntermediatePrecision::Float16));
}

/// Issue #5 (`iced_animate`): seven doubling diagonal zero-blur shadows on an
/// `8×8` rect produce 128 disjoint `8×8` patches (exceeding `MAX_REGION_RECTS`
/// = 64). `simplify` must cluster spatially closest pairs down to at most 64
/// disjoint compact regions instead of collapsing everything into one giant
/// `2040×2040` bounding box, while strictly covering every shadow patch.
#[test]
fn seven_doubling_diagonal_shadows_cluster_without_collapsing() {
    let src = TexelRect::new(0, 0, 8, 8);
    let offsets = [16.0_f32, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0];
    let list = FilterList::new(offsets.into_iter().map(|d| shadow(d, d, 0.0, Color::BLACK)));
    let plan = list.plan(1.0);

    let regions = plan.extent(&[src]);
    assert!(
        regions.len() > 1 && regions.len() <= super::chain::MAX_REGION_RECTS,
        "expected multiple compact clusters (2..=64), got {}",
        regions.len()
    );

    // Returned regions must be non-empty and pairwise disjoint.
    for (i, a) in regions.iter().enumerate() {
        assert!(!a.is_empty(), "empty region at {i}: {a:?}");
        for b in &regions[i + 1..] {
            let meet = a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
            assert!(!meet, "regions overlap or touch: {a:?} and {b:?}");
        }
    }

    // Total area must be a tiny fraction of the dense 2040×2040 bounding box.
    let total_area: u128 = regions
        .iter()
        .map(|r| u128::from(r.x1.abs_diff(r.x0)) * u128::from(r.y1.abs_diff(r.y0)))
        .sum();
    let dense_area = 2040_u128 * 2040_u128;
    assert!(
        total_area * 10 < dense_area,
        "clustered area {total_area} is too large relative to dense box {dense_area}"
    );

    // Every single one of the 128 exact 8×8 diagonal patches must be strictly
    // contained in at least one returned region.
    for k in 0_i64..128 {
        let off = k * 16;
        let patch = TexelRect::new(off, off, off + 8, off + 8);
        assert!(
            regions.iter().any(|r| r.x0 <= patch.x0
                && r.y0 <= patch.y0
                && r.x1 >= patch.x1
                && r.y1 >= patch.y1),
            "patch {patch:?} not covered by any region"
        );
    }

    // Extreme coordinate extents (e.g. from `blur(1e19)`) and > 256 disjoint
    // rects never overflow `u128` area arithmetic in `simplify`.
    let mut many: Vec<TexelRect> = (0_i64..400)
        .map(|k| TexelRect::new(k * 20, k * 20, k * 20 + 8, k * 20 + 8))
        .collect();
    many.push(TexelRect::new(
        i64::MIN,
        i64::MIN,
        i64::MIN + 10,
        i64::MIN + 10,
    ));
    many.push(TexelRect::new(
        i64::MAX - 10,
        i64::MAX - 10,
        i64::MAX,
        i64::MAX,
    ));
    let simplified = super::chain::simplify(many.clone());
    assert!(simplified.len() > 1 && simplified.len() <= super::chain::MAX_REGION_RECTS);
    for patch in &many {
        assert!(
            simplified.iter().any(|r| r.x0 <= patch.x0
                && r.y0 <= patch.y0
                && r.x1 >= patch.x1
                && r.y1 >= patch.y1),
            "extreme patch {patch:?} not covered"
        );
    }
}

/// Issue #6: chaining `blur(1e19).extent(...)` into `blur(1.0).extent(...)`
/// and `blur(1.0).input_for(...)` (plus non-finite / huge bounds and extreme
/// scales) must never panic with `i64` overflow/underflow and must return
/// finite rectangles for finite inputs.
#[test]
fn extreme_blur_extent_chains_into_extent_and_input_for_without_panic() {
    let rect = Rectangle::new(
        iced_core::Point::new(0.0, 0.0),
        iced_core::Size::new(100.0, 100.0),
    );
    let huge = FilterList::none().blur(1e19);
    let small = FilterList::none().blur(1.0);
    let ext = huge.extent(rect, 1.0);

    let assert_sane = |r: Rectangle, label: &str| {
        assert!(
            r.x.is_finite() && r.y.is_finite() && r.width.is_finite() && r.height.is_finite(),
            "{label}: non-finite rectangle {r:?}"
        );
        assert!(
            r.width >= 0.0 && r.height >= 0.0,
            "{label}: negative dimensions {r:?}"
        );
    };

    assert_sane(ext, "blur(1e19).extent(rect, 1.0)");

    for scale in [0.5_f32, 1.0, 2.0, 1e-30] {
        let chained_ext = small.extent(ext, scale);
        let chained_in = small.input_for(ext, scale);
        assert_sane(chained_ext, &format!("chained extent scale={scale}"));
        assert_sane(chained_in, &format!("chained input_for scale={scale}"));
    }

    // Huge finite bounds right at `f32::MAX` / `-f32::MAX`.
    let huge_bounds = [
        Rectangle::new(
            iced_core::Point::new(-f32::MAX, -f32::MAX),
            iced_core::Size::new(f32::MAX, f32::MAX),
        ),
        Rectangle::new(
            iced_core::Point::new(f32::MAX, f32::MAX),
            iced_core::Size::new(0.0, 0.0),
        ),
        Rectangle::new(
            iced_core::Point::new(-f32::MAX, -f32::MAX),
            iced_core::Size::new(0.0, 0.0),
        ),
    ];
    for b in huge_bounds {
        assert_sane(small.extent(b, 2.0), "huge finite extent");
        assert_sane(small.input_for(b, 2.0), "huge finite input_for");
    }

    // Non-finite bounds degrade without panicking.
    let non_finite = [
        Rectangle::new(
            iced_core::Point::new(f32::NAN, 0.0),
            iced_core::Size::new(10.0, 10.0),
        ),
        Rectangle::new(
            iced_core::Point::new(f32::NEG_INFINITY, 0.0),
            iced_core::Size::new(f32::INFINITY, 10.0),
        ),
    ];
    for b in non_finite {
        let _ = small.extent(b, 1.0);
        let _ = small.input_for(b, 1.0);
    }
}
