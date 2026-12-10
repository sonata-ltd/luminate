//! The filter executor's arithmetic: the §13.1 and §9.6–9.7 matrices,
//! exact fusion, the kernel's limits, plans and their regions, and the CPU
//! run (the browser-measured cases are in `tests/filter_browser_vectors.rs`;
//! the comparisons with the independent reference in the workspace's
//! `filter_reference.rs` and `filter_chains.rs`).

use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Rectangle, Vector};

use super::chain::{Pass, Plan, TexelRect};
use super::kernel::{self, Accuracy, Axis};
use super::matrix::{self, ColorMatrix, MatrixPass};

/// A list's plan and layout regions, as the crate resolves them.
trait Layout {
    fn plan(&self, scale: f32) -> Plan;
    fn extent(&self, bounds: Rectangle, scale: f32) -> Rectangle;
    fn input_for(&self, bounds: Rectangle, scale: f32) -> Rectangle;
}

impl Layout for FilterList {
    fn plan(&self, scale: f32) -> Plan {
        Plan::new(self, scale)
    }

    fn extent(&self, bounds: Rectangle, scale: f32) -> Rectangle {
        super::extent(self, bounds, scale)
    }

    fn input_for(&self, bounds: Rectangle, scale: f32) -> Rectangle {
        super::input_for(self, bounds, scale)
    }
}

/// `filter` at its used value, as a list holds it.
fn used(filter: Filter) -> Filter {
    FilterList::new([filter])
        .filters()
        .first()
        .copied()
        .unwrap_or_else(|| filter.kind().identity())
}

/// A small deterministic generator for the property tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random pointwise function, amounts over CSS's usual range and past it.
fn random_pointwise(rng: &mut Rng) -> Filter {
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
    // Used values: invert(1.5) is invert(1). A plan's list holds used
    // values, so the matrix is taken of the used one.
    assert!(close(
        rows(used(Filter::Invert(1.5))),
        rows(Filter::Invert(1.0))
    ));
}

/// Hue-rotate follows §9.6's 3-decimal matrix, not the prose's worked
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
        let f = used(random_pointwise(&mut rng));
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
        let m = ColorMatrix::of(&used(random_pointwise(&mut rng))).unwrap();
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

/// Clamps between functions are kept (browsers measured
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
            .map(|_| ColorMatrix::of(&used(random_pointwise(&mut rng))).unwrap())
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
    // Fusion multiplies matrices only where no clamp is lost, so the two
    // differ by f64 rounding alone.
    assert!(worst <= 1e-12, "worst {worst:e}");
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
    for level in [Accuracy::Standard, Accuracy::Fine] {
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
    for level in [Accuracy::Standard, Accuracy::Fine] {
        for sigma in [0.5, 1.0, 2.7, 5.9, 6.0, 13.0, 40.0, 300.0, 1e5] {
            for shift in [0.0, 0.5, -2.3, 17.75] {
                let axis = Axis::new(sigma, shift, level);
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

/// Reconstruction: the cubic B-spline's weights sum to 1, their mean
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

/// The reduction grows with σ up to [`MAX_SIGMA`](kernel::MAX_SIGMA): the
/// reduced σ stays at the level's ratio, and the tap table stays bounded,
/// at any σ.
#[test]
fn any_sigma_runs_with_bounded_taps() {
    for (sigma, halvings) in [
        (5.99, 0),
        (6.0, 1),
        (11.9, 1),
        (12.0, 2),
        (24.0, 3),
        (1e9, 18),
    ] {
        assert_eq!(
            kernel::halvings_for(sigma, Accuracy::Standard),
            halvings,
            "σ {sigma}"
        );
    }
    for sigma in [1e3, 1e6, 1e12, 1e18, 1e25, 1e38] {
        for (level, most) in [(Accuracy::Standard, 46), (Accuracy::Fine, 77)] {
            let axis = Axis::new(sigma, 0.0, level);
            assert!(
                axis.taps().weights().len() <= most,
                "{sigma}: {}",
                axis.work()
            );
            assert!(axis.halvings() <= kernel::halvings_for(kernel::MAX_SIGMA, level));
            let (lo, hi) = axis.window();
            assert!(lo < 0 && hi > 0);
        }
    }
    // Past MAX_SIGMA a blur is MAX_SIGMA's: it already spreads a texel
    // over far more than any texture, and its taps stay normalised.
    let extreme = Axis::new(1e38, 0.0, Accuracy::Standard);
    assert_eq!(extreme.sigma(), kernel::MAX_SIGMA);
    let mass: f64 = extreme.taps().weights().iter().map(|w| f64::from(*w)).sum();
    assert!((mass - 1.0).abs() < 1e-6, "{mass}");
}

/// A blur is Standard unless the gains after it would magnify its rounding
/// past [`PRECISE_GAIN`](super::chain::PRECISE_GAIN): then it is Fine, and the
/// plan asks for full-float intermediates. The taps stay within the levels'
/// documented counts at any σ.
#[test]
fn gains_after_a_blur_choose_its_accuracy() {
    let level = |list: &FilterList| {
        let plan = list.plan(1.0);
        match &plan.passes()[0] {
            Pass::Blur(b) => (b.accuracy(), plan.precise()),
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(
        level(&FilterList::new([blur(20.0)])),
        (Accuracy::Standard, false)
    );
    // A gain of 2 is still Standard; past it, Fine.
    assert_eq!(
        level(&FilterList::new([blur(20.0), Filter::Contrast(2.0)])),
        (Accuracy::Standard, false)
    );
    // The vibrancy filter `blur(20px) contrast(3) saturate(2)`.
    let vibrancy = FilterList::new([blur(20.0), Filter::Contrast(3.0), Filter::Saturate(2.0)]);
    assert_eq!(level(&vibrancy), (Accuracy::Fine, true));
    let before = FilterList::new([Filter::Contrast(4.0), blur(20.0)]).plan(1.0);
    assert!(
        !before.precise(),
        "a gain before the blur magnifies no blur"
    );
    // A matrix chain alone stores only its input: half floats hold it
    // well enough below a gain of 8, not past it.
    assert!(!FilterList::new([Filter::Contrast(4.0)]).plan(1.0).precise());
    assert!(
        FilterList::new([Filter::Contrast(10.0)])
            .plan(1.0)
            .precise()
    );
    for sigma in [0.5, 3.0, 5.9, 40.0, 1e4, 1e6, 1e30] {
        for list in [
            FilterList::new([blur(sigma)]),
            FilterList::new([blur(sigma), Filter::Brightness(1e6)]),
        ] {
            let plan = list.plan(1.0);
            let Pass::Blur(b) = &plan.passes()[0] else {
                panic!("{plan:?}")
            };
            let most = match b.accuracy() {
                Accuracy::Standard => 46,
                Accuracy::Fine => 77,
            };
            for axis in [b.x(), b.y()] {
                assert!(axis.taps().weights().len() <= most, "σ {sigma}");
            }
        }
    }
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
            Pass::TextShadows(_) => "text-shadows",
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
    // Huge offsets clamp to MAX_SHIFT (1e7 texels) and stay finite: the
    // shadow lands just inside 1e7 away, not at 1e8.
    let huge = FilterList::new([shadow(1e8, -1e8, 3.0, Color::BLACK)]).plan(1.0);
    let extent = huge.extent(&content);
    assert_eq!(extent.len(), 2);
    assert!(
        extent.iter().any(|r| r.x0 > 9_999_900
            && r.x0 < 10_000_000
            && r.y1 < -9_999_900
            && r.y1 > -10_000_000)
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
/// left, and covers every texel `input_for` does.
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

// ---- bounded work ------------------------------------------------------

/// `blur(1e20px) brightness(1000)`: the σ is clamped to
/// [`MAX_SIGMA`](kernel::MAX_SIGMA) and the blur, Fine for the gain after it,
/// keeps its bounded taps. One white texel spread over (1e6)² texels and
/// brightened 1000 times stays far below one 8-bit level everywhere.
#[test]
fn a_huge_blur_before_a_gain_plans_within_bounded_work() {
    let plan = FilterList::new(vec![blur(1e20), Filter::Brightness(1000.0)]).plan(1.0);
    let Pass::Blur(pass) = &plan.passes()[0] else {
        panic!("a blur first: {:?}", plan.passes());
    };
    assert_eq!(pass.accuracy(), Accuracy::Fine);
    assert_eq!(pass.x().sigma(), kernel::MAX_SIGMA);
    assert!(pass.x().taps().weights().len() <= 77);
    let mut input = super::Image::new(TexelRect::new(0, 0, 1, 1));
    input.set(0, 0, [1.0; 4]);
    let out = plan.run(&input, TexelRect::new(-3, -3, 4, 4));
    for texel in out.texels() {
        for c in texel {
            // About 1000·(1/(1e6·√(2π)))² ≈ 1.6e-10 exactly; 1e-6 leaves room
            // for the reduced levels' f32 rounding, far below a level.
            assert!((0.0..=1e-6).contains(c), "{texel:?}");
        }
    }
}

/// A chain of shadows on one texel evaluates each pass once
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
            let support = plan.stage_extents(&[input.rect()])[k].clone();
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
        assert!(evaluated <= bound, "{n} shadows: {evaluated} > {bound}");
    }
}

/// Evaluating each pass once gives the executor's result as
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

/// The streamed executor is the same arithmetic as the cached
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

/// Mirror is one logical backdrop operation even when its retained result is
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

/// `mirrored_line` with huge σ and non-zero `shift` stays bounded,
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
    // The mean as the executor takes it: weighted terms summed in order.
    let w = (1.0 / line.len() as f64) as f32;
    let expected = line.iter().fold([0.0_f32; 4], |sum, v| {
        std::array::from_fn(|c| sum[c] + v[c] * w)
    });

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

/// `Pass::Shadow` and `blur_alpha` blur only the single alpha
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

/// `stream.rs` sizes per-stage caches to their consumers' windows, so a
/// wide blur and a wide mirrored mean (past 1,024 texels) run without LRU
/// thrashing: each source texel is read at most once for an output tile.
#[test]
fn streamed_wide_blur_and_wide_mean_do_not_thrash() {
    // 1) A wide blur: σ = 300 reads past 1,024 source texels through its
    // reduced levels.
    let plan = FilterList::new([
        blur(300.0),
        Filter::Brightness(30.0),
        Filter::Contrast(10.0),
    ])
    .plan(1.0);
    let Pass::Blur(b) = &plan.passes()[0] else {
        panic!("expected blur");
    };
    let (lo, hi) = b.x().window();
    assert!(hi - lo > 1024, "window {lo}..{hi}");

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

/// Each stage's extent is the previous stage's stepped through its pass,
/// from the input to the plan's extent.
#[test]
fn stage_extents_run_from_the_input_to_the_extent() {
    let chain = FilterList::new([
        blur(3.0),
        shadow(12.0, -5.0, 2.0, Color::BLACK),
        Filter::Brightness(1.2),
        blur(6.0),
        shadow(-8.0, 10.0, 1.5, Color::WHITE),
    ])
    .plan(1.0);
    let input = [TexelRect::new(10, 20, 30, 45)];
    let stages = chain.stage_extents(&input);
    assert_eq!(stages.len(), chain.passes().len() + 1);
    assert_eq!(stages[0], input);
    assert_eq!(stages.last(), Some(&chain.extent(&input)));
    for (k, stage) in stages.iter().enumerate().skip(1) {
        let rest = super::chain::Plan::from_passes(chain.passes()[k..].to_vec());
        assert_eq!(rest.extent(stage), chain.extent(&input), "stage {k}");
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

/// Seven doubling diagonal zero-blur shadows on an `8×8` rect produce 128
/// disjoint `8×8` patches, far past `MAX_REGION_RECTS`. Each stage's region
/// is merged down to at most that many disjoint rectangles, not collapsed
/// into the `2040×2040` bounding box, and covers every shadow patch.
#[test]
fn seven_doubling_diagonal_shadows_cluster_without_collapsing() {
    let src = TexelRect::new(0, 0, 8, 8);
    let offsets = [16.0_f32, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0];
    let list = FilterList::new(offsets.into_iter().map(|d| shadow(d, d, 0.0, Color::BLACK)));
    let plan = list.plan(1.0);

    let regions = plan.extent(&[src]);
    assert!(
        regions.len() > 1 && regions.len() <= super::chain::MAX_REGION_RECTS,
        "expected several compact clusters, got {}",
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

    // The total area is a fraction of the dense 2040×2040 bounding box:
    // eight boxes along a diagonal cover about an eighth of it.
    let total_area: u128 = regions
        .iter()
        .map(|r| u128::from(r.x1.abs_diff(r.x0)) * u128::from(r.y1.abs_diff(r.y0)))
        .sum();
    let dense_area = 2040_u128 * 2040_u128;
    assert!(
        total_area * 6 < dense_area,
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

    // Extreme coordinate extents and many disjoint rects never overflow the
    // area arithmetic in `simplify`; past four times `MAX_REGION_RECTS` the
    // region is its bounding box.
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
    assert_eq!(simplified.len(), 1);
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

/// Chaining `blur(1e19).extent(...)` into `blur(1.0).extent(...)`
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

/// `Plan::damage()` on `20,000` disjoint `2×2` rectangles
/// must simplify in `O(n log n)` time (avoiding quadratic `merge_meeting`
/// before `pre_cluster`), cover every input rectangle in `<= 64` pairwise
/// disjoint boxes, and still collapse large duplicate or touching grids
/// cleanly without premature bounding-box bloat.
#[test]
fn damage_simplification_handles_twenty_thousand_rects_in_n_log_n() {
    let plan = FilterList::none().invert(1.0).plan(1.0);

    // 1. 20,000 disjoint 2×2 rectangles laid out on a 200×100 grid with gaps.
    let disjoint: Vec<TexelRect> = (0_i64..20_000)
        .map(|k| {
            let x = (k % 200) * 6;
            let y = (k / 200) * 6;
            TexelRect::new(x, y, x + 2, y + 2)
        })
        .collect();
    let start = std::time::Instant::now();
    let damage = plan.damage(&disjoint);
    let elapsed = start.elapsed();

    assert!(
        !damage.is_empty() && damage.len() <= super::chain::MAX_REGION_RECTS,
        "expected 1..=64 regions, got {}",
        damage.len()
    );
    // Pairwise disjoint and non-empty.
    for (i, a) in damage.iter().enumerate() {
        assert!(!a.is_empty(), "empty region at {i}: {a:?}");
        for b in &damage[i + 1..] {
            let meet = a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
            assert!(!meet, "regions meet: {a:?} and {b:?}");
        }
    }
    // Every input rectangle must be strictly covered by some output region.
    for patch in &disjoint {
        assert!(
            damage.iter().any(|r| r.x0 <= patch.x0
                && r.y0 <= patch.y0
                && r.x1 >= patch.x1
                && r.y1 >= patch.y1),
            "disjoint patch {patch:?} not covered"
        );
    }
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "20,000-rect damage() took {elapsed:?}"
    );

    // 2. 20,000 duplicate rectangles collapse to a single exact rectangle.
    let dupes = vec![TexelRect::new(10, 20, 30, 40); 20_000];
    assert_eq!(plan.damage(&dupes), vec![TexelRect::new(10, 20, 30, 40)]);

    // 3. A 300×300 grid (90,000 touching 2×2 tiles) collapses cleanly to the
    // single exact bounding box `[0..600, 0..600]`.
    let touching: Vec<TexelRect> = (0_i64..300)
        .flat_map(|y| (0_i64..300).map(move |x| TexelRect::new(x * 2, y * 2, x * 2 + 2, y * 2 + 2)))
        .collect();
    assert_eq!(plan.damage(&touching), vec![TexelRect::new(0, 0, 600, 600)]);
}

/// `Plan::run_mirrored_streamed` must always return an `Image` covering the
/// full requested `output` rectangle — never shrunk to `output ∩ bounds` —
/// with texels outside `bounds` transparent `[0.0; 4]`, texels inside
/// `bounds` bit-identical to `run_mirrored_over`, and source sampling strictly
/// confined to `bounds` (zero reads when disjoint).
#[test]
fn run_mirrored_streamed_preserves_output_rect_beyond_bounds() {
    let bounds = TexelRect::new(-5, 2, 12, 11);
    let mut input = super::Image::new(bounds);
    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let alpha = ((x * 29 + y * 13).rem_euclid(239) as f32 + 1.0) / 240.0;
            input.set(
                x,
                y,
                [
                    alpha * 0.25,
                    alpha * ((x - bounds.x0) as f32 / (bounds.x1 - bounds.x0) as f32),
                    alpha * ((y - bounds.y0) as f32 / (bounds.y1 - bounds.y0) as f32),
                    alpha,
                ],
            );
        }
    }

    let plans = [
        ("identity", FilterList::none().plan(1.0)),
        ("unreduced blur", FilterList::new([blur(4.0)]).plan(1.0)),
        ("reduced blur", FilterList::new([blur(18.0)]).plan(1.0)),
        ("mirrored mean", FilterList::new([blur(500.0)]).plan(1.0)),
        (
            "multi-pass",
            FilterList::new([
                Filter::Brightness(0.8),
                blur(5.5),
                shadow(-1.25, 2.5, 3.0, Color::from_rgba(0.2, 0.7, 0.3, 0.6)),
            ])
            .plan(1.0),
        ),
    ];

    let disjoint_outputs = [
        TexelRect::new(20, 2, 30, 11),
        TexelRect::new(-5, 20, 12, 28),
        TexelRect::new(-25, -15, -10, -5),
    ];
    let partial_outputs = [
        TexelRect::new(6, 2, 20, 11),
        TexelRect::new(-10, -2, 4, 8),
        TexelRect::new(-8, 0, 16, 15),
    ];

    let bits = |image: &super::Image| -> Vec<u32> {
        image
            .texels()
            .iter()
            .flatten()
            .map(|c| c.to_bits())
            .collect()
    };

    for (name, plan) in &plans {
        for output in disjoint_outputs {
            let reads = std::cell::Cell::new(0_usize);
            let actual = plan.run_mirrored_streamed(bounds, output, |x, y| {
                reads.set(reads.get() + 1);
                input.at(x, y)
            });
            let expected = plan.run_mirrored_over(&input, bounds, output);
            assert_eq!(actual.rect(), output, "{name} disjoint {output:?} rect");
            assert_eq!(reads.get(), 0, "{name} disjoint {output:?} must not read");
            assert_eq!(bits(&actual), bits(&expected), "{name} disjoint {output:?}");
            assert!(
                actual.texels().iter().all(|&t| t == [0.0; 4]),
                "{name} disjoint {output:?} must be transparent"
            );
        }

        for output in partial_outputs {
            let actual = plan.run_mirrored_streamed(bounds, output, |x, y| {
                assert!(
                    x >= bounds.x0 && x < bounds.x1 && y >= bounds.y0 && y < bounds.y1,
                    "{name} partial {output:?} sampled outside bounds at ({x}, {y})"
                );
                input.at(x, y)
            });
            let expected = plan.run_mirrored_over(&input, bounds, output);
            assert_eq!(actual.rect(), output, "{name} partial {output:?} rect");
            assert_eq!(bits(&actual), bits(&expected), "{name} partial {output:?}");
            for y in output.y0..output.y1 {
                for x in output.x0..output.x1 {
                    if x < bounds.x0 || x >= bounds.x1 || y < bounds.y0 || y >= bounds.y1 {
                        assert_eq!(
                            actual.at(x, y),
                            [0.0; 4],
                            "{name} exterior texel ({x}, {y}) must be transparent"
                        );
                    }
                }
            }
        }
    }
}
