//! The filter executor (`iced_texture_cache::effect`) against `filter_reference`, an independent `f64`
//! implementation written from the Filter Effects texts that shares none
//! of its code: the pointwise functions alone and chained (fused, in
//! `f32`), the kernel's weights, the taps of every axis, and the reduced
//! grids' worst-case error over every possible input.

use filter_reference as reference;
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_core::{Color, Degrees, Vector};
use iced_texture_cache::effect::kernel::{self, Accuracy, Axis};
use iced_texture_cache::effect::{Pass, Plan, Taps};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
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

/// A random pointwise function, in both vocabularies.
fn random_pointwise(rng: &mut Rng, most: f64) -> (Filter, reference::Function) {
    let a = (rng.unit() * most) as f32;
    let r = f64::from(a);
    match rng.below(8) {
        0 => (Filter::Brightness(a), reference::Function::Brightness(r)),
        1 => (Filter::Contrast(a), reference::Function::Contrast(r)),
        2 => (Filter::Grayscale(a), reference::Function::Grayscale(r)),
        3 => {
            let d = ((rng.unit() - 0.5) * 1440.0) as f32;
            (
                Filter::HueRotate(Degrees(d)),
                reference::Function::HueRotate(f64::from(d)),
            )
        }
        4 => (Filter::Invert(a), reference::Function::Invert(r)),
        5 => (Filter::Opacity(a), reference::Function::Opacity(r)),
        6 => (Filter::Saturate(a), reference::Function::Saturate(r)),
        _ => (Filter::Sepia(a), reference::Function::Sepia(r)),
    }
}

/// A random premultiplied texel, with extremes of alpha.
fn random_texel(rng: &mut Rng) -> [f32; 4] {
    let a = match rng.below(5) {
        0 => 1.0,
        1 => 0.0,
        2 => (rng.unit() * 1e-3) as f32,
        _ => rng.unit() as f32,
    };
    let c = |rng: &mut Rng| (rng.unit() as f32) * a;
    [c(rng), c(rng), c(rng), a]
}

fn run_matrix(list: &FilterList, texel: [f32; 4]) -> [f32; 4] {
    Plan::new(list, 1.0)
        .passes()
        .iter()
        .fold(texel, |t, pass| match pass {
            Pass::Matrix(m) => m.apply(t),
            other => panic!("not pointwise: {other:?}"),
        })
}

/// Each pointwise function, alone, in `f32`, against the reference's
/// `f64` step.
#[test]
fn single_functions_match_the_reference() {
    let mut rng = Rng::new(1);
    let mut worst = 0.0_f64;
    for _ in 0..20_000 {
        let (f, r) = random_pointwise(&mut rng, 3.0);
        let texel = random_texel(&mut rng);
        let got = run_matrix(&FilterList::new([f]), texel);
        let want = reference::pointwise(&r, texel.map(f64::from)).unwrap();
        for c in 0..4 {
            worst = worst.max((f64::from(got[c]) - want[c]).abs());
        }
    }
    assert!(worst < 2e-6, "{worst:e}");
}

/// Chains of up to six pointwise functions, fused where exact, in `f32`,
/// against the reference's clamped sequence in `f64`: within a few `f32`
/// roundings magnified by the chain's gains, so every 8-bit result is
/// the reference's rounding except where the reference sits within that
/// distance of a tie.
#[test]
fn chains_match_the_reference() {
    let mut rng = Rng::new(2);
    let mut worst = 0.0_f64;
    let mut off_tie = 0_u32;
    for _ in 0..20_000 {
        let n = 1 + rng.below(6) as usize;
        let (filters, functions): (Vec<Filter>, Vec<reference::Function>) =
            (0..n).map(|_| random_pointwise(&mut rng, 3.0)).unzip();
        let texel = random_texel(&mut rng);
        let got = run_matrix(&FilterList::new(filters), texel);
        let want = reference::pointwise_chain(&functions, texel.map(f64::from));
        for c in 0..4 {
            let diff = (f64::from(got[c]) - want[c]).abs();
            worst = worst.max(diff);
            let exact = want[c] * 255.0;
            let near_tie = (exact - exact.floor() - 0.5).abs() < 255.0 * 2e-4;
            if (f64::from(got[c]) * 255.0).round() != exact.round() && !near_tie {
                off_tie += 1;
            }
        }
    }
    assert!(worst < 2e-4, "{worst:e}");
    assert_eq!(off_tie, 0);
}

/// The production kernel weight (a second difference of `ψ`) equals the
/// reference's piecewise integral, within both computations' `f64`
/// rounding:
///
/// - production: `tent + σ·Δ²g` with `g(x) = φ(x) − x·Φ(−x)`, where
///   `Φ(−x) = ½ − φ·S` carries about two ulps of ½ (2.2e-16) and `x ≤ 3`
///   on that branch, so `g` is within 7e-16 and the second difference,
///   four values of `g` times σ, within `2.8e-15·σ`;
/// - reference: `(a + b·t)·mass − b·σ²·ΔG` on each half of the tent, two
///   terms of size up to `(1 + |t|)·mass` that cancel, each rounded to
///   about two ulps of its size, with `mass ≤ 1`: within `4.4e-16·(1 + |t|)`
///   per half, so `8.9e-16·(1 + |t|)`.
///
/// The tolerance is their sum plus 1e-15 for the final additions.
#[test]
fn kernel_weights_match_the_reference() {
    let mut worst_ratio = 0.0_f64;
    let mut worst = 0.0_f64;
    for sigma in [0.0, 1e-3, 0.05, 0.3, 1.0, 2.5, 7.0, 30.0, 200.0, 5000.0] {
        for k in -400..=400 {
            let t = f64::from(k) * (0.05 + sigma / 40.0) + 0.013;
            let got = kernel::weight(sigma, t);
            let want = reference::kernel_weight(sigma, t);
            let tolerance = 2.8e-15 * sigma + 8.9e-16 * (1.0 + t.abs()) + 1e-15;
            let error = (got - want).abs();
            worst = worst.max(error);
            worst_ratio = worst_ratio.max(error / tolerance);
        }
    }
    assert!(worst_ratio <= 1.0, "{worst:e}, {worst_ratio} of the bound");
}

/// The reference's literal kernel along one axis: the blur's weights, then
/// the offset as a resampling of its own (§13.1.10), as `(offset of input
/// from output, weight)` — the same at every output texel.
fn literal(sigma: f64, shift: f64) -> Vec<(i64, f64)> {
    let blur = reference::axis_weights(sigma, 0.0);
    let moved = reference::axis_weights(0.0, shift);
    let mut out: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
    for &(i, a) in &moved {
        for &(j, b) in &blur {
            *out.entry(i + j).or_insert(0.0) += a * b;
        }
    }
    out.into_iter().collect()
}

/// An axis's effective kernel for output texel `x`: through the halvings'
/// averages, the reduced Gaussian and the B-spline reconstruction, as
/// weights on full-resolution input texels, offsets relative to `x`.
fn effective(axis: &Axis, x: i64) -> Vec<(i64, f64)> {
    let taps = axis.taps();
    let Some((m, reconstruction)) = axis.reconstruction(x) else {
        return (taps.first()..)
            .zip(taps.weights())
            .map(|(i, w)| (i, f64::from(*w)))
            .collect();
    };
    let d = i64::try_from(axis.downscale()).unwrap();
    let pre = prefilter(d);
    let (lo, hi) = axis.window();
    let mut dense = vec![0.0_f64; usize::try_from(hi - lo + 1).unwrap()];
    for (b, r) in (m..).zip(&reconstruction) {
        for (j, w) in (b + taps.first()..).zip(taps.weights()) {
            let weight = f64::from(*r) * f64::from(*w);
            for &(h, v) in &pre {
                dense[usize::try_from(j * d + h - x - lo).unwrap()] += weight * v;
            }
        }
    }
    (lo..).zip(dense).filter(|(_, w)| *w != 0.0).collect()
}

/// The `d` (a power of two) full-resolution texels' weights in one sample
/// of a grid halved `log₂ d` times by `[1, 3, 3, 1]/8`, as `(offset from
/// the sample's first texel, weight)`: the halvings composed.
fn prefilter(d: i64) -> Vec<(i64, f64)> {
    const HALVING: [(i64, f64); 4] = [(-1, 0.125), (0, 0.375), (1, 0.375), (2, 0.125)];
    let mut pre = vec![(0_i64, 1.0_f64)];
    let mut step = 1_i64;
    while step < d {
        let mut next: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
        for &(a, wa) in &HALVING {
            for &(h, wh) in &pre {
                *next.entry(a * step + h).or_insert(0.0) += wa * wh;
            }
        }
        pre = next.into_iter().collect();
        step *= 2;
    }
    pre
}

/// `Σ |a − b|` and `Σ (a − b)` of two sparse kernels.
fn difference(a: &[(i64, f64)], b: &[(i64, f64)]) -> (f64, f64) {
    let mut merged: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
    for &(i, w) in a {
        *merged.entry(i).or_insert(0.0) += w;
    }
    for &(i, w) in b {
        *merged.entry(i).or_insert(0.0) -= w;
    }
    merged
        .values()
        .fold((0.0, 0.0), |(l1, sum), d| (l1 + d.abs(), sum + d))
}

/// The worst error of one axis over every input in `[0, 1]`, in colour
/// units: an output is `Σ wᵢ·inᵢ`, so the worst input puts 1 where the
/// production weight exceeds the reference's and 0 elsewhere —
/// `½(Σ|Δ| + |ΣΔ|)` exactly. Over the axis's phases.
fn axis_error(sigma: f64, shift: f64, level: Accuracy) -> f64 {
    let axis = Axis::new(sigma, shift, level);
    let want = literal(sigma, shift);
    (0..i64::try_from(axis.downscale()).unwrap())
        .map(|p| {
            let (l1, sum) = difference(&effective(&axis, p), &want);
            f64::midpoint(l1, sum.abs())
        })
        .fold(0.0, f64::max)
}

/// The σ values a level's bound is measured at: below its first reduction
/// (truncation only), both sides of it, and across the ratio range
/// `[r, 2r)` at 2, 4, 8 and 32 times reduced. `FILTER_LONG=1` sweeps the
/// range finely (the final gate).
fn sigmas_for(level: Accuracy) -> Vec<f64> {
    let r = level.ratio();
    let long = std::env::var_os("FILTER_LONG").is_some();
    let mut sigmas = vec![0.3, 1.0, r, 2.0 * r - 0.01];
    let fractions: Vec<f64> = if long {
        (0..20).map(|k| f64::from(k) * 0.05).collect()
    } else {
        vec![0.0, 0.5, 0.999]
    };
    for d in [2.0, 4.0, 8.0] {
        for f in &fractions {
            sigmas.push(r * d * 2.0_f64.powf(*f));
        }
    }
    sigmas.push(r * 32.0);
    sigmas
}

/// The reduced grids' accuracy, measured: the worst error of the separable 2D blur over
/// every possible input, against the untruncated `f64` Gaussian, stays
/// within the level's estimate at every σ, reduced grid or not, at any
/// offset. With `Kx`, `Ky` the production axes and `Ex`, `Ey` the
/// reference's (all non-negative, summing to 1), `Σ|KxKy − ExEy| ≤
/// Σ|Kx − Ex| + Σ|Ky − Ey|`, so the 2D worst case is at most the two
/// axes' sum. What is left of the step is for storage rounding and the
/// final rounding's half.
#[test]
fn downscale_bound() {
    for level in [Accuracy::Standard, Accuracy::Fine] {
        let mut worst = (0.0_f64, 0.0, 0.0);
        for sigma in sigmas_for(level) {
            for shift in [0.0, 0.37, 0.5, -3.25] {
                let error = 2.0 * axis_error(sigma, shift, level);
                if error > worst.0 {
                    worst = (error, sigma, shift);
                }
            }
        }
        // CPU arithmetic against the f64 reference: the level's estimate.
        assert!(
            worst.0 <= level.estimate(),
            "{level:?}: {:.5} steps at σ {} shift {}",
            worst.0 * 255.0,
            worst.1,
            worst.2
        );
    }
}

/// Unbounded reduction rests on the error converging as `d` grows at a
/// fixed ratio: measured 8 against 32 times reduced, per level.
#[test]
fn reduction_error_converges_with_depth() {
    for level in [Accuracy::Standard, Accuracy::Fine] {
        let at = |d: f64| 2.0 * axis_error(level.ratio() * d * 1.3, 0.37, level);
        let (e8, e32) = (at(8.0), at(32.0));
        assert!((e8 - e32).abs() * 255.0 < 0.02, "{e8} {e32}");
    }
}

/// The whole chain's variance is the requested blur's (plus the
/// offset's interpolation), at every phase, up to the kernel's truncation:
/// σ is preserved through the halvings, the reduced Gaussian and the
/// reconstruction.
#[test]
fn reduction_preserves_the_requested_variance() {
    let moments = |kernel: &[(i64, f64)]| {
        let sum: f64 = kernel.iter().map(|(_, w)| w).sum();
        let mean: f64 = kernel.iter().map(|&(i, w)| i as f64 * w).sum::<f64>() / sum;
        let var: f64 = kernel
            .iter()
            .map(|&(i, w)| (i as f64 - mean).powi(2) * w)
            .sum::<f64>()
            / sum;
        (mean, var)
    };
    // The kernel stops at `t = truncation` standard deviations; a Gaussian
    // cut there and renormalised keeps `1 − 2tφ(t)/(1 − 2Q(t))` of its
    // variance, so it is short by at most `2tφ(t)` (about 1.4e-4 at 4.5σ),
    // plus 1e-6 for the reduction's own rounding.
    let t = Accuracy::Fine.truncation();
    let cut = 2.0 * t * (-t * t / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    for sigma in [7.0, 30.0, 150.0] {
        for shift in [0.0, 0.37, -3.25] {
            let axis = Axis::new(sigma, shift, Accuracy::Fine);
            let (want_mean, want_var) = moments(&literal(sigma, shift));
            for p in 0..i64::try_from(axis.downscale()).unwrap() {
                let (mean, var) = moments(&effective(&axis, p));
                assert!(
                    (mean - want_mean).abs() < 1e-5,
                    "σ {sigma} shift {shift} p {p}: {mean} vs {want_mean}"
                );
                assert!(
                    ((var - want_var) / want_var).abs() < cut + 1e-6,
                    "σ {sigma} shift {shift} p {p}: {var} vs {want_var}"
                );
            }
        }
    }
}

/// The taps without a reduced grid are the reference's literal kernel,
/// up to the bounded truncation and `f32` rounding.
#[test]
fn unreduced_taps_match_the_literal_kernel() {
    for sigma in [0.0, 0.2, 0.9, 2.0, 5.9] {
        for shift in [0.0, 0.25, -1.5, 7.875] {
            let axis = Axis::new(sigma, shift, Accuracy::Standard);
            assert_eq!(axis.downscale(), 1);
            let (l1, _) = difference(&effective(&axis, 0), &literal(sigma, shift));
            assert!(l1 < 2.0 * 4.66e-4 + 1e-6, "σ {sigma} shift {shift}: {l1:e}");
        }
    }
}

/// The offset folded into the blur's taps is the two passes — the
/// blur's own taps, then the offset's linear interpolation — on random
/// signals, to `f32` rounding of the taps.
#[test]
fn folded_offset_equals_two_passes() {
    let mut rng = Rng::new(9);
    for sigma in [0.0, 0.6, 2.5, 5.0] {
        for shift in [0.25, -1.5, 3.875, 17.0] {
            let folded = Axis::new(sigma, shift, Accuracy::Fine);
            let blur = Axis::new(sigma, 0.0, Accuracy::Fine);
            let signal: Vec<f64> = (0..64).map(|_| rng.unit()).collect();
            let at = |v: &[f64], i: i64| {
                usize::try_from(i)
                    .ok()
                    .and_then(|i| v.get(i))
                    .copied()
                    .unwrap_or(0.0)
            };
            let apply = |taps: &Taps, v: &[f64], x: i64| {
                (taps.first()..)
                    .zip(taps.weights())
                    .map(|(i, w)| f64::from(*w) * at(v, x + i))
                    .sum::<f64>()
            };
            let n = shift.floor() as i64;
            let mu = shift - shift.floor();
            for x in -30..100 {
                let one = apply(folded.taps(), &signal, x);
                let blurred = |y: i64| apply(blur.taps(), &signal, y);
                let two = (1.0 - mu) * blurred(x - n) + mu * blurred(x - n - 1);
                assert!(
                    (one - two).abs() < 1e-6,
                    "σ {sigma} shift {shift} x {x}: {one} vs {two}"
                );
            }
        }
    }
}

/// A shadow's pass on one texel, without blur, against the literal chain.
#[test]
fn unblurred_shadows_compose_like_the_reference() {
    let list = FilterList::new([Filter::DropShadow(DropShadow::new(
        Vector::new(1.0, 1.0),
        Color::from_rgba(0.0, 0.0, 1.0, 0.5),
    ))]);
    let plan = Plan::new(&list, 1.0);
    let Pass::Shadow(pass) = &plan.passes()[0] else {
        panic!("{plan:?}")
    };
    assert_eq!(pass.color(), [0.0, 0.0, 0.5, 0.5]);
    let mut image = reference::Image::new(4, 4);
    image.set(1, 1, [0.5, 0.0, 0.0, 0.5]);
    let out = reference::drop_shadow(&image, 1.0, 1.0, 0.0, [0.0, 0.0, 1.0, 0.5]);
    // The shadow's alpha is the content's (0.5) times the flood's.
    let s = 0.5_f32;
    let shadow_only: [f32; 4] = pass.color().map(|c| c * s);
    assert_eq!(out.at(2, 2), shadow_only.map(f64::from));
}
