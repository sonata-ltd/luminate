//! The Gaussian both backends blur with, as data: taps computed here in
//! `f64`, rounded to `f32` once, and multiplied by the CPU and uploaded to
//! the GPU alike (design note amendment A1, C1–C3).
//!
//! **The texel model.** A texel is the average of the image over its
//! square. For filtering the image is piecewise constant over texel
//! squares; a blur is the continuous convolution of that image with the
//! Gaussian, and each output texel is the result's average over its own
//! square. So, per axis, an input texel whose centre sits `t` texels from
//! where an output texel reads weighs [`weight(σ, t)`](weight) `= ∫
//! tent(u)·G_σ(t − u) du`. At σ = 0 that is the tent: no blur is the
//! identity and a fractional offset is linear interpolation. Nothing jumps
//! as σ leaves 0, so σ needs no floor and no quantisation.
//!
//! **Exact grids.** A small blur runs at full resolution: taps over
//! `|t| ≤ T·σ + 1` ([`Accuracy::truncation`]), renormalised (the tails hold
//! `2·(1 − Φ(T))` of the mass per axis). A drop shadow's offset follows the
//! blur, as §13.1.10 orders it, folded into the same taps (C3).
//!
//! **Reduced grids** (C2). A larger blur runs on a grid reduced `d = 2ᵏ`
//! times, chosen so that the reduced σ stays near the level's ratio
//! ([`Accuracy::ratio`]) whatever σ is:
//!
//! 1. `k` separable `[1, 3, 3, 1]/8` halvings ([`HALVING`]): reduced sample
//!    `j` sits at full-resolution position `j·d + (d − 1)/2`, its prefilter
//!    has variance `(d² − 1)/4`;
//! 2. one shared, integer-centred Gaussian on the reduced grid;
//! 3. a cubic B-spline back to full resolution, its four weights computed
//!    from each output's reduced position ([`Axis::reconstruction`]) — the
//!    offset enters here. A cubic B-spline's moments up to order 3 are the
//!    same at every phase (variance exactly 1/3), so no phase blurs more
//!    than another.
//!
//! The reduced σ balances every added blur so the whole chain's variance is
//! the requested one: `d²·(σ_r² + 1/6 + 1/3) + (d² − 1)/4 = σ² + 1/6 +
//! μ(1 − μ)` (μ the offset's fraction). The result is an approximation with
//! a bound per accuracy level, measured exactly over every input; it is not
//! exact at any σ.
//!
//! **Any σ.** Memory and work stay bounded: `d` grows with σ, so the
//! reduced taps stay within the level's count; halvings cost the input
//! once plus a constant per level. Past `2⁶²` halvings stop (i64 block
//! arithmetic); the reduced σ then grows, but no two texels of the i64
//! coordinate space are more than `2⁶⁴/d + 8` reduced samples apart, so the
//! table ends there, unnormalised: nothing it cuts can be read. Mass is
//! conserved and nothing is renormalised away: an extreme blur spreads and
//! attenuates content, it does not make it uniform.

/// One halving's weights, per axis: reduced sample `j` is `Σᵢ
/// HALVING[i]·texel[2j − 1 + i]` along each axis.
pub const HALVING: [f32; 4] = [0.125, 0.375, 0.375, 0.125];

/// The most halvings an axis makes (i64 block arithmetic).
pub const MAX_HALVINGS: u32 = 62;

/// Below this σ (texels) weights come from the second difference of `ψ`,
/// accurate to `3e-15·σ` absolutely; from it, the moment series, accurate
/// relatively.
const SERIES_FROM: f64 = 1000.0;

/// How exactly a blur runs, and so what it costs (C2).
///
/// Each level reduces the grid only while the reduced σ stays at least
/// [`ratio`](Self::ratio) texels and truncates at
/// [`truncation`](Self::truncation)·σ. [`bound`](Self::bound) is its worst
/// error over every possible input, for the separable 2D blur, measured
/// exactly (the `downscale_bound` test, which fails if it is exceeded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Accuracy {
    /// Ratio 3, truncation 3.5: the cheapest.
    Standard,
    /// Ratio 4, truncation 4.5.
    Fine,
    /// Ratio 6, truncation 5.5.
    Finer,
    /// Ratio 12, truncation 6.5.
    Finest,
    /// No reduction, truncation 7: within rounding of the Gaussian.
    Exact,
}

impl Accuracy {
    /// Every level, cheapest first.
    pub const ALL: [Self; 5] = [
        Self::Standard,
        Self::Fine,
        Self::Finer,
        Self::Finest,
        Self::Exact,
    ];

    /// The least reduced σ, in reduced texels: the grid is reduced `d`
    /// times only where `σ/d` stays at least this. `∞` for
    /// [`Exact`](Self::Exact).
    #[must_use]
    pub fn ratio(self) -> f64 {
        match self {
            Self::Standard => 3.0,
            Self::Fine => 4.0,
            Self::Finer => 6.0,
            Self::Finest => 12.0,
            Self::Exact => f64::INFINITY,
        }
    }

    /// Where taps end, in standard deviations.
    #[must_use]
    pub fn truncation(self) -> f64 {
        match self {
            Self::Standard => 3.5,
            Self::Fine => 4.5,
            Self::Finer => 5.5,
            Self::Finest => 6.5,
            Self::Exact => 7.0,
        }
    }

    /// The worst error of the 2D blur over every input, in colour units
    /// (an 8-bit step is 1/255): the measured worst case times 1.25. The
    /// measurements (`tests/filter_reference.rs`, `downscale_bound`, over
    /// σ on both sides of every reduction and offsets 0, 0.37, 0.5, −3.25):
    /// 0.233, 0.096, 0.028 and 0.0035 steps on the prototype; every level
    /// includes the taps' rounding to `f32` (at most `2⁻²⁴` of the mass per
    /// axis), which is all the exact level's is beside its truncation tail,
    /// `2·2·(1 − Φ(7))`: `1.5e-7`.
    #[must_use]
    pub fn bound(self) -> f64 {
        match self {
            Self::Standard => 0.30 / 255.0,
            Self::Fine => 0.12 / 255.0,
            Self::Finer => 0.035 / 255.0,
            Self::Finest => 0.0045 / 255.0,
            Self::Exact => 1.5e-7,
        }
    }
}

/// How many times a blur of standard deviation `sigma` texels at `level`
/// halves its grid: `⌊log₂(σ/ratio)⌋`, at least 0, at most
/// [`MAX_HALVINGS`].
#[must_use]
pub fn halvings_for(sigma: f64, level: Accuracy) -> u32 {
    let k = (sigma / level.ratio()).log2().floor();
    if k.is_nan() || k < 1.0 {
        return 0;
    }
    k.min(f64::from(MAX_HALVINGS)) as u32
}

/// The full-resolution texels reduced sample `j` of a `downscale`-times
/// reduced grid averages, as `(offset from j·downscale, weight)`: the
/// halvings composed. Its weights sum to 1, its mean is `(d − 1)/2` and
/// its variance `(d² − 1)/4`. It has `3d − 2` entries, so its memory
/// grows with `downscale`: for analysis and tests of small reductions; the
/// backends halve level by level and never make it.
#[must_use]
pub fn prefilter(downscale: u32) -> Vec<(i64, f64)> {
    let mut taps: Vec<(i64, f64)> = vec![(0, 1.0)];
    let mut step: i64 = 1;
    while step < i64::from(downscale) {
        let mut next: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
        for (i, h) in [-1_i64, 0, 1, 2].into_iter().zip(HALVING) {
            for &(offset, w) in &taps {
                *next.entry(i * step + offset).or_insert(0.0) += f64::from(h) * w;
            }
        }
        taps = next.into_iter().collect();
        step *= 2;
    }
    taps
}

/// The weight of an input texel whose centre sits `t` texels from where
/// an output texel reads, under a Gaussian of standard deviation `sigma`
/// texels: see the [module](self).
///
/// Below σ = 1000: `∫ tent(u)·G_σ(t − u) du` is the second difference
/// `σ·Δ²ψ(t/σ)` of `ψ(z) = z·Φ(z) + φ(z)`; split as `ψ(z) = max(z, 0) +
/// ψ(−|z|)`, the first part's second difference is the tent exactly:
/// `weight = tent(t) + σ·Δ²ψ(−|·|)`, within about `3e-15·σ` absolutely.
/// From σ = 1000, where that cancels: the moment series `G(t)·Σₖ
/// m₂ₖ·He₂ₖ(t/σ)/((2k)!·σ²ᵏ)` with the tent's moments `m₂ₖ =
/// 2/((2k + 1)(2k + 2))`, to k = 3 (relative error below 1e-18).
#[must_use]
pub fn weight(sigma: f64, t: f64) -> f64 {
    let tent = (1.0 - t.abs()).max(0.0);
    if sigma <= 0.0 {
        return tent;
    }
    if sigma < SERIES_FROM {
        let g = |z: f64| tail_psi(z.abs());
        return tent + sigma * (g((t + 1.0) / sigma) - 2.0 * g(t / sigma) + g((t - 1.0) / sigma));
    }
    let z = t / sigma;
    let z2 = z * z;
    let he2 = z2 - 1.0;
    let he4 = z2 * z2 - 6.0 * z2 + 3.0;
    let he6 = z2 * z2 * z2 - 15.0 * z2 * z2 + 45.0 * z2 - 15.0;
    let s2 = 1.0 / (sigma * sigma);
    // m₂/2! = 1/12, m₄/4! = 1/360, m₆/6! = 1/20160.
    let series = 1.0 + s2 * (he2 / 12.0 + s2 * (he4 / 360.0 + s2 * he6 / 20160.0));
    density(z) / sigma * series
}

/// `ψ(−x) = φ(x) − x·Φ(−x)` for `x ≥ 0`.
fn tail_psi(x: f64) -> f64 {
    if x > 38.0 {
        // φ(38) underflows past 1e-300.
        return 0.0;
    }
    density(x) - x * lower_tail(x)
}

/// The standard normal density.
fn density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// `Φ(−x)` for `x ≥ 0`: Marsaglia's series `½ − φ(x)·Σ x^(2n+1)/(2n+1)!!`
/// below 3, where it converges quickly without cancellation in the sum;
/// beyond, the Mills ratio's continued fraction `Φ(−x) = φ(x)/(x + 1/(x +
/// 2/(x + 3/(x + …))))`, for relative accuracy in the tail.
fn lower_tail(x: f64) -> f64 {
    if x < 3.0 {
        let mut term = x;
        let mut sum = x;
        let mut n = 1.0;
        while term > 1e-17 * sum {
            term *= x * x / (2.0 * n + 1.0);
            sum += term;
            n += 1.0;
        }
        return 0.5 - density(x) * sum;
    }
    // Evaluated backwards: 60 levels are past convergence from x = 3.
    let mut fraction = x;
    for k in (1..=60).rev() {
        fraction = x + f64::from(k) / fraction;
    }
    density(x) / fraction
}

/// Taps over consecutive integers from `first`: trimmed of exact zeros at
/// both ends, normalised when `normalise`, rounded to `f32`.
fn taps_from(first: i64, mut weights: Vec<f64>, normalise: bool) -> Taps {
    let lead = weights.iter().take_while(|w| **w == 0.0).count();
    weights.drain(..lead);
    while weights.last() == Some(&0.0) {
        weights.pop();
    }
    let sum: f64 = if normalise { weights.iter().sum() } else { 1.0 };
    Taps {
        first: first.saturating_add(i64::try_from(lead).unwrap_or(i64::MAX)),
        weights: weights.iter().map(|w| (w / sum) as f32).collect(),
    }
}

/// Consecutive weights from `first`.
#[derive(Debug, Clone, PartialEq)]
pub struct Taps {
    first: i64,
    weights: Vec<f32>,
}

impl Taps {
    /// The first sample read, relative to the output texel (unreduced) or
    /// to the reduced sample being formed (reduced).
    #[must_use]
    pub fn first(&self) -> i64 {
        self.first
    }

    /// The weights, from [`first`](Self::first) on.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

/// One axis of a separable Gaussian, with its offset.
///
/// Unreduced ([`halvings`](Self::halvings) 0): output texel `x` is
/// `Σᵢ taps[i]·in[x + first + i]`. Reduced: the input is halved `k` times
/// ([`HALVING`]); the reduced Gaussian forms
/// `B[m] = Σᵢ taps[i]·D[m + first + i]` on the reduced samples `D`; output
/// texel `x` is `Σᵢ wᵢ·B[mₓ + i]` with `(mₓ, w) =`
/// [`reconstruction(x)`](Self::reconstruction).
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    halvings: u32,
    shift: f64,
    taps: Taps,
    sigma: f64,
    accuracy: Accuracy,
}

impl Axis {
    /// The blur along one axis at `level`: standard deviation `sigma`
    /// texels, the result moved by `shift` texels after it (a drop
    /// shadow's offset; 0 for a blur).
    ///
    /// Every level but [`Accuracy::Exact`] makes a bounded number of taps
    /// whatever σ is. The exact level makes [`exact_work`](Self::exact_work)
    /// of them: a plan checks that against its work bound first and never
    /// asks for more.
    ///
    /// # Panics
    ///
    /// At [`Accuracy::Exact`], if [`exact_work`](Self::exact_work) is past
    /// what memory can hold (about `14σ` taps).
    #[must_use]
    pub fn new(sigma: f64, shift: f64, level: Accuracy) -> Self {
        let sigma = if sigma > 0.0 && sigma.is_finite() {
            sigma
        } else {
            0.0
        };
        let shift = if shift.is_finite() { shift } else { 0.0 };
        let halvings = halvings_for(sigma, level);
        if halvings == 0 {
            return Self {
                halvings,
                shift,
                taps: literal(sigma, shift, level.truncation()),
                sigma,
                accuracy: level,
            };
        }
        let d = (1_u64 << halvings) as f64;
        let fraction = shift - shift.floor();
        let variance = sigma * sigma + 1.0 / 6.0 + fraction * (1.0 - fraction);
        let prefiltered = (d * d - 1.0) / 4.0;
        let reduced = ((variance - prefiltered) / (d * d) - 1.0 / 6.0 - 1.0 / 3.0)
            .max(0.0)
            .sqrt();
        let mut reach = (level.truncation() * reduced + 1.0).ceil();
        // Past 2⁶² halvings: no two i64 positions are further apart than
        // this many reduced samples, so taps beyond are never read.
        let span = (2.0_f64.powi(64) / d).ceil() + 8.0;
        let normalise = reach <= span;
        reach = reach.min(span);
        let r = reach as i64;
        let weights = (-r..=r).map(|k| weight(reduced, k as f64)).collect();
        Self {
            halvings,
            shift,
            taps: taps_from(-r, weights, normalise),
            sigma,
            accuracy: level,
        }
    }

    /// The [`work`](Self::work) of `Axis::new(sigma, shift,
    /// Accuracy::Exact)`, known from σ alone, without making its taps (a
    /// huge σ would ask for more than memory holds): `2·⌊7σ + 1⌋ + 1`
    /// taps, one more when the shift has a fraction. An upper bound, equal
    /// wherever no end weight is exactly zero (from σ about 0.03 on;
    /// `the_exact_work_is_known_before_the_taps_are_made` checks it around
    /// the exact work ceiling).
    #[must_use]
    pub fn exact_work(sigma: f64, shift: f64) -> u128 {
        let sigma = if sigma > 0.0 && sigma.is_finite() {
            sigma
        } else {
            0.0
        };
        let shift = if shift.is_finite() { shift } else { 0.0 };
        // `as` saturates: a σ past u128 counts as u128::MAX taps.
        let reach = (Accuracy::Exact.truncation() * sigma + 1.0).floor() as u128;
        let fraction = u128::from(shift - shift.floor() != 0.0);
        reach.saturating_mul(2).saturating_add(1 + fraction)
    }

    /// The standard deviation, texels.
    #[must_use]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// The axis offset in texels (a drop shadow's shift; `0.0` for a blur).
    #[must_use]
    pub fn shift(&self) -> f64 {
        self.shift
    }

    /// Whether, over a mirrored box `n` texels long (mirror edges extend
    /// it periodically, period `2n`), the blur is its box mean within the
    /// level's tolerance: the periodic blur's deviation from the mean is at
    /// most `Σ_{k≥1} e^{−2π²σ²k²/(2n)²} ≤ q/(1 − q)`, `q = e^{−π²σ²/(2n²)}`
    /// (each Fourier mode of the period attenuated by the Gaussian's
    /// transfer, the tent's and any finite shift's transfer having modulus
    /// at most 1 while leaving the constant mean unchanged), and this takes
    /// the mean only where that is within a quarter of the level's 2D
    /// bound. Both backends decide by this, so they take the same path.
    #[must_use]
    pub fn mirrored_mean(&self, n: u64) -> bool {
        if n == 0 || self.sigma <= 0.0 {
            return false;
        }
        let n = n as f64;
        let q = (-(std::f64::consts::PI.powi(2)) * self.sigma * self.sigma / (2.0 * n * n)).exp();
        q < 1.0 && q / (1.0 - q) <= self.accuracy.bound() / 4.0
    }

    /// An upper bound on the box lengths `n` for which
    /// [`mirrored_mean`](Self::mirrored_mean) holds (it holds for every
    /// shorter box and none longer: `q` grows with `n`); `None` when it
    /// holds for none. The mean's sum has `n` terms, so this bounds its
    /// rounding (D1): from `q/(1 − q) ≤ b/4`, `n ≤ πσ/√(2·ln(1 + 4/b))`,
    /// plus one for the `f64` evaluation.
    #[must_use]
    pub fn mirrored_mean_limit(&self) -> Option<u64> {
        if self.sigma <= 0.0 {
            return None;
        }
        let b = self.accuracy.bound();
        let n = std::f64::consts::PI * self.sigma / (2.0 * (1.0 + 4.0 / b).ln()).sqrt();
        if n < 1.0 && !self.mirrored_mean(1) {
            return None;
        }
        Some(if n >= u64::MAX as f64 {
            u64::MAX
        } else {
            n.floor() as u64 + 1
        })
    }

    /// How many times the grid is halved (0: not at all).
    #[must_use]
    pub fn halvings(&self) -> u32 {
        self.halvings
    }

    /// The reduction, `2^halvings`.
    #[must_use]
    pub fn downscale(&self) -> u64 {
        1 << self.halvings
    }

    /// The taps: over full-resolution texels relative to the output when
    /// unreduced, over reduced samples relative to the one formed when
    /// reduced.
    #[must_use]
    pub fn taps(&self) -> &Taps {
        &self.taps
    }

    /// For a reduced axis, the four blurred reduced samples output texel
    /// `x` reads and their cubic B-spline weights: `x`'s read point `x −
    /// shift`, in reduced samples (centred at `m·d + (d − 1)/2`), is `u`;
    /// with `m₀ = ⌊u⌋` and `f = u − m₀` the samples are `m₀ − 1 … m₀ + 2`
    /// weighted `(1 − f)³/6`, `(3f³ − 6f² + 4)/6`, `(−3f³ + 3f² + 3f +
    /// 1)/6`, `f³/6`. `None` when unreduced.
    #[must_use]
    pub fn reconstruction(&self, x: i64) -> Option<(i64, [f32; 4])> {
        if self.halvings == 0 {
            return None;
        }
        let d = 1_i64 << self.halvings;
        let (block, phase) = (x.div_euclid(d), x.rem_euclid(d));
        let df = d as f64;
        let q = (phase as f64 - self.shift - (df - 1.0) / 2.0) / df;
        let whole = q.floor();
        let f = q - whole;
        let m0 = block.saturating_add(whole as i64);
        let weights = [
            (1.0 - f).powi(3) / 6.0,
            (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0,
            (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0,
            f * f * f / 6.0,
        ];
        Some((m0.saturating_sub(1), weights.map(|w| w as f32)))
    }

    /// The input texels an output texel can read, relative to it,
    /// inclusive and conservative: through the reduction's averages and the
    /// reconstruction too. Saturated at the i64 range.
    #[must_use]
    pub fn window(&self) -> (i64, i64) {
        let count = i64::try_from(self.taps.weights.len()).unwrap_or(i64::MAX);
        if self.halvings == 0 {
            let first = self.taps.first;
            return (first, first.saturating_add(count - 1));
        }
        let d = (1_u64 << self.halvings) as f64;
        // Reduced samples m₀ − 1 − R … m₀ + 2 + R, m₀ within a sample of
        // the read point; each spans −(d − 1) … 2(d − 1) about j·d.
        let reach = self.taps.first.unsigned_abs() as f64 + 3.0;
        let centre = -self.shift - (d - 1.0) / 2.0;
        let saturate = |v: f64| {
            if v <= i64::MIN as f64 {
                i64::MIN
            } else if v >= i64::MAX as f64 {
                i64::MAX
            } else {
                v as i64
            }
        };
        (
            saturate((centre - reach * d - (d - 1.0)).floor()),
            saturate((centre + reach * d + 2.0 * (d - 1.0)).ceil()),
        )
    }

    /// How many multiplications an output texel costs on this axis (the
    /// halvings' share aside): the plan's measure of work.
    #[must_use]
    pub fn work(&self) -> usize {
        self.taps.weights.len() + if self.halvings == 0 { 0 } else { 4 }
    }

    /// Whether the axis copies its input unchanged.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.halvings == 0 && self.taps.first == 0 && self.taps.weights == [1.0]
    }
}

/// The unreduced taps of §13.1.10's chain: the blur's weights, truncated
/// at `truncation·σ + 1` and renormalised, then moved by `shift` texels
/// with the tent, folded: for `shift = n + μ`, input `i` (relative to the
/// output) weighs `(1 − μ)·b(i + n) + μ·b(i + n + 1)` — the two passes'
/// composition (C3).
fn literal(sigma: f64, shift: f64, truncation: f64) -> Taps {
    let reach = (truncation * sigma + 1.0).floor() as i64;
    let blur: Vec<f64> = (-reach..=reach).map(|t| weight(sigma, t as f64)).collect();
    let sum: f64 = blur.iter().sum();
    // b(t) for t = index − reach, 0 outside.
    let at = |index: usize| blur.get(index).map_or(0.0, |w| w / sum);
    let whole = shift.floor();
    let fraction = shift - whole;
    let n = whole as i64;
    // Weight k is input i = first + k, so i + n = k − reach − 1.
    let first = (-reach).saturating_sub(n).saturating_sub(1);
    let weights = (0..=blur.len())
        .map(|k| {
            let before = k.checked_sub(1).map_or(0.0, at);
            (1.0 - fraction) * before + fraction * at(k)
        })
        .collect();
    taps_from(first, weights, false)
}
