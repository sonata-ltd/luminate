//! A [`FilterList`] resolved for one texel grid: the [`Pass`]es both
//! backends run, and the regions they draw, read and damage.
//!
//! A run of pointwise functions becomes one [`MatrixPass`] (fused where
//! exact, [`super::matrix`]); each `blur()` a [`GaussianPass`]; each
//! `drop-shadow()` a [`ShadowPass`]. Identity functions are dropped — an
//! identity's clamp is an identity on in-range input, so that is exact.
//! Blurs are never merged (`blur(a) blur(b)` is `blur(√(a² + b²))` only
//! for the continuous Gaussian, not for the texel kernel), and nothing
//! fuses across a blur or a shadow.
//!
//! Regions are half-open [`TexelRect`]s in the grid the plan runs on, and
//! unions of them: a shadow far from its content draws two separate
//! areas, and reads two.

use iced_core::Rectangle;

use super::kernel::{Accuracy, Axis};
use super::matrix::ColorMatrix;
pub use super::matrix::MatrixPass;
use super::{Filter, FilterList};

/// The most disjoint rectangles a region keeps apart before spatially
/// closest pairs are clustered together (conservatively larger).
pub(crate) const MAX_REGION_RECTS: usize = 64;

/// Maximum rectangle count before [`simplify`] runs an O(n log n) spatial
/// pre-clustering pass ahead of exact least-added-area greedy merging.
const GREEDY_CLUSTER_THRESHOLD: usize = 256;

/// A half-open rectangle of texels: columns `x0..x1`, rows `y0..y1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelRect {
    /// The first column.
    pub x0: i64,
    /// The first row.
    pub y0: i64,
    /// One past the last column.
    pub x1: i64,
    /// One past the last row.
    pub y1: i64,
}

impl TexelRect {
    /// The rectangle `x0..x1` by `y0..y1`.
    #[must_use]
    pub const fn new(x0: i64, y0: i64, x1: i64, y1: i64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Whether it holds no texel.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }
}

/// One pass of a [`Plan`].
#[derive(Debug, Clone, PartialEq)]
pub enum Pass {
    /// Pointwise colour matrices.
    Matrix(MatrixPass),
    /// A Gaussian blur.
    Blur(GaussianPass),
    /// A drop shadow.
    Shadow(ShadowPass),
}

/// A separable Gaussian on all four premultiplied channels, with
/// transparent black outside the input (`edgeMode="none"`).
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianPass {
    x: Axis,
    y: Axis,
    accuracy: Accuracy,
}

impl GaussianPass {
    /// The accuracy level the plan chose for it.
    #[must_use]
    pub fn accuracy(&self) -> Accuracy {
        self.accuracy
    }

    /// The horizontal axis.
    #[must_use]
    pub fn x(&self) -> &Axis {
        &self.x
    }

    /// The vertical axis.
    #[must_use]
    pub fn y(&self) -> &Axis {
        &self.y
    }
}

/// A drop shadow: the input's alpha blurred and moved by the axes, `ŝ`,
/// then `out = in + color·ŝ·(1 − in.a)` with `color` premultiplied.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowPass {
    x: Axis,
    y: Axis,
    color: [f32; 4],
    accuracy: Accuracy,
}

impl ShadowPass {
    /// The accuracy level the plan chose for its blur.
    #[must_use]
    pub fn accuracy(&self) -> Accuracy {
        self.accuracy
    }

    /// The horizontal axis: blur and offset.
    #[must_use]
    pub fn x(&self) -> &Axis {
        &self.x
    }

    /// The vertical axis: blur and offset.
    #[must_use]
    pub fn y(&self) -> &Axis {
        &self.y
    }

    /// The shadow's colour, premultiplied.
    #[must_use]
    pub fn color(&self) -> [f32; 4] {
        self.color
    }
}

/// Storage precision of the intermediate buffers between filter passes.
///
/// Filter arithmetic runs in `f32` on both backends, while the intermediate
/// surfaces between passes are stored at different precisions:
///
/// - [`Float32`](Self::Float32): `f32` intermediates, used by the software CPU
///   executor ([`Plan::run`], [`Plan::run_mirrored`], and `tiny-skia`).
/// - [`Float16`](Self::Float16): IEEE-754 binary16 intermediates
///   (`Rgba16Float` for four-channel passes and `R16Float` for drop-shadow
///   alpha blurs), used by the `wgpu` backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IntermediatePrecision {
    /// 32-bit IEEE-754 floating-point intermediates (CPU executor).
    Float32,
    /// 16-bit IEEE-754 floating-point intermediates (`Rgba16Float` / `R16Float`
    /// GPU pipeline).
    Float16,
}

/// The passes of a [`FilterList`] on one texel grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    passes: Vec<Pass>,
    error_bound: f64,
    error_bound_f16: f64,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            passes: Vec::new(),
            error_bound: forward_bound(&[], &[], IntermediatePrecision::Float32),
            error_bound_f16: forward_bound(&[], &[], IntermediatePrecision::Float16),
        }
    }
}

/// The total error the plan aims to keep within, before the final
/// rounding: half an 8-bit step, leaving the other half for that rounding.
pub const ERROR_BUDGET: f64 = 0.5 / 255.0;

/// The default real-time cap on multiplications per output texel and axis
/// used by [`FilterList::plan`]: prevents ordinary UI vibrancy chains
/// (such as `blur(20px) contrast(3) saturate(2)`) from escalating into
/// multi-hundred or multi-thousand full-resolution tap kernels.
pub const DEFAULT_MAX_WORK: usize = 129;

/// The most multiplications per output texel and axis the exact level may
/// take when explicitly opted into via [`FilterList::plan_exact`].
pub(crate) const MAX_EXACT_WORK: usize = 2049;

/// A pass before its blurs are planned.
enum Spec {
    /// The fused stages, and the most the `f64` rounding of their fusion
    /// can move a value.
    Matrix(Vec<ColorMatrix>, f64),
    Blur(f64),
    Shadow {
        sigma: f64,
        dx: f64,
        dy: f64,
        color: [f32; 4],
    },
}

/// How much a premultiplied colour-matrix pass of stage gain product `g`
/// can magnify an input error (C5): unpremultiplying introduces at most
/// `2e/a'`, the RGB matrix stages magnify that by `g`, premultiplying
/// scales back by `a'`, and alpha's own error contributes at most `e`
/// (`(2g + 1)·e`, and at most `3g·e` when `g < 1` because alpha scales by
/// at most `g`).
fn premul_matrix_gain(stage_gain_product: f64) -> f64 {
    (2.0 * stage_gain_product + 1.0).min(3.0 * stage_gain_product)
}

impl Spec {
    /// How much the pass can magnify an error in its input (C5): a matrix
    /// pass `min(2·Π + 1, 3·Π)` of its stages' gains (unpremultiply, the
    /// stages, premultiply), a blur 1, a shadow [`SHADOW_GAIN`]. For
    /// choosing the blurs' levels; the bound itself is propagated pass by
    /// pass ([`Plan::error_bound`]).
    fn gain(&self) -> f64 {
        match self {
            Self::Matrix(stages, _) => {
                premul_matrix_gain(stages.iter().map(ColorMatrix::gain).product::<f64>())
            }
            Self::Blur(_) => 1.0,
            Self::Shadow { .. } => SHADOW_GAIN,
        }
    }
}

/// `f32`'s unit roundoff.
const UNIT: f64 = 1.0 / 16_777_216.0;

/// IEEE-754 binary16 (`f16`) unit roundoff (`2⁻¹¹`).
const UNIT_F16: f64 = 1.0 / 2048.0;

/// Smallest normal IEEE-754 binary16 value (`2⁻¹⁴`): bounds subnormal
/// quantisation and hardware flush-to-zero when writing `Rgba16Float` /
/// `R16Float` intermediates.
const SUBNORMAL_F16: f64 = 1.0 / 16_384.0;

/// Extra rounding allowance for the analytic `f32` cubic B-spline weights
/// evaluated in WGSL (`reconstruct_info`) relative to the `f64`-computed CPU
/// weights.
const WGSL_RECONSTRUCT_WEIGHT_ERROR: f64 = 16.0 * UNIT;

/// Conservative upper bound on the sequential loop length of `fs_line`
/// (mirrored box mean) on a GPU texture; boxes past the device texture limit
/// fall back to the CPU pairwise executor (`through_executor`).
const GPU_MAX_LINE_TERMS: u64 = 65_536;

/// `f64`'s.
const UNIT64: f64 = 1.0 / 9_007_199_254_740_992.0;

/// The smallest normal `f32`: a GPU may flush a product or sum below it to
/// 0, moving it by less than this.
const FLUSH: f64 = 1.175_494_350_822_287_5e-38;

/// How far the input of a filter decoded from 8-bit bytes is from `byte /
/// 255`: the division (correctly rounded on the CPU; WGSL's within 2.5 ULP
/// in the sRGB path), then the corner cut's product.
const DECODE: f64 = 6.0 * UNIT;

/// The most four cubic B-spline weights rounded to `f32` sum to (D1;
/// `reconstruction_weights_sum_within_their_mass` measures it).
pub(crate) const RECONSTRUCTION_MASS: f64 = 1.0 + 2.0 * UNIT;

/// How much a drop shadow can magnify an error in its input (D1, the class
/// audit of C5): `out = in + c·s·(1 − a)` moves by `|Δin|·(1 + c·s) +
/// c·(1 − a)·|Δs|`, up to 3 errors' worth with `c, s ≤ 1`, `a ≥ 0` (C5 said 2;
/// `a_shadow_magnifies_its_input_error_three_times` measures 2.97).
pub(crate) const SHADOW_GAIN: f64 = 3.0;

/// `γ_k = k·u/(1 − k·u)`: the relative error bound of `k` roundings.
fn gamma(unit: f64, k: u32) -> f64 {
    let k = f64::from(k) * unit;
    if k >= 1.0 {
        return f64::INFINITY;
    }
    k / (1.0 - k)
}

/// Additional quantisation error introduced when storing a value of magnitude
/// at most `magnitude` into an intermediate buffer of `precision`.
fn store_error(precision: IntermediatePrecision, magnitude: f64) -> f64 {
    match precision {
        IntermediatePrecision::Float32 => 0.0,
        IntermediatePrecision::Float16 => UNIT_F16 * magnitude + SUBNORMAL_F16,
    }
}

/// An error bound and a magnitude bound, colour units, through one
/// weighted sum of `n` terms of total weight `mass` (D1): the input's
/// error carried (`mass·e`), the products' and additions' rounding
/// (`γ_{⌈log₂ n⌉+1}` for CPU pairwise sums, `γ_n` for WGSL sequential loops),
/// the weights' own rounding to `f32` once more when `rounded` (the levels'
/// bounds already hold it: counted twice, conservatively), a flush to zero of
/// each product and partial sum, and — under [`IntermediatePrecision::Float16`]
/// — the `Rgba16Float` / `R16Float` intermediate write at the end of the stage.
fn sum_stage(
    (e, m): (f64, f64),
    n: u64,
    mass: f64,
    rounded: bool,
    precision: IntermediatePrecision,
    extra_weight_error: f64,
    clamped: bool,
) -> (f64, f64) {
    let k = match precision {
        IntermediatePrecision::Float32 => super::run::Pairwise::depth(n) + 1,
        IntermediatePrecision::Float16 => u32::try_from(n.max(1)).unwrap_or(u32::MAX),
    };
    let weights = if rounded { UNIT } else { 0.0 } + extra_weight_error;
    let e_sum = mass * e + (gamma(UNIT, k) + weights) * mass * (m + e) + 2.0 * n as f64 * FLUSH;
    let m_sum = mass * m;
    match precision {
        IntermediatePrecision::Float32 => (e_sum, m_sum),
        IntermediatePrecision::Float16 => {
            let store_mag = if clamped { 1.0 } else { m_sum + e_sum };
            (
                e_sum + store_error(precision, store_mag),
                if clamped { 1.0 } else { m_sum },
            )
        }
    }
}

/// Error and magnitude through one axis of a blur, every path it may take:
/// the taps (unreduced), or the halvings (exact weights, mass 1), the
/// reduced taps and the B-spline; and, for a backdrop filter, the mirrored
/// box's mean over at most [`Axis::mirrored_mean_limit`] terms. Under
/// [`IntermediatePrecision::Float16`], every halving, tap, reconstruction and
/// line-mean pass writes to an `Rgba16Float` / `R16Float` intermediate.
pub(crate) fn axis_error(
    axis: &Axis,
    input: (f64, f64),
    precision: IntermediatePrecision,
    clamped: bool,
) -> (f64, f64) {
    let taps = axis.taps().weights();
    let mass: f64 = taps.iter().map(|w| f64::from(w.abs())).sum();
    let n = taps.len() as u64;
    let mut path = input;
    if axis.halvings() > 0 {
        for _ in 0..axis.halvings() {
            path = sum_stage(path, 4, 1.0, false, precision, 0.0, false);
        }
        path = sum_stage(path, n, mass, true, precision, 0.0, false);
        let reconstruct_extra = match precision {
            IntermediatePrecision::Float32 => 0.0,
            IntermediatePrecision::Float16 => WGSL_RECONSTRUCT_WEIGHT_ERROR,
        };
        path = sum_stage(
            path,
            4,
            RECONSTRUCTION_MASS,
            true,
            precision,
            reconstruct_extra,
            clamped,
        );
    } else {
        path = sum_stage(path, n, mass, true, precision, 0.0, clamped);
    }
    if let Some(limit) = axis.mirrored_mean_limit() {
        let terms = match precision {
            IntermediatePrecision::Float32 => limit,
            IntermediatePrecision::Float16 => limit.min(GPU_MAX_LINE_TERMS),
        };
        // Weights `f32(1/n)`, n of them: mass within 1 + u.
        let mean = sum_stage(input, terms, 1.0 + UNIT, true, precision, 0.0, clamped);
        path = (path.0.max(mean.0), path.1.max(mean.1));
    }
    path
}

/// The error after a matrix pass of `stages` (`f32` coefficients, as both
/// backends multiply) for input error `e` and intermediate `precision`: the
/// input's error magnified `min(2·Π + 1, 3·Π)` of its stages' gains (C5), plus
/// the pass's own arithmetic — the unpremultiplying division (`u` on CPU;
/// WGSL's 2.5 ULP = `5u` on GPU), each stage's row (`(u + γ₅)` of its
/// magnitude, the absolute row sum with the constant: coefficient rounding,
/// four products, four sums left to right) magnified by the later stages'
/// gains, the fusion's slack and its `f64` rounding — twice (colour and alpha
/// both carry it into the premultiply), the premultiply's rounding, and the
/// final clamped intermediate store for `precision`.
pub(crate) fn matrix_error(
    stages: &[[f32; 20]],
    fused_rounding: f64,
    e: f64,
    precision: IntermediatePrecision,
) -> f64 {
    let gain = |s: &[f32; 20]| {
        (0..4)
            .map(|r| (0..4).map(|c| f64::from(s[r * 5 + c].abs())).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let magnitude = |s: &[f32; 20]| {
        (0..4)
            .map(|r| (0..5).map(|c| f64::from(s[r * 5 + c].abs())).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let mut after = 1.0;
    let mut arithmetic = 0.0;
    for stage in stages.iter().rev() {
        arithmetic += (UNIT + gamma(UNIT, 5)) * magnitude(stage) * after;
        after *= gain(stage);
    }
    let div_error = match precision {
        IntermediatePrecision::Float32 => UNIT,
        IntermediatePrecision::Float16 => 5.0 * UNIT,
    };
    // `after` is now every stage's gain: the division's error goes through all.
    arithmetic += div_error * after + super::matrix::FUSION_SLACK + fused_rounding;
    premul_matrix_gain(after) * e + 2.0 * arithmetic + UNIT + store_error(precision, 1.0)
}

/// Both axes of a blur at the cheapest level whose bound, with its own
/// `f32` arithmetic, meets `allowance` within `max_work` multiplications per
/// output texel per axis; failing that the most exact one within `max_work`
/// (always at least [`Accuracy::Standard`]), and whether it met `allowance`.
/// The exact level's work is known from σ before any of its taps are made
/// ([`Axis::exact_work`]): a huge σ would ask for more taps than memory
/// holds, only to be refused.
fn plan_axes(
    sigma: f64,
    dx: f64,
    dy: f64,
    allowance: f64,
    max_work: usize,
) -> (Axis, Axis, Accuracy, bool) {
    let mut best = None;
    for level in Accuracy::ALL {
        if level == Accuracy::Exact
            && Axis::exact_work(sigma, dx).max(Axis::exact_work(sigma, dy)) > max_work as u128
        {
            continue;
        }
        let x = Axis::new(sigma, dx, level);
        let y = Axis::new(sigma, dy, level);
        if level != Accuracy::Standard && x.work().max(y.work()) > max_work {
            continue;
        }
        let arithmetic = axis_error(
            &y,
            axis_error(&x, (0.0, 1.0), IntermediatePrecision::Float32, false),
            IntermediatePrecision::Float32,
            true,
        )
        .0;
        let met = level.bound() + arithmetic <= allowance;
        best = Some((x, y, level, met));
        if met {
            break;
        }
    }
    best.expect("Accuracy::Standard is always available")
}

/// A pass's inclusive horizontal and vertical read window relative to an
/// output texel.
pub(crate) type AxisWindow = ((i64, i64), (i64, i64));

/// Stack-allocated per-pass read windows (one for a matrix or blur, two for
/// a drop shadow).
pub(crate) struct PassWindows {
    items: [AxisWindow; 2],
    len: usize,
}

impl PassWindows {
    pub(crate) fn as_slice(&self) -> &[AxisWindow] {
        &self.items[..self.len]
    }
}

/// Propagates `region` forward through one `pass`.
fn step_extent(region: &[TexelRect], pass: &Pass) -> Vec<TexelRect> {
    let windows = Plan::windows(pass);
    simplify(
        region
            .iter()
            .flat_map(|r| {
                windows.as_slice().iter().map(move |&((x0, x1), (y0, y1))| {
                    TexelRect::new(
                        r.x0.saturating_sub(x1),
                        r.y0.saturating_sub(y1),
                        r.x1.saturating_sub(x0),
                        r.y1.saturating_sub(y0),
                    )
                })
            })
            .collect(),
    )
}

/// Computes the output support of `passes` for `input` without cloning any
/// [`Pass`].
pub(crate) fn extent_of_passes(passes: &[Pass], input: &[TexelRect]) -> Vec<TexelRect> {
    let mut region = simplify(input.to_vec());
    for pass in passes {
        region = step_extent(&region, pass);
    }
    region
}

/// Computes the input read by `passes` to draw `output` without cloning any
/// [`Pass`].
pub(crate) fn input_for_passes(passes: &[Pass], output: &[TexelRect]) -> Vec<TexelRect> {
    let mut region = simplify(output.to_vec());
    for pass in passes.iter().rev() {
        let windows = Plan::windows(pass);
        region = simplify(
            region
                .iter()
                .flat_map(|r| {
                    windows.as_slice().iter().map(move |&((x0, x1), (y0, y1))| {
                        TexelRect::new(
                            r.x0.saturating_add(x0),
                            r.y0.saturating_add(y0),
                            r.x1.saturating_add(x1),
                            r.y1.saturating_add(y1),
                        )
                    })
                })
                .collect(),
        );
    }
    region
}

/// Collects `list` into fused matrix runs, blur specs and shadow specs at
/// `scale`.
fn collect_specs(list: &FilterList, scale: f64) -> Vec<Spec> {
    let mut specs = Vec::new();
    let mut run: Vec<ColorMatrix> = Vec::new();
    let flush = |run: &mut Vec<ColorMatrix>, specs: &mut Vec<Spec>| {
        let stages = super::matrix::fuse(run);
        // Each fused stage is a product of the run's matrices in `f64`:
        // within `γ₅·k` (k factors, f64) of the exact product's norm,
        // which the factors' norms bound.
        let norms: f64 = run.iter().map(ColorMatrix::affine_norm).product();
        let factors = u32::try_from(run.len()).unwrap_or(u32::MAX);
        let fused_rounding = gamma(UNIT64, 5_u32.saturating_mul(factors)) * norms;
        run.clear();
        if !stages.is_empty() {
            specs.push(Spec::Matrix(stages, fused_rounding));
        }
    };
    for filter in list.filters() {
        // An identity's clamp is an identity on in-range input: exact.
        if filter.is_identity() {
            continue;
        }
        match filter {
            Filter::Blur(length) => {
                flush(&mut run, &mut specs);
                specs.push(Spec::Blur(f64::from(length.to_px()) * scale));
            }
            Filter::DropShadow(shadow) => {
                flush(&mut run, &mut specs);
                let offset = shadow.offset();
                let c = shadow.color();
                specs.push(Spec::Shadow {
                    sigma: f64::from(shadow.blur().to_px()) * scale,
                    dx: f64::from(offset.x) * scale,
                    dy: f64::from(offset.y) * scale,
                    color: [c.r * c.a, c.g * c.a, c.b * c.a, c.a],
                });
            }
            pointwise => run.push(ColorMatrix::of(pointwise).expect("a pointwise function")),
        }
    }
    flush(&mut run, &mut specs);
    specs
}

impl Plan {
    pub(crate) fn new(list: &FilterList, scale: f32) -> Self {
        Self::with_max_work(list, scale, DEFAULT_MAX_WORK)
    }

    pub(crate) fn with_max_work(list: &FilterList, scale: f32, max_work: usize) -> Self {
        let scale = if scale.is_finite() && scale > 0.0 {
            f64::from(scale)
        } else {
            debug_assert!(false, "a filter plan for a non-positive scale: {scale}");
            log::error!("a filter plan for a non-positive scale ({scale}) runs at scale 1");
            1.0
        };
        let specs = collect_specs(list, scale);

        // The gain of everything after each pass, and the blurs' shares of
        // the budget (C5).
        let mut after = vec![1.0_f64; specs.len()];
        for i in (0..specs.len().saturating_sub(1)).rev() {
            after[i] = after[i + 1] * specs[i + 1].gain();
        }
        let blurs = specs
            .iter()
            .filter(|s| !matches!(s, Spec::Matrix(..)))
            .count()
            .max(1) as f64;
        let mut passes = Vec::with_capacity(specs.len());
        let mut fused_rounding = Vec::new();
        for (spec, gain_after) in specs.into_iter().zip(after) {
            let allowance = ERROR_BUDGET / (blurs * gain_after);
            match spec {
                Spec::Matrix(stages, rounding) => {
                    fused_rounding.push(rounding);
                    passes.push(Pass::Matrix(MatrixPass::new(
                        stages.iter().map(ColorMatrix::to_f32).collect(),
                    )));
                }
                Spec::Blur(sigma) => {
                    let (x, y, accuracy, _) = plan_axes(sigma, 0.0, 0.0, allowance, max_work);
                    if x.is_identity() && y.is_identity() {
                        continue;
                    }
                    passes.push(Pass::Blur(GaussianPass { x, y, accuracy }));
                }
                Spec::Shadow {
                    sigma,
                    dx,
                    dy,
                    color,
                } => {
                    let (x, y, accuracy, _) = plan_axes(sigma, dx, dy, allowance, max_work);
                    passes.push(Pass::Shadow(ShadowPass {
                        x,
                        y,
                        color,
                        accuracy,
                    }));
                }
            }
        }
        let bound = forward_bound(&passes, &fused_rounding, IntermediatePrecision::Float32);
        let bound_f16 = forward_bound(&passes, &fused_rounding, IntermediatePrecision::Float16);
        let has_blur = passes.iter().any(|pass| match pass {
            Pass::Blur(_) => true,
            Pass::Shadow(shadow) => shadow.x().sigma() > 0.0 || shadow.y().sigma() > 0.0,
            Pass::Matrix(_) => false,
        });
        if bound > ERROR_BUDGET && has_blur {
            log::warn!(
                "a filter chain's blur is followed by gains no bounded blur within the \
                 work limit ({max_work}) can meet: its error may reach {:.3} of an 8-bit \
                 step, past the budget's 0.5 (`Plan::meets_budget` is false)",
                bound * 255.0
            );
        }
        Self {
            passes,
            error_bound: bound,
            error_bound_f16: bound_f16,
        }
    }

    /// The input pass `index` alone reads to draw `output`.
    ///
    /// # Panics
    ///
    /// If `index` is not a pass of the plan.
    #[must_use]
    pub fn pass_input_for(&self, index: usize, output: &[TexelRect]) -> Vec<TexelRect> {
        input_for_passes(std::slice::from_ref(&self.passes[index]), output)
    }

    /// Where the output of the first `count` passes can be non-zero for
    /// input within `input`.
    #[must_use]
    pub fn extent_after(&self, count: usize, input: &[TexelRect]) -> Vec<TexelRect> {
        extent_of_passes(&self.passes[..count.min(self.passes.len())], input)
    }

    /// Where each stage of the plan (from stage `0`, the input, through
    /// stage `self.passes().len()`, the final output) can be non-zero for
    /// input within `input`, computed incrementally in a single pass.
    #[must_use]
    pub fn stage_extents(&self, input: &[TexelRect]) -> Vec<Vec<TexelRect>> {
        let mut stages = Vec::with_capacity(self.passes.len() + 1);
        let mut region = simplify(input.to_vec());
        stages.push(region.clone());
        for pass in &self.passes {
            region = step_extent(&region, pass);
            stages.push(region.clone());
        }
        stages
    }

    /// A plan of these passes (for regions of part of a chain).
    #[cfg(test)]
    pub(crate) fn from_passes(passes: Vec<Pass>) -> Self {
        Self {
            passes,
            error_bound: 0.0,
            error_bound_f16: 0.0,
        }
    }

    /// The most the plan's output can differ from the exact filter chain
    /// (the reference's untruncated Gaussian, `f64`, every function
    /// clamped), in colour units, before the final rounding to the storage
    /// format, when run with [`IntermediatePrecision::Float32`] intermediates
    /// (the software CPU executor: [`Plan::run`], [`Plan::run_mirrored`], and
    /// `tiny-skia`).
    ///
    /// Equivalent to
    /// [`error_bound_for(IntermediatePrecision::Float32)`](Self::error_bound_for).
    /// On the `wgpu` backend, where intermediates are stored in half-float
    /// (`Rgba16Float` / `R16Float`), call
    /// [`error_bound_for(IntermediatePrecision::Float16)`](Self::error_bound_for)
    /// for the backend-accurate bound. Within [`ERROR_BUDGET`] exactly when
    /// [`meets_budget`](Self::meets_budget).
    #[must_use]
    pub fn error_bound(&self) -> f64 {
        self.error_bound
    }

    /// Whether the plan keeps the accuracy guarantee with
    /// [`IntermediatePrecision::Float32`] intermediates (the software CPU
    /// executor): its [`error_bound`](Self::error_bound) within
    /// [`ERROR_BUDGET`], so the stored result is within one 8-bit step of the
    /// exact chain (half a step of error, half of the final rounding).
    ///
    /// Equivalent to
    /// [`meets_budget_for(IntermediatePrecision::Float32)`](Self::meets_budget_for).
    /// On the `wgpu` backend (`Rgba16Float` / `R16Float` intermediates), call
    /// [`meets_budget_for(IntermediatePrecision::Float16)`](Self::meets_budget_for).
    /// `false` for a chain whose gains after a blur no bounded blur within the
    /// work limit can meet: the plan still runs (its most exact bounded
    /// levels), but promises only its `error_bound`, not the budget.
    #[must_use]
    pub fn meets_budget(&self) -> bool {
        self.meets_budget_for(IntermediatePrecision::Float32)
    }

    /// The most the plan's output can differ from the exact filter chain
    /// (the reference's untruncated Gaussian, `f64`, every function
    /// clamped), in colour units, before the final rounding to the storage
    /// format, for input decoded from 8-bit bytes and executed with
    /// intermediate buffers of `precision`: the largest error of any channel
    /// of any texel (the ∞-norm), propagated forward through the passes (D1) —
    /// the decode, every pass's `f32` arithmetic (pairwise sums on CPU or
    /// sequential loops on GPU, products, the weights' rounding, the division
    /// and premultiply), each blur's level bound, the fusion's slack, what
    /// later passes magnify of all of it (a matrix pass `min(2·Π + 1, 3·Π)`
    /// of its stages' gains, each the largest absolute row sum of the linear
    /// part; a blur its weights' mass; a shadow up to 3×), and — for
    /// [`IntermediatePrecision::Float16`] — IEEE-754 binary16 storage
    /// quantisation at input load (`fs_load`) and every `Rgba16Float` /
    /// `R16Float` intermediate write (including every halving, tap,
    /// reconstruction, line-mean, matrix, and shadow pass).
    ///
    /// Within [`ERROR_BUDGET`] exactly when
    /// [`meets_budget_for(precision)`](Self::meets_budget_for).
    #[must_use]
    pub fn error_bound_for(&self, precision: IntermediatePrecision) -> f64 {
        match precision {
            IntermediatePrecision::Float32 => self.error_bound,
            IntermediatePrecision::Float16 => self.error_bound_f16,
        }
    }

    /// Whether the plan keeps the [`ERROR_BUDGET`] accuracy guarantee when
    /// executed with intermediate buffers of `precision`: its
    /// [`error_bound_for(precision)`](Self::error_bound_for) is at most
    /// [`ERROR_BUDGET`].
    #[must_use]
    pub fn meets_budget_for(&self, precision: IntermediatePrecision) -> bool {
        self.error_bound_for(precision) <= ERROR_BUDGET
    }

    /// Each pass's windows: for every part it draws, the input texels an
    /// output texel reads, relative to it, per axis (inclusive).
    pub(crate) fn windows(pass: &Pass) -> PassWindows {
        match pass {
            Pass::Matrix(_) => PassWindows {
                items: [((0, 0), (0, 0)), ((0, 0), (0, 0))],
                len: 1,
            },
            Pass::Blur(blur) => PassWindows {
                items: [(blur.x.window(), blur.y.window()), ((0, 0), (0, 0))],
                len: 1,
            },
            Pass::Shadow(shadow) => PassWindows {
                items: [((0, 0), (0, 0)), (shadow.x.window(), shadow.y.window())],
                len: 2,
            },
        }
    }

    /// The passes, in order.
    #[must_use]
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// Whether the plan draws its input unchanged (no pass at all).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.passes.is_empty()
    }

    /// Where the plan can draw for input within `input`: its output's
    /// support.
    #[must_use]
    pub fn extent(&self, input: &[TexelRect]) -> Vec<TexelRect> {
        extent_of_passes(&self.passes, input)
    }

    /// The input the plan reads to draw `output`.
    #[must_use]
    pub fn input_for(&self, output: &[TexelRect]) -> Vec<TexelRect> {
        input_for_passes(&self.passes, output)
    }

    /// What a change of the input within `changed` can change in the
    /// output: the extent of the change, since every pass is the same at
    /// every position of its phase.
    #[must_use]
    pub fn damage(&self, changed: &[TexelRect]) -> Vec<TexelRect> {
        self.extent(changed)
    }

    /// [`FilterList::extent`]'s layout-space form.
    pub(crate) fn extent_of(&self, bounds: Rectangle, scale: f32) -> Rectangle {
        self.layout_region(bounds, scale, Self::extent)
    }

    /// [`FilterList::input_for`]'s layout-space form: the input the plan
    /// reads to draw `bounds` ([`input_for`](Self::input_for)).
    pub(crate) fn input_of(&self, bounds: Rectangle, scale: f32) -> Rectangle {
        self.layout_region(bounds, scale, Self::input_for)
    }

    /// `bounds` (logical pixels) carried through `region` on the texel grid
    /// of `scale`, conservatively: rounded outward to whole texels, plus one
    /// for the grid's unknown phase, and the result's bounding box.
    fn layout_region(
        &self,
        bounds: Rectangle,
        scale: f32,
        region: fn(&Self, &[TexelRect]) -> Vec<TexelRect>,
    ) -> Rectangle {
        if self.is_identity() {
            return bounds;
        }
        let s = if scale.is_finite() && scale > 0.0 {
            f64::from(scale)
        } else {
            1.0
        };
        let (x, y) = (f64::from(bounds.x), f64::from(bounds.y));
        let (right, bottom) = (x + f64::from(bounds.width), y + f64::from(bounds.height));
        if !x.is_finite() || !y.is_finite() || !right.is_finite() || !bottom.is_finite() {
            return bounds;
        }
        // One texel more on each side for the grid's unknown phase, saturating
        // at the `i64` bounds so extreme extents (such as `blur(1e19)`) never
        // underflow or overflow.
        let texels = TexelRect::new(
            ((x * s).floor() as i64).saturating_sub(1),
            ((y * s).floor() as i64).saturating_sub(1),
            ((right * s).ceil() as i64).saturating_add(1),
            ((bottom * s).ceil() as i64).saturating_add(1),
        );
        let Some(out) = bounding(&region(self, &[texels])) else {
            return bounds;
        };
        let (x0, y0) = (out.x0 as f64 / s, out.y0 as f64 / s);
        let (x1, y1) = (out.x1 as f64 / s, out.y1 as f64 / s);
        let max = f64::from(f32::MAX);
        Rectangle {
            x: x0.clamp(-max, max) as f32,
            y: y0.clamp(-max, max) as f32,
            width: (x1 - x0).clamp(0.0, max) as f32,
            height: (y1 - y0).clamp(0.0, max) as f32,
        }
    }
}

/// The plan's error bound (D1), propagated forward pass by pass from the
/// decoded input (error [`DECODE`], plus the `fs_load` half-float store under
/// [`IntermediatePrecision::Float16`]; magnitude 1) in the ∞-norm over
/// channels and texels: each pass maps the error `e` of its input to its
/// output's — a blur through its axes' sums ([`axis_error`]) plus its
/// level's bound, then clamped (magnitude 1); a shadow `2e + e_s + e·e_s`
/// (its content, and `e_s` its blurred alpha's error, [`SHADOW_GAIN`]) plus
/// its merge's rounding and final store; a matrix pass [`matrix_error`].
fn forward_bound(passes: &[Pass], fused_rounding: &[f64], precision: IntermediatePrecision) -> f64 {
    let mut e = DECODE + store_error(precision, 1.0);
    let mut rounding = fused_rounding.iter();
    for pass in passes {
        e = match pass {
            Pass::Matrix(matrix) => matrix_error(
                matrix.stages(),
                rounding.next().copied().unwrap_or(0.0),
                e,
                precision,
            ),
            Pass::Blur(blur) => {
                let x = axis_error(&blur.x, (e, 1.0), precision, false);
                axis_error(&blur.y, x, precision, true).0 + blur.accuracy.bound()
            }
            Pass::Shadow(shadow) => {
                let x = axis_error(&shadow.x, (e, 1.0), precision, false);
                let blurred = axis_error(&shadow.y, x, precision, true).0 + shadow.accuracy.bound();
                // c·s, ·(1 − a), 1 − a, the sum, and the colour's own
                // premultiplied rounding.
                2.0 * e
                    + blurred
                    + e * blurred
                    + 7.0 * UNIT * (1.0 + e)
                    + store_error(precision, 1.0)
            }
        };
    }
    e
}

/// The bounding box of a region; `None` when it is empty.
fn bounding(region: &[TexelRect]) -> Option<TexelRect> {
    region
        .iter()
        .filter(|r| !r.is_empty())
        .copied()
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
}

/// The bounding box of two rectangles.
fn rect_union(a: TexelRect, b: TexelRect) -> TexelRect {
    TexelRect::new(
        a.x0.min(b.x0),
        a.y0.min(b.y0),
        a.x1.max(b.x1),
        a.y1.max(b.y1),
    )
}

/// Exact texel area of a non-empty [`TexelRect`] in `u128`. Never overflows:
/// `(u64::MAX as u128)² < u128::MAX`.
fn rect_area(r: TexelRect) -> u128 {
    u128::from(r.x1.abs_diff(r.x0)) * u128::from(r.y1.abs_diff(r.y0))
}

/// Whether two rectangles overlap or share an edge or corner.
fn rects_meet(a: &TexelRect, b: &TexelRect) -> bool {
    a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1
}

/// Replaces any meeting rectangles in `region` by their bounding boxes so the
/// result is pairwise disjoint, in O(n²) worst-case time.
fn merge_meeting(region: &mut Vec<TexelRect>) {
    let mut done: Vec<TexelRect> = Vec::with_capacity(region.len());
    for mut cur in region.drain(..) {
        loop {
            let mut merged = false;
            let mut k = 0;
            while k < done.len() {
                if rects_meet(&cur, &done[k]) {
                    cur = rect_union(cur, done.swap_remove(k));
                    merged = true;
                } else {
                    k += 1;
                }
            }
            if !merged {
                break;
            }
        }
        done.push(cur);
    }
    *region = done;
}

/// Absorbs any other rectangle in `region` that meets `region[idx]`, repeating
/// until `region[idx]` is disjoint from all others.
fn absorb_meeting(region: &mut Vec<TexelRect>, mut idx: usize) {
    loop {
        let mut changed = false;
        let mut k = 0;
        while k < region.len() {
            if k != idx && rects_meet(&region[idx], &region[k]) {
                let other = region.swap_remove(k);
                if idx == region.len() {
                    idx = k;
                }
                region[idx] = rect_union(region[idx], other);
                changed = true;
            } else {
                k += 1;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Pre-reduces a very large rectangle list down to at most `target` in
/// O(n log n) by alternating spatial sorts and pairing neighbours.
fn pre_cluster(region: &mut Vec<TexelRect>, target: usize) {
    let mut by_x = true;
    while region.len() > target {
        if by_x {
            region.sort_unstable_by_key(|r| (r.x0, r.y0));
        } else {
            region.sort_unstable_by_key(|r| (r.y0, r.x0));
        }
        by_x = !by_x;
        let mut next = Vec::with_capacity(region.len().div_ceil(2));
        {
            let mut iter = region.drain(..);
            while let Some(a) = iter.next() {
                if let Some(b) = iter.next() {
                    next.push(rect_union(a, b));
                } else {
                    next.push(a);
                }
            }
        }
        *region = next;
    }
}

/// A region with empty rectangles dropped and any two that meet (overlap
/// or touch) replaced by their bounding box, conservatively; past
/// [`MAX_REGION_RECTS`], spatially closest pairs are clustered (minimising
/// added area) down to at most [`MAX_REGION_RECTS`] disjoint boxes rather than
/// collapsing the whole region into one bounding box.
pub(crate) fn simplify(mut region: Vec<TexelRect>) -> Vec<TexelRect> {
    region.retain(|r| !r.is_empty());
    merge_meeting(&mut region);
    if region.len() > GREEDY_CLUSTER_THRESHOLD {
        pre_cluster(&mut region, GREEDY_CLUSTER_THRESHOLD);
        merge_meeting(&mut region);
    }
    while region.len() > MAX_REGION_RECTS {
        let mut best = (0, 1);
        let mut best_added = u128::MAX;
        let mut best_area = u128::MAX;
        for i in 0..region.len() {
            let area_i = rect_area(region[i]);
            for j in i + 1..region.len() {
                let u = rect_union(region[i], region[j]);
                let u_area = rect_area(u);
                let added = u_area.saturating_sub(area_i.saturating_add(rect_area(region[j])));
                if added < best_added || (added == best_added && u_area < best_area) {
                    best = (i, j);
                    best_added = added;
                    best_area = u_area;
                }
            }
        }
        let (i, j) = best;
        let b = region.swap_remove(j);
        region[i] = rect_union(region[i], b);
        absorb_meeting(&mut region, i);
    }
    region
}
