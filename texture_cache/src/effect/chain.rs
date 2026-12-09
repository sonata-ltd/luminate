//! A [`FilterList`] resolved for one texel grid: the [`Pass`]es both
//! backends run, and the regions they draw, read and damage.
//!
//! A run of pointwise functions becomes one [`MatrixPass`] (fused where
//! exact, `effect::matrix`); each `blur()` a [`GaussianPass`]; each
//! `drop-shadow()` a [`ShadowPass`]. Identity functions are dropped: an
//! identity's clamp is an identity on in-range input, so that is exact.
//! Blurs are never merged (`blur(a) blur(b)` is `blur(√(a² + b²))` only
//! for the continuous Gaussian, not for the texel kernel), and nothing
//! fuses across a blur or a shadow.
//!
//! **Accuracy policy.** A blur runs at [`Accuracy::Standard`] unless the
//! matrices after it amplify its error by more than [`PRECISE_GAIN`], then
//! at [`Accuracy::Fine`]; such a plan also asks the GPU for `f32`
//! intermediates ([`Plan::precise`]), since half floats would show the same
//! amplified error. A chain whose gains amplify its stored input past
//! [`STORED_GAIN`], or runs more than [`STORED_PASSES`] passes, asks for
//! them too. The policy is checked against the
//! `f64` reference by
//! `workspace_tests/tests/it/filters/chains.rs`.
//!
//! Regions are half-open [`TexelRect`]s in the grid the plan runs on, and
//! unions of them: a shadow far from its content draws two separate
//! areas, and reads two.

use iced_animate::filter::{Filter, FilterList};
use iced_animate::shadow::TextShadowList;

use super::kernel::{Accuracy, Axis, MAX_SHIFT, MAX_SIGMA};
use super::matrix::ColorMatrix;
pub use super::matrix::MatrixPass;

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

/// The most disjoint rectangles a region keeps apart; past it the pairs
/// whose union adds the least area merge.
pub(crate) const MAX_REGION_RECTS: usize = 8;

/// The most stages one [`MatrixPass`] holds; a longer run of pointwise
/// functions that cannot fuse becomes several passes (what one GPU draw
/// takes).
pub const MAX_MATRIX_STAGES: usize = 48;

/// The amplification after a blur past which the plan blurs at
/// [`Accuracy::Fine`] with `f32` intermediates.
pub const PRECISE_GAIN: f64 = 2.0;

/// The amplification of a stored input past which the plan asks for `f32`
/// intermediates even without a blur: a half float holds a value near 1 to
/// about a sixteenth of an 8-bit step, so a gain past 8 shows it.
pub const STORED_GAIN: f64 = 8.0;

/// The most passes a plan runs on half-float intermediates: each pass
/// stores at least two, each rounded by up to a sixteenth of an 8-bit
/// step near 1, so past this many the roundings can add up to a level.
pub const STORED_PASSES: usize = 16;

/// One pass of a [`Plan`].
#[derive(Debug, Clone, PartialEq)]
pub enum Pass {
    /// Pointwise colour matrices.
    Matrix(MatrixPass),
    /// A Gaussian blur.
    Blur(GaussianPass),
    /// A drop shadow (or a single CSS text shadow).
    Shadow(ShadowPass),
    /// Two or more independent CSS text shadows, each blurring the pass's
    /// original input alpha and compositing beneath the preceding ones in CSS
    /// front-to-back order (`T over (S0 over (S1 over ...))`).
    TextShadows(Vec<ShadowPass>),
}

/// A separable Gaussian on all four premultiplied channels, with
/// transparent black outside the input (`edgeMode="none"`).
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianPass {
    x: Axis,
    y: Axis,
}

impl GaussianPass {
    /// The accuracy level the plan chose for it.
    #[must_use]
    pub fn accuracy(&self) -> Accuracy {
        self.x.accuracy()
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
}

impl ShadowPass {
    /// The accuracy level the plan chose for its blur.
    #[must_use]
    pub fn accuracy(&self) -> Accuracy {
        self.x.accuracy()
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

/// The passes of a [`FilterList`] on one texel grid.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Plan {
    passes: Vec<Pass>,
    precise: bool,
}

/// Parameters of one shadow before its axes are planned.
struct ShadowSpec {
    sigma: f64,
    dx: f64,
    dy: f64,
    color: [f32; 4],
}

/// A pass before its blurs are planned.
enum Spec {
    /// The fused stages.
    Matrix(Vec<ColorMatrix>),
    Blur(f64),
    Shadow(ShadowSpec),
    TextShadows(Vec<ShadowSpec>),
}

/// A pass's inclusive horizontal and vertical read window relative to an
/// output texel.
pub(crate) type AxisWindow = ((i64, i64), (i64, i64));

/// Per-pass read windows: inline for 1–2 windows (matrices, blurs, single
/// shadows) and heap-allocated for multi-shadow [`Pass::TextShadows`].
pub(crate) enum PassWindows {
    Inline([AxisWindow; 2], usize),
    Heap(Vec<AxisWindow>),
}

impl PassWindows {
    pub(crate) fn as_slice(&self) -> &[AxisWindow] {
        match self {
            Self::Inline(items, len) => &items[..*len],
            Self::Heap(items) => items.as_slice(),
        }
    }
}

/// `region` carried forward through one `pass`: where it can be non-zero.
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

/// `region` carried back through one `pass`: what it reads.
fn step_input(region: &[TexelRect], pass: &Pass) -> Vec<TexelRect> {
    let windows = Plan::windows(pass);
    simplify(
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
    )
}

/// The output support of `passes` for `input`.
pub(crate) fn extent_of_passes(passes: &[Pass], input: &[TexelRect]) -> Vec<TexelRect> {
    passes
        .iter()
        .fold(simplify(input.to_vec()), |region, pass| {
            step_extent(&region, pass)
        })
}

/// The input `passes` read to draw `output`.
pub(crate) fn input_for_passes(passes: &[Pass], output: &[TexelRect]) -> Vec<TexelRect> {
    passes
        .iter()
        .rev()
        .fold(simplify(output.to_vec()), |region, pass| {
            step_input(&region, pass)
        })
}

/// Collects `list` into fused matrix runs, blur specs and shadow specs at
/// `scale`.
fn collect_specs(list: &FilterList, scale: f64) -> Vec<Spec> {
    let mut specs = Vec::new();
    let mut run: Vec<ColorMatrix> = Vec::new();
    let flush = |run: &mut Vec<ColorMatrix>, specs: &mut Vec<Spec>| {
        let stages = super::matrix::fuse(run);
        run.clear();
        for chunk in stages.chunks(MAX_MATRIX_STAGES) {
            specs.push(Spec::Matrix(chunk.to_vec()));
        }
    };
    let clamp_sigma = |sigma: f64| sigma.min(MAX_SIGMA);
    let clamp_shift = |shift: f64| shift.clamp(-MAX_SHIFT, MAX_SHIFT);
    for filter in list.filters() {
        // An identity's clamp is an identity on in-range input: exact.
        if filter.is_identity() {
            continue;
        }
        match filter {
            Filter::Blur(length) => {
                flush(&mut run, &mut specs);
                specs.push(Spec::Blur(clamp_sigma(f64::from(length.to_px()) * scale)));
            }
            Filter::DropShadow(shadow) => {
                flush(&mut run, &mut specs);
                let offset = shadow.offset();
                let c = shadow.color();
                specs.push(Spec::Shadow(ShadowSpec {
                    sigma: clamp_sigma(f64::from(shadow.blur().to_px()) * scale),
                    dx: clamp_shift(f64::from(offset.x) * scale),
                    dy: clamp_shift(f64::from(offset.y) * scale),
                    color: [c.r * c.a, c.g * c.a, c.b * c.a, c.a],
                }));
            }
            pointwise => run.push(ColorMatrix::of(pointwise).expect("a pointwise function")),
        }
    }
    flush(&mut run, &mut specs);
    specs
}

fn sanitise_scale(scale: f32) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        f64::from(scale)
    } else {
        debug_assert!(false, "a filter plan for a non-positive scale: {scale}");
        log::error!("a filter plan for a non-positive scale ({scale}) runs at scale 1");
        1.0
    }
}

impl Plan {
    /// The plan for `list` on a grid `scale` texels to the logical pixel:
    /// its passes, each blur's accuracy, and whether it is [`precise`](Self::precise).
    #[must_use]
    pub fn new(list: &FilterList, scale: f32) -> Self {
        let scale = sanitise_scale(scale);
        Self::from_specs(collect_specs(list, scale))
    }

    /// The plan for `text_shadows` (run first, independently from the original
    /// input alpha) followed by `filter` on a grid `scale` texels to the
    /// logical pixel.
    ///
    /// Invisible text shadows (`color.a == 0.0`) are skipped. A single visible
    /// text shadow emits a plain [`Pass::Shadow`] (bit-for-bit identical to
    /// `Filter::DropShadow` with `σ = blur_radius / 2`); two or more emit
    /// [`Pass::TextShadows`]. Downstream matrix gains from `filter` propagate
    /// back into the text shadows' accuracy and [`precise`](Self::precise)
    /// flag. Returns `None` when the combined plan is an identity.
    #[must_use]
    pub fn new_with_text_shadows(
        text_shadows: &TextShadowList,
        filter: &FilterList,
        scale: f32,
    ) -> Option<Self> {
        let scale = sanitise_scale(scale);
        let mut visible: Vec<ShadowSpec> = text_shadows
            .shadows()
            .iter()
            .filter(|s| !s.is_invisible())
            .map(|s| {
                let offset = s.offset();
                let c = s.color();
                ShadowSpec {
                    sigma: (f64::from(s.sigma()) * scale).min(MAX_SIGMA),
                    dx: (f64::from(offset.x) * scale).clamp(-MAX_SHIFT, MAX_SHIFT),
                    dy: (f64::from(offset.y) * scale).clamp(-MAX_SHIFT, MAX_SHIFT),
                    color: [c.r * c.a, c.g * c.a, c.b * c.a, c.a],
                }
            })
            .collect();
        let mut specs = Vec::new();
        match visible.len() {
            0 => {}
            1 => {
                specs.push(Spec::Shadow(visible.pop().expect("single shadow")));
            }
            _ => {
                specs.push(Spec::TextShadows(visible));
            }
        }
        specs.extend(collect_specs(filter, scale));
        let plan = Self::from_specs(specs);
        (!plan.is_identity()).then_some(plan)
    }

    fn from_specs(specs: Vec<Spec>) -> Self {
        // The amplification of everything after each pass: the product of
        // the later matrices' gains.
        let mut after = vec![1.0_f64; specs.len()];
        for i in (0..specs.len().saturating_sub(1)).rev() {
            let gain = match &specs[i + 1] {
                Spec::Matrix(stages) => stages.iter().map(ColorMatrix::gain).product(),
                Spec::Blur(_) | Spec::Shadow(_) | Spec::TextShadows(_) => 1.0,
            };
            after[i] = after[i + 1] * gain;
        }
        // The input is stored once before any pass reads it; a half float
        // holds it to about a sixteenth of a step, which the whole chain's
        // gain magnifies.
        let total = match specs.first() {
            Some(Spec::Matrix(stages)) => {
                after[0] * stages.iter().map(ColorMatrix::gain).product::<f64>()
            }
            _ => after.first().copied().unwrap_or(1.0),
        };
        let mut precise = total > STORED_GAIN;
        let mut passes = Vec::with_capacity(specs.len());
        let build_shadow = |s: ShadowSpec, level: Accuracy| ShadowPass {
            x: Axis::new(s.sigma, s.dx, level),
            y: Axis::new(s.sigma, s.dy, level),
            color: s.color,
        };
        for (spec, gain_after) in specs.into_iter().zip(after) {
            let level = if gain_after > PRECISE_GAIN {
                Accuracy::Fine
            } else {
                Accuracy::Standard
            };
            match spec {
                Spec::Matrix(stages) => {
                    passes.push(Pass::Matrix(MatrixPass::new(
                        stages.iter().map(ColorMatrix::to_f32).collect(),
                    )));
                }
                Spec::Blur(sigma) => {
                    let x = Axis::new(sigma, 0.0, level);
                    let y = Axis::new(sigma, 0.0, level);
                    if x.is_identity() && y.is_identity() {
                        continue;
                    }
                    precise |= level == Accuracy::Fine;
                    passes.push(Pass::Blur(GaussianPass { x, y }));
                }
                Spec::Shadow(shadow) => {
                    precise |= level == Accuracy::Fine;
                    passes.push(Pass::Shadow(build_shadow(shadow, level)));
                }
                Spec::TextShadows(shadows) => {
                    precise |= level == Accuracy::Fine;
                    let built = shadows
                        .into_iter()
                        .map(|s| build_shadow(s, level))
                        .collect();
                    passes.push(Pass::TextShadows(built));
                }
            }
        }
        let stored_passes: usize = passes
            .iter()
            .map(|pass| match pass {
                Pass::TextShadows(shadows) => shadows.len(),
                _ => 1,
            })
            .sum();
        precise |= stored_passes > STORED_PASSES;
        Self { passes, precise }
    }

    /// A plan of these passes (for regions of part of a chain).
    #[cfg(test)]
    pub(crate) fn from_passes(passes: Vec<Pass>) -> Self {
        Self {
            passes,
            precise: false,
        }
    }

    /// Whether a backend should keep the intermediates between passes at
    /// full `f32` precision: what follows a blur amplifies its error past
    /// [`PRECISE_GAIN`], the chain amplifies its stored input past
    /// [`STORED_GAIN`], or it runs more than [`STORED_PASSES`] passes, so
    /// half floats would show.
    #[must_use]
    pub fn precise(&self) -> bool {
        self.precise
    }

    /// The input pass `index` alone reads to draw `output`.
    ///
    /// # Panics
    ///
    /// If `index` is not a pass of the plan.
    #[must_use]
    pub fn pass_input_for(&self, index: usize, output: &[TexelRect]) -> Vec<TexelRect> {
        step_input(output, &self.passes[index])
    }

    /// Where each stage of the plan (from stage `0`, the input, through
    /// stage `self.passes().len()`, the final output) can be non-zero for
    /// input within `input`.
    #[must_use]
    pub fn stage_extents(&self, input: &[TexelRect]) -> Vec<Vec<TexelRect>> {
        let mut stages = Vec::with_capacity(self.passes.len() + 1);
        stages.push(simplify(input.to_vec()));
        for pass in &self.passes {
            let next = step_extent(stages.last().expect("the input stage"), pass);
            stages.push(next);
        }
        stages
    }

    /// Each pass's windows: for every part it draws, the input texels an
    /// output texel reads, relative to it, per axis (inclusive).
    pub(crate) fn windows(pass: &Pass) -> PassWindows {
        match pass {
            Pass::Matrix(_) => PassWindows::Inline([((0, 0), (0, 0)), ((0, 0), (0, 0))], 1),
            Pass::Blur(blur) => {
                PassWindows::Inline([(blur.x.window(), blur.y.window()), ((0, 0), (0, 0))], 1)
            }
            Pass::Shadow(shadow) => PassWindows::Inline(
                [((0, 0), (0, 0)), (shadow.x.window(), shadow.y.window())],
                2,
            ),
            Pass::TextShadows(shadows) => {
                let mut windows = Vec::with_capacity(shadows.len() + 1);
                windows.push(((0, 0), (0, 0)));
                for shadow in shadows {
                    windows.push((shadow.x.window(), shadow.y.window()));
                }
                PassWindows::Heap(windows)
            }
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
}

/// The bounding box of a region; `None` when it is empty.
fn bounding(region: &[TexelRect]) -> Option<TexelRect> {
    region
        .iter()
        .filter(|r| !r.is_empty())
        .copied()
        .reduce(rect_union)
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

/// Texel area, exact (`(2⁶⁴)² < 2¹²⁸`).
fn rect_area(r: TexelRect) -> u128 {
    u128::from(r.x1.abs_diff(r.x0)) * u128::from(r.y1.abs_diff(r.y0))
}

/// Whether two rectangles overlap or share an edge or corner.
fn rects_meet(a: &TexelRect, b: &TexelRect) -> bool {
    a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1
}

/// A region with empty rectangles dropped and any two that meet (overlap
/// or touch) replaced by their bounding box, conservatively; past
/// [`MAX_REGION_RECTS`] the pair whose union adds the least area merges,
/// until it fits. A region of many more rectangles than that (no plan makes
/// one: a shadow at most doubles a region) is its bounding box.
pub(crate) fn simplify(mut region: Vec<TexelRect>) -> Vec<TexelRect> {
    region.retain(|r| !r.is_empty());
    if region.len() > 4 * MAX_REGION_RECTS {
        return bounding(&region).into_iter().collect();
    }
    let mut out: Vec<TexelRect> = Vec::with_capacity(region.len());
    for rect in region {
        absorb(&mut out, rect);
    }
    while out.len() > MAX_REGION_RECTS {
        let mut best = (0, 1, u128::MAX);
        for i in 0..out.len() {
            for j in i + 1..out.len() {
                let added = rect_area(rect_union(out[i], out[j]))
                    .saturating_sub(rect_area(out[i]) + rect_area(out[j]));
                if added < best.2 {
                    best = (i, j, added);
                }
            }
        }
        let b = out.swap_remove(best.1);
        let a = out.swap_remove(best.0);
        absorb(&mut out, rect_union(a, b));
    }
    out
}

/// Adds `rect` to the disjoint `region`, merging it with every rectangle it
/// meets (and what the merged box then meets).
fn absorb(region: &mut Vec<TexelRect>, mut rect: TexelRect) {
    while let Some(at) = region.iter().position(|r| rects_meet(r, &rect)) {
        rect = rect_union(rect, region.swap_remove(at));
    }
    region.push(rect);
}
