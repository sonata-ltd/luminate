//! A [`Plan`] run on premultiplied `f32` texels, with `f32` intermediates:
//! the software path, and the arithmetic the GPU shader mirrors step for
//! step.
//!
//! Each pass is evaluated only where it is needed: the requested output,
//! read back through each pass's window, cut to where the content (grown
//! by the passes before) can be non-zero. So an extreme blur of small
//! content costs the content, the halvings and the output, not its reach.
//! Each pass runs once over that region, however many later passes read
//! it. (Two extreme blurs in a row fall back to the streamed executor when
//! an intermediate image cannot be materialised in memory.)

mod stream;

use super::chain::{Pass, Plan, TexelRect, extent_of_passes};
use super::kernel::{Axis, HALVING};

/// Checked rectangle dimensions (`(width, height)`), or `None` if either
/// extent cannot be represented as a `usize`.
fn dimensions(r: TexelRect) -> Option<(usize, usize)> {
    if r.is_empty() {
        return Some((0, 0));
    }
    let w = usize::try_from(i128::from(r.x1) - i128::from(r.x0)).ok()?;
    let h = usize::try_from(i128::from(r.y1) - i128::from(r.y0)).ok()?;
    Some((w, h))
}

/// Premultiplied RGBA texels over a rectangle; transparent outside.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    rect: TexelRect,
    texels: Vec<[f32; 4]>,
}

impl Image {
    /// A transparent image over `rect`, or `None` if `rect` holds more
    /// texels than memory can allocate.
    #[must_use]
    pub fn try_new(rect: TexelRect) -> Option<Self> {
        if rect.is_empty() {
            return Some(Self {
                rect: TexelRect::new(rect.x0, rect.y0, rect.x0, rect.y0),
                texels: Vec::new(),
            });
        }
        let (w, h) = dimensions(rect)?;
        let len = w.checked_mul(h)?;
        let mut texels = Vec::new();
        texels.try_reserve_exact(len).ok()?;
        texels.resize(len, [0.0; 4]);
        Some(Self { rect, texels })
    }

    /// A transparent image over `rect`.
    ///
    /// # Panics
    ///
    /// If `rect` holds more texels than memory can address.
    #[must_use]
    pub fn new(rect: TexelRect) -> Self {
        Self::try_new(rect).expect("an addressable image")
    }

    /// The rectangle it covers.
    #[must_use]
    pub fn rect(&self) -> TexelRect {
        self.rect
    }

    /// The texels, row by row.
    #[must_use]
    pub fn texels(&self) -> &[[f32; 4]] {
        &self.texels
    }

    fn index(&self, x: i64, y: i64) -> Option<usize> {
        let r = self.rect;
        if x < r.x0 || y < r.y0 || x >= r.x1 || y >= r.y1 {
            return None;
        }
        Some(y.abs_diff(r.y0) as usize * width(r) + x.abs_diff(r.x0) as usize)
    }

    /// The texel at `(x, y)`: transparent outside.
    #[must_use]
    pub fn at(&self, x: i64, y: i64) -> [f32; 4] {
        self.index(x, y).map_or([0.0; 4], |i| self.texels[i])
    }

    /// Sets the texel at `(x, y)`; outside, nothing.
    pub fn set(&mut self, x: i64, y: i64, texel: [f32; 4]) {
        if let Some(i) = self.index(x, y) {
            self.texels[i] = texel;
        }
    }
}

/// Single-channel `f32` alpha values over a rectangle; `0.0` outside.
///
/// Used by drop-shadow blurs and available to shadow renderers that blur an
/// alpha mask without paying for unused colour channels.
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaImage {
    rect: TexelRect,
    values: Vec<f32>,
}

impl AlphaImage {
    /// A zeroed alpha image over `rect`, or `None` if `rect` holds more
    /// texels than memory can allocate.
    #[must_use]
    pub fn try_new(rect: TexelRect) -> Option<Self> {
        if rect.is_empty() {
            return Some(Self {
                rect: TexelRect::new(rect.x0, rect.y0, rect.x0, rect.y0),
                values: Vec::new(),
            });
        }
        let (w, h) = dimensions(rect)?;
        let len = w.checked_mul(h)?;
        let mut values = Vec::new();
        values.try_reserve_exact(len).ok()?;
        values.resize(len, 0.0);
        Some(Self { rect, values })
    }

    /// A zeroed alpha image over `rect`.
    ///
    /// # Panics
    ///
    /// If `rect` holds more texels than memory can address.
    #[must_use]
    pub fn new(rect: TexelRect) -> Self {
        Self::try_new(rect).expect("an addressable alpha image")
    }

    /// Extracts the alpha channel of `image` over its rectangle.
    #[must_use]
    pub fn from_alpha(image: &Image) -> Self {
        Self {
            rect: image.rect,
            values: image.texels.iter().map(|t| t[3]).collect(),
        }
    }

    /// The rectangle it covers.
    #[must_use]
    pub fn rect(&self) -> TexelRect {
        self.rect
    }

    /// The alpha values, row by row.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Mutable access to the alpha values, row by row.
    #[must_use]
    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }

    fn index(&self, x: i64, y: i64) -> Option<usize> {
        let r = self.rect;
        if x < r.x0 || y < r.y0 || x >= r.x1 || y >= r.y1 {
            return None;
        }
        Some(y.abs_diff(r.y0) as usize * width(r) + x.abs_diff(r.x0) as usize)
    }

    /// The alpha value at `(x, y)`: `0.0` outside.
    #[must_use]
    pub fn at(&self, x: i64, y: i64) -> f32 {
        self.index(x, y).map_or(0.0, |i| self.values[i])
    }

    /// Sets the alpha value at `(x, y)`; outside, nothing.
    pub fn set(&mut self, x: i64, y: i64, value: f32) {
        if let Some(i) = self.index(x, y) {
            self.values[i] = value;
        }
    }
}

/// Blurs a single-channel [`AlphaImage`] along `x` and `y` over `output`,
/// clamping results to `0..=1`, or returns `None` if an intermediate image
/// cannot be allocated.
///
/// Shares the exact [`Axis`] halving, tap, cubic B-spline reconstruction,
/// and in-order summation arithmetic of the four-channel filter executor.
#[must_use]
pub fn try_blur_alpha(
    source: &AlphaImage,
    x: &Axis,
    y: &Axis,
    output: TexelRect,
) -> Option<AlphaImage> {
    let values = try_separable_samples(source.rect, &source.values, x, y, output)?;
    let rect = if output.is_empty() {
        TexelRect::new(output.x0, output.y0, output.x0, output.y0)
    } else {
        output
    };
    Some(AlphaImage { rect, values })
}

/// Blurs a single-channel [`AlphaImage`] along `x` and `y` over `output`,
/// clamping results to `0..=1`.
///
/// # Panics
///
/// If `output` or its horizontal intermediate holds more texels than memory
/// can address.
#[must_use]
pub fn blur_alpha(source: &AlphaImage, x: &Axis, y: &Axis, output: TexelRect) -> AlphaImage {
    try_blur_alpha(source, x, y, output).expect("an addressable alpha blur")
}

/// Arithmetic over either a four-channel premultiplied texel (`[f32; 4]`) or
/// a single alpha channel (`f32`), keeping both paths bit-for-bit identical
/// in their per-channel `f32` operations.
trait Sample: Copy {
    const ZERO: Self;
    fn add(self, other: Self) -> Self;
    fn scale(self, weight: f32) -> Self;
    fn clamp_unit(self) -> Self;
}

impl Sample for [f32; 4] {
    const ZERO: Self = [0.0; 4];

    #[inline]
    fn add(self, b: Self) -> Self {
        [
            self[0] + b[0],
            self[1] + b[1],
            self[2] + b[2],
            self[3] + b[3],
        ]
    }

    #[inline]
    fn scale(self, w: f32) -> Self {
        [w * self[0], w * self[1], w * self[2], w * self[3]]
    }

    #[inline]
    fn clamp_unit(self) -> Self {
        self.map(|c| c.clamp(0.0, 1.0))
    }
}

impl Sample for f32 {
    const ZERO: Self = 0.0;

    #[inline]
    fn add(self, b: Self) -> Self {
        self + b
    }

    #[inline]
    fn scale(self, w: f32) -> Self {
        w * self
    }

    #[inline]
    fn clamp_unit(self) -> Self {
        self.clamp(0.0, 1.0)
    }
}

/// `Σ wᵢ·vᵢ` in order, sequentially, as the shader's loops sum: the same
/// order on every path of the CPU executor, so they agree bit for bit.
#[inline]
fn weighted<T: Sample>(terms: impl IntoIterator<Item = (f32, T)>) -> T {
    terms
        .into_iter()
        .fold(T::ZERO, |sum, (w, v)| sum.add(v.scale(w)))
}

/// `w · v`, per channel.
fn product(w: f32, v: [f32; 4]) -> [f32; 4] {
    v.scale(w)
}

/// A count as a signed coordinate (counts of texels in memory fit).
fn signed(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

fn width(r: TexelRect) -> usize {
    dimensions(r).map_or(0, |(w, _)| w)
}

#[cfg(test)]
fn height(r: TexelRect) -> usize {
    dimensions(r).map_or(0, |(_, h)| h)
}

fn intersect(a: TexelRect, b: TexelRect) -> TexelRect {
    TexelRect::new(
        a.x0.max(b.x0),
        a.y0.max(b.y0),
        a.x1.min(b.x1),
        a.y1.min(b.y1),
    )
}

fn grow(r: TexelRect, (x0, x1): (i64, i64), (y0, y1): (i64, i64)) -> TexelRect {
    TexelRect::new(
        r.x0.saturating_add(x0),
        r.y0.saturating_add(y0),
        r.x1.saturating_add(x1),
        r.y1.saturating_add(y1),
    )
}

fn bounds(region: &[TexelRect]) -> TexelRect {
    region
        .iter()
        .copied()
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
        .unwrap_or(TexelRect::new(0, 0, 0, 0))
}

impl Plan {
    /// The plan on `input` (transparent outside it), drawn over `output`.
    #[must_use]
    pub fn run(&self, input: &Image, output: TexelRect) -> Image {
        let stages = stage_supports(self.passes(), input.rect());
        let Some(drawn) = eval(self.passes(), &stages, input, output) else {
            let bounds: Vec<TexelRect> = stages.iter().map(|s| bounds(s)).collect();
            return stream::run(
                self.passes(),
                &bounds,
                output,
                &|x, y| input.at(x, y),
                false,
            );
        };
        let mut out = Image::new(output);
        for y in out.rect.y0..out.rect.y1 {
            for x in out.rect.x0..out.rect.x1 {
                out.set(x, y, drawn.at(x, y));
            }
        }
        out
    }

    /// Runs the plan over `output`, reading the finite input rectangle
    /// through `sample`, without materialising that rectangle as one 2D
    /// image.
    ///
    /// This is the exact fallback for a logical filter input represented by
    /// several storage windows. Every axis keeps the same in-order tap sums
    /// and staged `[1, 3, 3, 1] / 8` reductions as [`run`](Self::run), but
    /// retains only a bounded working set at each stage, independent of the
    /// input's dimensions and the distance between shadow and content.
    #[must_use]
    pub fn run_streamed<F>(&self, input: TexelRect, output: TexelRect, sample: F) -> Image
    where
        F: Fn(i64, i64) -> [f32; 4],
    {
        let supports = supports_rect(self.passes(), input);
        stream::run(self.passes(), &supports, output, &sample, false)
    }

    /// [`run_mirrored`](Self::run_mirrored) over one bounded output window,
    /// reading the finite backdrop box through `sample` without retaining
    /// that box. Every blur reflects at `bounds` before applying the same
    /// absolute-index reduction lattice and in-order tap sums as the image
    /// executor. Adjacent output windows are therefore storage partitions
    /// of one mirrored operation, not independent filters.
    ///
    /// The returned [`Image`] always covers `output`; texels outside `bounds`
    /// are transparent, matching [`run_mirrored_over`](Self::run_mirrored_over).
    #[must_use]
    pub fn run_mirrored_streamed<F>(&self, bounds: TexelRect, output: TexelRect, sample: F) -> Image
    where
        F: Fn(i64, i64) -> [f32; 4],
    {
        let supports = vec![bounds; self.passes().len() + 1];
        stream::run(self.passes(), &supports, output, &sample, true)
    }
}

impl Plan {
    /// The plan as a backdrop filter runs it (Filter Effects 2 §2.1): on the
    /// part of `input` within `bounds` (the pane's border box, texels),
    /// every pass cut to `bounds`, each blur reading its input mirrored
    /// across the box's edges (`edgeMode="mirror"`: index −1 reads 0, −2
    /// reads 1, periodically). Where the periodic blur is its box mean
    /// within tolerance ([`Axis::mirrored_mean`]), it is the mean, so an
    /// extreme σ costs nothing and reads nothing beyond the box.
    ///
    /// A drop shadow here reads transparent past the box: Filter Effects 2
    /// mirrors only `blur()` (`MIRROR_SHADOWS` is the one switch).
    ///
    /// # Panics
    ///
    /// If `bounds` holds more texels than memory can address.
    #[must_use]
    pub fn run_mirrored(&self, input: &Image, bounds: TexelRect) -> Image {
        self.run_mirrored_over(input, bounds, bounds)
    }

    /// Evaluates [`run_mirrored`](Self::run_mirrored) over only `output`,
    /// keeping every pass's working domain bounded to `(needed ∩ bounds)` so
    /// clipped strips of a large mirrored pane never allocate or filter the
    /// whole border box unless `mirrored_mean` or a blur's reach genuinely
    /// spans it. Falls back to [`run_mirrored_streamed`](Self::run_mirrored_streamed)
    /// if an intermediate cannot be allocated.
    #[must_use]
    pub fn run_mirrored_over(&self, input: &Image, bounds: TexelRect, output: TexelRect) -> Image {
        let needed = mirrored_domains(self, bounds, output);
        let Some(drawn) = eval_mirrored(self.passes(), &needed, input, bounds) else {
            return self.run_mirrored_streamed(bounds, output, |x, y| input.at(x, y));
        };
        let mut out = Image::new(output);
        if drawn.rect.is_empty() || output.is_empty() {
            return out;
        }
        let copy = intersect(drawn.rect, output);
        for y in copy.y0..copy.y1 {
            for x in copy.x0..copy.x1 {
                out.set(x, y, drawn.at(x, y));
            }
        }
        out
    }
}

/// Evaluates `passes` mirrored at `bounds`, each pass `i` reading `needed[i]`
/// and writing `needed[i + 1]`. Returns `None` if any intermediate cannot be
/// allocated.
fn eval_mirrored(
    passes: &[Pass],
    needed: &[TexelRect],
    input: &Image,
    bounds: TexelRect,
) -> Option<Image> {
    let first = needed[0];
    let mut current = Image::try_new(first)?;
    if bounds.is_empty() || needed.last().is_none_or(TexelRect::is_empty) {
        return Some(current);
    }
    for y in first.y0..first.y1 {
        for x in first.x0..first.x1 {
            current.set(x, y, input.at(x, y));
        }
    }
    for (i, pass) in passes.iter().enumerate() {
        let rect = needed[i + 1];
        current = match pass {
            Pass::Matrix(matrix) => {
                let mut out = Image::try_new(rect)?;
                for y in rect.y0..rect.y1 {
                    for x in rect.x0..rect.x1 {
                        out.set(x, y, matrix.apply(current.at(x, y)));
                    }
                }
                out
            }
            Pass::Blur(blur) => try_mirrored_over(&current, blur.x(), blur.y(), rect, bounds)?,
            Pass::Shadow(shadow) => {
                let alpha = AlphaImage::from_alpha(&current);
                let blurred = if MIRROR_SHADOWS {
                    try_mirrored_alpha_over(&alpha, shadow.x(), shadow.y(), rect, bounds)?
                } else {
                    try_blur_alpha(&alpha, shadow.x(), shadow.y(), rect)?
                };
                merge_shadow(&current, &blurred, shadow.color(), rect)?
            }
            Pass::TextShadows(shadows) => {
                let orig_alpha = AlphaImage::from_alpha(&current);
                let mut acc = current;
                for shadow in shadows {
                    let blurred = if MIRROR_SHADOWS {
                        try_mirrored_alpha_over(&orig_alpha, shadow.x(), shadow.y(), rect, bounds)?
                    } else {
                        try_blur_alpha(&orig_alpha, shadow.x(), shadow.y(), rect)?
                    };
                    acc = merge_shadow(&acc, &blurred, shadow.color(), rect)?;
                }
                acc
            }
        };
    }
    Some(current)
}

/// Exact half-open span `[in_lo, in_hi) ⊆ [m_lo, m_hi)` reached by reflecting
/// every integer in the inclusive range `[raw_lo, raw_hi]` across `[m_lo, m_hi)`.
pub(crate) fn reflect_span(raw_lo: i64, raw_hi: i64, m_lo: i64, m_hi: i64) -> (i64, i64) {
    let n = i128::from(m_hi) - i128::from(m_lo);
    if n <= 0 || raw_lo > raw_hi {
        return (m_lo, m_lo);
    }
    let lo128 = i128::from(m_lo);
    let u0 = i128::from(raw_lo) - lo128;
    let u1 = i128::from(raw_hi) - lo128;
    let b0 = u0.div_euclid(n);
    let b1 = u1.div_euclid(n);
    if b1 - b0 >= 2 {
        return (m_lo, m_hi);
    }
    let t0 = i128::from(reflect(raw_lo, m_lo, m_hi)) - lo128;
    let t1 = i128::from(reflect(raw_hi, m_lo, m_hi)) - lo128;
    let (min_t, max_t) = if b0 == b1 {
        (t0.min(t1), t0.max(t1))
    } else if b0.rem_euclid(2) == 0 {
        (t0.min(t1), n - 1)
    } else {
        (0, t0.max(t1))
    };
    let in_lo = i64::try_from(lo128 + min_t).expect("reflected bound fits");
    let in_hi = i64::try_from(lo128 + max_t + 1).expect("reflected bound fits");
    (in_lo, in_hi)
}

/// Exact half-open level ranges `[(l_lo, l_hi); halvings]` (level 1 at index 0
/// up to level `halvings` at index `halvings - 1`) and blurred range
/// `(b_lo, b_hi_excl)` required to reconstruct `out_lo..out_hi` for a reduced
/// axis (`axis.halvings() > 0`).
pub(crate) fn reduced_level_ranges(
    axis: &Axis,
    out_lo: i64,
    out_hi: i64,
) -> (Vec<(i64, i64)>, (i64, i64)) {
    let h = axis.halvings() as usize;
    debug_assert!(h > 0 && out_hi > out_lo);
    let taps = axis.taps();
    let count = i64::try_from(taps.weights().len()).unwrap_or(0);
    let (b_lo, _) = axis.reconstruction(out_lo).expect("reduced");
    let (b_hi, _) = axis.reconstruction(out_hi - 1).expect("reduced");
    let b_hi_excl = b_hi.saturating_add(4);
    let mut ranges = vec![(0_i64, 0_i64); h];
    ranges[h - 1] = (
        b_lo.saturating_add(taps.first()),
        b_hi_excl
            .saturating_sub(1)
            .saturating_add(taps.first())
            .saturating_add(count),
    );
    for s in (0..h - 1).rev() {
        let (c_lo, c_hi) = ranges[s + 1];
        ranges[s] = (
            c_lo.saturating_mul(2).saturating_sub(1),
            c_hi.saturating_sub(1).saturating_mul(2).saturating_add(3),
        );
    }
    (ranges, (b_lo, b_hi_excl))
}

/// Exact inclusive level-0 raw coordinate span read by `axis` over `out_lo..out_hi`.
pub(crate) fn axis_raw_span(axis: &Axis, out_lo: i64, out_hi: i64) -> (i64, i64) {
    if out_hi <= out_lo {
        return (1, 0);
    }
    let taps = axis.taps();
    let count = i64::try_from(taps.weights().len()).unwrap_or(0);
    if count == 0 {
        return (1, 0);
    }
    if axis.halvings() == 0 {
        let raw_lo = out_lo.saturating_add(taps.first());
        let raw_hi = (out_hi - 1)
            .saturating_add(taps.first())
            .saturating_add(count - 1);
        return (raw_lo, raw_hi);
    }
    let (ranges, _) = reduced_level_ranges(axis, out_lo, out_hi);
    let (l1_lo, l1_hi) = ranges[0];
    (
        l1_lo.saturating_mul(2).saturating_sub(1),
        l1_hi.saturating_sub(1).saturating_mul(2).saturating_add(2),
    )
}

/// Exact half-open input span inside `[m_lo, m_hi)` needed by mirrored `axis`
/// to produce `out_lo..out_hi`.
pub(crate) fn mirrored_axis_input(
    axis: &Axis,
    out_lo: i64,
    out_hi: i64,
    m_lo: i64,
    m_hi: i64,
) -> (i64, i64) {
    if out_hi <= out_lo || m_hi <= m_lo {
        return (m_lo, m_lo);
    }
    let n = m_hi.abs_diff(m_lo);
    if axis.mirrored_mean(n) {
        return (m_lo, m_hi);
    }
    let (raw_lo, raw_hi) = axis_raw_span(axis, out_lo, out_hi);
    reflect_span(raw_lo, raw_hi, m_lo, m_hi)
}

/// Per-stage bounded working domains (`len == plan.passes().len() + 1`) for a
/// mirrored `plan` inside `mirror` producing `target`. Every domain is
/// contained in `mirror`, spanning the full `mirror` along an axis only when
/// `mirrored_mean` or a blur's reach genuinely requires it.
pub(crate) fn mirrored_domains(
    plan: &Plan,
    mirror: TexelRect,
    target: TexelRect,
) -> Vec<TexelRect> {
    let n = plan.passes().len();
    let mut needed = vec![TexelRect::new(0, 0, 0, 0); n + 1];
    needed[n] = intersect(target, mirror);
    for i in (0..n).rev() {
        let out = needed[i + 1];
        if out.is_empty() {
            continue;
        }
        needed[i] = match &plan.passes()[i] {
            Pass::Matrix(_) => out,
            Pass::Blur(blur) => {
                let (x0, x1) = mirrored_axis_input(blur.x(), out.x0, out.x1, mirror.x0, mirror.x1);
                let (y0, y1) = mirrored_axis_input(blur.y(), out.y0, out.y1, mirror.y0, mirror.y1);
                TexelRect::new(x0, y0, x1, y1)
            }
            Pass::Shadow(shadow) => {
                let grown = intersect(grow(out, shadow.x().window(), shadow.y().window()), mirror);
                if grown.is_empty() {
                    out
                } else {
                    TexelRect::new(
                        out.x0.min(grown.x0),
                        out.y0.min(grown.y0),
                        out.x1.max(grown.x1),
                        out.y1.max(grown.y1),
                    )
                }
            }
            Pass::TextShadows(shadows) => shadows.iter().fold(out, |acc, shadow| {
                let grown = intersect(grow(out, shadow.x().window(), shadow.y().window()), mirror);
                if grown.is_empty() {
                    acc
                } else {
                    TexelRect::new(
                        acc.x0.min(grown.x0),
                        acc.y0.min(grown.y0),
                        acc.x1.max(grown.x1),
                        acc.y1.max(grown.y1),
                    )
                }
            }),
        };
    }
    needed
}

/// Whether a drop shadow in a backdrop filter reads its input mirrored too
/// (`false`: Filter Effects 2 mirrors only `blur()`, so a shadow reads
/// transparent past the box).
pub(crate) const MIRROR_SHADOWS: bool = false;

/// The index `i` reads in a box `lo..hi` extended by mirroring.
///
/// Computed in `i128` so arbitrary `i64` coordinates (including `i64::MIN`
/// and `i64::MAX`) never overflow; returns `lo` if `hi <= lo`.
fn reflect(i: i64, lo: i64, hi: i64) -> i64 {
    let lo128 = i128::from(lo);
    let n = i128::from(hi) - lo128;
    if n <= 0 {
        return lo;
    }
    let period = 2 * n;
    let m = (i128::from(i) - lo128).rem_euclid(period);
    let reflected = if m < n {
        lo128 + m
    } else {
        lo128 + period - 1 - m
    };
    i64::try_from(reflected).expect("reflected index lies inside lo..hi")
}

/// The `0..n` offset that absolute coordinate `i` reads in a box `lo..hi`
/// (`n = hi - lo > 0`) extended by mirroring.
fn reflect_offset(i: i128, lo: i64, hi: i64) -> usize {
    let lo128 = i128::from(lo);
    let n = i128::from(hi) - lo128;
    debug_assert!(n > 0);
    let period = 2 * n;
    let m = (i - lo128).rem_euclid(period);
    let offset = if m < n { m } else { period - 1 - m };
    usize::try_from(offset).expect("reflected offset fits in line length")
}

/// Allocates a buffer of `len` copies of `T::ZERO`, returning `None` if
/// memory cannot hold it.
fn try_zeroed<T: Sample>(len: usize) -> Option<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, T::ZERO);
    Some(buf)
}

/// Reusable buffers for one axis's reduction levels and reduced blur, so a
/// separable pass allocates them once, not once per line.
struct Scratch<T> {
    level: Vec<T>,
    next: Vec<T>,
    blurred: Vec<T>,
    out: Vec<T>,
}

impl<T> Scratch<T> {
    fn new() -> Self {
        Self {
            level: Vec::new(),
            next: Vec::new(),
            blurred: Vec::new(),
            out: Vec::new(),
        }
    }
}

/// A separable blur of `source` (over `src_area ⊆ mirror`) with edges mirrored
/// across `mirror`, evaluated over only `out_area ⊆ mirror`, clamped.
fn try_mirrored_samples_over<T: Sample>(
    src_area: TexelRect,
    source: &[T],
    along_x: &Axis,
    along_y: &Axis,
    out_area: TexelRect,
    mirror: TexelRect,
) -> Option<Vec<T>> {
    let (out_w, out_h) = dimensions(out_area)?;
    let out_len = out_w.checked_mul(out_h)?;
    if out_len == 0 {
        return Some(Vec::new());
    }
    let (src_w, src_h) = dimensions(src_area)?;
    if src_w == 0 || src_h == 0 {
        return try_zeroed::<T>(out_len);
    }
    let mut scratch = Scratch::new();
    let mut transposed = try_zeroed::<T>(out_w.checked_mul(src_h)?)?;
    for row in 0..src_h {
        let line = &source[row * src_w..(row + 1) * src_w];
        mirrored_line_over_into(
            along_x,
            line,
            src_area.x0,
            out_area.x0,
            out_area.x1,
            mirror.x0,
            mirror.x1,
            &mut scratch,
        );
        for (col, &value) in scratch.out.iter().enumerate() {
            transposed[col * src_h + row] = value;
        }
    }
    let mut out = try_zeroed::<T>(out_len)?;
    for col in 0..out_w {
        let line = &transposed[col * src_h..(col + 1) * src_h];
        mirrored_line_over_into(
            along_y,
            line,
            src_area.y0,
            out_area.y0,
            out_area.y1,
            mirror.y0,
            mirror.y1,
            &mut scratch,
        );
        for (row, &value) in scratch.out.iter().enumerate() {
            out[row * out_w + col] = value.clamp_unit();
        }
    }
    Some(out)
}

/// A separable blur of `source` (over a sub-rect of `mirror`) with edges
/// mirrored across `mirror`, evaluated over only `out_area`, clamped.
fn try_mirrored_over(
    source: &Image,
    along_x: &Axis,
    along_y: &Axis,
    out_area: TexelRect,
    mirror: TexelRect,
) -> Option<Image> {
    let texels = try_mirrored_samples_over(
        source.rect(),
        &source.texels,
        along_x,
        along_y,
        out_area,
        mirror,
    )?;
    let rect = if out_area.is_empty() {
        TexelRect::new(out_area.x0, out_area.y0, out_area.x0, out_area.y0)
    } else {
        out_area
    };
    Some(Image { rect, texels })
}

/// Single-channel mirrored blur of `source` over `out_area` within `mirror`, clamped.
fn try_mirrored_alpha_over(
    source: &AlphaImage,
    along_x: &Axis,
    along_y: &Axis,
    out_area: TexelRect,
    mirror: TexelRect,
) -> Option<AlphaImage> {
    let values = try_mirrored_samples_over(
        source.rect(),
        &source.values,
        along_x,
        along_y,
        out_area,
        mirror,
    )?;
    let rect = if out_area.is_empty() {
        TexelRect::new(out_area.x0, out_area.y0, out_area.x0, out_area.y0)
    } else {
        out_area
    };
    Some(AlphaImage { rect, values })
}

/// One axis over `out_lo..out_hi` inside mirror box `m_lo..m_hi`, reading from
/// `line` (covering `src_lo..src_lo + line.len()`), into `scratch.out`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn mirrored_line_over_into<T: Sample>(
    axis: &Axis,
    line: &[T],
    src_lo: i64,
    out_lo: i64,
    out_hi: i64,
    m_lo: i64,
    m_hi: i64,
    scratch: &mut Scratch<T>,
) {
    scratch.out.clear();
    if out_hi <= out_lo || m_hi <= m_lo || line.is_empty() {
        return;
    }
    let full_box = src_lo == m_lo && i128::from(m_hi) - i128::from(m_lo) == line.len() as i128;
    if full_box && out_lo == m_lo && out_hi == m_hi {
        mirrored_line_into(axis, line, m_lo, m_hi, scratch);
        return;
    }
    let n = m_hi.abs_diff(m_lo);
    let out_len = usize::try_from(out_hi - out_lo).expect("addressable output span");
    if axis.mirrored_mean(n) {
        debug_assert!(full_box);
        let weight = (1.0 / n as f64) as f32;
        let mean = weighted(line.iter().map(|&v| (weight, v)));
        scratch.out.resize(out_len, mean);
        return;
    }
    let taps = axis.taps();
    if axis.halvings() == 0 {
        scratch.out.extend((out_lo..out_hi).map(|x| {
            weighted((taps.first()..).zip(taps.weights()).map(|(offset, &w)| {
                let r = reflect(x.saturating_add(offset), m_lo, m_hi);
                let at = usize::try_from(r - src_lo).expect("reflected tap inside source slice");
                (w, line[at])
            }))
        }));
        return;
    }
    let (ranges, (b_lo, b_hi_excl)) = reduced_level_ranges(axis, out_lo, out_hi);
    let (l1_lo, l1_hi) = ranges[0];
    // When we hold the whole box and the windowed level-1 span exceeds `n`,
    // evaluate the periodic halvings in `O(n)` and reconstruct only `out_lo..out_hi`.
    if full_box && l1_hi.abs_diff(l1_lo) >= n {
        let mut period = line.len();
        scratch.level.clear();
        scratch.level.extend((0..period).map(|t| {
            let base = 2 * t as i128;
            weighted(
                [-1_i128, 0, 1, 2]
                    .into_iter()
                    .zip(HALVING)
                    .map(|(offset, h)| (h, line[reflect_offset(base + offset, m_lo, m_hi)])),
            )
        }));
        for _ in 1..axis.halvings() {
            let next_period = if period.is_multiple_of(2) {
                period / 2
            } else {
                period
            };
            let level = &scratch.level;
            scratch.next.clear();
            scratch.next.extend((0..next_period).map(|t| {
                weighted(
                    [-1_isize, 0, 1, 2]
                        .into_iter()
                        .zip(HALVING)
                        .map(|(offset, h)| {
                            let at =
                                (2 * t.cast_signed() + offset).rem_euclid(period.cast_signed());
                            (h, level[at as usize])
                        }),
                )
            }));
            std::mem::swap(&mut scratch.level, &mut scratch.next);
            period = next_period;
        }
        let level = &scratch.level;
        let periodic = |m: i64| level[m.rem_euclid(signed(period)) as usize];
        scratch.blurred.clear();
        scratch.blurred.extend((b_lo..b_hi_excl).map(|m| {
            weighted(
                (taps.first()..)
                    .zip(taps.weights())
                    .map(|(offset, &w)| (w, periodic(m + offset))),
            )
        }));
    } else {
        scratch.level.clear();
        scratch.level.extend((l1_lo..l1_hi).map(|j| {
            weighted(
                [-1_i64, 0, 1, 2]
                    .into_iter()
                    .zip(HALVING)
                    .map(|(offset, h)| {
                        let r = reflect(j.saturating_mul(2).saturating_add(offset), m_lo, m_hi);
                        let at =
                            usize::try_from(r - src_lo).expect("reflected halve tap inside slice");
                        (h, line[at])
                    }),
            )
        }));
        for s in 1..ranges.len() {
            let prev_lo = ranges[s - 1].0;
            let (cur_lo, cur_hi) = ranges[s];
            let level = &scratch.level;
            scratch.next.clear();
            scratch.next.extend((cur_lo..cur_hi).map(|j| {
                weighted(
                    [-1_i64, 0, 1, 2]
                        .into_iter()
                        .zip(HALVING)
                        .map(|(offset, h)| {
                            let at = usize::try_from(
                                j.saturating_mul(2).saturating_add(offset) - prev_lo,
                            )
                            .expect("halve tap inside previous level");
                            (h, level[at])
                        }),
                )
            }));
            std::mem::swap(&mut scratch.level, &mut scratch.next);
        }
        let lh_lo = ranges[ranges.len() - 1].0;
        let level = &scratch.level;
        scratch.blurred.clear();
        scratch.blurred.extend((b_lo..b_hi_excl).map(|m| {
            weighted((taps.first()..).zip(taps.weights()).map(|(offset, &w)| {
                let at = usize::try_from(m.saturating_add(offset) - lh_lo)
                    .expect("tap inside reduced level");
                (w, level[at])
            }))
        }));
    }
    let blurred = &scratch.blurred;
    scratch.out.extend((out_lo..out_hi).map(|x| {
        let (m, weights) = axis.reconstruction(x).expect("reduced");
        weighted((m..).zip(weights).map(|(sample, w)| {
            let at = usize::try_from(sample - b_lo).expect("reconstruct inside blurred");
            (w, blurred[at])
        }))
    }));
}

/// One axis over a line of `lo..hi`, mirrored at its ends, into
/// `scratch.out`: its mean where that is within tolerance, otherwise
/// evaluated directly on the periodic mirrored signal (period `2n` at full
/// resolution, halved periodically at each reduction level, as the GPU
/// shader's `periodic_axis` does) in `O(n)` memory whatever σ is.
fn mirrored_line_into<T: Sample>(
    axis: &Axis,
    line: &[T],
    lo: i64,
    hi: i64,
    scratch: &mut Scratch<T>,
) {
    let n = line.len();
    scratch.out.clear();
    if n == 0 {
        return;
    }
    if axis.mirrored_mean(n as u64) {
        let weight = (1.0 / n as f64) as f32;
        let mean = weighted(line.iter().map(|&v| (weight, v)));
        scratch.out.resize(n, mean);
        return;
    }
    let taps = axis.taps();
    if axis.halvings() == 0 {
        scratch.out.extend((0..n).map(|i| {
            let x = i128::from(lo) + i as i128;
            weighted(
                (taps.first()..)
                    .zip(taps.weights())
                    .map(|(offset, &w)| (w, line[reflect_offset(x + i128::from(offset), lo, hi)])),
            )
        }));
        return;
    }
    // Periodic halvings: period `n` after the first halving of the
    // `2n`-periodic mirrored box, then halved whenever even.
    let mut period = n;
    scratch.level.clear();
    scratch.level.extend((0..period).map(|t| {
        let base = 2 * t as i128;
        weighted(
            [-1_i128, 0, 1, 2]
                .into_iter()
                .zip(HALVING)
                .map(|(offset, h)| (h, line[reflect_offset(base + offset, lo, hi)])),
        )
    }));
    for _ in 1..axis.halvings() {
        let next_period = if period.is_multiple_of(2) {
            period / 2
        } else {
            period
        };
        let level = &scratch.level;
        scratch.next.clear();
        scratch.next.extend((0..next_period).map(|t| {
            weighted(
                [-1_isize, 0, 1, 2]
                    .into_iter()
                    .zip(HALVING)
                    .map(|(offset, h)| {
                        let at = (2 * t.cast_signed() + offset).rem_euclid(period.cast_signed());
                        (h, level[at as usize])
                    }),
            )
        }));
        std::mem::swap(&mut scratch.level, &mut scratch.next);
        period = next_period;
    }
    // The reduced Gaussian over the samples the outputs reconstruct from.
    let last_x = lo + signed(n - 1);
    let (m_lo, _) = axis.reconstruction(lo).expect("reduced");
    let (m_hi, _) = axis.reconstruction(last_x).expect("reduced");
    let level = &scratch.level;
    let periodic = |m: i64| level[m.rem_euclid(signed(period)) as usize];
    scratch.blurred.clear();
    scratch.blurred.extend((m_lo..=m_hi + 3).map(|m| {
        weighted(
            (taps.first()..)
                .zip(taps.weights())
                .map(|(offset, &w)| (w, periodic(m + offset))),
        )
    }));
    // The B-spline back to full resolution.
    let blurred = &scratch.blurred;
    scratch.out.extend((lo..=last_x).map(|x| {
        let (m, weights) = axis.reconstruction(x).expect("reduced");
        weighted(
            (m..)
                .zip(weights)
                .map(|(sample, w)| (w, blurred[(sample - m_lo) as usize])),
        )
    }));
}

#[cfg(test)]
pub(crate) fn mirrored_line(axis: &Axis, line: &[[f32; 4]], lo: i64, hi: i64) -> Vec<[f32; 4]> {
    let mut scratch = Scratch::new();
    mirrored_line_into(axis, line, lo, hi, &mut scratch);
    scratch.out
}

#[cfg(test)]
pub(crate) fn reflect_for_test(i: i64, lo: i64, hi: i64) -> i64 {
    reflect(i, lo, hi)
}

#[cfg(test)]
pub(crate) fn axis_for_test(
    axis: &Axis,
    line: &[[f32; 4]],
    first: i64,
    out_first: i64,
    count: usize,
) -> Vec<[f32; 4]> {
    let mut scratch = Scratch::new();
    axis_into(axis, line, first, out_first, count, &mut scratch);
    scratch.out
}

#[cfg(test)]
thread_local! {
    /// Texels of pass output the executor has computed on this thread
    /// (each pass's output area, summed): the work `Plan::run` does.
    pub(crate) static EVALUATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Largest single `gather_alpha` allocation (in texels) observed on this thread.
    pub(crate) static MAX_GATHER_ALPHA_TEXELS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Where each pass's input can be non-zero, and (last) the plan's output:
/// bounding boxes of the extents, pass by pass.
#[cfg(test)]
fn supports(passes: &[Pass], input: &Image) -> Vec<TexelRect> {
    supports_rect(passes, input.rect())
}

fn stage_supports(passes: &[Pass], input: TexelRect) -> Vec<Vec<TexelRect>> {
    let mut supports = Vec::with_capacity(passes.len() + 1);
    let mut support = super::chain::simplify(vec![input]);
    for pass in passes {
        supports.push(support.clone());
        support = extent_of_passes(std::slice::from_ref(pass), &support);
    }
    supports.push(support);
    supports
}

fn supports_rect(passes: &[Pass], input: TexelRect) -> Vec<TexelRect> {
    stage_supports(passes, input)
        .into_iter()
        .map(|support| bounds(&support))
        .collect()
}

/// Pairwise non-empty intersections of two disjoint region lists.
fn cut_regions(region: &[TexelRect], support: &[TexelRect]) -> Vec<TexelRect> {
    let mut out = Vec::new();
    for &r in region {
        for &s in support {
            let hit = intersect(r, s);
            if !hit.is_empty() {
                out.push(hit);
            }
        }
    }
    out
}

/// The plan's passes on `input`, over `output` cut to the output's support.
/// Returns `None` if an intermediate image cannot be allocated, allowing
/// `Plan::run` to fall back cleanly to the streamed executor.
///
/// Each pass runs once: first, back from `output`, the
/// region of each stage the rest of the chain reads (its windows; for a
/// shadow both its content and its blurred alpha), merged where parts meet
/// and cut to where the stage can be non-zero (keeping disconnected regions
/// separate so empty gaps between source and distant shadows never inflate
/// intermediates); then, forward, each pass over its stage's region from the
/// stage before. A texel's value depends only on its position (every sum is
/// anchored to absolute indices and the windows are conservative), so this
/// computes exactly what evaluating each pass afresh for every reader would,
/// without the work growing with the number of readers (a chain of shadows
/// was exponential).
fn eval(
    passes: &[Pass],
    supports: &[Vec<TexelRect>],
    input: &Image,
    output: TexelRect,
) -> Option<Image> {
    let n = passes.len();
    let mut needed: Vec<Vec<TexelRect>> = vec![Vec::new(); n + 1];
    needed[n] = cut_regions(&[output], &supports[n]);
    for k in (0..n).rev() {
        if needed[k + 1].is_empty() {
            continue;
        }
        let windows = Plan::windows(&passes[k]);
        let grown = needed[k + 1]
            .iter()
            .flat_map(|r| {
                windows
                    .as_slice()
                    .iter()
                    .map(move |&(wx, wy)| grow(*r, wx, wy))
            })
            .collect();
        needed[k] = cut_regions(&super::chain::simplify(grown), &supports[k]);
    }
    let mut stage: Vec<Image> = needed[0]
        .iter()
        .map(|&r| gather(&[input], r))
        .collect::<Option<Vec<_>>>()?;
    for (k, pass) in passes.iter().enumerate() {
        let before: Vec<&Image> = stage.iter().collect();
        let next = needed[k + 1]
            .iter()
            .map(|&rect| -> Option<Image> {
                #[cfg(test)]
                EVALUATED.with(|e| e.set(e.get() + (width(rect) * height(rect)) as u64));
                match pass {
                    Pass::Matrix(matrix) => {
                        let mut out = gather(&before, rect)?;
                        for texel in &mut out.texels {
                            *texel = matrix.apply(*texel);
                        }
                        Some(out)
                    }
                    Pass::Blur(blur) => {
                        let read = grow(rect, blur.x().window(), blur.y().window());
                        let source = gather(&before, bounds(&cut_regions(&[read], &supports[k])))?;
                        try_separable(&source, blur.x(), blur.y(), rect)
                    }
                    Pass::Shadow(shadow) => {
                        let content = gather(&before, bounds(&cut_regions(&[rect], &supports[k])))?;
                        let read = grow(rect, shadow.x().window(), shadow.y().window());
                        let source =
                            gather_alpha(&before, bounds(&cut_regions(&[read], &supports[k])))?;
                        let blurred = try_blur_alpha(&source, shadow.x(), shadow.y(), rect)?;
                        merge_shadow(&content, &blurred, shadow.color(), rect)
                    }
                    Pass::TextShadows(shadows) => {
                        let mut acc = gather(&before, bounds(&cut_regions(&[rect], &supports[k])))?;
                        let reads: Vec<TexelRect> = shadows
                            .iter()
                            .map(|shadow| {
                                let read = grow(rect, shadow.x().window(), shadow.y().window());
                                bounds(&cut_regions(&[read], &supports[k]))
                            })
                            .collect();
                        let union = bounds(&reads);
                        if !union.is_empty() {
                            if should_share_text_shadow_alpha(&reads, union) {
                                let orig_alpha = gather_alpha(&before, union)?;
                                for (shadow, read) in shadows.iter().zip(reads) {
                                    if read.is_empty() {
                                        continue;
                                    }
                                    let blurred =
                                        try_blur_alpha(&orig_alpha, shadow.x(), shadow.y(), rect)?;
                                    acc = merge_shadow(&acc, &blurred, shadow.color(), rect)?;
                                }
                            } else {
                                for (shadow, read) in shadows.iter().zip(reads) {
                                    if read.is_empty() {
                                        continue;
                                    }
                                    let orig_alpha = gather_alpha(&before, read)?;
                                    let blurred =
                                        try_blur_alpha(&orig_alpha, shadow.x(), shadow.y(), rect)?;
                                    acc = merge_shadow(&acc, &blurred, shadow.color(), rect)?;
                                }
                            }
                        }
                        Some(acc)
                    }
                }
            })
            .collect::<Option<Vec<_>>>()?;
        stage = next;
    }
    let parts: Vec<&Image> = stage.iter().collect();
    gather(&parts, bounds(&cut_regions(&[output], &supports[n])))
}

/// `parts` (disjoint) over `rect`, transparent where none covers it.
fn gather(parts: &[&Image], rect: TexelRect) -> Option<Image> {
    let mut out = Image::try_new(rect)?;
    if rect.is_empty() {
        return Some(out);
    }
    for part in parts {
        let r = intersect(part.rect, rect);
        if r.is_empty() {
            continue;
        }
        let columns = width(r);
        for y in r.y0..r.y1 {
            let from = part.index(r.x0, y).expect("inside the part");
            let to = out.index(r.x0, y).expect("inside the image");
            out.texels[to..to + columns].copy_from_slice(&part.texels[from..from + columns]);
        }
    }
    Some(out)
}

/// Exact area of `r` in texels using `u128` to avoid overflow on wide coordinates.
fn rect_area_u128(r: TexelRect) -> u128 {
    if r.is_empty() {
        0
    } else {
        let w = (i128::from(r.x1) - i128::from(r.x0)).max(0) as u128;
        let h = (i128::from(r.y1) - i128::from(r.y0)).max(0) as u128;
        w * h
    }
}

/// Shares one `gather_alpha` buffer over `union` only when its area is at most
/// twice the sum of the individual read areas; distant disjoint shadows gather
/// their tight read rectangles independently instead of allocating empty gap.
fn should_share_text_shadow_alpha(reads: &[TexelRect], union: TexelRect) -> bool {
    if union.is_empty() {
        return false;
    }
    let union_area = rect_area_u128(union);
    let sum_area = reads
        .iter()
        .fold(0_u128, |acc, &r| acc.saturating_add(rect_area_u128(r)));
    union_area <= sum_area.saturating_mul(2)
}

/// Extracts only the alpha channel of `parts` (disjoint) over `rect`, `0.0`
/// where none covers it.
fn gather_alpha(parts: &[&Image], rect: TexelRect) -> Option<AlphaImage> {
    #[cfg(test)]
    if !rect.is_empty() {
        let area = (width(rect) as u64).saturating_mul(height(rect) as u64);
        MAX_GATHER_ALPHA_TEXELS.with(|m| m.set(m.get().max(area)));
    }
    let mut out = AlphaImage::try_new(rect)?;
    if rect.is_empty() {
        return Some(out);
    }
    for part in parts {
        let r = intersect(part.rect, rect);
        if r.is_empty() {
            continue;
        }
        let columns = width(r);
        for y in r.y0..r.y1 {
            let from = part.index(r.x0, y).expect("inside the part");
            let to = out.index(r.x0, y).expect("inside the alpha image");
            for (dst, src) in out.values[to..to + columns]
                .iter_mut()
                .zip(&part.texels[from..from + columns])
            {
                *dst = src[3];
            }
        }
    }
    Some(out)
}

/// A drop shadow's merge over `rect`: the content over its colour times
/// the blurred, moved alpha.
fn merge_shadow(
    content: &Image,
    blurred: &AlphaImage,
    color: [f32; 4],
    rect: TexelRect,
) -> Option<Image> {
    let mut out = Image::try_new(rect)?;
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let input = content.at(x, y);
            let s = blurred.at(x, y);
            let texel = std::array::from_fn(|c| {
                (input[c] + color[c] * s * (1.0 - input[3])).clamp(0.0, 1.0)
            });
            out.set(x, y, texel);
        }
    }
    Some(out)
}

/// The streamed executor's first form: each pass evaluated afresh
/// for every reader (a shadow evaluates the passes before it twice). The
/// reference the forward evaluation is compared with, bit for bit.
#[cfg(test)]
pub(crate) fn run_recursive(plan: &Plan, input: &Image, output: TexelRect) -> Image {
    let supports = supports(plan.passes(), input);
    let mut out = Image::new(output);
    let drawn = eval_recursive(plan.passes(), &supports, input, output);
    for y in out.rect.y0..out.rect.y1 {
        for x in out.rect.x0..out.rect.x1 {
            out.set(x, y, drawn.at(x, y));
        }
    }
    out
}

/// The first `passes.len()` passes over `rect`, cut to their support.
#[cfg(test)]
fn eval_recursive(
    passes: &[Pass],
    supports: &[TexelRect],
    input: &Image,
    rect: TexelRect,
) -> Image {
    let eval = eval_recursive;
    let n = passes.len();
    let rect = intersect(rect, supports[n]);
    if rect.is_empty() {
        return Image::new(rect);
    }
    let Some((last, before)) = passes.split_last() else {
        let mut out = Image::new(rect);
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                out.set(x, y, input.at(x, y));
            }
        }
        return out;
    };
    match last {
        Pass::Matrix(matrix) => {
            let mut out = eval(before, supports, input, rect);
            for texel in &mut out.texels {
                *texel = matrix.apply(*texel);
            }
            out
        }
        Pass::Blur(blur) => {
            let source = eval(
                before,
                supports,
                input,
                grow(rect, blur.x().window(), blur.y().window()),
            );
            try_separable(&source, blur.x(), blur.y(), rect).expect("an addressable blur")
        }
        Pass::Shadow(shadow) => {
            let content = eval(before, supports, input, rect);
            let source = eval(
                before,
                supports,
                input,
                grow(rect, shadow.x().window(), shadow.y().window()),
            );
            // Reference keeps the original 4-channel separable path so
            // `evaluating_each_pass_once_changes_no_bit` proves the
            // 1-channel shadow blur is bit-for-bit identical on alpha.
            let blurred =
                try_separable(&source, shadow.x(), shadow.y(), rect).expect("an addressable blur");
            let color = shadow.color();
            let mut out = Image::new(rect);
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let input = content.at(x, y);
                    let s = blurred.at(x, y)[3];
                    let texel = std::array::from_fn(|c| {
                        (input[c] + color[c] * s * (1.0 - input[3])).clamp(0.0, 1.0)
                    });
                    out.set(x, y, texel);
                }
            }
            out
        }
        Pass::TextShadows(shadows) => {
            let mut acc = eval(before, supports, input, rect);
            for shadow in shadows {
                let source = eval(
                    before,
                    supports,
                    input,
                    grow(rect, shadow.x().window(), shadow.y().window()),
                );
                let blurred = try_separable(&source, shadow.x(), shadow.y(), rect)
                    .expect("an addressable blur");
                let color = shadow.color();
                let mut next = Image::new(rect);
                for y in rect.y0..rect.y1 {
                    for x in rect.x0..rect.x1 {
                        let cur = acc.at(x, y);
                        let s = blurred.at(x, y)[3];
                        let texel = std::array::from_fn(|c| {
                            (cur[c] + color[c] * s * (1.0 - cur[3])).clamp(0.0, 1.0)
                        });
                        next.set(x, y, texel);
                    }
                }
                acc = next;
            }
            acc
        }
    }
}

/// A separable blur of `source` (over `s`) along `x` and `y` over `rect`:
/// the x axis on every row the y axis can read (kept transposed, so the y
/// axis reads each column contiguously), then the y axis, each result
/// clamped to `0..=1` (§9.1).
fn try_separable_samples<T: Sample>(
    s: TexelRect,
    source: &[T],
    x: &Axis,
    y: &Axis,
    rect: TexelRect,
) -> Option<Vec<T>> {
    let (out_w, out_h) = dimensions(rect)?;
    let out_len = out_w.checked_mul(out_h)?;
    let mut out = try_zeroed::<T>(out_len)?;
    if s.is_empty() || out_len == 0 {
        return Some(out);
    }
    let (src_w, src_h) = dimensions(s)?;
    let mut scratch = Scratch::new();
    // The x axis: output columns, every source row, stored column-major.
    let mut transposed = try_zeroed::<T>(out_w.checked_mul(src_h)?)?;
    for row in 0..src_h {
        let line = &source[row * src_w..(row + 1) * src_w];
        axis_into(x, line, s.x0, rect.x0, out_w, &mut scratch);
        for (col, &value) in scratch.out.iter().enumerate() {
            transposed[col * src_h + row] = value;
        }
    }
    // The y axis: each output column.
    for col in 0..out_w {
        let line = &transposed[col * src_h..(col + 1) * src_h];
        axis_into(y, line, s.y0, rect.y0, out_h, &mut scratch);
        for (row, &value) in scratch.out.iter().enumerate() {
            out[row * out_w + col] = value.clamp_unit();
        }
    }
    Some(out)
}

/// A separable blur of `source` over `rect`, returning `None` if an
/// intermediate cannot be allocated.
fn try_separable(source: &Image, x: &Axis, y: &Axis, rect: TexelRect) -> Option<Image> {
    let texels = try_separable_samples(source.rect(), &source.texels, x, y, rect)?;
    let rect = if rect.is_empty() {
        TexelRect::new(rect.x0, rect.y0, rect.x0, rect.y0)
    } else {
        rect
    };
    Some(Image { rect, texels })
}

/// The sample at `i` of `values` (starting at `start`); zero outside.
#[inline]
fn at<T: Sample>(values: &[T], start: i64, i: i64) -> T {
    i.checked_sub(start)
        .and_then(|k| usize::try_from(k).ok())
        .and_then(|k| values.get(k))
        .copied()
        .unwrap_or(T::ZERO)
}

/// One axis on a line of samples starting at `first`, giving `count`
/// outputs from `out_first` into `scratch.out`.
fn axis_into<T: Sample>(
    axis: &Axis,
    line: &[T],
    first: i64,
    out_first: i64,
    count: usize,
    scratch: &mut Scratch<T>,
) {
    scratch.out.clear();
    if count == 0 {
        return;
    }
    if line.is_empty() {
        scratch.out.resize(count, T::ZERO);
        return;
    }
    let taps = axis.taps();
    if axis.halvings() == 0 {
        // Unreduced: the taps over full-resolution texels.
        scratch.out.extend((0..count).map(|k| {
            let x = out_first.saturating_add(signed(k));
            weighted(
                (taps.first()..)
                    .zip(taps.weights())
                    .map(|(offset, &w)| (w, at(line, first, x.saturating_add(offset)))),
            )
        }));
        return;
    }
    // Halvings: sample j of the next level reads 2j − 1 … 2j + 2.
    scratch.level.clear();
    scratch.level.extend_from_slice(line);
    let mut start = first;
    for _ in 0..axis.halvings() {
        let last = start.saturating_add(signed(scratch.level.len() - 1));
        let lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
        let hi = (last + 1).div_euclid(2);
        let level = &scratch.level;
        scratch.next.clear();
        scratch.next.extend((lo..=hi).map(|j| {
            weighted(
                [-1_i64, 0, 1, 2]
                    .into_iter()
                    .zip(HALVING)
                    .map(|(offset, h)| (h, at(level, start, 2 * j + offset))),
            )
        }));
        std::mem::swap(&mut scratch.level, &mut scratch.next);
        start = lo;
    }
    // The reduced Gaussian over the samples the outputs reconstruct from.
    let last_out = out_first.saturating_add(signed(count - 1));
    let (m_lo, _) = axis.reconstruction(out_first).expect("reduced");
    let (m_hi, _) = axis.reconstruction(last_out).expect("reduced");
    let level = &scratch.level;
    scratch.blurred.clear();
    scratch
        .blurred
        .extend((m_lo..=m_hi.saturating_add(3)).map(|m| {
            weighted(
                (taps.first()..)
                    .zip(taps.weights())
                    .map(|(offset, &w)| (w, at(level, start, m.saturating_add(offset)))),
            )
        }));
    // The B-spline back to full resolution.
    let blurred = &scratch.blurred;
    scratch.out.extend((out_first..=last_out).map(|x| {
        let (m, weights) = axis.reconstruction(x).expect("reduced");
        weighted(
            (m..)
                .zip(weights)
                .map(|(sample, w)| (w, at(blurred, m_lo, sample))),
        )
    }));
}

#[cfg(test)]
mod mirrored_over_tests {
    use super::*;
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_animate::values::Length;
    use iced_core::{Color, Vector};

    #[test]
    fn mirrored_over_matches_full_mirrored_across_kernels_and_chains() {
        let bounds = TexelRect::new(-17, 11, 143, 91);
        let mut input = Image::new(bounds);
        for y in bounds.y0..bounds.y1 {
            for x in bounds.x0..bounds.x1 {
                let r = ((x.rem_euclid(29)) as f32) / 28.0;
                let g = ((y.rem_euclid(23)) as f32) / 22.0;
                let b = (((x + y).rem_euclid(19)) as f32) / 18.0;
                let a = 0.5 + 0.5 * (((x * 3 + y * 5).rem_euclid(7)) as f32) / 6.0;
                input.set(x, y, [r * a, g * a, b * a, a]);
            }
        }
        let chains = [
            (
                "unreduced blur",
                FilterList::new([Filter::Blur(Length::px(3.5))]),
            ),
            (
                "reduced blur",
                FilterList::new([Filter::Blur(Length::px(18.0))]),
            ),
            (
                "mirrored mean",
                FilterList::new([Filter::Blur(Length::px(500.0))]),
            ),
            (
                "double blur",
                FilterList::new([
                    Filter::Blur(Length::px(3.0)),
                    Filter::Blur(Length::px(14.0)),
                ]),
            ),
            (
                "blur then matrix",
                FilterList::new([Filter::Blur(Length::px(4.0)), Filter::Brightness(0.8)]),
            ),
            (
                "blur then shadow",
                FilterList::new([
                    Filter::Blur(Length::px(4.0)),
                    Filter::DropShadow(
                        DropShadow::new(
                            Vector::new(5.0, -4.0),
                            Color::from_rgba(0.1, 0.2, 0.8, 0.7),
                        )
                        .with_blur(Length::px(3.0)),
                    ),
                ]),
            ),
        ];
        let outputs = [
            TexelRect::new(-17, 11, 25, 45),
            TexelRect::new(40, 30, 95, 70),
            TexelRect::new(110, 60, 143, 91),
            TexelRect::new(-25, 5, 10, 30),
        ];
        for (label, list) in chains {
            let plan = Plan::new(&list, 1.0);
            let full = plan.run_mirrored(&input, bounds);
            for output in outputs {
                let partial = plan.run_mirrored_over(&input, bounds, output);
                for y in output.y0..output.y1 {
                    for x in output.x0..output.x1 {
                        assert_eq!(
                            partial.at(x, y),
                            full.at(x, y),
                            "{label} output={output:?} mismatch at ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn single_text_shadow_matches_drop_shadow_bit_for_bit() {
        use iced_animate::shadow::{TextShadow, TextShadowList};

        let ts = TextShadow::new(Vector::new(6.0, -4.0), Color::from_rgba(0.8, 0.2, 0.1, 0.7))
            .with_blur_radius(7.0);
        assert_eq!(ts.sigma(), 3.5);

        let ts_list = TextShadowList::new([
            TextShadow::new(Vector::new(99.0, 99.0), Color::TRANSPARENT).with_blur_radius(20.0),
            ts,
        ]);
        let plan_ts = Plan::new_with_text_shadows(&ts_list, &FilterList::none(), 1.5)
            .expect("one visible text shadow");
        assert!(
            matches!(plan_ts.passes(), [Pass::Shadow(_)]),
            "single visible text shadow emits plain Pass::Shadow"
        );

        let drop_list = FilterList::new([Filter::DropShadow(ts.to_drop_shadow())]);
        let plan_ds = Plan::new(&drop_list, 1.5);
        assert_eq!(plan_ts, plan_ds);

        let mut input = Image::new(TexelRect::new(0, 0, 12, 12));
        for y in 3..9 {
            for x in 3..9 {
                input.set(x, y, [0.9, 0.9, 0.9, 1.0]);
            }
        }
        let out_rect = TexelRect::new(-12, -16, 28, 24);
        let got_ts = plan_ts.run(&input, out_rect);
        let got_ds = plan_ds.run(&input, out_rect);
        let got_stream = plan_ts.run_streamed(input.rect(), out_rect, |x, y| input.at(x, y));
        let bits = |img: &Image| -> Vec<u32> {
            img.texels().iter().flatten().map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(&got_ts), bits(&got_ds));
        assert_eq!(bits(&got_stream), bits(&got_ts));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn text_shadows_are_independent_and_respect_css_order_on_cpu_and_streamed() {
        use iced_animate::shadow::{TextShadow, TextShadowList};

        // Empty / invisible returns None when filter is identity.
        assert!(
            Plan::new_with_text_shadows(&TextShadowList::none(), &FilterList::none(), 1.0)
                .is_none()
        );
        assert!(
            Plan::new_with_text_shadows(
                &TextShadowList::from(TextShadow::new(Vector::new(4.0, 4.0), Color::TRANSPARENT)),
                &FilterList::none(),
                1.0,
            )
            .is_none()
        );

        // Two sharp shadows A (+10, 0, red) and B (0, +10, blue):
        // With a 4x4 white glyph at [0..4, 0..4]:
        //   - Text occupies [0..4, 0..4]
        //   - A occupies [10..14, 0..4] (red)
        //   - B occupies [0..4, 10..14] (blue)
        //   - (10..14, 10..14) MUST be transparent (0,0,0,0)! If B shadowed A
        //     (as chained DropShadow does), (11, 11) would be blue!
        let a = TextShadow::new(Vector::new(10.0, 0.0), Color::from_rgba(1.0, 0.0, 0.0, 1.0));
        let b = TextShadow::new(Vector::new(0.0, 10.0), Color::from_rgba(0.0, 0.0, 1.0, 1.0));
        let plan =
            Plan::new_with_text_shadows(&TextShadowList::new([a, b]), &FilterList::none(), 1.0)
                .expect("two text shadows");
        assert!(matches!(plan.passes(), [Pass::TextShadows(v)] if v.len() == 2));

        let mut small = Image::new(TexelRect::new(0, 0, 4, 4));
        for y in 0..4 {
            for x in 0..4 {
                small.set(x, y, [1.0, 1.0, 1.0, 1.0]);
            }
        }
        let out_rect = TexelRect::new(-2, -2, 18, 18);
        let cpu = plan.run(&small, out_rect);
        let streamed = plan.run_streamed(small.rect(), out_rect, |x, y| small.at(x, y));
        let recursive = run_recursive(&plan, &small, out_rect);
        assert_eq!(cpu, streamed, "streamed must match CPU bit-for-bit");
        assert_eq!(cpu, recursive, "recursive reference must match CPU");

        // Verify glyph, shadow A, shadow B, and ZERO shadow-of-shadow at (+10, +10).
        assert_eq!(cpu.at(1, 1), [1.0, 1.0, 1.0, 1.0], "original text on top");
        assert_eq!(cpu.at(11, 1), [1.0, 0.0, 0.0, 1.0], "shadow A at (+10, 0)");
        assert_eq!(cpu.at(1, 11), [0.0, 0.0, 1.0, 1.0], "shadow B at (0, +10)");
        assert_eq!(
            cpu.at(11, 11),
            [0.0, 0.0, 0.0, 0.0],
            "shadow B must NOT cast a shadow of shadow A at (+10, +10)"
        );

        // Contrast with chained DropShadow, which DOES cast a shadow at (+10, +10):
        let chained = Plan::new(
            &FilterList::new([
                Filter::DropShadow(a.to_drop_shadow()),
                Filter::DropShadow(b.to_drop_shadow()),
            ]),
            1.0,
        );
        assert_eq!(
            chained.run(&small, out_rect).at(11, 11),
            [0.0, 0.0, 1.0, 1.0],
            "sanity check: chained drop-shadow casts shadow of shadow"
        );

        // Overlap order: with a 14x14 glyph at [0..14, 0..14] and shadows
        // A (+10, 0, red) & B (0, +10, blue), they overlap at [10..14, 10..14]
        // (and outside the glyph at e.g. overlapping offsets (+6, 4) & (+6, 4)):
        // use offsets (+6, 0) & (+8, 0) on a 4x4 glyph at [0..4, 0..4]:
        //   - A covers [6..10, 0..4] (red, first in list)
        //   - B covers [8..12, 0..4] (blue, second in list)
        //   - Overlap [8..10, 0..4] MUST be red (A on top of B)!
        let ov_a = TextShadow::new(Vector::new(6.0, 0.0), Color::from_rgba(1.0, 0.0, 0.0, 1.0));
        let ov_b = TextShadow::new(Vector::new(8.0, 0.0), Color::from_rgba(0.0, 0.0, 1.0, 1.0));
        let ov_plan = Plan::new_with_text_shadows(
            &TextShadowList::new([ov_a, ov_b]),
            &FilterList::none(),
            1.0,
        )
        .expect("overlapping shadows");
        let ov_cpu = ov_plan.run(&small, out_rect);
        let ov_stream = ov_plan.run_streamed(small.rect(), out_rect, |x, y| small.at(x, y));
        assert_eq!(ov_cpu, ov_stream);
        assert_eq!(ov_cpu.at(7, 1), [1.0, 0.0, 0.0, 1.0], "A only");
        assert_eq!(ov_cpu.at(9, 1), [1.0, 0.0, 0.0, 1.0], "A on top of B");
        assert_eq!(ov_cpu.at(11, 1), [0.0, 0.0, 1.0, 1.0], "B only");

        // Translucent overlap order: A (alpha 0.5 red) over B (alpha 1.0 blue) -> (0.5, 0, 0.5, 1.0).
        let semi_a = TextShadow::new(Vector::new(6.0, 0.0), Color::from_rgba(1.0, 0.0, 0.0, 0.5));
        let semi_plan = Plan::new_with_text_shadows(
            &TextShadowList::new([semi_a, ov_b]),
            &FilterList::none(),
            1.0,
        )
        .expect("semi overlapping shadows");
        let semi_cpu = semi_plan.run(&small, out_rect);
        let semi_stream = semi_plan.run_streamed(small.rect(), out_rect, |x, y| small.at(x, y));
        assert_eq!(semi_cpu, semi_stream);
        let overlap = semi_cpu.at(9, 1);
        assert!(
            (overlap[0] - 0.5).abs() < 1e-6
                && (overlap[2] - 0.5).abs() < 1e-6
                && (overlap[3] - 1.0).abs() < 1e-6
        );

        // Downstream matrix gain triggers Accuracy::Fine and precise = true.
        let with_gain = Plan::new_with_text_shadows(
            &TextShadowList::new([a.with_blur_radius(6.0), b.with_blur_radius(10.0)]),
            &FilterList::new([Filter::Contrast(8.0)]),
            1.0,
        )
        .expect("text shadows with contrast");
        assert!(with_gain.precise());
        match &with_gain.passes()[0] {
            Pass::TextShadows(shadows) => {
                assert!(
                    shadows
                        .iter()
                        .all(|s| s.accuracy() == crate::effect::Accuracy::Fine)
                );
            }
            other => panic!("expected Pass::TextShadows, got {other:?}"),
        }

        // Disjoint distant offsets keep PassWindows & extent/input_for separate.
        let far_a = TextShadow::new(Vector::new(200.0, 0.0), Color::BLACK);
        let far_b = TextShadow::new(Vector::new(-200.0, 0.0), Color::BLACK);
        let far_plan = Plan::new_with_text_shadows(
            &TextShadowList::new([far_a, far_b]),
            &FilterList::none(),
            1.0,
        )
        .expect("far shadows");
        let extents = far_plan.extent(&[TexelRect::new(0, 0, 10, 10)]);
        assert_eq!(
            extents.len(),
            3,
            "content + 2 distant shadows stay disjoint: {extents:?}"
        );
    }

    #[test]
    fn s5_distant_disjoint_text_shadows_do_not_allocate_bounding_union_alpha() {
        use iced_animate::shadow::{TextShadow, TextShadowList};

        // Pass 0 scatters a 32x32 input to (-2000, -2000) and (+2000, +2000).
        // Pass 1 pulls both distant copies back into [0..32, 0..32] via
        // Pass::TextShadows with two disjoint read rectangles 4000 px apart.
        let scatter = Plan::new_with_text_shadows(
            &TextShadowList::new([
                TextShadow::new(
                    Vector::new(-2000.0, -2000.0),
                    Color::from_rgba(1.0, 0.0, 0.0, 0.5),
                ),
                TextShadow::new(
                    Vector::new(2000.0, 2000.0),
                    Color::from_rgba(0.0, 1.0, 0.0, 0.5),
                ),
            ]),
            &FilterList::none(),
            1.0,
        )
        .expect("scatter plan");
        let gather_plan = Plan::new_with_text_shadows(
            &TextShadowList::new([
                TextShadow::new(
                    Vector::new(2000.0, 2000.0),
                    Color::from_rgba(1.0, 0.0, 0.0, 0.5),
                ),
                TextShadow::new(
                    Vector::new(-2000.0, -2000.0),
                    Color::from_rgba(0.0, 0.0, 1.0, 1.0),
                ),
            ]),
            &FilterList::none(),
            1.0,
        )
        .expect("gather plan");
        let mut passes = Vec::new();
        passes.extend_from_slice(scatter.passes());
        passes.extend_from_slice(gather_plan.passes());

        let mut input = Image::new(TexelRect::new(0, 0, 32, 32));
        for y in 4..28 {
            for x in 4..28 {
                input.set(x, y, [0.5, 0.5, 0.5, 0.5]);
            }
        }
        let out_rect = TexelRect::new(0, 0, 32, 32);
        let supports = stage_supports(&passes, input.rect());

        MAX_GATHER_ALPHA_TEXELS.with(|m| m.set(0));
        let got = eval(&passes, &supports, &input, out_rect).expect("eval must succeed");
        let max_alpha = MAX_GATHER_ALPHA_TEXELS.with(std::cell::Cell::get);

        assert!(
            max_alpha <= 4096,
            "Pass::TextShadows must gather disjoint reads independently instead of allocating their bounding union ({max_alpha} texels > 4096)"
        );

        // Verify exact reference values at (10, 10):
        // Stage 1: input alpha is 0.5; scatter shadows have color alpha 0.5 -> alpha 0.25 at (-1990,-1990) and (2010,2010).
        let stage1_a = scatter.run(&input, TexelRect::new(-2000, -2000, -1968, -1968));
        let stage1_b = scatter.run(&input, TexelRect::new(2000, 2000, 2032, 2032));
        let stage1_c = scatter.run(&input, out_rect);
        assert_eq!(stage1_a.at(-1990, -1990)[3], 0.25);
        assert_eq!(stage1_b.at(2010, 2010)[3], 0.25);
        assert_eq!(stage1_c.at(10, 10)[3], 0.5);
        let px = got.at(10, 10);
        // Content [0.5, 0.5, 0.5, 0.5] over shadow1 (red, color=[0.5,0,0,0.5], s=0.25 -> src=[0.125,0,0,0.125]):
        //   acc1 = [0.5 + 0.125*0.5, 0.5, 0.5, 0.5 + 0.125*0.5] = [0.5625, 0.5, 0.5, 0.5625]
        // Over shadow2 (blue, color=[0,0,1,1], s=0.25 -> src=[0,0,0.25,0.25]):
        //   acc2 = [0.5625, 0.5, 0.5 + 0.25*0.4375, 0.5625 + 0.25*0.4375] = [0.5625, 0.5, 0.609375, 0.671875]
        for (got_c, want_c) in px.iter().zip([0.5625_f32, 0.5, 0.609_375, 0.671_875]) {
            assert!(
                (got_c - want_c).abs() < 1e-6,
                "pixel mismatch: got {px:?}, want [0.5625, 0.5, 0.609375, 0.671875]"
            );
        }
    }
}
