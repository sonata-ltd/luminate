//! A [`Plan`] run on premultiplied `f32` texels, with `f32` intermediates
//! (amendment A1, C4): the software path, and the arithmetic the GPU
//! shader mirrors step for step.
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
/// and pairwise summation arithmetic of the four-channel filter executor.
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

/// Generic pairwise sum binary counter supporting up to `2⁶⁴ − 1` terms.
#[derive(Debug, Clone)]
struct PairwiseSum<T: Sample> {
    // Level `l`: the sum of a complete subtree of 2^l terms. 64 levels
    // cover every count a `u64` can represent without out-of-bounds access.
    partial: [T; 64],
    count: u64,
}

impl<T: Sample> PairwiseSum<T> {
    fn new() -> Self {
        Self {
            partial: [T::ZERO; 64],
            count: 0,
        }
    }

    fn push(&mut self, term: T) {
        let mut carry = term;
        let mut bits = self.count;
        let mut level = 0;
        while bits & 1 == 1 {
            carry = self.partial[level].add(carry);
            bits >>= 1;
            level += 1;
        }
        self.partial[level] = carry;
        self.count += 1;
    }

    fn total(&self) -> T {
        let mut total: Option<T> = None;
        let mut bits = self.count;
        let mut level = 0;
        while bits != 0 {
            if bits & 1 == 1 {
                total = Some(total.map_or(self.partial[level], |t| self.partial[level].add(t)));
            }
            bits >>= 1;
            level += 1;
        }
        total.unwrap_or(T::ZERO)
    }
}

/// A balanced (pairwise) sum of texels (D1): the tree that adds terms
/// `2i` and `2i + 1`, then those pairs' sums pairwise, level by level, an
/// odd one at a level's end carried up to the next. Every term passes
/// through at most [`depth(n)`](Self::depth) `= ⌈log₂ n⌉` additions, so the
/// rounding of a sum of `n` terms is within `γ_{⌈log₂ n⌉}` of its terms'
/// magnitudes instead of a sequential sum's `γ_{n−1}`.
///
/// Built as a binary counter: [`push`](Self::push) adds a term to the
/// partial sum of each complete subtree below it (the set low bits of the
/// count), [`total`](Self::total) folds the remaining partials from the
/// smallest up. The software CPU executor uses this tree for `f32`
/// intermediates ([`IntermediatePrecision::Float32`](super::IntermediatePrecision::Float32)),
/// whereas the `wgpu` shader runs standard sequential loops on half-float
/// intermediates ([`IntermediatePrecision::Float16`](super::IntermediatePrecision::Float16)).
#[derive(Debug, Clone)]
pub(crate) struct Pairwise {
    inner: PairwiseSum<[f32; 4]>,
}

impl Default for Pairwise {
    fn default() -> Self {
        Self::new()
    }
}

impl Pairwise {
    /// An empty sum.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            inner: PairwiseSum::new(),
        }
    }

    /// Adds `term` as the next term.
    pub(crate) fn push(&mut self, term: [f32; 4]) {
        self.inner.push(term);
    }

    /// The sum of the terms pushed (0 for none).
    #[must_use]
    pub(crate) fn total(&self) -> [f32; 4] {
        self.inner.total()
    }

    /// The most additions a term of a sum of `n` passes through:
    /// `⌈log₂ n⌉` (0 for one term or none).
    #[must_use]
    pub(crate) fn depth(n: u64) -> u32 {
        if n <= 1 {
            0
        } else {
            u64::BITS - (n - 1).leading_zeros()
        }
    }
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
    /// several storage windows. Every axis keeps the same pairwise tap order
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
    /// absolute-index reduction lattice and pairwise tap order as the image
    /// executor. Adjacent output windows are therefore storage partitions
    /// of one mirrored operation, not independent filters.
    #[must_use]
    pub fn run_mirrored_streamed<F>(&self, bounds: TexelRect, output: TexelRect, sample: F) -> Image
    where
        F: Fn(i64, i64) -> [f32; 4],
    {
        let output = intersect(output, bounds);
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
    /// A drop shadow's edge here is PROVISIONAL (the design note's D2): the
    /// text mirrors only `blur()`, so a shadow reads transparent past the
    /// box (`MIRROR_SHADOWS` is the one switch).
    ///
    /// # Panics
    ///
    /// If `bounds` holds more texels than memory can address.
    #[must_use]
    pub fn run_mirrored(&self, input: &Image, bounds: TexelRect) -> Image {
        let mut current = Image::new(bounds);
        if bounds.is_empty() {
            return current;
        }
        for y in bounds.y0..bounds.y1 {
            for x in bounds.x0..bounds.x1 {
                current.set(x, y, input.at(x, y));
            }
        }
        for pass in self.passes() {
            current = match pass {
                Pass::Matrix(matrix) => {
                    for texel in &mut current.texels {
                        *texel = matrix.apply(*texel);
                    }
                    current
                }
                Pass::Blur(blur) => mirrored(&current, blur.x(), blur.y()),
                Pass::Shadow(shadow) => {
                    let alpha = AlphaImage::from_alpha(&current);
                    let blurred = if MIRROR_SHADOWS {
                        mirrored_alpha(&alpha, shadow.x(), shadow.y())
                    } else {
                        blur_alpha(&alpha, shadow.x(), shadow.y(), bounds)
                    };
                    merge_shadow(&current, &blurred, shadow.color(), bounds)
                        .expect("an addressable shadow output")
                }
            };
        }
        current
    }
}

/// Whether a drop shadow in a backdrop filter reads its input mirrored too
/// (the design note's D2, provisional: `false`, the text's `blur()` alone).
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
fn reflect_offset_i128(i: i128, lo: i64, hi: i64) -> usize {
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

/// A separable blur of `source` (over `area`) with mirrored edges, over the
/// same box, clamped.
fn try_mirrored_samples<T: Sample>(
    area: TexelRect,
    source: &[T],
    along_x: &Axis,
    along_y: &Axis,
) -> Option<Vec<T>> {
    let (columns, rows) = dimensions(area)?;
    let len = columns.checked_mul(rows)?;
    if len == 0 {
        return Some(Vec::new());
    }
    let mut horizontal = try_zeroed::<T>(len)?;
    for row in 0..rows {
        let start = row * columns;
        let line = &source[start..start + columns];
        let blurred = mirrored_line_samples(along_x, line, area.x0, area.x1);
        horizontal[start..start + columns].copy_from_slice(&blurred);
    }
    let mut out = try_zeroed::<T>(len)?;
    let mut column = try_zeroed::<T>(rows)?;
    for col in 0..columns {
        for (row, slot) in column.iter_mut().enumerate() {
            *slot = horizontal[row * columns + col];
        }
        for (row, value) in mirrored_line_samples(along_y, &column, area.y0, area.y1)
            .into_iter()
            .enumerate()
        {
            out[row * columns + col] = value.clamp_unit();
        }
    }
    Some(out)
}

/// A separable blur of `source` (over its box) with mirrored edges, over
/// the same box, clamped.
fn mirrored(source: &Image, along_x: &Axis, along_y: &Axis) -> Image {
    let area = source.rect();
    let texels = try_mirrored_samples(area, &source.texels, along_x, along_y)
        .expect("an addressable mirrored image");
    Image { rect: area, texels }
}

/// Single-channel mirrored blur of `source` over its box, clamped.
fn mirrored_alpha(source: &AlphaImage, along_x: &Axis, along_y: &Axis) -> AlphaImage {
    let area = source.rect();
    let values = try_mirrored_samples(area, &source.values, along_x, along_y)
        .expect("an addressable mirrored alpha image");
    AlphaImage { rect: area, values }
}

/// One axis over a line of `lo..hi`, mirrored at its ends: its mean where
/// that is within tolerance, otherwise evaluated directly on the periodic
/// mirrored signal (period `2n` at full resolution, halved periodically at
/// each reduction level, matching the GPU shader's `periodic_axis` bit for
/// bit) in `O(n)` memory whatever σ is.
fn mirrored_line_samples<T: Sample>(axis: &Axis, line: &[T], lo: i64, hi: i64) -> Vec<T> {
    let n = line.len();
    if n == 0 {
        return Vec::new();
    }
    if axis.mirrored_mean(n as u64) {
        let weight = (1.0 / n as f64) as f32;
        let mut mean = PairwiseSum::<T>::new();
        for &v in line {
            mean.push(v.scale(weight));
        }
        return vec![mean.total(); n];
    }
    let taps = axis.taps();
    if axis.halvings() == 0 {
        return (0..n)
            .map(|i| {
                let x = i128::from(lo) + i as i128;
                let mut sum = PairwiseSum::<T>::new();
                for (offset, &w) in (taps.first()..).zip(taps.weights()) {
                    let idx = reflect_offset_i128(x + i128::from(offset), lo, hi);
                    sum.push(line[idx].scale(w));
                }
                sum.total()
            })
            .collect();
    }
    // Periodic halvings (period `n` after the first halving of the `2n`-periodic
    // mirrored box, then halved whenever even, matching `gpu.rs`'s `periodic_axis`).
    let mut period = n;
    let mut level: Vec<T> = (0..period)
        .map(|t| {
            let base = 2 * t as i128;
            let mut sum = PairwiseSum::<T>::new();
            for (offset, h) in [-1_i128, 0, 1, 2].into_iter().zip(HALVING) {
                let idx = reflect_offset_i128(base + offset, lo, hi);
                sum.push(line[idx].scale(h));
            }
            sum.total()
        })
        .collect();
    for _ in 1..axis.halvings() {
        let next_period = if period.is_multiple_of(2) {
            period / 2
        } else {
            period
        };
        let period_i128 = period as i128;
        let next: Vec<T> = (0..next_period)
            .map(|t| {
                let base = 2 * t as i128;
                let mut sum = PairwiseSum::<T>::new();
                for (offset, h) in [-1_i128, 0, 1, 2].into_iter().zip(HALVING) {
                    let idx = usize::try_from((base + offset).rem_euclid(period_i128))
                        .expect("periodic index fits");
                    sum.push(level[idx].scale(h));
                }
                sum.total()
            })
            .collect();
        level = next;
        period = next_period;
    }
    // The reduced Gaussian over the samples the outputs reconstruct from.
    let last_x = i64::try_from(i128::from(lo) + (n - 1) as i128).expect("last_x inside i64");
    let (m_lo, _) = axis.reconstruction(lo).expect("reduced");
    let (m_hi, _) = axis.reconstruction(last_x).expect("reduced");
    let period_i128 = period as i128;
    let blurred_len =
        usize::try_from(i128::from(m_hi) - i128::from(m_lo) + 4).expect("bounded reduced span");
    let blurred: Vec<T> = (0..blurred_len)
        .map(|k| {
            let m = i128::from(m_lo) + k as i128;
            let mut sum = PairwiseSum::<T>::new();
            for (offset, &w) in (taps.first()..).zip(taps.weights()) {
                let idx = usize::try_from((m + i128::from(offset)).rem_euclid(period_i128))
                    .expect("periodic index fits");
                sum.push(level[idx].scale(w));
            }
            sum.total()
        })
        .collect();
    // The B-spline back to full resolution.
    (0..n)
        .map(|i| {
            let x = i64::try_from(i128::from(lo) + i as i128).expect("x inside i64");
            let (m, weights) = axis.reconstruction(x).expect("reduced");
            let mut sum = PairwiseSum::<T>::new();
            for (sample, w) in (0_i128..4).zip(weights) {
                let v = usize::try_from(i128::from(m) + sample - i128::from(m_lo))
                    .ok()
                    .and_then(|k| blurred.get(k))
                    .copied()
                    .unwrap_or(T::ZERO);
                sum.push(v.scale(w));
            }
            sum.total()
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn mirrored_line(axis: &Axis, line: &[[f32; 4]], lo: i64, hi: i64) -> Vec<[f32; 4]> {
    mirrored_line_samples(axis, line, lo, hi)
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
    axis_samples(axis, line, first, out_first, count)
}

#[cfg(test)]
thread_local! {
    /// Texels of pass output the executor has computed on this thread
    /// (each pass's output area, summed): the work `Plan::run` does.
    pub(crate) static EVALUATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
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
/// Each pass runs once (review r1 #10): first, back from `output`, the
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

/// Extracts only the alpha channel of `parts` (disjoint) over `rect`, `0.0`
/// where none covers it.
fn gather_alpha(parts: &[&Image], rect: TexelRect) -> Option<AlphaImage> {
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

/// The executor as it was before review r1 #10: each pass evaluated afresh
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
    }
}

/// A separable blur of `source` (over `s`) along `x` and `y` over `rect`:
/// the x axis on every row the y axis can read, then the y axis, each
/// result clamped to `0..=1` (§9.1).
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
    // The x axis: output columns, every source row.
    let horiz_len = out_w.checked_mul(src_h)?;
    let mut horizontal = try_zeroed::<T>(horiz_len)?;
    for row in 0..src_h {
        let start = row * src_w;
        let line = &source[start..start + src_w];
        let blurred = axis_samples(x, line, s.x0, rect.x0, out_w);
        horizontal[row * out_w..(row + 1) * out_w].copy_from_slice(&blurred);
    }
    // The y axis: each output column.
    let mut column = try_zeroed::<T>(src_h)?;
    for col in 0..out_w {
        for (row, slot) in column.iter_mut().enumerate() {
            *slot = horizontal[row * out_w + col];
        }
        for (row, value) in axis_samples(y, &column, s.y0, rect.y0, out_h)
            .into_iter()
            .enumerate()
        {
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

/// One axis on a line of samples starting at `first`, giving `count`
/// outputs from `out_first`.
fn axis_samples<T: Sample>(
    axis: &Axis,
    line: &[T],
    first: i64,
    out_first: i64,
    count: usize,
) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    if line.is_empty() {
        return vec![T::ZERO; count];
    }
    let at = |values: &[T], start: i64, i: i64| -> T {
        i.checked_sub(start)
            .and_then(|k| usize::try_from(k).ok())
            .and_then(|k| values.get(k))
            .copied()
            .unwrap_or(T::ZERO)
    };
    let taps = axis.taps();
    let Some(_) = axis.reconstruction(out_first) else {
        // Unreduced: the taps over full-resolution texels.
        return (0..count)
            .map(|k| {
                let x = out_first.saturating_add(signed(k));
                let mut sum = PairwiseSum::<T>::new();
                for (offset, &w) in (taps.first()..).zip(taps.weights()) {
                    sum.push(at(line, first, x.saturating_add(offset)).scale(w));
                }
                sum.total()
            })
            .collect();
    };
    // Halvings: sample j of the next level reads 2j − 1 … 2j + 2.
    let mut level = line.to_vec();
    let mut start = first;
    for _ in 0..axis.halvings() {
        let last = start.saturating_add(signed(level.len() - 1));
        let lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
        let hi = (last + 1).div_euclid(2);
        let next: Vec<T> = (lo..=hi)
            .map(|j| {
                let mut sum = PairwiseSum::<T>::new();
                for (offset, h) in [-1_i64, 0, 1, 2].into_iter().zip(HALVING) {
                    sum.push(at(&level, start, 2 * j + offset).scale(h));
                }
                sum.total()
            })
            .collect();
        level = next;
        start = lo;
    }
    // The reduced Gaussian over the samples the outputs reconstruct from.
    let last_out = out_first.saturating_add(signed(count - 1));
    let (m_lo, _) = axis.reconstruction(out_first).expect("reduced");
    let (m_hi, _) = axis.reconstruction(last_out).expect("reduced");
    let blurred: Vec<T> = (m_lo..=m_hi.saturating_add(3))
        .map(|m| {
            let mut sum = PairwiseSum::<T>::new();
            for (offset, &w) in (taps.first()..).zip(taps.weights()) {
                sum.push(at(&level, start, m.saturating_add(offset)).scale(w));
            }
            sum.total()
        })
        .collect();
    // The B-spline back to full resolution.
    (out_first..=last_out)
        .map(|x| {
            let (m, weights) = axis.reconstruction(x).expect("reduced");
            let mut sum = PairwiseSum::<T>::new();
            for (sample, w) in (m..).zip(weights) {
                sum.push(at(&blurred, m_lo, sample).scale(w));
            }
            sum.total()
        })
        .collect()
}
