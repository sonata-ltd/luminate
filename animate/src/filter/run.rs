//! A [`Plan`] run on premultiplied `f32` texels, with `f32` intermediates
//! (amendment A1, C4): the software path, and the arithmetic the GPU
//! shader mirrors step for step.
//!
//! Each pass is evaluated only where it is needed: the requested output,
//! read back through each pass's window, cut to where the content (grown
//! by the passes before) can be non-zero. So an extreme blur of small
//! content costs the content, the halvings and the output, not its reach.
//! Each pass runs once over that region, however many later passes read
//! it. (Two extreme blurs in a row do need the first's output over the second's
//! reach: the remaining limit noted in the design note.)

mod stream;

use super::chain::{Pass, Plan, TexelRect};
use super::kernel::{Axis, HALVING};

/// Premultiplied RGBA texels over a rectangle; transparent outside.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    rect: TexelRect,
    texels: Vec<[f32; 4]>,
}

impl Image {
    /// A transparent image over `rect`.
    ///
    /// # Panics
    ///
    /// If `rect` holds more texels than memory can address.
    #[must_use]
    pub fn new(rect: TexelRect) -> Self {
        let rect = if rect.is_empty() {
            TexelRect::new(rect.x0, rect.y0, rect.x0, rect.y0)
        } else {
            rect
        };
        let (w, h) = (width(rect), height(rect));
        Self {
            rect,
            texels: vec![[0.0; 4]; w.checked_mul(h).expect("an addressable image")],
        }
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
        Some((y - r.y0) as usize * width(r) + (x - r.x0) as usize)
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
/// smallest up. The wgpu filter shader runs the same tree
/// (`texture_cache`'s `shader/pairwise.wgsl`), each sum and product kept
/// from the compiler's contraction and reassociation, so both backends
/// round every sum alike.
#[derive(Debug, Clone)]
pub struct Pairwise {
    // Level `l`: the sum of a complete subtree of 2^l terms. 32 levels
    // hold any line of texels in memory (fewer than 2^32 terms).
    partial: [[f32; 4]; 32],
    count: u64,
}

impl Default for Pairwise {
    fn default() -> Self {
        Self::new()
    }
}

impl Pairwise {
    /// An empty sum.
    #[must_use]
    pub fn new() -> Self {
        Self {
            partial: [[0.0; 4]; 32],
            count: 0,
        }
    }

    /// Adds `term` as the next term.
    pub fn push(&mut self, term: [f32; 4]) {
        let mut carry = term;
        let mut bits = self.count;
        let mut level = 0;
        while bits & 1 == 1 {
            carry = add(self.partial[level], carry);
            bits >>= 1;
            level += 1;
        }
        self.partial[level] = carry;
        self.count += 1;
    }

    /// The sum of the terms pushed (0 for none).
    #[must_use]
    pub fn total(&self) -> [f32; 4] {
        let mut total = None;
        let mut bits = self.count;
        let mut level = 0;
        while bits != 0 {
            if bits & 1 == 1 {
                total = Some(total.map_or(self.partial[level], |t| add(self.partial[level], t)));
            }
            bits >>= 1;
            level += 1;
        }
        total.unwrap_or([0.0; 4])
    }

    /// The most additions a term of a sum of `n` passes through:
    /// `⌈log₂ n⌉` (0 for one term or none).
    #[must_use]
    pub fn depth(n: u64) -> u32 {
        if n <= 1 { 0 } else { (n - 1).bit_width() }
    }
}

fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// `w · v`, per channel.
fn product(w: f32, v: [f32; 4]) -> [f32; 4] {
    [w * v[0], w * v[1], w * v[2], w * v[3]]
}

/// A count as a signed coordinate (counts of texels in memory fit).
fn signed(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

fn width(r: TexelRect) -> usize {
    usize::try_from(r.x1.saturating_sub(r.x0)).unwrap_or(0)
}

fn height(r: TexelRect) -> usize {
    usize::try_from(r.y1.saturating_sub(r.y0)).unwrap_or(0)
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
        let supports = supports(self.passes(), input);
        let mut out = Image::new(output);
        let drawn = eval(self.passes(), &supports, input, output);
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
                    let blurred = if MIRROR_SHADOWS {
                        mirrored(&current, shadow.x(), shadow.y())
                    } else {
                        let source = current.clone();
                        separable(&source, shadow.x(), shadow.y(), bounds)
                    };
                    let color = shadow.color();
                    let mut out = Image::new(bounds);
                    for y in bounds.y0..bounds.y1 {
                        for x in bounds.x0..bounds.x1 {
                            let input = current.at(x, y);
                            let s = blurred.at(x, y)[3];
                            let texel = std::array::from_fn(|c| {
                                (input[c] + color[c] * s * (1.0 - input[3])).clamp(0.0, 1.0)
                            });
                            out.set(x, y, texel);
                        }
                    }
                    out
                }
            };
        }
        current
    }
}

/// Whether a drop shadow in a backdrop filter reads its input mirrored too
/// (the design note's D2, provisional: `false`, the text's `blur()` alone).
pub const MIRROR_SHADOWS: bool = false;

/// The index `i` reads in a box `lo..hi` extended by mirroring.
fn reflect(i: i64, lo: i64, hi: i64) -> i64 {
    let n = hi - lo;
    let m = (i - lo).rem_euclid(2 * n);
    if m < n { lo + m } else { lo + 2 * n - 1 - m }
}

/// A separable blur of `source` (over its box) with mirrored edges, over
/// the same box, clamped.
fn mirrored(source: &Image, along_x: &Axis, along_y: &Axis) -> Image {
    let area = source.rect();
    let columns = width(area);
    let mut horizontal = Image::new(area);
    for row in area.y0..area.y1 {
        let start = (row - area.y0) as usize * columns;
        let line = &source.texels[start..start + columns];
        for (col, texel) in (area.x0..).zip(mirrored_line(along_x, line, area.x0, area.x1)) {
            horizontal.set(col, row, texel);
        }
    }
    let mut out = Image::new(area);
    let mut column = vec![[0.0; 4]; height(area)];
    for col in area.x0..area.x1 {
        for (row, texel) in (area.y0..).zip(column.iter_mut()) {
            *texel = horizontal.at(col, row);
        }
        for (row, texel) in (area.y0..).zip(mirrored_line(along_y, &column, area.y0, area.y1)) {
            out.set(col, row, texel.map(|c| c.clamp(0.0, 1.0)));
        }
    }
    out
}

/// One axis over a line of `lo..hi`, mirrored at its ends: its mean where
/// that is within tolerance, otherwise the line extended by mirroring over
/// the axis's window and blurred.
fn mirrored_line(axis: &Axis, line: &[[f32; 4]], lo: i64, hi: i64) -> Vec<[f32; 4]> {
    let n = line.len();
    if axis.mirrored_mean(n as u64) {
        let weight = (1.0 / n as f64) as f32;
        let mut mean = Pairwise::new();
        for v in line {
            mean.push(product(weight, *v));
        }
        return vec![mean.total(); n];
    }
    let (wlo, whi) = axis.window();
    let (from, to) = (lo.saturating_add(wlo), (hi - 1).saturating_add(whi));
    let extended: Vec<[f32; 4]> = (from..=to)
        .map(|i| line[usize::try_from(reflect(i, lo, hi) - lo).expect("inside the line")])
        .collect();
    self::axis(axis, &extended, from, lo, n)
}

#[cfg(test)]
thread_local! {
    /// Texels of pass output the executor has computed on this thread
    /// (each pass's output area, summed): the work `Plan::run` does.
    pub(crate) static EVALUATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Where each pass's input can be non-zero, and (last) the plan's output:
/// bounding boxes of the extents, pass by pass.
fn supports(passes: &[Pass], input: &Image) -> Vec<TexelRect> {
    supports_rect(passes, input.rect())
}

fn supports_rect(passes: &[Pass], input: TexelRect) -> Vec<TexelRect> {
    let mut supports = Vec::with_capacity(passes.len() + 1);
    let mut support = vec![input];
    for pass in passes {
        supports.push(bounds(&support));
        support = Plan::from_passes(vec![pass.clone()]).extent(&support);
    }
    supports.push(bounds(&support));
    supports
}

/// The plan's passes on `input`, over `output` cut to the output's support.
///
/// Each pass runs once (review r1 #10): first, back from `output`, the
/// region of each stage the rest of the chain reads (its windows; for a
/// shadow both its content and its blurred alpha), merged where parts meet
/// and cut to where the stage can be non-zero; then, forward, each pass
/// over its stage's region from the stage before. A texel's value depends
/// only on its position (every sum is anchored to absolute indices and the
/// windows are conservative), so this computes exactly what evaluating
/// each pass afresh for every reader would, without the work growing with
/// the number of readers (a chain of shadows was exponential).
fn eval(passes: &[Pass], supports: &[TexelRect], input: &Image, output: TexelRect) -> Image {
    let n = passes.len();
    let cut = |region: Vec<TexelRect>, support: TexelRect| -> Vec<TexelRect> {
        region
            .into_iter()
            .map(|r| intersect(r, support))
            .filter(|r| !r.is_empty())
            .collect()
    };
    let mut needed: Vec<Vec<TexelRect>> = vec![Vec::new(); n + 1];
    needed[n] = cut(vec![output], supports[n]);
    for k in (0..n).rev() {
        let windows = Plan::windows(&passes[k]);
        let grown = needed[k + 1]
            .iter()
            .flat_map(|r| windows.iter().map(move |&(wx, wy)| grow(*r, wx, wy)))
            .collect();
        needed[k] = cut(super::chain::simplify(grown), supports[k]);
    }
    let mut stage: Vec<Image> = needed[0].iter().map(|&r| gather(&[input], r)).collect();
    for (k, pass) in passes.iter().enumerate() {
        let before: Vec<&Image> = stage.iter().collect();
        let next = needed[k + 1]
            .iter()
            .map(|&rect| {
                #[cfg(test)]
                EVALUATED.with(|e| e.set(e.get() + (width(rect) * height(rect)) as u64));
                match pass {
                    Pass::Matrix(matrix) => {
                        let mut out = gather(&before, rect);
                        for texel in &mut out.texels {
                            *texel = matrix.apply(*texel);
                        }
                        out
                    }
                    Pass::Blur(blur) => {
                        let read = grow(rect, blur.x().window(), blur.y().window());
                        let source = gather(&before, intersect(read, supports[k]));
                        separable(&source, blur.x(), blur.y(), rect)
                    }
                    Pass::Shadow(shadow) => {
                        let content = gather(&before, intersect(rect, supports[k]));
                        let read = grow(rect, shadow.x().window(), shadow.y().window());
                        let source = gather(&before, intersect(read, supports[k]));
                        let blurred = separable(&source, shadow.x(), shadow.y(), rect);
                        merge_shadow(&content, &blurred, shadow.color(), rect)
                    }
                }
            })
            .collect();
        stage = next;
    }
    let parts: Vec<&Image> = stage.iter().collect();
    gather(&parts, intersect(output, supports[n]))
}

/// `parts` (disjoint) over `rect`, transparent where none covers it.
fn gather(parts: &[&Image], rect: TexelRect) -> Image {
    let mut out = Image::new(rect);
    if rect.is_empty() {
        return out;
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
    out
}

/// A drop shadow's merge over `rect`: the content over its colour times
/// the blurred, moved alpha.
fn merge_shadow(content: &Image, blurred: &Image, color: [f32; 4], rect: TexelRect) -> Image {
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
            separable(&source, blur.x(), blur.y(), rect)
        }
        Pass::Shadow(shadow) => {
            let content = eval(before, supports, input, rect);
            let source = eval(
                before,
                supports,
                input,
                grow(rect, shadow.x().window(), shadow.y().window()),
            );
            let blurred = separable(&source, shadow.x(), shadow.y(), rect);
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

/// A separable blur of `source` over `rect`: the x axis on every row the
/// y axis can read, then the y axis, each result clamped to `0..=1`
/// (§9.1).
fn separable(source: &Image, x: &Axis, y: &Axis, rect: TexelRect) -> Image {
    let s = source.rect();
    let mut out = Image::new(rect);
    if s.is_empty() {
        return out;
    }
    // The x axis: output columns, every source row.
    let horizontal_rect = TexelRect::new(rect.x0, s.y0, rect.x1, s.y1);
    let mut horizontal = Image::new(horizontal_rect);
    for row in s.y0..s.y1 {
        let start = (row - s.y0) as usize * width(s);
        let line = &source.texels[start..start + width(s)];
        for (col, texel) in (rect.x0..).zip(axis(x, line, s.x0, rect.x0, width(rect))) {
            horizontal.set(col, row, texel);
        }
    }
    // The y axis: each output column.
    let mut column = vec![[0.0; 4]; height(s)];
    for col in rect.x0..rect.x1 {
        for (row, texel) in (s.y0..).zip(column.iter_mut()) {
            *texel = horizontal.at(col, row);
        }
        for (row, texel) in (rect.y0..).zip(axis(y, &column, s.y0, rect.y0, height(rect))) {
            out.set(col, row, texel.map(|c| c.clamp(0.0, 1.0)));
        }
    }
    out
}

/// One axis on a line of texels starting at `first`, giving `count`
/// outputs from `out_first`.
fn axis(axis: &Axis, line: &[[f32; 4]], first: i64, out_first: i64, count: usize) -> Vec<[f32; 4]> {
    let at = |values: &[[f32; 4]], start: i64, i: i64| -> [f32; 4] {
        i.checked_sub(start)
            .and_then(|k| usize::try_from(k).ok())
            .and_then(|k| values.get(k))
            .copied()
            .unwrap_or([0.0; 4])
    };
    let taps = axis.taps();
    let Some(_) = axis.reconstruction(out_first) else {
        // Unreduced: the taps over full-resolution texels.
        return (out_first..out_first.saturating_add(signed(count)))
            .map(|x| {
                let mut sum = Pairwise::new();
                for (offset, w) in (taps.first()..).zip(taps.weights()) {
                    sum.push(product(*w, at(line, first, x.saturating_add(offset))));
                }
                sum.total()
            })
            .collect();
    };
    // Halvings: sample j of the next level reads 2j − 1 … 2j + 2.
    let mut level = line.to_vec();
    let mut start = first;
    for _ in 0..axis.halvings() {
        let last = start + signed(level.len()) - 1;
        let lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
        let hi = (last + 1).div_euclid(2);
        let next: Vec<[f32; 4]> = (lo..=hi)
            .map(|j| {
                let mut sum = Pairwise::new();
                for (offset, h) in [-1_i64, 0, 1, 2].into_iter().zip(HALVING) {
                    sum.push(product(h, at(&level, start, 2 * j + offset)));
                }
                sum.total()
            })
            .collect();
        level = next;
        start = lo;
    }
    // The reduced Gaussian over the samples the outputs reconstruct from.
    let last_out = out_first.saturating_add(signed(count)) - 1;
    let (m_lo, _) = axis.reconstruction(out_first).expect("reduced");
    let (m_hi, _) = axis.reconstruction(last_out).expect("reduced");
    let blurred: Vec<[f32; 4]> = (m_lo..=m_hi.saturating_add(3))
        .map(|m| {
            let mut sum = Pairwise::new();
            for (offset, w) in (taps.first()..).zip(taps.weights()) {
                sum.push(product(*w, at(&level, start, m.saturating_add(offset))));
            }
            sum.total()
        })
        .collect();
    // The B-spline back to full resolution.
    (out_first..=last_out)
        .map(|x| {
            let (m, weights) = axis.reconstruction(x).expect("reduced");
            let mut sum = Pairwise::new();
            for (sample, w) in (m..).zip(weights) {
                sum.push(product(w, at(&blurred, m_lo, sample)));
            }
            sum.total()
        })
        .collect()
}
