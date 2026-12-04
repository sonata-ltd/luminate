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
    /// streams the reductions through constant-size queues. Work can be
    /// larger than the cached image executor; memory is bounded by the
    /// requested output and filter chain, not by the input's area.
    #[must_use]
    pub fn run_streamed<F>(&self, input: TexelRect, output: TexelRect, sample: F) -> Image
    where
        F: Fn(i64, i64) -> [f32; 4],
    {
        let supports = supports_rect(self.passes(), input);
        let mut out = Image::new(output);
        for y in output.y0..output.y1 {
            for x in output.x0..output.x1 {
                out.set(
                    x,
                    y,
                    streamed_stage(self.passes(), &supports, &sample, self.passes().len(), x, y),
                );
            }
        }
        out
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
        let mut out = Image::new(output);
        for y in output.y0..output.y1 {
            for x in output.x0..output.x1 {
                out.set(
                    x,
                    y,
                    streamed_mirrored_stage(
                        self.passes(),
                        bounds,
                        &sample,
                        self.passes().len(),
                        x,
                        y,
                    ),
                );
            }
        }
        out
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

/// One streamed reduction level. `input` and `output` are inclusive ranges
/// that can contain nonzero samples; values outside `input` are transparent.
struct ReductionStage {
    input: (i64, i64),
    output: (i64, i64),
    next: i64,
    first: i64,
    values: std::collections::VecDeque<[f32; 4]>,
}

/// A cascade of halving stages. Feeding full-resolution samples in order
/// emits the requested final reduced samples without retaining a full line.
struct ReductionCascade {
    stages: Vec<ReductionStage>,
    final_first: i64,
    final_values: Vec<[f32; 4]>,
}

impl ReductionCascade {
    fn new(ranges: &[(i64, i64)]) -> Self {
        let stages = ranges
            .windows(2)
            .map(|pair| ReductionStage {
                input: pair[0],
                output: pair[1],
                next: pair[1].0,
                first: pair[0].0,
                values: std::collections::VecDeque::new(),
            })
            .collect();
        Self {
            stages,
            final_first: ranges.last().map_or(0, |range| range.0),
            final_values: Vec::new(),
        }
    }

    fn feed(&mut self, level: usize, index: i64, value: [f32; 4]) {
        if level == self.stages.len() {
            debug_assert_eq!(
                index,
                self.final_first + signed(self.final_values.len()),
                "reduction samples are emitted in order"
            );
            self.final_values.push(value);
            return;
        }
        self.stages[level].values.push_back(value);
        loop {
            let produced = {
                let stage = &mut self.stages[level];
                if stage.next > stage.output.1 {
                    None
                } else {
                    let last = stage.next.saturating_mul(2).saturating_add(2);
                    if index < last.min(stage.input.1) {
                        None
                    } else {
                        let at = |i: i64| {
                            if i < stage.input.0 || i > stage.input.1 || i < stage.first {
                                return [0.0; 4];
                            }
                            usize::try_from(i - stage.first)
                                .ok()
                                .and_then(|at| stage.values.get(at))
                                .copied()
                                .unwrap_or([0.0; 4])
                        };
                        let j = stage.next;
                        let mut sum = Pairwise::new();
                        for (offset, weight) in [-1_i64, 0, 1, 2].into_iter().zip(HALVING) {
                            sum.push(product(
                                weight,
                                at(j.saturating_mul(2).saturating_add(offset)),
                            ));
                        }
                        stage.next = stage.next.saturating_add(1);
                        let keep = stage.next.saturating_mul(2).saturating_sub(1);
                        while stage.first < keep && !stage.values.is_empty() {
                            let _ = stage.values.pop_front();
                            stage.first = stage.first.saturating_add(1);
                        }
                        Some((j, sum.total()))
                    }
                }
            };
            let Some((j, value)) = produced else {
                break;
            };
            self.feed(level + 1, j, value);
        }
    }

    fn at(&self, index: i64) -> [f32; 4] {
        usize::try_from(index - self.final_first)
            .ok()
            .and_then(|at| self.final_values.get(at))
            .copied()
            .unwrap_or([0.0; 4])
    }
}

fn inside(rect: TexelRect, x: i64, y: i64) -> bool {
    x >= rect.x0 && y >= rect.y0 && x < rect.x1 && y < rect.y1
}

fn streamed_stage(
    passes: &[Pass],
    supports: &[TexelRect],
    input: &dyn Fn(i64, i64) -> [f32; 4],
    stage: usize,
    x: i64,
    y: i64,
) -> [f32; 4] {
    if !inside(supports[stage], x, y) {
        return [0.0; 4];
    }
    if stage == 0 {
        return input(x, y);
    }
    let before = |x, y| streamed_stage(passes, supports, input, stage - 1, x, y);
    match &passes[stage - 1] {
        Pass::Matrix(matrix) => matrix.apply(before(x, y)),
        Pass::Blur(blur) => {
            streamed_separable(&before, supports[stage - 1], blur.x(), blur.y(), x, y)
        }
        Pass::Shadow(shadow) => {
            let source = before(x, y);
            let blurred =
                streamed_separable(&before, supports[stage - 1], shadow.x(), shadow.y(), x, y);
            let alpha = blurred[3];
            let color = shadow.color();
            std::array::from_fn(|channel| {
                (source[channel] + color[channel] * alpha * (1.0 - source[3])).clamp(0.0, 1.0)
            })
        }
    }
}

fn streamed_separable(
    input: &dyn Fn(i64, i64) -> [f32; 4],
    support: TexelRect,
    x_axis: &Axis,
    y_axis: &Axis,
    x: i64,
    y: i64,
) -> [f32; 4] {
    if support.is_empty() {
        return [0.0; 4];
    }
    let horizontal = |row| {
        streamed_axis(x_axis, x, (support.x0, support.x1 - 1), &|column| {
            input(column, row)
        })
    };
    streamed_axis(y_axis, y, (support.y0, support.y1 - 1), &horizontal)
        .map(|channel| channel.clamp(0.0, 1.0))
}

fn streamed_mirrored_stage(
    passes: &[Pass],
    bounds: TexelRect,
    input: &dyn Fn(i64, i64) -> [f32; 4],
    stage: usize,
    x: i64,
    y: i64,
) -> [f32; 4] {
    if !inside(bounds, x, y) {
        return [0.0; 4];
    }
    if stage == 0 {
        return input(x, y);
    }
    let before = |x, y| streamed_mirrored_stage(passes, bounds, input, stage - 1, x, y);
    match &passes[stage - 1] {
        Pass::Matrix(matrix) => matrix.apply(before(x, y)),
        Pass::Blur(blur) => streamed_mirrored_separable(&before, bounds, blur.x(), blur.y(), x, y),
        Pass::Shadow(shadow) => {
            let source = before(x, y);
            let blurred = if MIRROR_SHADOWS {
                streamed_mirrored_separable(&before, bounds, shadow.x(), shadow.y(), x, y)
            } else {
                streamed_separable(&before, bounds, shadow.x(), shadow.y(), x, y)
            };
            let alpha = blurred[3];
            let color = shadow.color();
            std::array::from_fn(|channel| {
                (source[channel] + color[channel] * alpha * (1.0 - source[3])).clamp(0.0, 1.0)
            })
        }
    }
}

fn streamed_mirrored_separable(
    input: &dyn Fn(i64, i64) -> [f32; 4],
    bounds: TexelRect,
    x_axis: &Axis,
    y_axis: &Axis,
    x: i64,
    y: i64,
) -> [f32; 4] {
    if bounds.is_empty() {
        return [0.0; 4];
    }
    let horizontal = |row| {
        streamed_mirrored_axis(x_axis, x, (bounds.x0, bounds.x1), &|column| {
            input(column, row)
        })
    };
    streamed_mirrored_axis(y_axis, y, (bounds.y0, bounds.y1), &horizontal)
        .map(|channel| channel.clamp(0.0, 1.0))
}

/// One mirrored axis output without retaining its source line. Reduction
/// stages consume only the finite range required by this output; their
/// level-zero indices are reflected into `bounds` before sampling.
fn streamed_mirrored_axis(
    axis: &Axis,
    output: i64,
    bounds: (i64, i64),
    input: &dyn Fn(i64) -> [f32; 4],
) -> [f32; 4] {
    let (lo, hi) = bounds;
    if lo >= hi {
        return [0.0; 4];
    }
    if axis.mirrored_mean(u64::try_from(hi - lo).unwrap_or(u64::MAX)) {
        let weight = (1.0 / (hi - lo) as f64) as f32;
        let mut mean = Pairwise::new();
        for index in lo..hi {
            mean.push(product(weight, input(index)));
        }
        return mean.total();
    }
    let taps = axis.taps();
    if taps.weights().is_empty() {
        return [0.0; 4];
    }
    let Some((first_reconstructed, reconstruction)) = axis.reconstruction(output) else {
        let mut sum = Pairwise::new();
        for (offset, weight) in (taps.first()..).zip(taps.weights()) {
            sum.push(product(
                *weight,
                input(reflect(output.saturating_add(offset), lo, hi)),
            ));
        }
        return sum.total();
    };
    let last_tap = taps.first().saturating_add(
        i64::try_from(taps.weights().len())
            .unwrap_or(i64::MAX)
            .saturating_sub(1),
    );
    let final_required = (
        first_reconstructed.saturating_add(taps.first()),
        first_reconstructed
            .saturating_add(3)
            .saturating_add(last_tap),
    );
    let levels = usize::try_from(axis.halvings()).unwrap_or(0);
    let mut ranges = vec![(0, 0); levels + 1];
    ranges[levels] = final_required;
    for level in (1..=levels).rev() {
        let (from, to) = ranges[level];
        ranges[level - 1] = (
            from.saturating_mul(2).saturating_sub(1),
            to.saturating_mul(2).saturating_add(2),
        );
    }
    let mut reduced = ReductionCascade::new(&ranges);
    for index in ranges[0].0..=ranges[0].1 {
        reduced.feed(0, index, input(reflect(index, lo, hi)));
    }
    let blurred = |sample: i64| {
        let mut sum = Pairwise::new();
        for (offset, weight) in (taps.first()..).zip(taps.weights()) {
            sum.push(product(*weight, reduced.at(sample.saturating_add(offset))));
        }
        sum.total()
    };
    let mut sum = Pairwise::new();
    for (sample, weight) in (first_reconstructed..).zip(reconstruction) {
        sum.push(product(weight, blurred(sample)));
    }
    sum.total()
}

/// One output of an axis, preserving the executor's multiplication and
/// pairwise-add order. Reduced samples are streamed through the halving
/// cascade instead of being retained as a full line.
fn streamed_axis(
    axis: &Axis,
    output: i64,
    nonzero: (i64, i64),
    input: &dyn Fn(i64) -> [f32; 4],
) -> [f32; 4] {
    let taps = axis.taps();
    if taps.weights().is_empty() || nonzero.0 > nonzero.1 {
        return [0.0; 4];
    }
    let Some((first_reconstructed, reconstruction)) = axis.reconstruction(output) else {
        let mut sum = Pairwise::new();
        for (offset, weight) in (taps.first()..).zip(taps.weights()) {
            let index = output.saturating_add(offset);
            let value = if index < nonzero.0 || index > nonzero.1 {
                [0.0; 4]
            } else {
                input(index)
            };
            sum.push(product(*weight, value));
        }
        return sum.total();
    };

    let last_tap = taps.first().saturating_add(
        i64::try_from(taps.weights().len())
            .unwrap_or(i64::MAX)
            .saturating_sub(1),
    );
    let final_required = (
        first_reconstructed.saturating_add(taps.first()),
        first_reconstructed
            .saturating_add(3)
            .saturating_add(last_tap),
    );
    let levels = usize::try_from(axis.halvings()).unwrap_or(0);
    let mut required = vec![(0, 0); levels + 1];
    required[levels] = final_required;
    for level in (1..=levels).rev() {
        let (lo, hi) = required[level];
        required[level - 1] = (
            lo.saturating_mul(2).saturating_sub(1),
            hi.saturating_mul(2).saturating_add(2),
        );
    }
    let mut possible = vec![(0, -1); levels + 1];
    possible[0] = nonzero;
    for level in 1..=levels {
        let (lo, hi) = possible[level - 1];
        // `[2j-1, 2j+2]` intersects `lo..=hi`.
        let lower = lo.saturating_sub(2);
        let ceil_half = lower.div_euclid(2) + i64::from(lower.rem_euclid(2) != 0);
        possible[level] = (ceil_half, hi.saturating_add(1).div_euclid(2));
    }
    let ranges: Vec<_> = required
        .iter()
        .zip(possible)
        .map(|(&(r0, r1), (p0, p1))| (r0.max(p0), r1.min(p1)))
        .collect();
    if ranges.iter().any(|range| range.0 > range.1) {
        return [0.0; 4];
    }
    let mut reduced = ReductionCascade::new(&ranges);
    for index in ranges[0].0..=ranges[0].1 {
        reduced.feed(0, index, input(index));
    }
    let blurred = |sample: i64| {
        let mut sum = Pairwise::new();
        for (offset, weight) in (taps.first()..).zip(taps.weights()) {
            sum.push(product(*weight, reduced.at(sample.saturating_add(offset))));
        }
        sum.total()
    };
    let mut sum = Pairwise::new();
    for (sample, weight) in (first_reconstructed..).zip(reconstruction) {
        sum.push(product(weight, blurred(sample)));
    }
    sum.total()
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
