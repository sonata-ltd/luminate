//! Pure-Rust stroke dashing along cubic Bézier paths.
//!
//! Dashing is performed directly on cubic subpaths rather than forwarded to
//! renderer-specific dash implementations, guaranteeing consistent SVG
//! `stroke-dasharray` / `stroke-dashoffset` semantics across every backend:
//! odd-length arrays are doubled, negative and large offsets wrap cleanly in
//! `f64`, `[0.0, gap]` patterns emit zero-length dot subpaths for round/square
//! caps, curved segments stay exact cubics via de Casteljau subdivision, and
//! closed loops merge a dash crossing the start/end seam without doubling caps
//! or alpha.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::engine::Target;
use crate::key::MotionKey;
use crate::track::{self, Curve};
use crate::{Anim, Interpolate, InterpolateContext, Motion};

use super::cubic::Cubic;
use super::data::{MAX_PATH_SEGMENTS, PathData, PathError, Subpath};

/// Upper bound on segment count produced by [`DashPattern::interpolate`] when
/// taking the least common multiple of two different pattern lengths.
const MAX_INTERP_SEGMENTS: usize = 64;

/// Sanitises a dash or gap length: non-finite or negative values clamp to
/// `+0.0`.
#[inline]
const fn sanitise_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

/// Sanitises a signed dash offset: non-finite values become `+0.0`, and `-0.0`
/// normalises to `+0.0`.
#[inline]
const fn sanitise_signed(v: f32) -> f32 {
    if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    }
}

/// A repeating stroke dash pattern and phase offset, in path or logical-pixel
/// units (SVG `stroke-dasharray` / `stroke-dashoffset`).
///
/// Even indices (`0, 2, ...`) are drawn dashes; odd indices (`1, 3, ...`) are
/// undrawn gaps. Odd-length patterns repeat twice when stroked (`[a]` behaves as
/// `[a, a]`), matching SVG and Canvas 2D. An empty pattern (or one whose entries
/// are all zero) represents a solid stroke.
///
/// Every constructor and builder sanitises non-finite and negative segment
/// lengths eagerly so [`PartialEq`] stays reflexive for [`Motion`] idempotency.
#[derive(Debug, Clone, PartialEq)]
pub struct DashPattern {
    segments: Arc<[f32]>,
    offset: f32,
}

impl Default for DashPattern {
    fn default() -> Self {
        Self::solid()
    }
}

impl DashPattern {
    /// A solid stroke with no dashes.
    #[must_use]
    pub fn solid() -> Self {
        Self {
            segments: Arc::from([]),
            offset: 0.0,
        }
    }

    /// Creates a dash pattern from alternating dash and gap lengths.
    ///
    /// Non-finite and negative entries are clamped to `0.0`. An empty sequence,
    /// or one whose sanitised entries are all zero, collapses to
    /// [`DashPattern::solid`].
    #[must_use]
    pub fn new(segments: impl IntoIterator<Item = f32>) -> Self {
        let segs: Vec<f32> = segments.into_iter().map(sanitise_non_negative).collect();
        if segs.is_empty() || segs.iter().all(|&v| v == 0.0) {
            return Self::solid();
        }
        Self {
            segments: Arc::from(segs),
            offset: 0.0,
        }
    }

    /// Creates a zero-length dot pattern (`[0.0, spacing]`) for round or square
    /// caps, with centre-to-centre spacing `spacing`.
    ///
    /// Collapses to [`DashPattern::solid`] if `spacing` is non-positive or
    /// non-finite.
    #[must_use]
    pub fn dotted(spacing: f32) -> Self {
        let gap = sanitise_non_negative(spacing);
        if gap > 0.0 {
            Self {
                segments: Arc::from([0.0, gap]),
                offset: 0.0,
            }
        } else {
            Self::solid()
        }
    }

    /// Creates a simple two-entry `[dash, gap]` pattern.
    #[must_use]
    pub fn dashed(dash: f32, gap: f32) -> Self {
        Self::new([dash, gap])
    }

    /// Sets the dash phase offset, in the same units as the segment lengths
    /// (positive offsets shift the pattern backward along the path, matching
    /// SVG `stroke-dashoffset`).
    ///
    /// Non-finite values become `0.0`.
    #[must_use]
    pub fn with_offset(mut self, offset: f32) -> Self {
        self.offset = sanitise_signed(offset);
        self
    }

    /// The authored dash and gap lengths (empty for a solid stroke).
    #[must_use]
    pub fn segments(&self) -> &[f32] {
        &self.segments
    }

    /// The dash phase offset.
    #[must_use]
    pub const fn offset(&self) -> f32 {
        self.offset
    }

    /// `true` when this pattern represents a solid (undashed) stroke.
    #[must_use]
    pub fn is_solid(&self) -> bool {
        self.segments.is_empty()
    }

    /// The full repeating cycle length, accounting for odd-length doubling.
    ///
    /// Returns `0.0` for a solid pattern.
    #[must_use]
    pub fn period(&self) -> f32 {
        if self.segments.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.segments.iter().map(|&v| f64::from(v)).sum();
        let full = if self.segments.len() % 2 == 1 {
            sum * 2.0
        } else {
            sum
        };
        full.min(f64::from(f32::MAX)) as f32
    }

    /// Whether two dash patterns have bitwise-identical segments and offset
    /// (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.offset.to_bits() == other.offset.to_bits()
            && (Arc::ptr_eq(&self.segments, &other.segments)
                || (self.segments.len() == other.segments.len()
                    && self
                        .segments
                        .iter()
                        .zip(other.segments.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())))
    }

    /// Feeds the pattern's segment bits and offset bits to `state`,
    /// consistently with [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.segments.len().hash(state);
        for segment in self.segments.iter() {
            segment.to_bits().hash(state);
        }
        self.offset.to_bits().hash(state);
    }
}

impl From<DashPattern> for Anim<DashPattern> {
    /// A dash pattern that never moves.
    fn from(pattern: DashPattern) -> Self {
        Self::constant(pattern)
    }
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_capped(a: usize, b: usize, cap: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    let g = gcd(a, b);
    (a / g).saturating_mul(b).min(cap)
}

impl crate::Compose for DashPattern {}

impl Interpolate for DashPattern {
    /// Interpolates two dash patterns following CSS repeatable-list rules:
    ///
    /// - `solid <-> dashed` switches discretely at `t = 0.5`.
    /// - Two dashed patterns expand to the least common multiple of their
    ///   lengths (capped cleanly at 64 entries) and blend each entry linearly,
    ///   clamping negative overshoot to `0.0`.
    /// - `offset` blends linearly.
    /// - Exact endpoints (`t == 0.0`, `t == 1.0`) return their authored ends.
    fn interpolate(&self, to: &Self, t: f32, _cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if self.is_solid() != to.is_solid() {
            return if t < 0.5 { self.clone() } else { to.clone() };
        }
        let offset = sanitise_signed(track::lerp(self.offset, to.offset, t));
        if self.is_solid() {
            return Self::solid().with_offset(offset);
        }
        let a = self.segments();
        let b = to.segments();
        let count = lcm_capped(a.len(), b.len(), MAX_INTERP_SEGMENTS);
        let blended = (0..count).map(|i| track::lerp(a[i % a.len()], b[i % b.len()], t));
        Self::new(blended).with_offset(offset)
    }
}

impl Target for DashPattern {
    type Output = Self;
    type Options = ();

    fn animate(self, motion: &Motion, key: MotionKey, curve: &Curve, (): ()) -> Anim<Self> {
        motion.transition(key, curve, self)
    }
}

/// Per-subpath arc-length table in `f64` for accurate dash slicing without
/// `f32` accumulation drift on long paths.
struct SubpathArcTable {
    first: Vec<usize>,
    samples: Vec<(f64, f64)>,
    total_len: f64,
}

impl SubpathArcTable {
    fn new(subpath: &Subpath) -> Self {
        let mut first = Vec::with_capacity(subpath.segments.len());
        let mut samples = Vec::new();
        let mut total = 0.0_f64;

        for segment in &subpath.segments {
            first.push(samples.len());
            samples.push((0.0, total));

            let n = segment.steps().max(1);
            let mut prev = segment.eval_f64(0.0);
            for step in 1..=n {
                let t = f64::from(step) / f64::from(n);
                let pt = segment.eval_f64(t);
                total += (pt[0] - prev[0]).hypot(pt[1] - prev[1]);
                prev = pt;
                samples.push((t, total));
            }
        }

        Self {
            first,
            samples,
            total_len: total,
        }
    }

    /// Locates `(segment_index, t)` at arc-length `s ∈ [0, total_len]`.
    fn locate(&self, s: f64) -> (usize, f32) {
        let s = s.clamp(0.0, self.total_len);
        let k = self
            .samples
            .partition_point(|&(_, sample_s)| sample_s <= s)
            .saturating_sub(1);
        let segment = self
            .first
            .partition_point(|&start_idx| start_idx <= k)
            .saturating_sub(1);
        let seg_end = self
            .first
            .get(segment + 1)
            .copied()
            .unwrap_or(self.samples.len());

        if k + 1 >= seg_end {
            return (segment, self.samples[k].0 as f32);
        }

        let (t0, s0) = self.samples[k];
        let (t1, s1) = self.samples[k + 1];
        let t = if s1 > s0 {
            t0 + (t1 - t0) * ((s - s0) / (s1 - s0))
        } else {
            t0
        };

        (segment, t.clamp(0.0, 1.0) as f32)
    }

    fn point_at(&self, subpath: &Subpath, s: f64) -> iced_core::Point {
        let (seg, t) = self.locate(s);
        subpath.segments[seg].eval(t)
    }

    /// Appends exact cubic subsegments covering `[s0, s1]` into `out`,
    /// enforcing `budget`. Returns `Err(())` if `budget` is exhausted.
    fn extract_slice(
        &self,
        subpath: &Subpath,
        s0: f64,
        s1: f64,
        out: &mut Vec<Cubic>,
        budget: &mut usize,
    ) -> Result<(), ()> {
        if s1 <= s0 || self.total_len <= 0.0 {
            return Ok(());
        }
        let (first_seg, t0) = self.locate(s0);
        let (last_seg, t1) = self.locate(s1);

        for (offset, segment) in subpath.segments[first_seg..=last_seg].iter().enumerate() {
            let seg = first_seg + offset;
            let from = if seg == first_seg { t0 } else { 0.0 };
            let to = if seg == last_seg { t1 } else { 1.0 };
            if to <= from {
                continue;
            }
            if *budget == 0 {
                return Err(());
            }
            *budget -= 1;
            out.push(segment.subsegment(from, to));
        }

        Ok(())
    }
}

/// Prepared even-length dash pattern in `f64` with its initial `(idx, rem)`
/// state at `s = 0`.
struct PreparedDash {
    arr: Vec<f64>,
    period: f64,
    on_per_cycle: usize,
    init_idx: usize,
    init_rem: f64,
}

impl PreparedDash {
    fn prepare(pattern: &DashPattern) -> Option<Self> {
        let segs = pattern.segments();
        if segs.is_empty() {
            return None;
        }
        let arr: Vec<f64> = if segs.len() % 2 == 1 {
            segs.iter()
                .chain(segs.iter())
                .map(|&v| f64::from(v))
                .collect()
        } else {
            segs.iter().map(|&v| f64::from(v)).collect()
        };
        let period: f64 = arr.iter().sum();
        if !(period.is_finite() && period > 0.0) {
            return None;
        }
        let on_per_cycle = arr.len() / 2;

        let mut off = f64::from(pattern.offset()).rem_euclid(period);
        if off >= period {
            off = 0.0;
        }

        // Strict `off > seg || (off == seg && seg > 0.0)` preserves an initial
        // `0.0` dot at `offset == 0.0` while skipping a completed positive dash.
        let mut init_idx = 0usize;
        while init_idx < arr.len() {
            let seg = arr[init_idx];
            if off > seg || (off == seg && seg > 0.0) {
                off -= seg;
                init_idx += 1;
            } else {
                break;
            }
        }
        if init_idx >= arr.len() {
            init_idx = 0;
            off = 0.0;
        }
        let init_rem = (arr[init_idx] - off).max(0.0);

        Some(Self {
            arr,
            period,
            on_per_cycle,
            init_idx,
            init_rem,
        })
    }
}

/// Emits positive-length dash segments within `[dist, end_dist]` clipped to
/// `clip_list`. Returns `Err(())` if `budget` is exhausted.
#[allow(clippy::too_many_arguments)]
fn emit_positive_dash(
    subpath: &Subpath,
    table: &SubpathArcTable,
    dist: f64,
    end_dist: f64,
    total_len: f64,
    eps: f64,
    clip_list: &[(f64, f64)],
    out: &mut Vec<Subpath>,
    budget: &mut usize,
    first_positive_idx: &mut Option<usize>,
    last_positive_idx: &mut Option<usize>,
) -> Result<(), ()> {
    for &(c0, c1) in clip_list {
        let a = dist.max(c0);
        let b = end_dist.min(c1);
        if b <= a + eps * 0.1 {
            continue;
        }
        let mut segs = Vec::new();
        if table
            .extract_slice(subpath, a, b, &mut segs, budget)
            .is_err()
        {
            if !segs.is_empty() {
                out.push(Subpath {
                    segments: segs,
                    closed: false,
                });
            }
            return Err(());
        }
        if !segs.is_empty() {
            let pushed_idx = out.len();
            if a <= eps && first_positive_idx.is_none() {
                *first_positive_idx = Some(pushed_idx);
            }
            if b >= total_len - eps {
                *last_positive_idx = Some(pushed_idx);
            }
            out.push(Subpath {
                segments: segs,
                closed: false,
            });
        }
    }
    Ok(())
}

/// Advances `dist` in O(1) by an integer multiple of `period` into the
/// neighbourhood of the next active clip interval, returning `false` once
/// `dist` has passed every interval in `clips`.
fn fast_forward_to_clip(dist: &mut f64, period: f64, eps: f64, clips: &[(f64, f64)]) -> bool {
    let mut next_c0 = f64::INFINITY;
    for &(c0, c1) in clips {
        if c1 >= *dist - eps {
            next_c0 = next_c0.min(c0);
        }
    }
    if !next_c0.is_finite() {
        return false;
    }
    if *dist + 2.0 * period < next_c0 - eps {
        let skip = ((next_c0 - eps - *dist) / period).floor() - 1.0;
        if skip >= 1.0 {
            *dist += skip * period;
        }
    }
    true
}

/// Merges the final positive dash with the initial positive dash on a closed
/// subpath while keeping any leading zero-length dots untouched.
fn merge_closed_seam(
    out: &mut Vec<Subpath>,
    first_positive_idx: Option<usize>,
    last_positive_idx: Option<usize>,
) {
    if let (Some(fi), Some(li)) = (first_positive_idx, last_positive_idx) {
        if fi == li {
            out[fi].closed = true;
        } else if li > fi {
            let first = out.remove(fi);
            out[li - 1].segments.extend(first.segments);
        }
    }
}

/// Emits a zero-length dot at `dist` when inside an active clip interval.
/// Returns `Err(())` if `budget` is exhausted.
#[allow(clippy::too_many_arguments)]
fn emit_zero_length_dot(
    subpath: &Subpath,
    table: &SubpathArcTable,
    dist: f64,
    total_len: f64,
    eps: f64,
    clips: Option<&[(f64, f64)]>,
    out: &mut Vec<Subpath>,
    budget: &mut usize,
) -> Result<(), ()> {
    if subpath.closed && dist >= total_len - eps {
        return Ok(());
    }
    let s_dot = dist.min(total_len);
    let in_clip = clips.is_none_or(|cs| {
        cs.iter()
            .any(|&(c0, c1)| s_dot >= c0 - eps && s_dot <= c1 + eps)
    });
    if !in_clip {
        return Ok(());
    }
    if *budget == 0 {
        return Err(());
    }
    *budget -= 1;
    let pt = table.point_at(subpath, s_dot);
    out.push(Subpath {
        segments: vec![Cubic::point(pt)],
        closed: false,
    });
    Ok(())
}

/// Handles a degenerate zero-length subpath by emitting a single dot when the
/// pattern starts "on" and `0.0` lies inside an active clip interval.
fn dash_zero_length_subpath(
    subpath: &Subpath,
    prepared: &PreparedDash,
    clips: Option<&[(f64, f64)]>,
    out: &mut Vec<Subpath>,
    budget: &mut usize,
) -> bool {
    let allowed = clips.is_none_or(|cs| cs.iter().any(|&(a, b)| a <= 0.0 && b >= 0.0));
    if allowed && prepared.init_idx.is_multiple_of(2) {
        if *budget == 0 {
            return true;
        }
        *budget -= 1;
        out.push(Subpath {
            segments: vec![Cubic::point(subpath.segments[0].p0)],
            closed: false,
        });
    }
    false
}

/// Dashes a single subpath against optional sorted clip intervals in `[0, L]`.
///
/// Returns `true` if the segment budget was exceeded.
#[allow(clippy::too_many_arguments)]
fn dash_one_subpath(
    subpath: &Subpath,
    table: &SubpathArcTable,
    prepared: &PreparedDash,
    clips: Option<&[(f64, f64)]>,
    strict_budget: bool,
    out: &mut Vec<Subpath>,
    budget: &mut usize,
) -> bool {
    let total_len = table.total_len;
    if subpath.segments.is_empty() {
        return false;
    }
    if total_len <= 0.0 {
        return dash_zero_length_subpath(subpath, prepared, clips, out, budget);
    }

    let full_interval = [(0.0, total_len)];
    let clip_list = clips.unwrap_or(&full_interval);
    if clip_list.is_empty() {
        return false;
    }

    // Reject sub-ULP periods that cannot reliably advance across `total_len`,
    // and in strict mode reject patterns whose estimated dash count exceeds
    // the remaining budget up front.
    if prepared.period <= total_len * 1e-9 {
        return true;
    }
    if strict_budget {
        let clip_span: f64 = clip_list.iter().map(|&(a, b)| (b - a).max(0.0)).sum();
        let est_dashes = (clip_span / prepared.period) * (prepared.on_per_cycle as f64);
        if !est_dashes.is_finite() || est_dashes > (*budget as f64) * 2.0 {
            return true;
        }
    }

    let eps = total_len * 1e-7;
    let mut first_positive_idx: Option<usize> = None;
    let mut last_positive_idx: Option<usize> = None;
    let mut idx = prepared.init_idx;
    let mut first_step = true;
    let mut dist = 0.0_f64;

    let max_steps = (*budget)
        .saturating_add(1)
        .saturating_mul(prepared.arr.len().saturating_add(2))
        .saturating_add(prepared.arr.len().saturating_mul(4))
        .saturating_add(64);
    let mut steps = 0usize;

    while dist <= total_len + eps {
        if let Some(cs) = clips
            && !fast_forward_to_clip(&mut dist, prepared.period, eps, cs)
        {
            break;
        }

        steps += 1;
        if steps > max_steps {
            return true;
        }

        let is_on = idx.is_multiple_of(2);
        let d_len = if first_step {
            first_step = false;
            prepared.init_rem
        } else {
            prepared.arr[idx]
        };

        if d_len == 0.0 {
            if is_on
                && emit_zero_length_dot(subpath, table, dist, total_len, eps, clips, out, budget)
                    .is_err()
            {
                return true;
            }
            if dist >= total_len - eps {
                break;
            }
        } else {
            if dist >= total_len - eps {
                break;
            }
            let end_dist = (dist + d_len).min(total_len);
            if is_on
                && emit_positive_dash(
                    subpath,
                    table,
                    dist,
                    end_dist,
                    total_len,
                    eps,
                    clip_list,
                    out,
                    budget,
                    &mut first_positive_idx,
                    &mut last_positive_idx,
                )
                .is_err()
            {
                return true;
            }
            dist += d_len;
        }

        idx = (idx + 1) % prepared.arr.len();
    }

    if subpath.closed {
        merge_closed_seam(out, first_positive_idx, last_positive_idx);
    }

    false
}

/// Core dashing entry point returning `(subpaths, exceeded_budget)`.
fn dash_subpaths_inner(
    subpaths: &[Subpath],
    pattern: &DashPattern,
    clips: Option<&[Vec<(f64, f64)>]>,
    max_segments: usize,
) -> (Vec<Subpath>, bool) {
    let Some(prepared) = PreparedDash::prepare(pattern) else {
        return (subpaths.to_vec(), false);
    };

    let mut out = Vec::new();
    let mut budget = max_segments;

    for (i, subpath) in subpaths.iter().enumerate() {
        let clip_slice = clips.and_then(|all| all.get(i)).map(Vec::as_slice);
        if clip_slice.is_some_and(<[(f64, f64)]>::is_empty) {
            continue;
        }
        let table = SubpathArcTable::new(subpath);
        if dash_one_subpath(
            subpath,
            &table,
            &prepared,
            clip_slice,
            true,
            &mut out,
            &mut budget,
        ) {
            return (out, true);
        }
    }

    (out, false)
}

/// Dashes `subpaths` with `pattern`, optionally restricting output to
/// per-subpath arc-length clip intervals so dashes stay anchored to the path
/// while a [`DrawRange`](super::DrawRange) sweeps across it.
///
/// When `range` is `Some((start, end, wraps))`, the clip intervals are computed
/// in `subpaths`'s own arc-length space (with `start, end` as fractions of the
/// total length across all subpaths, matching `ArcLength::trim_around`).
///
/// If dashing exceeds [`MAX_PATH_SEGMENTS`], emission stops cleanly at the
/// budget and logs a warning rather than returning an error.
#[allow(dead_code)] // called by the path widget (`feature = "geometry"`) and tests
pub(crate) fn dash_subpaths_clipped(
    subpaths: &[Subpath],
    pattern: &DashPattern,
    range: Option<(f32, f32, bool)>,
) -> Vec<Subpath> {
    let Some(prepared) = PreparedDash::prepare(pattern) else {
        return subpaths.to_vec();
    };

    let tables: Vec<SubpathArcTable> = subpaths.iter().map(SubpathArcTable::new).collect();
    let clips: Option<Vec<Vec<(f64, f64)>>> = range.map(|(start, end, wraps)| {
        let total: f64 = tables.iter().map(|t| t.total_len).sum();
        if total <= 0.0 {
            return vec![Vec::new(); subpaths.len()];
        }
        if wraps && subpaths.len() == 1 && subpaths[0].closed {
            let l = tables[0].total_len;
            let s_hi = (f64::from(end) * l).clamp(0.0, l);
            let s_lo = (f64::from(start + 1.0) * l).clamp(0.0, l);
            let mut intervals = Vec::with_capacity(2);
            if s_hi > 0.0 {
                intervals.push((0.0, s_hi));
            }
            if s_lo < l {
                intervals.push((s_lo, l));
            }
            return vec![intervals];
        }

        let g0 = f64::from(start.clamp(0.0, 1.0)) * total;
        let g1 = f64::from(end.clamp(0.0, 1.0)) * total;
        if g1 <= g0 {
            return vec![Vec::new(); subpaths.len()];
        }

        let mut cursor = 0.0_f64;
        tables
            .iter()
            .map(|table| {
                let sub_start = cursor;
                let sub_end = cursor + table.total_len;
                cursor = sub_end;
                let lo = g0.max(sub_start) - sub_start;
                let hi = g1.min(sub_end) - sub_start;
                if hi > lo { vec![(lo, hi)] } else { Vec::new() }
            })
            .collect()
    });

    let mut out = Vec::new();
    let mut budget = MAX_PATH_SEGMENTS;
    let mut exceeded = false;

    for (i, (subpath, table)) in subpaths.iter().zip(&tables).enumerate() {
        let clip_slice = clips.as_ref().and_then(|all| all.get(i)).map(Vec::as_slice);
        if clip_slice.is_some_and(<[(f64, f64)]>::is_empty) {
            continue;
        }
        if dash_one_subpath(
            subpath,
            table,
            &prepared,
            clip_slice,
            false,
            &mut out,
            &mut budget,
        ) {
            exceeded = true;
            break;
        }
    }

    if exceeded {
        log::warn!(
            "path dashing exceeded MAX_PATH_SEGMENTS ({MAX_PATH_SEGMENTS}); truncating remaining dashes"
        );
    }

    out
}

impl PathData {
    /// Returns a new path sliced into dashes according to `pattern`.
    ///
    /// - A solid pattern returns a clone of `self`.
    /// - Odd-length patterns are doubled (`[a]` becomes `[a, a]`).
    /// - Dash state resets at the start of every subpath.
    /// - Zero-length "on" entries (`[0.0, gap]`) emit single-point subpaths so
    ///   round or square caps draw dots on every backend.
    /// - Curved segments are subdivided with de Casteljau rather than flattened
    ///   to chords.
    /// - Closed loops whose dash crosses the start/end seam merge into a single
    ///   continuous dash without extra caps or doubled alpha.
    ///
    /// # Errors
    ///
    /// - [`PathError::TooManySegments`] if dashing would exceed
    ///   [`MAX_PATH_SEGMENTS`].
    /// - [`PathError::Empty`] if the pattern and offset leave no visible dashes
    ///   on the path.
    pub fn dashed(&self, pattern: &DashPattern) -> Result<Self, PathError> {
        if pattern.is_solid() {
            return Ok(self.clone());
        }
        let (subpaths, exceeded) =
            dash_subpaths_inner(&self.subpaths, pattern, None, MAX_PATH_SEGMENTS);
        if exceeded {
            return Err(PathError::TooManySegments);
        }
        Self::from_subpaths(subpaths)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::time::Duration;

    use iced_core::Point;

    use super::*;
    use crate::path::ArcLength;
    use crate::testing::FrameClock;
    use crate::{Curve, Motion, TimingFunction, key};

    const CX: InterpolateContext = InterpolateContext::DEFAULT;

    fn hash_pattern(p: &DashPattern) -> u64 {
        let mut h = DefaultHasher::new();
        p.hash_exact(&mut h);
        h.finish()
    }

    fn line(len: f32) -> PathData {
        PathData::builder()
            .move_to(Point::ORIGIN)
            .line_to(Point::new(len, 0.0))
            .build()
            .unwrap()
    }

    #[test]
    fn sanitisation_and_constructors_collapse_invalid_inputs() {
        assert!(DashPattern::default().is_solid());
        assert!(DashPattern::solid().is_solid());
        assert_eq!(DashPattern::solid().period(), 0.0);

        assert!(DashPattern::new([]).is_solid());
        assert!(DashPattern::new([0.0, 0.0, -5.0, f32::NAN, f32::INFINITY]).is_solid());
        assert!(DashPattern::dotted(0.0).is_solid());
        assert!(DashPattern::dotted(-4.0).is_solid());
        assert!(DashPattern::dotted(f32::NAN).is_solid());

        let dirty = DashPattern::new([-2.0, 5.0, f32::NAN, 3.0]).with_offset(f32::NAN);
        assert_eq!(dirty.segments(), &[0.0, 5.0, 0.0, 3.0]);
        assert_eq!(dirty.offset(), 0.0);
        assert_eq!(dirty.period(), 8.0);
        assert_eq!(dirty, dirty, "reflexive PartialEq after sanitisation");

        let neg_zero = DashPattern::dashed(4.0, 2.0).with_offset(-0.0);
        let pos_zero = DashPattern::dashed(4.0, 2.0).with_offset(0.0);
        assert!(neg_zero.exact_eq(&pos_zero));
        assert_eq!(hash_pattern(&neg_zero), hash_pattern(&pos_zero));
    }

    #[test]
    fn odd_length_array_doubles_for_period_and_dashing() {
        let odd = DashPattern::new([10.0]);
        assert_eq!(odd.segments(), &[10.0]);
        assert_eq!(odd.period(), 20.0);

        let three = DashPattern::new([4.0, 2.0, 6.0]);
        assert_eq!(three.period(), 24.0);

        // 40 px line with `[10.0]` -> `[10, 10]` -> dashes `[0..10]` and `[20..30]`.
        let dashed = line(40.0).dashed(&odd).unwrap();
        assert_eq!(dashed.subpath_count(), 2);
        assert!((dashed.subpaths[0].segments[0].p0.x - 0.0).abs() < 1e-4);
        assert!((dashed.subpaths[0].segments[0].p3.x - 10.0).abs() < 1e-4);
        assert!((dashed.subpaths[1].segments[0].p0.x - 20.0).abs() < 1e-4);
        assert!((dashed.subpaths[1].segments[0].p3.x - 30.0).abs() < 1e-4);
    }

    #[test]
    fn negative_and_large_offsets_wrap_cleanly() {
        let pat = DashPattern::dashed(6.0, 4.0); // period = 10
        let pos = line(20.0).dashed(&pat.clone().with_offset(8.0)).unwrap();
        let neg = line(20.0).dashed(&pat.clone().with_offset(-2.0)).unwrap();
        let large = line(20.0).dashed(&pat.with_offset(1_000_008.0)).unwrap();

        assert_eq!(pos.subpath_count(), neg.subpath_count());
        assert_eq!(pos.subpath_count(), large.subpath_count());
        for i in 0..pos.subpath_count() {
            assert!(
                (pos.subpaths[i].segments[0].p0.x - neg.subpaths[i].segments[0].p0.x).abs() < 1e-3
            );
            assert!(
                (pos.subpaths[i].segments[0].p0.x - large.subpaths[i].segments[0].p0.x).abs()
                    < 1e-3
            );
            assert!(
                (pos.subpaths[i].segments[0].p3.x - neg.subpaths[i].segments[0].p3.x).abs() < 1e-3
            );
        }
        // Offset 8.0 skips 6 (on) + 2 (of 4 off), leaving 2 gap then [2..8], [12..18].
        assert_eq!(pos.subpath_count(), 2);
        assert!((pos.subpaths[0].segments[0].p0.x - 2.0).abs() < 1e-4);
        assert!((pos.subpaths[0].segments[0].p3.x - 8.0).abs() < 1e-4);
        assert!((pos.subpaths[1].segments[0].p0.x - 12.0).abs() < 1e-4);
        assert!((pos.subpaths[1].segments[0].p3.x - 18.0).abs() < 1e-4);
    }

    #[test]
    fn dotted_pattern_emits_zero_length_dots_including_initial_at_zero_offset() {
        let dots = DashPattern::dotted(10.0);
        assert_eq!(dots.segments(), &[0.0, 10.0]);
        assert_eq!(dots.period(), 10.0);

        let dashed = line(20.0).dashed(&dots).unwrap();
        assert_eq!(dashed.subpath_count(), 3, "dots at 0, 10, 20");
        for (i, expected_x) in [0.0_f32, 10.0, 20.0].into_iter().enumerate() {
            let seg = dashed.subpaths[i].segments[0];
            assert_eq!(seg, Cubic::point(Point::new(expected_x, 0.0)));
            assert!(!dashed.subpaths[i].closed);
        }

        // Offset 3.0 skips the initial 0.0 dot and shifts remaining dots to 7.0, 17.0.
        let shifted = line(20.0).dashed(&dots.with_offset(3.0)).unwrap();
        assert_eq!(shifted.subpath_count(), 2);
        assert!((shifted.subpaths[0].segments[0].p0.x - 7.0).abs() < 1e-4);
        assert!((shifted.subpaths[1].segments[0].p0.x - 17.0).abs() < 1e-4);
    }

    #[test]
    fn dashing_a_cubic_keeps_all_points_on_the_original_curve() {
        let curve = Cubic::new(
            Point::new(0.0, 0.0),
            Point::new(0.0, 100.0),
            Point::new(100.0, 100.0),
            Point::new(100.0, 0.0),
        );
        let path = PathData::builder()
            .move_to(curve.p0)
            .cubic_to(curve.p1, curve.p2, curve.p3)
            .build()
            .unwrap();
        let dashed = path.dashed(&DashPattern::dashed(15.0, 10.0)).unwrap();
        assert!(dashed.subpath_count() >= 4);

        // Dense reference polyline of the original cubic.
        let dense: Vec<Point> = (0..=4000).map(|i| curve.eval(i as f32 / 4000.0)).collect();
        let dist_to_curve = |p: Point| {
            dense
                .iter()
                .map(|&q| p.distance(q))
                .fold(f32::INFINITY, f32::min)
        };

        // Every point along every dashed cubic must lie on the original curve
        // (and not on a flattened chord).
        let mut has_curved_dash = false;
        for sp in &dashed.subpaths {
            for seg in &sp.segments {
                if !seg.is_line() {
                    has_curved_dash = true;
                }
                for step in 0..=10 {
                    let p = seg.eval(step as f32 / 10.0);
                    let err = dist_to_curve(p);
                    assert!(err < 0.05, "dashed point {p:?} strayed {err} from curve");
                }
            }
        }
        assert!(has_curved_dash, "dashed curve stays cubic, not chords");
    }

    #[test]
    fn closed_loop_seam_merges_dash_crossing_start_and_end() {
        // Square of perimeter 40.
        let square = PathData::builder()
            .move_to(Point::new(0.0, 0.0))
            .line_to(Point::new(10.0, 0.0))
            .line_to(Point::new(10.0, 10.0))
            .line_to(Point::new(0.0, 10.0))
            .close()
            .build()
            .unwrap();

        // `[8, 6]` has period 14: dashes on `[0..8]`, `[14..22]`, `[28..36]` (ends at 36, gap `[36..40]`).
        // With offset `0` and `[10, 4]` (period 14): dashes on `[0..10]`, `[14..24]`, `[28..38]` -> gap `[38..40]`.
        // With `[6, 4]` on perimeter 14? Let's use `[8, 7]` (period 15):
        // `[0..8]`, `[15..23]`, `[30..38]` -> gap at 38..40.
        // With `[10, 6]` (period 16): `[0..10]`, `[16..26]`, `[32..40]`!
        // Here `[32..40]` and `[0..10]` both touch the seam at 0/40 and MUST merge into ONE subpath!
        let dashed = square.dashed(&DashPattern::dashed(10.0, 6.0)).unwrap();
        assert_eq!(
            dashed.subpath_count(),
            2,
            "final [32..40] and initial [0..10] merge into one continuous dash"
        );
        // The merged dash has length 18 (8 + 10) and is open.
        let lengths: Vec<f32> = dashed
            .subpaths
            .iter()
            .map(|sp| ArcLength::new(&PathData::from_subpaths(vec![sp.clone()]).unwrap()).length())
            .collect();
        assert!(
            lengths.iter().any(|&l| (l - 18.0).abs() < 0.05),
            "merged seam dash length ~18: {lengths:?}"
        );
        assert!(
            lengths.iter().any(|&l| (l - 10.0).abs() < 0.05),
            "middle dash length ~10: {lengths:?}"
        );

        // Single dash longer than the entire perimeter stays one closed loop.
        let full = square.dashed(&DashPattern::dashed(100.0, 5.0)).unwrap();
        assert_eq!(full.subpath_count(), 1);
        assert!(full.is_closed_loop());
    }

    #[test]
    fn max_path_segments_budget_is_enforced() {
        let long = line(1_000_000.0);
        let tiny = DashPattern::dashed(1.0, 1.0);
        assert_eq!(long.dashed(&tiny), Err(PathError::TooManySegments));

        // Widget helper clamps cleanly instead of erroring.
        let clipped = dash_subpaths_clipped(&long.subpaths, &tiny, None);
        let segs: usize = clipped.iter().map(|s| s.segments.len()).sum();
        assert!(segs <= MAX_PATH_SEGMENTS);
        assert!(segs > 0);
    }

    #[test]
    fn interpolate_and_motion_idempotency() {
        // LCM of lengths 2 and 3 is 6.
        let a = DashPattern::new([2.0, 4.0]).with_offset(0.0);
        let b = DashPattern::new([10.0, 6.0, 14.0]).with_offset(10.0);
        let mid = a.interpolate(&b, 0.5, &CX);
        assert_eq!(mid.segments(), &[6.0, 5.0, 8.0, 7.0, 4.0, 9.0]);
        assert_eq!(mid.offset(), 5.0);
        assert_eq!(a.interpolate(&b, 0.0, &CX), a);
        assert_eq!(a.interpolate(&b, 1.0, &CX), b);

        // Discrete solid <-> dashed switches at 0.5.
        let solid = DashPattern::solid();
        assert!(solid.interpolate(&a, 0.49, &CX).is_solid());
        assert_eq!(solid.interpolate(&a, 0.5, &CX), a);

        // LCM cap at 64 entries for coprime lengths 11 and 13 (lcm = 143 -> capped at 64).
        let p11 = DashPattern::new(vec![2.0; 11]);
        let p13 = DashPattern::new(vec![4.0; 13]);
        let capped = p11.interpolate(&p13, 0.5, &CX);
        assert_eq!(capped.segments().len(), MAX_INTERP_SEGMENTS);

        // Motion::to idempotency and smooth transition.
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let h1 = m.to(k, &curve, a.clone());
        let h2 = m.to(k, &curve, a.clone());
        assert!(!h1.is_animating());
        assert!(!h2.is_animating());

        let anim = m.to(k, &curve, b.clone());
        assert!(anim.is_animating());
        let _ = clock.run(6);
        let during = anim.get();
        assert_ne!(during, a);
        assert_ne!(during, b);
        let _ = clock.run_until_settled();
        assert_eq!(anim.get(), b);
    }

    #[test]
    fn clipped_dashing_keeps_dashes_anchored_while_draw_range_sweeps() {
        let p = line(100.0);
        let pat = DashPattern::dashed(10.0, 10.0);
        // Full dashes at [0..10], [20..30], [40..50], [60..70], [80..90].
        // DrawRange [0.25, 0.65] -> arc [25..65] clips to [25..30], [40..50], [60..65].
        let clipped = dash_subpaths_clipped(&p.subpaths, &pat, Some((0.25, 0.65, false)));
        assert_eq!(clipped.len(), 3);
        assert!((clipped[0].segments[0].p0.x - 25.0).abs() < 1e-4);
        assert!((clipped[0].segments[0].p3.x - 30.0).abs() < 1e-4);
        assert!((clipped[1].segments[0].p0.x - 40.0).abs() < 1e-4);
        assert!((clipped[1].segments[0].p3.x - 50.0).abs() < 1e-4);
        assert!((clipped[2].segments[0].p0.x - 60.0).abs() < 1e-4);
        assert!((clipped[2].segments[0].p3.x - 65.0).abs() < 1e-4);
    }

    #[test]
    fn d5_tiny_dash_patterns_respect_budget_and_never_hang() {
        use std::sync::mpsc;
        use std::thread;

        fn run_bounded<T: Send + 'static>(
            label: &str,
            f: impl FnOnce() -> T + Send + 'static,
        ) -> T {
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                let _ = tx.send(f());
            });
            rx.recv_timeout(Duration::from_millis(500))
                .unwrap_or_else(|_| panic!("D5: {label} hung / exceeded 500 ms"))
        }

        // Case 1: sub-ULP dash period must not infinite-loop; must return TooManySegments.
        let r1 = run_bounded("line(1.0) with 1e-17 dash", || {
            line(1.0).dashed(&DashPattern::dashed(1e-17, 1e-17))
        });
        assert_eq!(r1, Err(PathError::TooManySegments));

        // Case 2: micro-dash shorter than eps*0.1 must not spin 10^8 times or return Empty.
        let r2 = run_bounded("line(1000.0) with 1e-5 dash", || {
            line(1000.0).dashed(&DashPattern::dashed(1e-5, 1e-5))
        });
        assert_eq!(r2, Err(PathError::TooManySegments));

        // Case 3: clipped dashing near end of path must fast-forward past pre-clip dots in O(1).
        let r3 = run_bounded("dash_subpaths_clipped fast-forward", || {
            let p = line(1000.0);
            dash_subpaths_clipped(
                &p.subpaths,
                &DashPattern::dotted(1e-5),
                Some((0.99999, 1.0, false)),
            )
        });
        assert!(
            !r3.is_empty(),
            "D5: expected dots in [999.99, 1000.0] after fast-forward"
        );
        assert!(
            r3.iter().all(|sp| sp.segments[0].p0.x >= 999.98),
            "D5: dots should lie inside active clip interval"
        );
    }

    #[test]
    fn d6_closed_loop_seam_merge_preserves_leading_zero_length_dot() {
        let square = PathData::builder()
            .move_to(Point::new(0.0, 0.0))
            .line_to(Point::new(10.0, 0.0))
            .line_to(Point::new(10.0, 10.0))
            .line_to(Point::new(0.0, 10.0))
            .close()
            .build()
            .unwrap();

        // Case 1: leading 0.0 dot + full-perimeter positive dash.
        let full = square
            .dashed(&DashPattern::new([0.0, 0.0, 100.0, 5.0]))
            .unwrap();
        assert_eq!(
            full.subpath_count(),
            2,
            "D6: expected leading dot plus one closed loop subpath"
        );
        assert_eq!(
            full.subpaths[0].segments,
            vec![Cubic::point(Point::new(0.0, 0.0))],
            "D6: leading dot must remain untouched"
        );
        assert!(!full.subpaths[0].closed);
        assert!(
            full.subpaths[1].closed,
            "D6: full-perimeter positive dash must be closed"
        );
        assert_eq!(full.subpaths[1].segments.len(), 4);

        // Case 2: leading 0.0 dot + periodic positive dashes crossing the seam.
        let merged = square
            .dashed(&DashPattern::new([0.0, 0.0, 10.0, 6.0]))
            .unwrap();
        assert_eq!(
            merged.subpath_count(),
            5,
            "D6: expected 3 dots + 1 middle dash + 1 seam-merged dash"
        );
        assert_eq!(
            merged.subpaths[0].segments,
            vec![Cubic::point(Point::new(0.0, 0.0))],
            "D6: leading dot at s=0 must remain untouched"
        );
        let lengths: Vec<f32> = merged
            .subpaths
            .iter()
            .map(|sp| ArcLength::new(&PathData::from_subpaths(vec![sp.clone()]).unwrap()).length())
            .collect();
        assert!(
            lengths.iter().any(|&l| (l - 18.0).abs() < 0.05),
            "D6: expected merged seam dash of length ~18, got {lengths:?}"
        );
        assert!(
            lengths.iter().any(|&l| (l - 10.0).abs() < 0.05),
            "D6: expected middle dash of length ~10, got {lengths:?}"
        );
    }
}
