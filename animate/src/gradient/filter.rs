//! The footprint filter: a destination pixel's colour is the gradient's
//! colour averaged over the pixel's footprint (a box filter), in the
//! premultiplied storage encoding.
//!
//! Locally `t` is affine over a pixel, `t ≈ s + α·x + β·y` with `x, y` in
//! `[−½, ½]` device pixels, so `t` over the pixel is distributed as a
//! trapezoid (a box of width `|α|` convolved with one of width `|β|`); the
//! pixel's colour is the integral of the line's colour against it. That
//! integral is exact for whole segments (precomputed moments) and whole
//! periods, and 3-point Gauss–Legendre on the partial pieces at its two
//! ends. Near a radial or conic centre, where `t` is not affine over the
//! pixel, the pixel is subdivided; a sub-pixel containing a conic centre
//! takes the whole turn's average.
//!
//! The GPU shader mirrors this module operation for operation.

// Mirrored by the shader operation for operation: `0.5·(a + b)` stays as
// written (`midpoint` rounds differently), and the geometry keeps its
// single-letter names.
#![allow(clippy::many_single_char_names, clippy::manual_midpoint)]
// `!(x > 0.0)` is meant throughout: true for a NaN, which `x <= 0.0` is not.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
use super::field::Field;
use super::resolve::{Resolved, Segment, sample_in, sample_in_f64, wrap_into_period};
use crate::color::Decoder;

/// The index of the last segment starting at or before `t`: at a position
/// shared by several stops (zero-length segments), the colour is the last
/// stop's (right-continuous). `t` is within `[first.start, last.end)`.
pub(crate) fn find(segments: &[Segment], t: f32) -> usize {
    find_f64(segments, f64::from(t))
}

/// [`find`] in `f64`.
pub(crate) fn find_f64(segments: &[Segment], t: f64) -> usize {
    let (mut lo, mut hi) = (0, segments.len());
    // First index whose start is > t, minus one.
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if f64::from(segments[mid].start) <= t {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.saturating_sub(1)
}

/// The index of the last segment starting at or before `u` (`f64`) that starts
/// strictly before `last.end`, so a wrapped coordinate near the end of a period
/// never lands on a zero-length hard stop at `last.end`.
pub(crate) fn find_in_period(segments: &[Segment], u: f64) -> usize {
    let last_end = segments.last().map_or(f64::INFINITY, |s| f64::from(s.end));
    let (mut lo, mut hi) = (0, segments.len());
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        let start = f64::from(segments[mid].start);
        if start <= u && start < last_end {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.saturating_sub(1)
}

const GAUSS3: [(f64, f64); 3] = [
    (-0.774_596_669_241_483_4, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (0.774_596_669_241_483_4, 5.0 / 9.0),
];

const GAUSS5: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
    (0.906_179_845_938_664, 0.236_926_885_056_189_1),
];

/// `∫ g` and `∫ (u − start) g` over `segment`, in `f64`, by adaptive
/// 5-point Gauss–Legendre on the `f32` per-sample colour (the function the
/// backends sample), to well below a thousandth of a byte.
pub(crate) fn segment_integrals(segment: &Segment, decoder: &Decoder) -> ([f64; 4], [f64; 4]) {
    let (a, b) = (f64::from(segment.start), f64::from(segment.end));
    if b <= a {
        return ([0.0; 4], [0.0; 4]);
    }
    let g = |u: f64| -> [f64; 4] {
        // In the segment's own parameter, so the colour is exactly the
        // one `sample_in` gives at that point.
        sample_in(segment, u as f32, decoder).map(f64::from)
    };
    let mut m0 = [0.0; 4];
    let mut m1 = [0.0; 4];
    // Adaptively within each piece graded toward a steep hint's end, so the
    // error estimate never misses a rise narrower than its first samples.
    let (levels, toward_end) = grading(segment.hint);
    for k in 0..=levels {
        let (lo, hi) = graded_piece(k, levels, toward_end);
        let (pa, pb) = (a + f64::from(lo) * (b - a), a + f64::from(hi) * (b - a));
        if pb > pa {
            adaptive(&g, pa, pb, a, 0, &mut m0, &mut m1);
        }
    }
    (m0, m1)
}

#[allow(clippy::too_many_arguments)]
fn adaptive(
    g: &impl Fn(f64) -> [f64; 4],
    a: f64,
    b: f64,
    origin: f64,
    depth: u32,
    m0: &mut [f64; 4],
    m1: &mut [f64; 4],
) {
    let rule = |a: f64, b: f64| {
        let (mid, half) = (f64::midpoint(a, b), (b - a) / 2.0);
        let mut i0 = [0.0; 4];
        let mut i1 = [0.0; 4];
        for (x, w) in GAUSS5 {
            let u = mid + half * x;
            let v = g(u);
            for i in 0..4 {
                i0[i] += w * half * v[i];
                i1[i] += w * half * v[i] * (u - origin);
            }
        }
        (i0, i1)
    };
    let (whole0, whole1) = rule(a, b);
    let mid = f64::midpoint(a, b);
    let (l0, l1) = rule(a, mid);
    let (r0, r1) = rule(mid, b);
    let error = (0..4)
        .map(|i| (l0[i] + r0[i] - whole0[i]).abs())
        .fold(0.0, f64::max);
    // The integrand is an `f32` function (noise ~1e-7): a tolerance of
    // 1e-6 per unit length is a few ten-thousandths of a byte on the
    // average, and is reachable.
    if depth >= 14 || error <= 1e-6 * (b - a) {
        for i in 0..4 {
            m0[i] += l0[i] + r0[i];
            m1[i] += l1[i] + r1[i];
        }
        let _ = (whole1, origin);
        return;
    }
    adaptive(g, a, mid, origin, depth + 1, m0, m1);
    adaptive(g, mid, b, origin, depth + 1, m0, m1);
}

/// A linear weight `w0 + w1·(u − origin)`. Kept relative to an origin
/// near the integration interval, so `f32` does not cancel catastrophically
/// far from the line's start.
#[derive(Debug, Clone, Copy)]
struct Weight {
    w0: f32,
    w1: f32,
    origin: f32,
}

impl Weight {
    fn at(self, u: f32) -> f32 {
        self.w0 + self.w1 * (u - self.origin)
    }

    /// `∫ w` over `[x, y]`.
    fn over(self, x: f32, y: f32) -> f32 {
        let (x, y) = (x - self.origin, y - self.origin);
        self.w0 * (y - x) + self.w1 * 0.5 * (y - x) * (y + x)
    }

    fn to_f64(self) -> Weight64 {
        Weight64 {
            w0: f64::from(self.w0),
            w1: f64::from(self.w1),
            origin: f64::from(self.origin),
        }
    }
}

/// [`Weight`] in `f64`, used for periodic wrapping and large-period
/// integration so `f32` quantisation near `origin + length` never loses
/// coverage or distorts ramp weights.
#[derive(Debug, Clone, Copy)]
struct Weight64 {
    w0: f64,
    w1: f64,
    origin: f64,
}

impl Weight64 {
    fn at(self, u: f64) -> f64 {
        self.w0 + self.w1 * (u - self.origin)
    }

    /// `∫ w` over `[x, y]`.
    fn over(self, x: f64, y: f64) -> f64 {
        let (x, y) = (x - self.origin, y - self.origin);
        self.w0 * (y - x) + self.w1 * 0.5 * (y - x) * (y + x)
    }

    /// The same weight, `u` moved by `shift` (`u = v + shift`), as a function
    /// of `v`.
    fn shifted(self, shift: f64) -> Self {
        Self {
            origin: self.origin - shift,
            ..self
        }
    }
}

fn add(out: &mut [f32; 4], c: [f32; 4], k: f32) {
    for i in 0..4 {
        out[i] += c[i] * k;
    }
}

/// `∫_a^b g(u)·w(u) du` over the line itself (before repetition and the
/// conic turn): pads, whole segments from their moments, partial ones by
/// Gauss–Legendre. Requires `a ≤ b`.
fn line_integral(resolved: &Resolved, a: f32, b: f32, weight: Weight) -> [f32; 4] {
    let mut out = [0.0_f32; 4];
    if b <= a {
        return out;
    }
    let segments = &resolved.segments;
    let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
        add(&mut out, resolved.before, weight.over(a, b));
        return out;
    };
    let (lo, hi) = (first.start, last.end);
    if a < lo {
        add(&mut out, resolved.before, weight.over(a, b.min(lo)));
    }
    if b > hi {
        add(&mut out, resolved.after, weight.over(a.max(hi), b));
    }
    let (a, b) = (a.max(lo), b.min(hi));
    if b <= a {
        return out;
    }
    let decoder = &resolved.decoder;
    let i = find(segments, a);
    let j = find(segments, b);
    if i == j {
        add(&mut out, partial(&segments[i], a, b, weight, decoder), 1.0);
        return out;
    }
    add(
        &mut out,
        partial(&segments[i], a, segments[i].end, weight, decoder),
        1.0,
    );
    if j > i + 1 {
        // Whole segments i+1 .. j-1, about the first one's start r:
        // Σ g·(w0 + w1 (u − o)) = (w0 + w1 (r − o)) D0 + w1 D1.
        let r = segments[i + 1].start;
        let (d0, d1) = whole(resolved, i + 1, j);
        let k0 = weight.at(r);
        for c in 0..4 {
            out[c] += k0 * d0[c] + weight.w1 * d1[c];
        }
    }
    add(
        &mut out,
        partial(&segments[j], segments[j].start, b, weight, decoder),
        1.0,
    );
    out
}

/// `Σ m0` and `Σ (m1 + (start − r)·m0)` over the whole segments
/// `lo .. hi` (`lo < hi`), `r` the start of segment `lo`: from the moment
/// tree's nodes covering the run (at most two a level, bottom up: left
/// ones in order, right ones in reverse), each node's sums local to it,
/// shifted by its first segment's distance from `r` — at most the run's
/// length. So the run's integral keeps `f32`'s relative precision however
/// far along the line it is, where a difference of prefix sums from the
/// line's start cancels (review round 6, finding 4). The shader takes the
/// same nodes in the same order.
pub(crate) fn whole(resolved: &Resolved, lo: usize, hi: usize) -> ([f32; 4], [f32; 4]) {
    let segments = &resolved.segments;
    let tree = &resolved.moments;
    let size = tree.len() / 2;
    let r = segments[lo].start;
    let mut d0 = [0.0_f32; 4];
    let mut d1 = [0.0_f32; 4];
    let mut take = |v: usize, level: u32| {
        let first = (v << level) - size;
        let shift = segments[first].start - r;
        let [m0, m1] = tree[v];
        for c in 0..4 {
            d0[c] += m0[c];
            d1[c] += m1[c] + shift * m0[c];
        }
    };
    let (mut l, mut h) = (lo + size, hi + size);
    let mut level = 0;
    while l < h {
        if l & 1 == 1 {
            take(l, level);
            l += 1;
        }
        if h & 1 == 1 {
            h -= 1;
            take(h, level);
        }
        l >>= 1;
        h >>= 1;
        level += 1;
    }
    (d0, d1)
}

/// One segment's part of the integral, over `[a, b]` within it: the
/// whole segment from its moments (exact); a part of it by 3-point
/// Gauss–Legendre, on pieces graded toward the steep end of a hint's
/// easing (see [`grading`]), so a steep hint is integrated as accurately
/// as a linear one.
fn partial(segment: &Segment, a: f32, b: f32, weight: Weight, decoder: &Decoder) -> [f32; 4] {
    if b <= a {
        return [0.0; 4];
    }
    if segment.constant {
        return decoder.decode(segment.c0).map(|c| c * weight.over(a, b));
    }
    let whole = a <= segment.start && b >= segment.end;
    let finite = |v: &[f32; 4]| v.iter().all(|c| c.is_finite());
    if whole && finite(&segment.m0) && finite(&segment.m1) {
        // ∫ g·(w0 + w1 (u − o)) = w(start)·m0 + w1·m1.
        let k0 = weight.at(segment.start);
        return [0, 1, 2, 3].map(|i| k0 * segment.m0[i] + weight.w1 * segment.m1[i]);
    }
    quadrature(segment, a, b, weight, decoder)
}

/// `partial`'s quadrature over `[a, b]`: 3-point Gauss–Legendre on the
/// pieces graded toward the steep end of the stop pair's hint (graded over
/// the pair's own interval, whichever piece of it `segment` is).
fn quadrature(segment: &Segment, a: f32, b: f32, weight: Weight, decoder: &Decoder) -> [f32; 4] {
    let (levels, toward_end) = grading(segment.hint);
    let (origin, length) = if segment.inv_len > 0.0 {
        (segment.origin, 1.0 / segment.inv_len)
    } else {
        (segment.start, segment.end - segment.start)
    };
    let mut out = [0.0; 4];
    for k in 0..=levels {
        let (lo, hi) = graded_piece(k, levels, toward_end);
        // The pair's own ends are `[a, b]`'s (which lie within it), not
        // `origin + length`: that sum is rounded at the scale of the
        // pair's start, 64 units off near the end of a pair 1e9 long
        // seen near its end (round 8), and would drop the footprint past
        // it. Interior grading cuts may move by that much: each is shared
        // by its two pieces, so nothing is lost or counted twice.
        let pa = if lo == 0.0 {
            a
        } else {
            (origin + lo * length).max(a)
        };
        let pb = if hi == 1.0 {
            b
        } else {
            (origin + hi * length).min(b)
        };
        if pb <= pa {
            continue;
        }
        let (mid, half) = (0.5 * (pa + pb), 0.5 * (pb - pa));
        for (x, w) in GAUSS3 {
            let u = mid + half * x as f32;
            let g = sample_in(segment, u, decoder);
            add(&mut out, g, w as f32 * half * weight.at(u));
        }
    }
    out
}

/// Even pieces in λ (and in angle) along each edge of `conic_fan`.
const FAN_PIECES: usize = 32;

/// At most this many steps of [`bracketed_newton`].
const NEWTON_STEPS: u32 = 32;

/// The root in `[0, 1]` of an increasing function given as `(value,
/// slope)` at `f`, from the guess `guess`: Newton, kept inside the
/// bracket the signs give (a step that leaves it bisects instead), until
/// the value is 0, the step does not move, or [`NEWTON_STEPS`]. Where the
/// angle turns sharply (a ray passing close to the centre) Newton alone
/// overshoots; bisection alone gains a bit a step. The shader runs the
/// same steps.
fn bracketed_newton(guess: f32, at: impl Fn(f32) -> (f32, f32)) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    let mut f = if (0.0..=1.0).contains(&guess) {
        guess
    } else {
        0.5
    };
    for _ in 0..NEWTON_STEPS {
        let (d, rate) = at(f);
        if d == 0.0 || !d.is_finite() {
            break;
        }
        if d > 0.0 {
            hi = f;
        } else {
            lo = f;
        }
        let mut next = f - d / rate;
        if !(next > lo && next < hi) {
            next = 0.5 * lo + 0.5 * hi;
        }
        if next == f {
            break;
        }
        f = next;
    }
    f
}

/// Pieces of `conic_sweep` between consecutive cuts, even in the angle:
/// at least this many, and none wider than [`SWEEP_DEGREES`].
const SWEEP_PIECES: u32 = 8;

/// The widest piece of `conic_sweep`, in degrees: near the centre the
/// area per degree varies like `1/cos²`, which a linear fit over 20° (a
/// pixel spanning 170° in 8 pieces) missed by 8e-4 of the colour.
const SWEEP_DEGREES: f32 = 2.0;

/// The area of the parallelogram `corners` (relative to its centre, which
/// is `rel` from a conic centre) at angles below the ray from the conic
/// centre through `x` (relative to the parallelogram's centre; the side
/// where `cross(q, w) + cross(x, rel) ≤ 0`, `q = rel + x`, as
/// `conic_sweep`'s angle, `cross(rel, rel)` = 0 left out so nothing
/// cancels): Green's theorem over the four edges clipped to that side and
/// the chord along the ray. No polygon is stored (the shader's driver
/// lowers dynamically indexed arrays into select chains); the area
/// between two rays is the difference of two of these. The shader
/// computes the same.
fn sweep_below(corners: &[[f32; 2]; 4], rel: [f32; 2], x: [f32; 2]) -> f32 {
    let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let q = [rel[0] + x[0], rel[1] + x[1]];
    let offset = cross(x, rel);
    let mut twice = 0.0;
    let (mut exit_at, mut entry_at) = ([0.0_f32; 2], [0.0_f32; 2]);
    let mut crossed = false;
    for i in 0..4 {
        let (p, r) = (corners[i], corners[(i + 1) % 4]);
        let sp = -(cross(q, p) + offset);
        let sr = -(cross(q, r) + offset);
        let (pin, rin) = (sp >= 0.0, sr >= 0.0);
        if pin && rin {
            twice += cross(p, r);
        } else if pin != rin {
            let t = sp / (sp - sr);
            let c = [p[0] + (r[0] - p[0]) * t, p[1] + (r[1] - p[1]) * t];
            crossed = true;
            if pin {
                twice += cross(p, c);
                exit_at = c;
            } else {
                twice += cross(c, r);
                entry_at = c;
            }
        }
    }
    if crossed {
        twice += cross(exit_at, entry_at);
    }
    (0.5 * twice).abs()
}

/// Even pieces between consecutive radii of `radial_disk`'s cuts.
const DISK_PIECES: usize = 16;

/// The most pieces one stop pair is cut into by [`split`], and how deep.
const SPLIT_PIECES: usize = 256;
const SPLIT_DEPTH: u32 = 20;

/// How closely a piece's quadrature must agree with its halves', per unit
/// length of the piece, in colour units (a few hundredths of a byte).
const SPLIT_TOLERANCE: f32 = 1e-4;

/// Cuts each stop pair's interval into pieces on which [`quadrature`] is
/// accurate for the decoded colour — not only for the hint's easing: the
/// colour space's conversion (HSL's hue sectors, a gamut boundary, a
/// transfer function's knee) can turn sharply where the interpolation is
/// smooth. A piece is kept when its quadrature and its two halves' agree
/// for the constant and the linear weight (the filter's weights are
/// linear) within [`SPLIT_TOLERANCE`]; else it is halved, at most
/// [`SPLIT_DEPTH`] times and into at most [`SPLIT_PIECES`]. Each piece
/// keeps its pair's parameter (`origin`, `inv_len`), so the colour is the
/// same function wherever it is cut; the shader reads the pieces as
/// segments, unchanged.
pub(crate) fn split(segments: Vec<Segment>, decoder: &Decoder) -> Vec<Segment> {
    let mut out = Vec::with_capacity(segments.len());
    for segment in segments {
        if segment.constant || !(segment.end > segment.start) || segment.inv_len == 0.0 {
            out.push(segment);
            continue;
        }
        // Against the f64 adaptive integral of the decoded colour (cut in
        // eight first, so no feature hides between the first nodes), for
        // the constant and the linear weight.
        let g = |u: f64| -> [f64; 4] { sample_in(&segment, u as f32, decoder).map(f64::from) };
        let accurate = |x: f32, y: f32| -> bool {
            let width = y - x;
            if !(width > 0.0) {
                return true;
            }
            let (fx, fy) = (f64::from(x), f64::from(y));
            let mut m0 = [0.0; 4];
            let mut m1 = [0.0; 4];
            for k in 0..8 {
                let (a, b) = (
                    fx + (fy - fx) * f64::from(k) / 8.0,
                    fx + (fy - fx) * f64::from(k + 1) / 8.0,
                );
                // At most 6 levels each (from depth 8 of the 14 allowed).
                adaptive(&g, a, b, fx, 8, &mut m0, &mut m1);
            }
            let flat = Weight {
                w0: 1.0,
                w1: 0.0,
                origin: x,
            };
            let ramp = Weight {
                w0: 0.0,
                w1: 1.0 / width,
                origin: x,
            };
            let q0 = quadrature(&segment, x, y, flat, decoder);
            let q1 = quadrature(&segment, x, y, ramp, decoder);
            (0..4).all(|c| {
                (f64::from(q0[c]) - m0[c]).abs() <= f64::from(SPLIT_TOLERANCE * width)
                    && (f64::from(q1[c]) - m1[c] / f64::from(width)).abs()
                        <= f64::from(SPLIT_TOLERANCE * width)
            })
        };
        // Depth first, in order, so the pieces come out sorted.
        let mut pieces = Vec::new();
        let mut pending = vec![(segment.start, segment.end, 0_u32)];
        let mut made = 0;
        while let Some((x, y, depth)) = pending.pop() {
            if depth >= SPLIT_DEPTH || made + pending.len() + 2 > SPLIT_PIECES || accurate(x, y) {
                pieces.push((x, y));
                made += 1;
            } else {
                // Halves first: `x + y` overflows for a pair longer than
                // `f32::MAX` measured from its midpoint.
                let m = 0.5 * x + 0.5 * y;
                pending.push((m, y, depth + 1));
                pending.push((x, m, depth + 1));
            }
        }
        for (x, y) in pieces {
            out.push(Segment {
                start: x,
                end: y,
                ..segment
            });
        }
    }
    out
}

/// How a segment's part is cut for quadrature: how many halvings toward
/// its steep end, and whether that end is its end (`P^e` with `e > 1`) or
/// its start (`e < 1`, where the slope is unbounded). `0` for a linear
/// segment, or a step (`e` 0 or ∞). From the exponent's binary exponent
/// (`frexp`), exactly as the shader takes it: `|e₂| + 4`, at most 16.
pub(crate) fn grading(exponent: f32) -> (u32, bool) {
    if exponent == 1.0 || exponent == 0.0 || !exponent.is_finite() {
        return (0, false);
    }
    // frexp: exponent = m · 2^e₂ with m in [0.5, 1).
    let e2 = i32::try_from((exponent.to_bits() >> 23) & 0xff).unwrap_or(0) - 126;
    ((e2.unsigned_abs() + 4).min(16), exponent > 1.0)
}

/// Piece `k` of `levels + 1`, in the segment's own `[0, 1]`: halving toward
/// the steep end, the last piece reaching it.
pub(crate) fn graded_piece(k: u32, levels: u32, toward_end: bool) -> (f32, f32) {
    if levels == 0 {
        return (0.0, 1.0);
    }
    // Exact powers of two (the shader halves as many times).
    let edge = |j: u32| (0..j).fold(1.0_f32, |v, _| v * 0.5);
    let (near, far) = if k == levels {
        (0.0, edge(k))
    } else {
        (edge(k + 1), edge(k))
    };
    if toward_end {
        (1.0 - far, 1.0 - near)
    } else {
        (near, far)
    }
}

/// One period of a periodic function: where it starts, its length, and
/// `∫ g` and `∫ (u − start)·g` over it.
#[derive(Debug, Clone, Copy)]
struct Cycle {
    origin: f32,
    length: f32,
    total0: [f32; 4],
    total1: [f32; 4],
}

/// Graded 3-point Gauss–Legendre over `[a, b]` within `seg`, in `f64`.
fn quadrature_f64(seg: &Segment, a: f64, b: f64, weight: Weight64, decoder: &Decoder) -> [f64; 4] {
    let (levels, toward_end) = grading(seg.hint);
    let (origin, length) = if seg.inv_len > 0.0 {
        (f64::from(seg.origin), 1.0 / f64::from(seg.inv_len))
    } else {
        (
            f64::from(seg.start),
            f64::from(seg.end) - f64::from(seg.start),
        )
    };
    let mut out = [0.0_f64; 4];
    for k in 0..=levels {
        let (lo, hi) = graded_piece(k, levels, toward_end);
        let pa = if lo == 0.0 {
            a
        } else {
            (origin + f64::from(lo) * length).max(a)
        };
        let pb = if hi == 1.0 {
            b
        } else {
            (origin + f64::from(hi) * length).min(b)
        };
        if !(pb > pa) {
            continue;
        }
        let (mid, half) = (0.5 * (pa + pb), 0.5 * (pb - pa));
        for (node, gw) in GAUSS3 {
            let u = mid + half * node;
            let wt = gw * half * weight.at(u);
            let g = sample_in_f64(seg, u, decoder);
            for i in 0..4 {
                out[i] += f64::from(g[i]) * wt;
            }
        }
    }
    out
}

/// Segment-by-segment `f64` integration over `[a, b]` for intervals where
/// `f32` cannot resolve the endpoints or midpoint accurately (for example near
/// the end of a huge period such as `1e8`).
fn line_integral_f64_exact(
    resolved: &Resolved,
    a: f64,
    b: f64,
    weight: Weight64,
    in_period: bool,
) -> [f32; 4] {
    let mut out = [0.0_f64; 4];
    if !(b > a) {
        return [0.0; 4];
    }
    let segments = &resolved.segments;
    let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
        let mass = weight.over(a, b);
        return resolved.before.map(|c| (f64::from(c) * mass) as f32);
    };
    let (lo, hi) = (f64::from(first.start), f64::from(last.end));
    if a < lo {
        let mass = weight.over(a, b.min(lo));
        for (slot, &c) in out.iter_mut().zip(&resolved.before) {
            *slot += f64::from(c) * mass;
        }
    }
    if !in_period && b > hi {
        let mass = weight.over(a.max(hi), b);
        for (slot, &c) in out.iter_mut().zip(&resolved.after) {
            *slot += f64::from(c) * mass;
        }
    }
    let seg_a = a.max(lo);
    let seg_b = if in_period { b } else { b.min(hi) };
    if !(seg_b > seg_a) {
        return out.map(|v| v as f32);
    }
    let decoder = &resolved.decoder;
    let k0 = if in_period {
        find_in_period(segments, seg_a)
    } else {
        find_f64(segments, seg_a)
    };
    let end_probe = seg_b.next_down().max(seg_a);
    let k1 = if in_period {
        find_in_period(segments, end_probe)
    } else {
        find_f64(segments, end_probe)
    };
    for k in k0..=k1 {
        let seg = &segments[k];
        let x = seg_a.max(f64::from(seg.start));
        let y = if in_period && k == k1 {
            seg_b
        } else {
            seg_b.min(f64::from(seg.end))
        };
        if !(y > x) {
            continue;
        }
        if seg.constant {
            let c = decoder.decode(seg.c0);
            let mass = weight.over(x, y);
            for i in 0..4 {
                out[i] += f64::from(c[i]) * mass;
            }
        } else {
            let part = quadrature_f64(seg, x, y, weight, decoder);
            for i in 0..4 {
                out[i] += part[i];
            }
        }
    }
    out.map(|v| v as f32)
}

/// [`line_integral`] driven by `f64` endpoints: delegates to the precomputed
/// `f32` moment-tree path whenever `f32` resolves `[a, b]` cleanly, and falls
/// back to [`line_integral_f64_exact`] when `f32` quantisation would collapse
/// or distort the interval.
fn line_integral_f64(
    resolved: &Resolved,
    a: f64,
    b: f64,
    weight: Weight64,
    in_period: bool,
) -> [f32; 4] {
    let w64 = b - a;
    if !(w64 > 0.0) {
        return [0.0; 4];
    }
    let scale = a.abs().max(b.abs());
    let (a32, b32) = (a as f32, b as f32);
    let w32 = f64::from(b32) - f64::from(a32);
    let ends_ok = w32 > 0.0
        && scale <= 1e18
        && scale * 1e-5 <= w64
        && (w32 - w64).abs() <= 1e-3 * w64
        && (!in_period || resolved.segments.last().is_none_or(|last| b32 <= last.end));
    if ends_ok {
        let w0 = weight.at(f64::from(a32)) as f32;
        let w1 = weight.w1 as f32;
        let w1_ok = w1.is_finite() && (weight.w1 == 0.0 || w1.abs() >= 1e-30);
        if w0.is_finite() && w1_ok {
            let out = line_integral(
                resolved,
                a32,
                b32,
                Weight {
                    w0,
                    w1,
                    origin: a32,
                },
            );
            if out.iter().all(|c| c.is_finite()) {
                return out;
            }
        }
    }
    line_integral_f64_exact(resolved, a, b, weight, in_period)
}

/// `∫_a^b` of `inner` repeated by `cycle`, against `weight`, in `f64`. `inner`
/// is handed intervals within `[origin, origin + length]`; if shifting a piece
/// collapses even in `f64`, `sample_at` preserves its full weight mass.
fn periodic_f64(
    a: f64,
    b: f64,
    weight: Weight64,
    cycle: Cycle,
    inner: &impl Fn(f64, f64, Weight64) -> [f32; 4],
    sample_at: &impl Fn(f64) -> [f32; 4],
) -> [f32; 4] {
    if !(b > a) {
        return [0.0; 4];
    }
    let Cycle {
        origin,
        length,
        total0,
        total1,
    } = cycle;
    let (o64, l64) = (f64::from(origin), f64::from(length));
    let end64 = o64 + l64;
    let ja = ((a - o64) / l64).floor();
    let jb = ((b - o64) / l64).floor();

    let piece = |x: f64, y: f64, j: f64| -> [f32; 4] {
        let w = y - x;
        if !(w > 0.0) {
            return [0.0; 4];
        }
        let shift = j * l64;
        let u = (x - shift).clamp(o64, end64);
        let v = (y - shift).clamp(o64, end64);
        let shifted_w = v - u;
        if !(shifted_w > 0.0) || (shifted_w - w).abs() > 1e-6 * w {
            let at = (0.5 * (u + v)).min(end64.next_down().max(o64));
            let mass = weight.over(x, y);
            return sample_at(at).map(|c| (f64::from(c) * mass) as f32);
        }
        inner(u, v, weight.shifted(shift))
    };

    if ja == jb {
        return piece(a, b, ja);
    }
    let mut out = piece(a, o64 + (ja + 1.0) * l64, ja);
    let last = piece(o64 + jb * l64, b, jb);
    add(&mut out, last, 1.0);
    // Whole periods j = ja+1 ..= jb-1: Σ_j (w0 + w1 (origin + jL − o)) T0 + w1 T1.
    let n = jb - ja - 1.0;
    if n > 0.0 {
        let mean_j = 0.5 * (ja + jb);
        let k0 = (n * weight.at(o64 + mean_j * l64)) as f32;
        let n_w1 = (n * weight.w1) as f32;
        for i in 0..4 {
            out[i] += k0 * total0[i] + n_w1 * total1[i];
        }
    }
    out
}

/// The line (repeated, if it repeats) integrated over `[a, b]` in `f64`.
fn repeated_integral_f64(resolved: &Resolved, a: f64, b: f64, weight: Weight64) -> [f32; 4] {
    match resolved.period {
        None => line_integral_f64(resolved, a, b, weight, false),
        Some(period) => periodic_f64(
            a,
            b,
            weight,
            Cycle {
                origin: period.first,
                length: period.length,
                total0: resolved.total0,
                total1: resolved.period1,
            },
            &|u, v, w| line_integral_f64(resolved, u, v, w, true),
            &|u| resolved.sample_line_f64(u, true),
        ),
    }
}

/// As [`repeated_integral_f64`], with a conic gradient's turn: the line
/// restricted to `[0, 360)` and repeated every 360°.
fn integral_f64(resolved: &Resolved, a: f64, b: f64, weight: Weight64) -> [f32; 4] {
    if let Some(solid) = resolved.solid {
        let mass = weight.over(a, b);
        return solid.map(|c| (f64::from(c) * mass) as f32);
    }
    if resolved.field.is_conic() {
        periodic_f64(
            a,
            b,
            weight,
            Cycle {
                origin: 0.0,
                length: 360.0,
                total0: resolved.turn0,
                total1: resolved.turn1,
            },
            &|u, v, w| repeated_integral_f64(resolved, u, v, w),
            &|u| resolved.sample_f64(u),
        )
    } else {
        repeated_integral_f64(resolved, a, b, weight)
    }
}

/// [`integral_f64`] for `f32` callers.
fn integral(resolved: &Resolved, a: f32, b: f32, weight: Weight) -> [f32; 4] {
    integral_f64(resolved, f64::from(a), f64::from(b), weight.to_f64())
}

/// A conic gradient's integrals over one turn: `∫ g` and `∫ u·g` over
/// `[0, 360)`.
pub(crate) fn turn_integrals(resolved: &Resolved) -> ([f32; 4], [f32; 4]) {
    let constant = Weight64 {
        w0: 1.0,
        w1: 0.0,
        origin: 0.0,
    };
    let ramp = Weight64 {
        w0: 0.0,
        w1: 1.0,
        origin: 0.0,
    };
    (
        repeated_integral_f64(resolved, 0.0, 360.0, constant),
        repeated_integral_f64(resolved, 0.0, 360.0, ramp),
    )
}

/// The segment the support `[s − half, s + half]` lies within, if one
/// (a reduced `s` in `f64`, so no period boundary is crossed inside it).
fn within_one_f64(resolved: &Resolved, s: f64, half: f64) -> Option<&Segment> {
    let segments = &resolved.segments;
    let (first, last) = (segments.first()?, segments.last()?);
    let (lo, hi) = (s - half, s + half);
    if resolved.field.is_conic() && (lo < 0.0 || hi > 360.0) {
        return None;
    }
    if let Some(period) = resolved.period {
        let p_start = f64::from(period.first);
        let p_end = p_start + f64::from(period.length);
        if lo < p_start || hi > p_end {
            return None;
        }
        let k_lo = find_in_period(segments, lo);
        let last_end = f64::from(last.end);
        let hi_in = if hi > lo && hi >= last_end {
            last_end.next_down().max(lo)
        } else {
            hi
        };
        let k_hi = find_in_period(segments, hi_in);
        return (k_lo == k_hi).then(|| &segments[k_lo]);
    }
    if lo < f64::from(first.start) || hi >= f64::from(last.end) {
        return None;
    }
    let k = find_f64(segments, lo);
    (find_f64(segments, hi) == k).then(|| &segments[k])
}

/// Samples a coordinate already reduced into the conic turn (for conics) or
/// into one period (for non-conic repeating gradients).
fn sample_reduced(resolved: &Resolved, s64: f64) -> [f32; 4] {
    if resolved.field.is_conic() {
        resolved.sample_f64(s64)
    } else {
        resolved.sample_line_f64(s64, resolved.period.is_some())
    }
}

/// The trapezoid-filtered colour at `s`: `t` spread over a pixel by
/// `|alpha|` along one device axis and `|beta|` along the other.
fn filtered(resolved: &Resolved, s: f32, alpha: f32, beta: f32) -> [f32; 4] {
    // A footprint that is not a number (an overflowing map) reaches past
    // `f32`: the limits below take it (`max`/`min` would drop a NaN, and
    // WGSL's need not).
    let (a, b) = if alpha.is_finite() && beta.is_finite() {
        (alpha.abs().max(beta.abs()), alpha.abs().min(beta.abs()))
    } else {
        (f32::INFINITY, f32::INFINITY)
    };
    // Reduce `s` into one period in `f64` first: exact by periodicity, and
    // keeping `f64` prevents a pre-seam point just below `period.first` from
    // rounding up to `last.end` (and snapping to `period.first`) when
    // `period.length` is large.
    let s64 = if resolved.field.is_conic() {
        wrap_into_period(f64::from(s), 0.0, 360.0)
    } else if let Some(period) = resolved.period {
        wrap_into_period(
            f64::from(s),
            f64::from(period.first),
            f64::from(period.length),
        )
    } else {
        f64::from(s)
    };
    // Limits, so that no infinity or NaN reaches the integrals: a centre
    // or a footprint past `f32` (an extreme map or position), and a
    // footprint over a million periods or turns, which the filter has
    // converged on the average of (D6).
    if let Some(limit) = limit(resolved, s64, a) {
        return limit;
    }
    if a < 1e-6 {
        return sample_reduced(resolved, s64);
    }
    let (a64, b64) = (f64::from(a), f64::from(b));
    // A footprint wholly in a pad is the pad's colour, decided from the
    // distances to the line's ends (exact enough far along the line, where
    // `s ± ½` could round to one value) before any endpoint is built.
    if resolved.period.is_none()
        && !resolved.field.is_conic()
        && let (Some(first), Some(last)) = (resolved.segments.first(), resolved.segments.last())
    {
        let reach = 0.5 * a64 + 0.5 * b64;
        if f64::from(last.end) - s64 <= -reach {
            return resolved.after;
        }
        if f64::from(first.start) - s64 >= reach {
            return resolved.before;
        }
    }
    // Within one segment (one smooth piece, see `split`): built relative
    // to the footprint, so its width survives however far along the line
    // it is (`s ± ½` can round to one value there). Small against a piece
    // with no steep hint end in it: the centre value, within (w/len)²/24
    // of its curvature (under a hundred-thousandth of a byte at w/len =
    // 1/64). Else the trapezoid by Gauss–Legendre in the footprint's own
    // coordinate.
    let half = 0.5 * a64 + 0.5 * b64;
    if resolved.solid.is_none()
        && let Some(segment) = within_one_f64(resolved, s64, half)
    {
        if !steep_end_in(segment)
            && half < (f64::from(segment.end) - f64::from(segment.start)) / 128.0
        {
            return sample_in_f64(segment, s64, &resolved.decoder);
        }
        return local(segment, s64, a, b, &resolved.decoder);
    }
    if b < 1e-4 * a {
        let (lo, hi) = (s64 - 0.5 * a64, s64 + 0.5 * a64);
        let width = hi - lo;
        if !(width > 0.0) {
            return sample_reduced(resolved, s64);
        }
        let box_weight = Weight64 {
            w0: 1.0 / width,
            w1: 0.0,
            origin: s64,
        };
        return integral_f64(resolved, lo, hi, box_weight);
    }
    let (outer, inner) = (0.5 * a64 + 0.5 * b64, 0.5 * a64 - 0.5 * b64);
    // Relative to s: rising (v + outer)/(a·b), flat 1/a, falling
    // (outer − v)/(a·b). The ramps are integrated against (v ± outer)/a —
    // weights of order 1/a, as the flat part's — and the result divided by
    // b: neither `a·b` nor `1/(a·b)` is ever formed.
    let ramp = 1.0 / a64;
    let ends = [s64 - outer, s64 - inner, s64 + inner, s64 + outer];
    let weights = [
        Weight64 {
            w0: outer * ramp,
            w1: ramp,
            origin: s64,
        },
        Weight64 {
            w0: 1.0 / a64,
            w1: 0.0,
            origin: s64,
        },
        Weight64 {
            w0: outer * ramp,
            w1: -ramp,
            origin: s64,
        },
    ];
    let divisors = [b64, 1.0, b64];
    let mut mass = 0.0_f64;
    let mut out = [0.0_f64; 4];
    for k in 0..3 {
        mass += weights[k].over(ends[k], ends[k + 1]) / divisors[k];
        let part = integral_f64(resolved, ends[k], ends[k + 1], weights[k]);
        for i in 0..4 {
            out[i] += f64::from(part[i]) / divisors[k];
        }
    }
    if !(mass > 0.0) || !mass.is_finite() {
        return sample_reduced(resolved, s64);
    }
    out.map(|c| (c / mass) as f32)
}

/// `1 − 2^-21`: how near the stop pair's end, as a share of its length,
/// the piece reaching it ends ([`steep_end_in`]).
const STEEP_END: f32 = 1.0 - 1.0 / 2_097_152.0;

/// Whether the stop pair's steep hint end (see [`grading`]) lies in this
/// piece of it.
fn steep_end_in(segment: &Segment) -> bool {
    if segment.hint == 1.0 || segment.inv_len == 0.0 {
        return false;
    }
    let (levels, toward_end) = grading(segment.hint);
    if levels == 0 {
        return false;
    }
    if toward_end {
        // The piece reaching the pair's end: within `2^-21` of the pair's
        // length of it, by the piece's own offset from the pair's start
        // (`origin + 1/inv_len` is rounded at the scale of the start, 64
        // units off near the end of a pair 1e9 long; no other piece ends
        // within `2^-20` of it, see `SPLIT_DEPTH`).
        (segment.end - segment.origin) * segment.inv_len >= STEEP_END
    } else {
        segment.start <= segment.origin
    }
}

/// The trapezoid filter of one segment's colour at `s`, in the footprint's
/// own coordinate `v = u − s`: the colour's parameter is `(s − origin)/L +
/// v/L`, so nothing is lost to `s`'s magnitude. 5-point Gauss–Legendre on
/// the ramps and the flat part (the weights are linear on each: exact for
/// them), normalised by the weights' own sum.
fn local(segment: &Segment, s: f64, a: f32, b: f32, decoder: &Decoder) -> [f32; 4] {
    let base = (s - f64::from(segment.origin)) * f64::from(segment.inv_len);
    let inv_len = f64::from(segment.inv_len);
    let at = |v: f32| -> [f32; 4] {
        if segment.constant {
            return decoder.decode(segment.c0);
        }
        let p = (base + f64::from(v) * inv_len).clamp(0.0, 1.0) as f32;
        let c = super::resolve::ease(p, segment.hint);
        let mix = |x: f32, y: f32| x + (y - x) * c;
        decoder.decode([
            mix(segment.c0[0], segment.c1[0]),
            mix(segment.c0[1], segment.c1[1]),
            mix(segment.c0[2], segment.c1[2]),
            mix(segment.c0[3], segment.c1[3]),
        ])
    };
    // (from, to, weight at from, weight at to), in v.
    let parts: [(f32, f32, f32, f32); 3] = if b < 1e-4 * a {
        [
            (-0.5 * a, 0.5 * a, 1.0, 1.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
        ]
    } else {
        let (outer, inner) = (0.5 * a + 0.5 * b, 0.5 * a - 0.5 * b);
        // Relative weights: the flat part 1, the ramps falling to 0 (the
        // common factor 1/a cancels in the normalisation).
        [
            (-outer, -inner, 0.0, 1.0),
            (-inner, inner, 1.0, 1.0),
            (inner, outer, 1.0, 0.0),
        ]
    };
    let mut out = [0.0_f32; 4];
    let mut mass = 0.0_f32;
    for (lo, hi, wlo, whi) in parts {
        if !(hi > lo) {
            continue;
        }
        let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        for (x, w) in GAUSS5 {
            let x = x as f32;
            let v = mid + half * x;
            let weight = w as f32 * half * (wlo + (whi - wlo) * 0.5 * (x + 1.0));
            add(&mut out, at(v), weight);
            mass += weight;
        }
    }
    if !(mass > 0.0) {
        return sample_in_f64(segment, s, decoder);
    }
    out.map(|c| c / mass)
}

/// `|s| + a` is finite, decided without forming the sum (which could
/// overflow): both finite, and `|s|` at most the largest float less `a`.
/// The shader decides the same, its finiteness by bit pattern.
fn reach_finite(s: f32, a: f32) -> bool {
    s.is_finite() && a.is_finite() && s.abs() <= f32::MAX - a
}

/// [`filtered`]'s limits; `None` within them. The shader takes the same.
fn limit(resolved: &Resolved, s64: f64, a: f32) -> Option<[f32; 4]> {
    let s32 = s64 as f32;
    let periodic = if resolved.field.is_conic() {
        Some((360.0, resolved.turn0.map(|c| c / 360.0)))
    } else {
        resolved
            .period
            .map(|period| (period.length, super::resolve::average(resolved)))
    };
    match periodic {
        Some((_, average)) if !resolved.finite => Some(if s64.is_finite() {
            sample_reduced(resolved, s64)
        } else {
            average
        }),
        Some((length, average)) => (!reach_finite(s32, a) || a * 1e-6 >= length).then_some(average),
        // A footprint reaching past `f32` (`a` itself, or its ends):
        // mostly the pads either side.
        None if s64.is_nan() || (s64.is_finite() && !reach_finite(s32, a)) => {
            Some([0, 1, 2, 3].map(|i| 0.5 * resolved.before[i] + 0.5 * resolved.after[i]))
        }
        None if s64 == f64::INFINITY => Some(resolved.after),
        None if s64 == f64::NEG_INFINITY => Some(resolved.before),
        // Integrals past `f32` (see `Resolved::finite`): the centre.
        None if !resolved.finite => Some(sample_reduced(resolved, s64)),
        None => None,
    }
}

/// Whether a zero-width field's footprint, `u = x − c` spread by `α`, `β`
/// about `u`, reaches across the cusp at 0 — finite throughout (else the
/// limits of [`filtered`] take it, as for any footprint past `f32`). The
/// shader decides the same.
fn crosses_cusp(u: f32, alpha: f32, beta: f32) -> bool {
    if !u.is_finite() || !alpha.is_finite() || !beta.is_finite() {
        return false;
    }
    let (a, b) = (alpha.abs().max(beta.abs()), alpha.abs().min(beta.abs()));
    if !reach_finite(u, a) {
        return false;
    }
    let outer = if b < 1e-4 * a {
        0.5 * a
    } else {
        0.5 * a + 0.5 * b
    };
    u.abs() < outer
}

/// `t = |u|` over a footprint across the cusp, exactly: `u` is distributed
/// as [`filtered`]'s trapezoid about `s` (its very pieces, weights and
/// divisors); folding it at 0, the part below is the same integral in
/// `v = −u` with the weight mirrored, so both halves go through the exact
/// integrals of linear weights, normalised by the weights' own mass
/// (review round 5, finding 4: fixed subdivisions there were 5.4 steps
/// off). The shader folds inside its `filtered`, so the integrals keep one
/// call site.
fn folded(resolved: &Resolved, s: f32, a: f32, b: f32) -> [f32; 4] {
    if a < 1e-6 {
        return resolved.sample(s.abs());
    }
    let mut ends = [s - 0.5 * a, s + 0.5 * a, 0.0, 0.0];
    let width = ends[1] - ends[0];
    let mut weights = [Weight {
        w0: 1.0 / width,
        w1: 0.0,
        origin: s,
    }; 3];
    let mut divisors = [1.0; 3];
    let mut pieces = 1;
    if b >= 1e-4 * a {
        // As `filtered`.
        let (outer, inner) = (0.5 * a + 0.5 * b, 0.5 * a - 0.5 * b);
        let ramp = 1.0 / a;
        ends = [s - outer, s - inner, s + inner, s + outer];
        weights = [
            Weight {
                w0: outer * ramp,
                w1: ramp,
                origin: s,
            },
            Weight {
                w0: 1.0 / a,
                w1: 0.0,
                origin: s,
            },
            Weight {
                w0: outer * ramp,
                w1: -ramp,
                origin: s,
            },
        ];
        divisors = [b, 1.0, b];
        pieces = 3;
    } else if !(width > 0.0) {
        return resolved.sample(s.abs());
    }
    let mut mass = 0.0;
    let mut out = [0.0; 4];
    for k in 0..2 * pieces {
        let i = k / 2;
        let (mut w, mut x, mut y) = (weights[i], ends[i], ends[i + 1]);
        if k % 2 == 0 {
            // u ≥ 0: as it is.
            x = x.max(0.0);
        } else {
            // u < 0: v = −u in [−min(hi, 0), −lo], weight w(−v).
            w = Weight {
                w0: w.w0,
                w1: -w.w1,
                origin: -w.origin,
            };
            (x, y) = (-(y.min(0.0)), -x);
        }
        if !(y > x) {
            continue;
        }
        mass += w.over(x, y) / divisors[i];
        add(&mut out, integral(resolved, x, y, w), 1.0 / divisors[i]);
    }
    if !(mass > 0.0) || !mass.is_finite() {
        return resolved.sample(s.abs());
    }
    out.map(|c| c / mass)
}

/// `atan2(y, x)` in radians, by the polynomial the shader shares
/// ([`atan2_degrees`](crate::color::atan2_degrees)), so the sectors of
/// `radial_disk`'s areas are the same on both paths and accurate (WGSL's
/// `atan2` may be off by 4 096 ULP; on a needle-thin footprint the areas
/// are differences of such sectors).
fn angle_of(y: f32, x: f32) -> f32 {
    crate::color::atan2_degrees(y, x) * 0.017_453_292
}

/// Whether `t = |x|` (`x` relative to a radial centre, in the disk's
/// metric) is too far from affine over the footprint spanned by `j0`, `j1`
/// for [`filtered`]'s trapezoid: the footprint reaches within 16 of its
/// own reaches of the centre, or the level circles bow across it by more
/// than a small part of `t`'s spread. Across the radius the footprint
/// spreads `t` by `H = |j0·u| + |j1·u|` (`u` the radial direction), along
/// the circle it spans `T = |j0×u| + |j1×u|`, and the circle through it
/// departs from the tangent line by up to `T²/(8|x|)`: a hard edge's
/// coverage is then off by about `T²/(24·|x|·H)`, under a third of a byte
/// step where `32·T² ≤ |x|·H`. A footprint thin across the radius and
/// long along the circle is thus taken exactly however far out it is.
/// The shader decides the same.
fn curves_across(rel: [f32; 2], j0: [f32; 2], j1: [f32; 2]) -> bool {
    let reach = 0.5 * (j0[0].hypot(j0[1]) + j1[0].hypot(j1[1]));
    let r = rel[0].hypot(rel[1]);
    if reach * 16.0 > r {
        return true;
    }
    // At the centre with an empty footprint, or past `f32`: no direction
    // (and no NaN for the shader to compare).
    if !(r > 0.0) || !r.is_finite() {
        return false;
    }
    let u = [rel[0] / r, rel[1] / r];
    let spread = (j0[0] * u[0] + j0[1] * u[1]).abs() + (j1[0] * u[0] + j1[1] * u[1]).abs();
    let along = (j0[0] * u[1] - j0[1] * u[0]).abs() + (j1[0] * u[1] - j1[1] * u[0]).abs();
    along * along * 32.0 > r * spread
}

/// How far a conic gradient's angle is from affine over the footprint
/// spanned by `j0`, `j1`, `rel` from the centre, for [`filtered`]'s
/// trapezoid: the largest share of the footprint an edge can be misplaced
/// by, times `r = |rel|` (box units; the share is this over `r`). The
/// level sets are rays, which the affine model takes as parallel to the
/// radius: an edge's ray, `d` across from the pixel's centre, crosses the
/// footprint `h` out along the radius at `d·(1 + h/r)` rather than `d`,
/// so it covers `d·m(d)·f(d)/r` more or less of it, `m(d)` the mean radial
/// offset of the footprint's chord at `d` and `f(d)` the footprint's
/// density across the radius there. That is zero for a footprint
/// symmetric about the radius (a pixel square seen along a diagonal or an
/// axis) and largest for a needle at an angle to it, `H/(4r)` (`H` its
/// radial extent) with the edge at its end: 2.05 steps for a needle 6
/// units long at 45°, 62 units out (review round 8, far case 730). With
/// columns `(τᵢ, hᵢ)` across and along the radius (signs made `τ ≥ 0`,
/// `τ_b ≥ τ_s`), `f` is flat at `1/τ_b` for `|d| ≤ P = (τ_b − τ_s)/2`,
/// where `m(d) = d·h_b/τ_b`, so the plateau's largest is at `P`; on the
/// ramp to `(τ_b + τ_s)/2` the small column's coefficient runs over
/// `[a₁, ½]`, `a₁ = (d − τ_b/2)/τ_s`, so `f = (½ − a₁)/τ_b` and `m` gains
/// `(h_s − h_b·τ_s/τ_b)·(a₁ + ½)/2`: a cubic in `d`, sampled at 17
/// points (within 1% of its maximum against a brute-force chord integral
/// over 2 000 random footprints). 0 at the centre or past `f32`. The
/// shader computes the same.
fn conic_bend(rel: [f32; 2], j0: [f32; 2], j1: [f32; 2]) -> f32 {
    let r = rel[0].hypot(rel[1]);
    if !(r > 0.0) || !r.is_finite() {
        return 0.0;
    }
    let u = [rel[0] / r, rel[1] / r];
    // Across (τ, made ≥ 0 with its column) and along (h) the radius.
    let column = |j: [f32; 2]| {
        let (tau, h) = (j[0] * u[1] - j[1] * u[0], j[0] * u[0] + j[1] * u[1]);
        if tau < 0.0 { (-tau, -h) } else { (tau, h) }
    };
    let (c0, c1) = (column(j0), column(j1));
    let ((tb, hb), (ts, hs)) = if c0.0 >= c1.0 { (c0, c1) } else { (c1, c0) };
    if !(tb > 0.0) || !tb.is_finite() || !hb.is_finite() || !hs.is_finite() {
        return 0.0;
    }
    let plateau = 0.5 * tb - 0.5 * ts;
    let mut most = plateau * plateau * (hb.abs() / tb) / tb;
    if ts > 0.0 {
        let k = hs - hb * (ts / tb);
        for i in 0..=16 {
            let d = plateau + ts * (i as f32 / 16.0);
            let a1 = (d - 0.5 * tb) / ts;
            let m = d * (hb / tb) + k * (0.5 * a1 + 0.25);
            most = most.max((d * m * (0.5 - a1) / tb).abs());
        }
    }
    most
}

/// A third of an 8-bit step of a full-range edge: the share of a
/// footprint [`conic_bend`] may misplace an edge by.
const CONIC_BEND: f32 = 1.0 / 768.0;

/// Into how many pieces along each column a conic pixel's footprint
/// (`rel` from the centre, at least 16 reaches out) is cut so that each
/// piece's [`conic_bend`] is within [`CONIC_BEND`] at the pixel's nearest
/// point to the centre: `None` where the whole footprint already is. The
/// counts are in proportion to the columns' lengths (a needle is cut
/// along its length only: cut only along its longest column, a square
/// would become needles, which bend more than it does), doubled until
/// the pieces are within, at most 32 each (past that a piece is taken as
/// it is). The shader cuts the same.
fn conic_split(rel: [f32; 2], j0: [f32; 2], j1: [f32; 2], reach: f32) -> Option<[u32; 2]> {
    let near = rel[0].hypot(rel[1]) - reach;
    let within = |n: [u32; 2]| {
        let (n0, n1) = (n[0] as f32, n[1] as f32);
        conic_bend(rel, [j0[0] / n0, j0[1] / n0], [j1[0] / n1, j1[1] / n1]) <= CONIC_BEND * near
    };
    if within([1, 1]) {
        return None;
    }
    let (l0, l1) = (j0[0].hypot(j0[1]), j1[0].hypot(j1[1]));
    let longest = l0.max(l1);
    let mut n = 2_u32;
    loop {
        let count = |l: f32| ((n as f32 * l / longest).ceil() as u32).clamp(1, n);
        let split = [count(l0), count(l1)];
        if n >= 32 || within(split) {
            return Some(split);
        }
        n *= 2;
    }
}

impl Resolved {
    /// [`sample`](Self::sample) at `t` in the exact paths' coordinate: a
    /// conic angle UNWRAPPED about the pixel (below 0 or past 360 by a
    /// part of a turn) brought into the turn first. (Build round: the
    /// sweep's piece just below the seam took the start pad's colour, not
    /// the end's: 2.8 % of a seam pixel's area in the wrong colour, 7 levels,
    /// `gradient_evidence` pixel (49, 5) of "conic from 20deg".)
    fn sample_unwrapped(&self, t: f32) -> [f32; 4] {
        if self.field.is_conic() {
            let t = wrap_into_period(f64::from(t), 0.0, 360.0);
            self.sample_f64(t)
        } else {
            self.sample(t)
        }
    }

    /// A footprint a million times wider than where a non-repeating radial
    /// gradient's line lies from `p` (the centre's distance plus the line's
    /// reach along either axis): the pixel is all but entirely past the
    /// last stop, so its colour is the last pad's. Linearising `t` over
    /// such a footprint would not give that (`t` is far from linear across
    /// it); `t` varies along both axes, so the whole footprint's reach is
    /// the measure. (A conic centre is integrated exactly by
    /// `conic_fan`.) The shader takes the same.
    fn far(&self, rel: [f32; 2], reach: f32) -> Option<[f32; 4]> {
        // Not `ZeroWidth`: `t = |x − c|` does not vary along y, so the
        // whole footprint's reach says nothing (see `folded`).
        let Field::Radial { ratio, .. } = self.field else {
            return None;
        };
        if self.period.is_some() || !reach.is_finite() {
            return None;
        }
        let end = self.segments.last().map_or(0.0, |s| s.end.max(0.0));
        let extent = rel[0].abs().max(rel[1].abs()) + end * ratio.recip().max(1.0);
        (reach * 1e-6 >= extent).then_some(self.after)
    }

    /// One piece of `conic_fan`'s or `radial_disk`'s integral: `∫ g·w` over
    /// `[lo, hi]`, unless the piece, brought into the period (or the turn)
    /// it falls in, is not resolved there by `f32` to a thousandth of its
    /// width — a pixel at a
    /// centre whose `t` is reduced to millions of units — where the colour
    /// cannot vary across it: its midpoint's colour times the weight's mass.
    fn piece(&self, lo: f32, hi: f32, weight: Weight) -> [f32; 4] {
        let width = hi - lo;
        let reduced = if self.field.is_conic() {
            wrap_into_period(f64::from(lo), 0.0, 360.0) as f32
        } else if let Some(period) = self.period {
            wrap_into_period(
                f64::from(lo),
                f64::from(period.first),
                f64::from(period.length),
            ) as f32
        } else {
            lo
        };
        if ((reduced + width) - reduced - width).abs() > 1e-3 * width {
            let mid = 0.5 * (f64::from(lo) + f64::from(hi));
            let c = if self.field.is_conic() {
                self.sample_f64(wrap_into_period(mid, 0.0, 360.0))
            } else {
                self.sample_f64(mid)
            };
            return c.map(|v| v * weight.over(lo, hi));
        }
        integral(self, lo, hi, weight)
    }

    /// A conic gradient over the pixel at `p` near its centre, exactly as
    /// the footprint covers each angle: the pixel's parallelogram in the
    /// box (`p` plus the Jacobian's columns times ±½) is a fan of four
    /// triangles from the centre, one per edge, signed. Along an edge
    /// `x(λ) = vᵢ + λ·e`, `r²·dθ/dλ = cross(vᵢ, e)` is constant (`Kₑ`), so
    /// the edge's triangle contributes `½Kₑ ∫₀¹ g(θ(λ)) dλ`; that integral
    /// is taken in the angle, `∫ g(θ)·dλ/dθ dθ`, with `dλ/dθ = r²/Kₑ`
    /// linear on 32 pieces of the edge's sweep (exact in the colour: the
    /// filter's own integrals of linear weights), normalised by the same
    /// weights' mass. A stretched footprint thus weighs the angles it
    /// covers; the turn's average only where it covers all evenly. Scaled
    /// by the reach first, so huge or tiny footprints neither overflow nor
    /// underflow. `None` for a degenerate (zero-area) footprint.
    #[allow(clippy::too_many_lines)] // one exact integral, its cuts and its weight
    pub(crate) fn conic_fan(
        &self,
        rel: [f32; 2],
        jacobian: [[f32; 2]; 2],
        reach: f32,
    ) -> Option<[f32; 4]> {
        if !(reach > 0.0) || !reach.is_finite() {
            return None;
        }
        let k = 1.0 / reach;
        let rel = [rel[0] * k, rel[1] * k];
        let (j0, j1) = (
            [jacobian[0][0] * k, jacobian[0][1] * k],
            [jacobian[1][0] * k, jacobian[1][1] * k],
        );
        let corner = |dx: f32, dy: f32| {
            [
                rel[0] + j0[0] * dx + j1[0] * dy,
                rel[1] + j0[1] * dx + j1[1] * dy,
            ]
        };
        let v = [
            corner(-0.5, -0.5),
            corner(0.5, -0.5),
            corner(0.5, 0.5),
            corner(-0.5, 0.5),
        ];
        let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
        let Field::Conic { from, .. } = self.field else {
            return None;
        };
        // The conic parameter: degrees clockwise from the top (y down),
        // from the gradient's start angle.
        let angle = |x: [f32; 2]| {
            let a = (crate::color::atan2_degrees(x[0], -x[1]) - from).rem_euclid(360.0);
            if a >= 360.0 { 0.0 } else { a }
        };
        // A piece across a whole period (or turn) is the minified regime:
        // integrated as one piece by the periodic sums, its jumps not cut.
        let whole_period =
            |width: f32| width >= 360.0 || self.period.is_some_and(|period| width >= period.length);
        let mut area = 0.0;
        let mut out = [0.0_f32; 4];
        for i in 0..4 {
            let (a, b) = (v[i], v[(i + 1) % 4]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let big_k = cross(a, e);
            if big_k == 0.0 || !big_k.is_finite() {
                continue;
            }
            area += big_k;
            let start = angle(a);
            // Pieces uniform in λ (so where the edge passes close and its
            // angle turns fast, they are short in λ's terms as in θ's):
            // on each, dλ/dθ is taken linear in θ between its ends' exact
            // values (r²·(π/180)/|K|), scaled so it integrates to the
            // piece's Δλ exactly.
            let at = |lambda: f32| {
                let x = [a[0] + lambda * e[0], a[1] + lambda * e[1]];
                let density =
                    (x[0] * x[0] + x[1] * x[1]) * (std::f32::consts::PI / 180.0) / big_k.abs();
                (angle(x), density)
            };
            let mut edge = [0.0_f32; 4];
            let mut mass = 0.0;
            // The cuts: uniform in λ, and where the angle passes each of
            // as many even steps of the edge's sweep (a long edge seen
            // edge-on from close by turns through almost all of its sweep
            // within a sliver of λ).
            let end = angle(b);
            let mut sweep = end - start;
            if sweep > 180.0 {
                sweep -= 360.0;
            } else if sweep < -180.0 {
                sweep += 360.0;
            }
            let mut cuts: Vec<f32> = (0..=FAN_PIECES)
                .map(|k| k as f32 / FAN_PIECES as f32)
                .collect();
            for k in 1..FAN_PIECES {
                let r = (start + sweep * k as f32 / FAN_PIECES as f32).to_radians();
                let dir = [r.sin(), -r.cos()];
                let denom = cross(dir, e);
                if denom != 0.0 {
                    cuts.push((-cross(dir, a) / denom).clamp(0.0, 1.0));
                }
            }
            // And geometrically away from the foot of the perpendicular
            // from the centre, where r² (so dλ/dθ) grows fastest: from the
            // edge's distance h, ×1.25 a step, so dλ/dθ ∝ 1 + (s/h)² stays
            // close to linear on every piece however long the edge.
            let length2 = e[0] * e[0] + e[1] * e[1];
            if length2 > 0.0 {
                let foot = (-(a[0] * e[0] + a[1] * e[1]) / length2).clamp(0.0, 1.0);
                let length = length2.sqrt();
                let h = big_k.abs() / length;
                cuts.push(foot);
                let mut step = h / length;
                let mut count = 0;
                while step < 1.0 && count < 60 {
                    for side in [-1.0, 1.0] {
                        let c = foot + side * step;
                        if (0.0..=1.0).contains(&c) {
                            cuts.push(c);
                        }
                    }
                    step *= 1.25;
                    count += 1;
                }
            }
            cuts.sort_by(f32::total_cmp);
            // λ where the (unwrapped) conic parameter `u` is reached on
            // this edge (D89), within a piece from `(lo, llo)` to `(hi,
            // lhi)`: Newton on the angle's own polynomial, `dθ/dλ =
            // K/|x|²` (in degrees), from the piece's linear guess, kept
            // within the piece; to `f32`'s resolution of the angle, so the
            // mass either side of a jump there is the area's. (Not from
            // the ray's direction by `sin`/`cos`: the shader's are good to
            // 2⁻¹¹ only.)
            let crossing = |u: f32, lo: f32, hi: f32, llo: f32, lhi: f32| {
                // In the share `f` of the way from `llo` to `lhi`, where
                // the angle rises from `lo` to `hi`: bracketed Newton.
                let span = lhi - llo;
                let f = bracketed_newton((u - lo) / (hi - lo), |f| {
                    let l = llo + span * f;
                    let x = [a[0] + e[0] * l, a[1] + e[1] * l];
                    let mut d = angle(x) - u;
                    d -= 360.0 * ((d + 180.0) / 360.0).floor();
                    let rate = big_k / (x[0] * x[0] + x[1] * x[1]) * crate::color::DEGREES * span;
                    (d, rate)
                });
                llo + span * f
            };
            // One piece from `(t, density, λ)` `x` to `y` (`x.0 ≤ y.0`):
            // the density linear in `t`, scaled to the piece's exact Δλ.
            let mut sub = |x: (f32, f32, f32), y: (f32, f32, f32), mass: &mut f32| {
                let ((lo, dlo, llo), (hi, dhi, lhi)) = (x, y);
                let dl = (lhi - llo).abs();
                if hi > lo {
                    let linear = 0.5 * (dlo + dhi) * (hi - lo);
                    let scale = if linear > 0.0 { dl / linear } else { 0.0 };
                    let weight = Weight {
                        w0: dlo * scale,
                        w1: (dhi - dlo) / (hi - lo) * scale,
                        origin: lo,
                    };
                    *mass += dl;
                    add(&mut edge, self.piece(lo, hi, weight), 1.0);
                } else if dl > 0.0 {
                    // No turn at all over the piece: its colour, Δλ of it.
                    *mass += dl;
                    add(&mut edge, self.sample_unwrapped(lo), dl);
                }
            };
            let (mut l0, (_, mut d0)) = (0.0_f32, at(0.0));
            let mut unwrapped = start;
            let mut t0 = unwrapped;
            for &l1 in &cuts[1..] {
                if l1 <= l0 {
                    continue;
                }
                let (raw, d1) = at(l1);
                let mut step = raw - unwrapped.rem_euclid(360.0);
                if step > 180.0 {
                    step -= 360.0;
                } else if step < -180.0 {
                    step += 360.0;
                }
                let t1 = unwrapped + step;
                let (lo, hi, dlo, dhi, llo, lhi) = if t1 >= t0 {
                    (t0, t1, d0, d1, l0, l1)
                } else {
                    (t1, t0, d1, d0, l1, l0)
                };
                // Cut at every jump of the colour inside the piece (D89),
                // where the ray crosses the edge.
                let mut from_here = (lo, dlo, llo);
                if hi > lo && !whole_period(hi - lo) {
                    let (lmin, lmax) = (l0.min(l1), l0.max(l1));
                    let mut at_t = lo;
                    while let Some((x, _)) = self.next_jump(at_t, hi) {
                        let lx = crossing(x, lo, hi, llo, lhi);
                        if lx.is_finite() {
                            let lx = lx.clamp(lmin, lmax);
                            let (_, dx) = at(lx);
                            let to = (x, dx, lx);
                            sub(from_here, to, &mut mass);
                            from_here = to;
                        }
                        at_t = x;
                    }
                }
                sub(from_here, (hi, dhi, lhi), &mut mass);
                unwrapped = t1;
                (l0, t0, d0) = (l1, t1, d1);
            }
            if mass > 0.0 {
                add(&mut out, edge, big_k / mass);
            }
        }
        if area == 0.0 || !area.is_finite() || out.iter().any(|c| !c.is_finite()) {
            return None;
        }
        Some(out.map(|c| c / area))
    }

    /// A conic gradient over a pixel that does not hold its centre, by the
    /// pixel's AREA in each angle (D89; the fan's four signed triangles
    /// cancel to ~10⁻⁴ of the colour some 50 reaches out). Rays from the
    /// centre sweep the pixel's parallelogram from its corner of least
    /// angle `A` to its corner of most `B`, each through the point
    /// `q(μ) = A + μ·(B − A)`; along a ray through `q` the parallelogram is
    /// the chord `q + s·û`, `s ∈ [s_in, s_out]` (solved in the pixel's own
    /// coordinates, so nothing cancels), and the area per radian there is
    /// `½(r_out² − r_in²) = ½(s_out − s_in)(2|q| + s_in + s_out)`. The
    /// sweep is cut where the colour jumps (each jump's `μ` by Newton on
    /// the angle's polynomial), where the rays pass the other two corners
    /// (the chord's kinks), and in [`SWEEP_PIECES`] even pieces between;
    /// on each, the area per degree is taken linear, fitted to its two
    /// halves' areas (3-point Gauss–Legendre in `μ` of a smooth function),
    /// and the colour integrated against it exactly (`piece`); normalised
    /// by the areas' sum. Scaled by the reach first. `None` where the
    /// pixel holds the centre, is degenerate, or is past `f32`. The
    /// shader computes the same.
    #[allow(clippy::too_many_lines)] // one integral, its cuts and its weights
    pub(crate) fn conic_sweep(
        &self,
        rel: [f32; 2],
        jacobian: [[f32; 2]; 2],
        reach: f32,
    ) -> Option<[f32; 4]> {
        let Field::Conic { from, .. } = self.field else {
            return None;
        };
        if !(reach > 0.0) || !reach.is_finite() {
            return None;
        }
        let k = 1.0 / reach;
        let rel = [rel[0] * k, rel[1] * k];
        let (j0, j1) = (
            [jacobian[0][0] * k, jacobian[0][1] * k],
            [jacobian[1][0] * k, jacobian[1][1] * k],
        );
        let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
        let det = cross(j0, j1);
        if det == 0.0 || !det.is_finite() || !rel[0].is_finite() || !rel[1].is_finite() {
            return None;
        }
        let local = |dx: f32, dy: f32| [j0[0] * dx + j1[0] * dy, j0[1] * dx + j1[1] * dy];
        let corners = [
            local(-0.5, -0.5),
            local(0.5, -0.5),
            local(0.5, 0.5),
            local(-0.5, 0.5),
        ];
        // Holds the centre (`-rel`, pixel-local): the fan's case.
        let sides: [f32; 4] = std::array::from_fn(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            cross([b[0] - a[0], b[1] - a[1]], [-rel[0] - a[0], -rel[1] - a[1]])
        });
        if sides.iter().all(|&v| v >= 0.0) || sides.iter().all(|&v| v <= 0.0) {
            return None;
        }
        let angle = |x: [f32; 2]| {
            let a = (crate::color::atan2_degrees(x[0], -x[1]) - from).rem_euclid(360.0);
            if a >= 360.0 { 0.0 } else { a }
        };
        let s = angle(rel);
        let unwrap = |a: f32| {
            let mut d = a - s;
            if d > 180.0 {
                d -= 360.0;
            } else if d < -180.0 {
                d += 360.0;
            }
            s + d
        };
        let theta_of = |w: [f32; 2]| unwrap(angle([rel[0] + w[0], rel[1] + w[1]]));
        let th = corners.map(theta_of);
        let (mut ia, mut ib) = (0, 0);
        for i in 1..4 {
            if th[i] < th[ia] {
                ia = i;
            }
            if th[i] > th[ib] {
                ib = i;
            }
        }
        if !(th[ib] > th[ia]) {
            return None;
        }
        let (wa, wb) = (corners[ia], corners[ib]);
        let delta = [wb[0] - wa[0], wb[1] - wa[1]];
        let at = |mu: f32| [wa[0] + mu * delta[0], wa[1] + mu * delta[1]];
        // The parallelogram's area below the ray through q(μ)
        // ([`sweep_below`]); a piece's is the difference at its ends.
        let below = |mu: f32| -> f32 { sweep_below(&corners, rel, at(mu)) };
        // The rays through the other two corners cross AB at these μ.
        let mut cuts: Vec<(f32, f32)> = vec![(0.0, th[ia]), (1.0, th[ib])];
        for (i, &wc) in corners.iter().enumerate() {
            if i == ia || i == ib {
                continue;
            }
            let num = cross(rel, [wa[0] - wc[0], wa[1] - wc[1]]) + cross(wc, wa);
            let den = cross([rel[0] + wc[0], rel[1] + wc[1]], delta);
            let mu = -num / den;
            if mu > 0.0 && mu < 1.0 {
                cuts.push((mu, th[i].clamp(th[ia], th[ib])));
            }
        }
        cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
        // μ where the angle is `u`, between (m0, t0) and (m1, t1).
        let solve = |u: f32, m0: f32, t0: f32, m1: f32, t1: f32| {
            let span = m1 - m0;
            let f = bracketed_newton((u - t0) / (t1 - t0), |f| {
                let x = at(m0 + span * f);
                let q = [rel[0] + x[0], rel[1] + x[1]];
                let mut d = theta_of(x) - u;
                d -= 360.0 * ((d + 180.0) / 360.0).floor();
                let rate =
                    cross(q, delta) / (q[0] * q[0] + q[1] * q[1]) * crate::color::DEGREES * span;
                (d, rate)
            });
            m0 + span * f
        };
        // Jumps, inside each kink interval.
        let mut breaks: Vec<(f32, f32)> = Vec::with_capacity(cuts.len() + 4);
        for pair in cuts.windows(2) {
            let ((m0, t0), (m1, t1)) = (pair[0], pair[1]);
            breaks.push((m0, t0));
            // As the fan: an interval across a whole period is the
            // minified regime, its jumps not cut.
            let whole = t1 - t0 >= 360.0 || self.period.is_some_and(|p| t1 - t0 >= p.length);
            if t1 > t0 && !whole {
                let mut at_t = t0;
                while let Some((x, _)) = self.next_jump(at_t, t1) {
                    breaks.push((solve(x, m0, t0, m1, t1), x));
                    at_t = x;
                }
            }
        }
        breaks.push(cuts[cuts.len() - 1]);
        let mut out = [0.0_f32; 4];
        let mut mass = 0.0_f32;
        for pair in breaks.windows(2) {
            let ((m0, t0), (m1, t1)) = (pair[0], pair[1]);
            if !(m1 > m0) {
                continue;
            }
            // Pieces even in the angle, each's ends and middle placed by
            // Newton (the angle turns fastest where the rays pass close):
            // at least SWEEP_PIECES, none over SWEEP_DEGREES. No turn
            // across the interval: one piece, split at its middle μ, its
            // colour the interval's.
            let turns = t1 > t0;
            let pieces = if turns {
                ((t1 - t0) / SWEEP_DEGREES).ceil().max(SWEEP_PIECES as f32) as u32
            } else {
                1
            };
            let mut a = m0;
            let mut below_a = 0.0;
            for p in 0..pieces {
                let fa = p as f32 / pieces as f32;
                let fb = (p + 1) as f32 / pieces as f32;
                let ta = t0 + (t1 - t0) * fa;
                let tb = if p + 1 == pieces {
                    t1
                } else {
                    t0 + (t1 - t0) * fb
                };
                let b = if p + 1 == pieces {
                    m1
                } else {
                    solve(tb, m0, t0, m1, t1)
                };
                let tm = 0.5 * ta + 0.5 * tb;
                let mid = if turns {
                    solve(tm, a, ta, b, tb)
                } else {
                    0.5 * m0 + 0.5 * m1
                };
                if p == 0 {
                    below_a = below(a);
                }
                let (below_mid, below_b) = (below(mid), below(b));
                let (left, right) = (below_mid - below_a, below_b - below_mid);
                below_a = below_b;
                a = b;
                let total = left + right;
                if !(total > 0.0) {
                    continue;
                }
                mass += total;
                if !(tb > ta) {
                    add(&mut out, self.sample_unwrapped(ta), total);
                    continue;
                }
                // Density w0 + w1·(θ − ta) with `left` over [ta, tm] and
                // `right` over [tm, tb]; flat where that is degenerate.
                let (h1, h) = (tm - ta, tb - ta);
                let d = h1 * (h * h - h1 * h1) * 0.5 - (h - h1) * h1 * h1 * 0.5;
                let (mut w0, mut w1) = if d != 0.0 && h1 > 0.0 && h > h1 {
                    (
                        (left * (h * h - h1 * h1) * 0.5 - right * h1 * h1 * 0.5) / d,
                        (right * h1 - left * (h - h1)) / d,
                    )
                } else {
                    (total / h, 0.0)
                };
                if !w0.is_finite() || !w1.is_finite() {
                    (w0, w1) = (total / h, 0.0);
                }
                let weight = Weight { w0, w1, origin: ta };
                // Normalised by its own mass over the piece, so the piece
                // carries exactly `total`.
                let own = weight.over(ta, tb);
                let part = if own > 0.0 && own.is_finite() {
                    self.piece(ta, tb, weight).map(|c| c * (total / own))
                } else {
                    self.sample_unwrapped(0.5 * ta + 0.5 * tb)
                        .map(|c| c * total)
                };
                add(&mut out, part, 1.0);
            }
        }
        if !(mass > 0.0) || !mass.is_finite() || out.iter().any(|c| !c.is_finite()) {
            return None;
        }
        Some(out.map(|c| c / mass))
    }

    /// A radial gradient over the pixel at `p` near its centre, exactly as
    /// the footprint covers each radius: in the ellipse's own metric
    /// (`y` scaled by `ratio`, where `t` is the distance from the centre),
    /// the pixel is a parallelogram, and `A(τ)`, its area within radius
    /// `τ`, is exact (a circle–polygon intersection). So the colour is
    /// `∫ g(t) dA(t)` over the area: on pieces between the radii where
    /// `dA/dτ` is not smooth — the vertices', the edges' nearest points'
    /// (where it grows as a square root, so cut geometrically towards
    /// them) — `dA/dt` is taken linear, fitted to the exact areas of the
    /// piece's two halves (so each piece's mass is exact, and its first
    /// moment to second order), and the colour integrated against it
    /// exactly; normalised by the weights' mass. (Not from the angle
    /// `Θ(τ)` of each circle inside the footprint, `dA/dτ = τ·Θ`: on a
    /// needle-thin footprint Θ is a small difference of angles near 2π,
    /// noisy in `f32`.) Scaled first, so neither huge nor tiny footprints
    /// overflow. `None` for a degenerate footprint.
    #[allow(clippy::too_many_lines)] // one exact integral, its pieces and its weight
    fn radial_disk(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2], ratio: f32) -> Option<[f32; 4]> {
        let to_disk = |x: [f32; 2]| [x[0], x[1] * ratio];
        let rel = to_disk(rel);
        let (j0, j1) = (to_disk(jacobian[0]), to_disk(jacobian[1]));
        let scale = rel[0]
            .abs()
            .max(rel[1].abs())
            .max(j0[0].abs() + j1[0].abs())
            .max(j0[1].abs() + j1[1].abs());
        if !(scale > 0.0) || !scale.is_finite() {
            return None;
        }
        let k = 1.0 / scale;
        let corner = |dx: f32, dy: f32| {
            [
                (rel[0] + j0[0] * dx + j1[0] * dy) * k,
                (rel[1] + j0[1] * dx + j1[1] * dy) * k,
            ]
        };
        let mut v = [
            corner(-0.5, -0.5),
            corner(0.5, -0.5),
            corner(0.5, 0.5),
            corner(-0.5, 0.5),
        ];
        let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
        let mut area = 0.0;
        for i in 0..4 {
            area += cross(v[i], v[(i + 1) % 4]);
        }
        if area == 0.0 || !area.is_finite() {
            return None;
        }
        if area < 0.0 {
            v.swap(1, 3);
        }
        let mut cuts = vec![0.0_f32];
        let mut feet = Vec::with_capacity(4);
        let inside = (0..4).all(|i| {
            cross(
                [v[(i + 1) % 4][0] - v[i][0], v[(i + 1) % 4][1] - v[i][1]],
                [-v[i][0], -v[i][1]],
            ) >= 0.0
        });
        let mut nearest = if inside { 0.0_f32 } else { f32::INFINITY };
        let mut farthest = 0.0_f32;
        for i in 0..4 {
            let (a, b) = (v[i], v[(i + 1) % 4]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let length = e[0].hypot(e[1]);
            if length == 0.0 {
                continue;
            }
            farthest = farthest.max(a[0].hypot(a[1]));
            cuts.push(a[0].hypot(a[1]));
            // The edge's nearest point to the centre.
            let l = (-(a[0] * e[0] + a[1] * e[1]) / (length * length)).clamp(0.0, 1.0);
            let q = [a[0] + l * e[0], a[1] + l * e[1]];
            let d = q[0].hypot(q[1]);
            if !inside {
                nearest = nearest.min(d);
            }
            if l > 0.0 && l < 1.0 {
                feet.push(d);
                cuts.push(d);
            }
        }
        if !inside {
            cuts.push(nearest);
            feet.push(nearest);
        }
        // Radii past `f32` once scaled back: the limits of the path
        // through `filtered` take such a pixel.
        if !(farthest * scale).is_finite() {
            return None;
        }
        cuts.push(farthest);
        cuts.sort_by(f32::total_cmp);
        cuts.dedup();
        // Between consecutive cuts, `DISK_PIECES` even pieces, and towards a cut where
        // an edge's nearest point (or the nearest point overall) lies, 8
        // more halving towards it.
        let mut fine = Vec::with_capacity(cuts.len() * 20);
        for w in cuts.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            if !(hi > lo) {
                continue;
            }
            for k in 0..DISK_PIECES {
                fine.push(lo + (hi - lo) * k as f32 / DISK_PIECES as f32);
            }
            if feet.contains(&lo) {
                let mut step = (hi - lo) / DISK_PIECES as f32;
                for _ in 0..8 {
                    step *= 0.5;
                    fine.push(lo + step);
                }
            }
            if feet.contains(&hi) {
                let mut step = (hi - lo) / DISK_PIECES as f32;
                for _ in 0..8 {
                    step *= 0.5;
                    fine.push(hi - step);
                }
            }
        }
        fine.push(farthest);
        fine.sort_by(f32::total_cmp);
        fine.dedup();
        // The exact area of the parallelogram within radius τ: per edge,
        // the triangle (centre, a, b) ∩ disk, signed — straight where the
        // edge is inside the circle, a sector where it is outside. In the
        // edge's own frame: `x` along it from the foot of the perpendicular
        // from the centre, `d` that perpendicular's signed length, so the
        // crossings are `x = ±√(r² − d²)` with no cancellation (from the
        // ends' coordinates, `r² − |a|²` loses a circle much smaller than
        // the edge's distance from the centre entirely).
        // Each edge's frame (`d`, and its ends' `x`), the same for every
        // radius: computed once (finish pass, GRADIENT: the same operations
        // on the same values, so the same bits, without recomputing them for
        // every radius the integral asks for).
        let frames: [Option<(f32, f32, f32, f32)>; 4] = std::array::from_fn(|i| {
            let (a, b) = (v[i], v[(i + 1) % 4]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let length = e[0].hypot(e[1]);
            if !(length > 0.0) {
                return None;
            }
            let u = [e[0] / length, e[1] / length];
            let d = cross(u, a);
            let (xa, xb) = (a[0] * u[0] + a[1] * u[1], b[0] * u[0] + b[1] * u[1]);
            let turn = d * (xa - xb);
            let angle = if turn == 0.0 {
                0.0
            } else {
                angle_of(turn, xa * xb + d * d)
            };
            Some((d, xa, xb, angle))
        });
        let disk_area = |r: f32| -> f32 {
            let mut total = 0.0_f32;
            for &(d, xa, xb, angle) in frames.iter().flatten() {
                let crosses = r > d.abs();
                let h = if crosses {
                    ((r - d.abs()) * (r + d.abs())).sqrt()
                } else {
                    0.0
                };
                let mut stops = [xa, xb, xb, xb];
                let mut n = 1;
                for x in [-h, h] {
                    if crosses && x > xa && x < xb {
                        stops[n] = x;
                        n += 1;
                    }
                }
                stops[n] = xb;
                for k in 0..n {
                    let (x1, x2) = (stops[k], stops[k + 1]);
                    let inside = crosses && (0.5 * (x1 + x2)).abs() <= h;
                    let turn = d * (x1 - x2);
                    total += if inside {
                        0.5 * turn
                    } else if turn == 0.0 {
                        // No angle (WGSL leaves atan2(0, 0) undefined).
                        0.0
                    } else {
                        let angle = if n == 1 {
                            angle
                        } else {
                            angle_of(turn, x1 * x2 + d * d)
                        };
                        0.5 * r * r * angle
                    };
                }
            }
            total
        };
        let mut out = [0.0_f32; 4];
        let mut mass = 0.0;
        // A(0) = 0: `fine[0]` is radius 0.
        let mut below = 0.0;
        for w in fine.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            if !(hi > lo) {
                continue;
            }
            let (middle, above) = (disk_area(0.5 * (lo + hi)), disk_area(hi));
            let (left, right) = (middle - below, above - middle);
            below = above;
            let piece = (left + right).max(0.0);
            if piece == 0.0 {
                continue;
            }
            // In t: τ·scale.
            let (tlo, thi) = (lo * scale, hi * scale);
            if !(thi > tlo) {
                // Distinct radii that are one `t` once scaled back: one
                // colour, its area (× scale, the weights' units below).
                mass += piece * scale;
                add(&mut out, self.sample(tlo), piece * scale);
                continue;
            }
            // The density per unit τ, `w0 + w1·(τ − lo)`, with `left` over
            // the first half and `right` over the second (`w1·half² =
            // right − left`); in t its slope is divided by the scale, so
            // its mass in t is the area times the scale. (Per unit t
            // instead, a footprint of 10²³ underflows the slope.)
            let half = 0.5 * (hi - lo);
            let mut w1 = (right - left) / half / half;
            let mut w0 = left / half - 0.5 * w1 * half;
            if !w1.is_finite() || !w0.is_finite() {
                (w0, w1) = (0.5 * piece / half, 0.0);
            }
            let weight = Weight {
                w0,
                w1: w1 / scale,
                origin: tlo,
            };
            mass += weight.over(tlo, thi);
            add(&mut out, self.piece(tlo, thi, weight), 1.0);
        }
        if !(mass > 0.0) || !mass.is_finite() || out.iter().any(|c| !c.is_finite()) {
            return None;
        }
        Some(out.map(|c| c / mass))
    }

    // For a distant ellipse the tangent usually covers the pixel to much
    // better than a stored level. Across a very eccentric ellipse the
    // curvature can still matter. Subdivide until the quadratic remainder
    // (transverse extent squared / radius) is small against the spread.
    fn radial_window_grid(&self, p: [f32; 2], jacobian: [[f32; 2]; 2]) -> u32 {
        let Field::RadialWindow {
            ratio,
            inverse_radius,
            normal,
            ..
        } = self.field
        else {
            return 1;
        };
        if inverse_radius == 0.0 {
            return 1;
        }
        let inverse_radius = f64::from(inverse_radius);
        let ratio = f64::from(ratio);
        let radial = [
            f64::from(normal[0]) + f64::from(p[0]) * inverse_radius,
            f64::from(normal[1]) + f64::from(p[1]) * ratio * inverse_radius,
        ];
        let length = radial[0].hypot(radial[1]);
        if length == 0.0 {
            return 32;
        }
        let mut along = 0.0;
        let mut across = 0.0;
        for [dx, dy] in jacobian {
            let dx = f64::from(dx);
            let dy = f64::from(dy) * ratio;
            along += (dx * radial[0] + dy * radial[1]).abs();
            across += (dx * radial[1] - dy * radial[0]).abs();
        }
        if across == 0.0 {
            return 1;
        }
        let error = across * across * inverse_radius / (length * length * along);
        if error <= 1.0 / 4096.0 {
            1
        } else {
            (error * 4096.0).sqrt().ceil().clamp(2.0, 32.0) as u32
        }
    }

    // Direct box-coordinate sampling (renderers amortise this over a tile).
    fn distant_pixel(&self, p: [f32; 2], jacobian: [[f32; 2]; 2]) -> Option<Self> {
        if !matches!(self.field, Field::Radial { .. } | Field::ZeroWidth { .. }) {
            return None;
        }
        let step = jacobian.map(|[x, y]| f64::from(x).hypot(f64::from(y)));
        self.measured_for_pixels(
            p.map(f64::from),
            step[0].max(step[1]).max(f64::MIN_POSITIVE),
        )
    }

    /// The colour of a destination pixel whose centre is at `p` in the
    /// gradient box, `jacobian` the box displacement per device pixel along
    /// each device axis (`[∂p/∂x, ∂p/∂y]`): the gradient box-filtered over
    /// the pixel, premultiplied, in the storage encoding.
    #[must_use]
    pub fn pixel(&self, p: [f32; 2], jacobian: [[f32; 2]; 2]) -> [f32; 4] {
        if let Some(window) = self.distant_pixel(p, jacobian) {
            return window.pixel_local([0.0; 2], jacobian);
        }
        self.pixel_local(self.field.relative(p), jacobian)
    }

    /// [`pixel`](Self::pixel) of the pixel whose centre is `rel` from the
    /// field's [`origin`](Field::origin) (box units): what a renderer
    /// calls, with `rel` measured from the origin's own device position,
    /// so a pixel near the origin keeps its precision however far that is
    /// from the box's corner.
    #[must_use]
    pub fn pixel_local(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2]) -> [f32; 4] {
        let p = rel;
        if let Some(solid) = self.solid {
            return solid;
        }
        // How far the pixel reaches, in box units.
        let reach =
            0.5 * (jacobian[0][0].hypot(jacobian[0][1]) + jacobian[1][0].hypot(jacobian[1][1]));
        if let Some(after) = self.far(p, reach) {
            return after;
        }
        if let Field::ZeroWidth { .. } = self.field {
            // Exact from the x extent alone (see `affine_pixel_at`), never
            // subdivided.
            return self.affine_pixel(p, jacobian);
        }
        // Near a centre: a conic pixel over the angles it covers, a radial
        // one over the radii. A radial pixel also wherever its footprint is
        // not small against its distance from the centre measured where `t`
        // is the distance (y scaled by the ratio: a thin ellipse curves
        // within a few pixels of its centre's row however far along it), or
        // `t` curves across it by more than a small part of its own spread
        // (see [`curves_across`]). One call each, as the shader makes.
        let near = self
            .field
            .singular_distance_at(p)
            .is_some_and(|d| reach * 16.0 > d);
        // A conic pixel whose angles (or the affine model's spread of
        // them) hold a jump of the colour: over its exact angles too (D89),
        // since the affine model reaches past the pixel's own angles (the
        // repeating checker's black pixel by a white ray, takeover 37). A
        // radial pixel whose radii hold a jump likewise over its exact
        // radii (build round: D89 for radial hard stops off the centre).
        let exact = match self.field {
            Field::Conic { .. } if near || self.jumps_in_pixel(p, jacobian) => self
                .conic_sweep(p, jacobian, reach)
                .or_else(|| self.conic_fan(p, jacobian, reach)),
            Field::Radial { ratio, .. }
                if near
                    || curves_across(
                        [p[0], p[1] * ratio],
                        [jacobian[0][0], jacobian[0][1] * ratio],
                        [jacobian[1][0], jacobian[1][1] * ratio],
                    )
                    || self.jumps_in_pixel(p, jacobian) =>
            {
                self.radial_disk(p, jacobian, ratio)
            }
            _ => None,
        };
        if let Some(colour) = exact {
            return colour;
        }
        // Sub-footprints along each column: n × n near a radial centre; a
        // conic pixel cut where its rays tilt across it (`conic_split`).
        let split = match self.field.singular_distance_at(p) {
            Some(d) if reach > d => [8, 8],
            Some(d) if reach * 16.0 > d => [4, 4],
            _ if self.field.is_conic() => {
                conic_split(p, jacobian[0], jacobian[1], reach).unwrap_or([1, 1])
            }
            _ => [self.radial_window_grid(p, jacobian); 2],
        };
        if split == [1, 1] {
            return self.affine_pixel(p, jacobian);
        }
        let (n0, n1) = (split[0] as f32, split[1] as f32);
        let sub = [
            [jacobian[0][0] / n0, jacobian[0][1] / n0],
            [jacobian[1][0] / n1, jacobian[1][1] / n1],
        ];
        let mut out = [0.0; 4];
        for j in 0..split[1] {
            for i in 0..split[0] {
                let (x, y) = ((i as f32 + 0.5) / n0 - 0.5, (j as f32 + 0.5) / n1 - 0.5);
                // An offset from `p`, kept apart from it: added to `p`
                // in `affine_pixel_at`, never to a box coordinate.
                let delta = [
                    jacobian[0][0] * x + jacobian[1][0] * y,
                    jacobian[0][1] * x + jacobian[1][1] * y,
                ];
                let c = self.affine_pixel_at(p, delta, sub);
                for k in 0..4 {
                    out[k] += c[k];
                }
            }
        }
        out.map(|c| c / (n0 * n1))
    }

    /// Whether [`pixel_local`](Self::pixel_local) takes the pixel at `rel`
    /// anywhere but its fast path (a solid, the far pad, the affine
    /// footprint, or a conic footprint cut by `conic_split`): near a centre,
    /// over a conic pixel's exact angles or a radial pixel's exact radii.
    /// The same predicates, in the same order, as `pixel_local` decides
    /// them. A renderer whose shader runs only the fast path (the `wgpu`
    /// one) computes such pixels on the CPU (build round, D89).
    #[must_use]
    pub fn takes_exact_path(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2]) -> bool {
        let p = rel;
        if self.solid.is_some() {
            return false;
        }
        let reach =
            0.5 * (jacobian[0][0].hypot(jacobian[0][1]) + jacobian[1][0].hypot(jacobian[1][1]));
        if self.far(p, reach).is_some() {
            return false;
        }
        let near = self
            .field
            .singular_distance_at(p)
            .is_some_and(|d| reach * 16.0 > d);
        match self.field {
            Field::ZeroWidth { .. } | Field::Linear { .. } | Field::Solid => false,
            Field::RadialWindow { .. } => near || self.radial_window_grid(p, jacobian) > 1,
            Field::Conic { .. } => near || self.jumps_in_pixel(p, jacobian),
            Field::Radial { ratio, .. } => {
                near || curves_across(
                    [p[0], p[1] * ratio],
                    [jacobian[0][0], jacobian[0][1] * ratio],
                    [jacobian[1][0], jacobian[1][1] * ratio],
                ) || self.jumps_in_pixel(p, jacobian)
            }
        }
    }

    /// Whether the colour is the same over the whole footprint of the
    /// pixel at `p` (a solid, a pad, or one constant segment): the dither
    /// leaves such pixels alone, so flat fills stay flat. Conservative:
    /// `false` near a radial or conic centre and across a period's end.
    #[must_use]
    pub fn is_flat(&self, p: [f32; 2], jacobian: [[f32; 2]; 2]) -> bool {
        if let Some(window) = self.distant_pixel(p, jacobian) {
            return window.is_flat_local([0.0; 2], jacobian);
        }
        self.is_flat_local(self.field.relative(p), jacobian)
    }

    /// [`is_flat`](Self::is_flat) of the pixel `rel` from the field's
    /// [`origin`](Field::origin), as [`pixel_local`](Self::pixel_local).
    #[must_use]
    pub fn is_flat_local(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2]) -> bool {
        let p = rel;
        if self.solid.is_some() {
            return true;
        }
        let reach =
            0.5 * (jacobian[0][0].hypot(jacobian[0][1]) + jacobian[1][0].hypot(jacobian[1][1]));
        // A zero-width field needs no exclusion: across its cusp the
        // footprint's `t` lies in `[0, |s| + half]`, within the interval
        // tested below, so the test stays exact (and depends on `x` alone).
        if !matches!(self.field, Field::ZeroWidth { .. })
            && let Some(d) = self.field.singular_distance_at(p)
            && reach * 16.0 > d
        {
            return false;
        }
        if self.radial_window_grid(p, jacobian) > 1 {
            return false;
        }
        // Nor where the circles bow across the footprint (see
        // `curves_across`): its `t` then reaches past the linear spread.
        if let Field::Radial { ratio, .. } = self.field
            && curves_across(
                [p[0], p[1] * ratio],
                [jacobian[0][0], jacobian[0][1] * ratio],
                [jacobian[1][0], jacobian[1][1] * ratio],
            )
        {
            return false;
        }
        // Nor where the rays tilt across it (see `conic_split`).
        if self.field.is_conic() && conic_split(p, jacobian[0], jacobian[1], reach).is_some() {
            return false;
        }
        let s = self.field.t_at(p);
        let g = self.field.gradient_at(p);
        let alpha = g[0] * jacobian[0][0] + g[1] * jacobian[0][1];
        let beta = g[0] * jacobian[1][0] + g[1] * jacobian[1][1];
        let half = 0.5 * alpha.abs() + 0.5 * beta.abs();
        // Not flat where the centre or the reach is past `f32` (the shader
        // decides the same by bit pattern).
        if !s.is_finite() || !half.is_finite() {
            return false;
        }
        let half64 = f64::from(half);
        let (s64, start, end) = if self.field.is_conic() {
            (wrap_into_period(f64::from(s), 0.0, 360.0), 0.0, 360.0)
        } else if let Some(period) = self.period {
            let p_start = f64::from(period.first);
            let p_len = f64::from(period.length);
            (
                wrap_into_period(f64::from(s), p_start, p_len),
                p_start,
                p_start + p_len,
            )
        } else {
            (f64::from(s), f64::NEG_INFINITY, f64::INFINITY)
        };
        let (lo, hi) = (s64 - half64, s64 + half64);
        if lo < start || hi > end {
            return false;
        }
        let segments = &self.segments;
        let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
            return true;
        };
        let (first_start, last_end) = (f64::from(first.start), f64::from(last.end));
        if let Some(period) = self.period {
            let p_start = f64::from(period.first);
            let p_end = p_start + f64::from(period.length);
            if lo < p_start || hi > p_end {
                return false;
            }
            let k_lo = find_in_period(segments, lo);
            let hi_in = if hi > lo && hi >= last_end {
                last_end.next_down().max(lo)
            } else {
                hi
            };
            return k_lo == find_in_period(segments, hi_in) && segments[k_lo].constant;
        }
        if hi < first_start || lo >= last_end {
            return true;
        }
        if lo < first_start || hi >= last_end {
            return false;
        }
        let k = find_f64(segments, lo);
        k == find_f64(segments, hi) && segments[k].constant
    }

    fn affine_pixel(&self, p: [f32; 2], jacobian: [[f32; 2]; 2]) -> [f32; 4] {
        self.affine_pixel_at(p, [0.0, 0.0], jacobian)
    }

    fn affine_pixel_at(&self, p: [f32; 2], delta: [f32; 2], jacobian: [[f32; 2]; 2]) -> [f32; 4] {
        if let Field::ZeroWidth { .. } = self.field {
            // `t = |u|`, `u = x − c`: only the footprint's x extent matters
            // (α, β the Jacobian's x components, so stretching along y,
            // even past `f32`, changes nothing). Away from the cusp `t` is
            // affine over the footprint (slope ±1); across it, folded.
            let u = p[0] + delta[0];
            let (alpha, beta) = (jacobian[0][0], jacobian[1][0]);
            if crosses_cusp(u, alpha, beta) {
                return folded(
                    self,
                    u,
                    alpha.abs().max(beta.abs()),
                    alpha.abs().min(beta.abs()),
                );
            }
            return filtered(self, u.abs(), alpha, beta);
        }
        let q = [p[0] + delta[0], p[1] + delta[1]];
        let s = self.field.t_at(q);
        let g = self.field.gradient_at(q);
        let alpha = g[0] * jacobian[0][0] + g[1] * jacobian[0][1];
        let beta = g[0] * jacobian[1][0] + g[1] * jacobian[1][1];
        filtered(self, s, alpha, beta)
    }
}
