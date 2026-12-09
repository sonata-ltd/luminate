//! The one gradient evaluator both backends run.
//!
//! A draw packs each term's baked ramp ([`BakedRamp`]) into a store of
//! `vec4<f32>`s, measured from one reference pixel near what is drawn
//! (the only `f64` step: positions are subtracted in `f64`, whole periods
//! taken out, and only then narrowed). `shader/gradient.wgsl` evaluates
//! that store on the GPU; [`Store::shade`] is the same arithmetic in Rust,
//! function for function, for the software backend and for snapshot
//! rasters. Both read the same packed numbers, so the backends agree by
//! construction, to the GPU's rounding of its own `f32` operations.
//!
//! Per pixel: each term's colour is the ramp box-filtered over the pixel's
//! footprint on the gradient line (four slices across it where the line
//! is oblique; for a radial or conic term, strips of the pixel measured at
//! their ends and middle, so rings and rays keep their curvature),
//! weighted and summed (a cross-fade). Near a radial or conic centre,
//! where the footprint is not a band, the pixel is sampled 4×4; a pixel
//! the painted shape covers in part 8×8, each sub-pixel weighted by the
//! share of it the shape covers.

#![allow(
    clippy::manual_midpoint,
    reason = "mirrors shader/gradient.wgsl operation for operation, so both backends round alike"
)]

use iced_animate::__internal::geometry::{self, RoundedRect};
use iced_animate::gradient::Geometry;
use iced_animate::gradient::bake::{BakedRamp, BakedSegment};

/// Vectors per term header in the store.
pub(crate) const TERM_HEADER_LEN: usize = 6;

/// Vectors per baked segment in the store.
pub(crate) const SEG_LEN: usize = 4;

/// Coordinates are clamped to this before narrowing to `f32`.
const SAFE_F32_LIMIT: f64 = 1e35;

/// The longest period an `f32` position is wrapped by: past it, a store
/// holds two periods (see `push_ramp`). At 2^16 a wrap rounds by at most
/// 1/128 of a unit.
const LONG_PERIOD: f64 = 65_536.0;

/// A pixel whose 4-strip integral may be off by more than this once
/// encoded (the error times the sRGB encode's slope at the channel's value:
/// an output level; at a kink the error is about half that) is refined to
/// 16 strips: 1/256.
const BEND: f32 = 1.0 / 256.0;

/// A partly covered pixel's coverage of a sub-pixel (its centre and side),
/// and whether a corner's arc (not only the straight sides) cuts it.
type Partial<'a> = (&'a dyn Fn([f32; 2], f32) -> f32, bool);
/// `1 / π · 180`.
const DEGREES: f32 = 57.295_78;

/// Term kinds, as the shader reads them.
pub(crate) const LINEAR: f32 = 0.0;
pub(crate) const RADIAL: f32 = 1.0;
pub(crate) const ZERO_WIDTH: f32 = 2.0;
pub(crate) const SOLID: f32 = 3.0;
pub(crate) const CONIC: f32 = 4.0;
pub(crate) const SNAPSHOT: f32 = 5.0;

fn narrow(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT) as f32
    }
}

/// Where a draw measures from: the reference point, in the gradient box's
/// own coordinates (logical pixels from its top-left corner).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Window {
    pub(crate) reference: [f64; 2],
}

/// The term headers and segments of one draw.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Store {
    /// Headers first (`TERM_HEADER_LEN` per term), then the segments.
    pub(crate) data: Vec<[f32; 4]>,
    pub(crate) terms: usize,
}

impl Store {
    /// An empty store with room for `terms` term headers: push exactly
    /// that many terms.
    pub(crate) fn with_terms(terms: usize) -> Self {
        Self {
            data: vec![[0.0; 4]; terms * TERM_HEADER_LEN],
            terms: 0,
        }
    }

    fn header(&mut self, header: [[f32; 4]; TERM_HEADER_LEN]) {
        let at = self.terms * TERM_HEADER_LEN;
        self.data[at..at + TERM_HEADER_LEN].copy_from_slice(&header);
        self.terms += 1;
    }

    /// A term of one colour throughout.
    pub(crate) fn push_solid(&mut self, weight: f32, color: [f32; 4]) {
        self.header([
            [SOLID, 0.0, 0.0, weight],
            [0.0; 4],
            [0.0; 4],
            color,
            color,
            color,
        ]);
    }

    /// A snapshot term sampled at `uv = p · k + offset` (texels).
    pub(crate) fn push_snapshot(&mut self, weight: f32, k: [f32; 2], offset: [f32; 2]) {
        self.header([
            [SNAPSHOT, 0.0, 0.0, weight],
            [k[0], k[1], offset[0], offset[1]],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
        ]);
    }

    /// `ramp`, measured for `window`, with at most `max_segments`
    /// segments; `base` is where this store starts in the shader's.
    #[allow(
        clippy::too_many_lines,
        reason = "long but linear; left whole in the integration pass"
    )]
    pub(crate) fn push_ramp(
        &mut self,
        ramp: &BakedRamp,
        weight: f32,
        window: &Window,
        max_segments: usize,
        base: usize,
    ) {
        if let Some(solid) = ramp.solid {
            return self.push_solid(weight, solid);
        }
        let reference = window.reference;
        // The term's kind, its geometry for the shader, where its line
        // positions are measured from (`offset`, subtracted from every
        // position) and the point near what is drawn the period and the
        // prefix sums are anchored at.
        let (kind, geom, offset, anchor) = match ramp.geometry {
            Geometry::Linear { start, direction } => {
                let t = (reference[0] - start[0]) * direction[0]
                    + (reference[1] - start[1]) * direction[1];
                (
                    LINEAR,
                    [direction[0] as f32, direction[1] as f32, 0.0, 0.0],
                    t,
                    t,
                )
            }
            Geometry::Radial { centre, ratio } => {
                // Radii are measured from the reference's own (`r0`): the
                // evaluator takes `r − r0` without forming `r`, which `f32`
                // holds only to its spacing far from the centre.
                let d = [reference[0] - centre[0], reference[1] - centre[1]];
                let r0 = d[0].hypot(d[1] * ratio);
                (
                    RADIAL,
                    [narrow(d[0]), narrow(d[1]), narrow(ratio), narrow(r0)],
                    r0,
                    r0,
                )
            }
            Geometry::ZeroWidth { centre_x } => {
                let d = reference[0] - centre_x;
                (ZERO_WIDTH, [narrow(d), 0.0, 0.0, 0.0], 0.0, d.abs())
            }
            Geometry::Conic { centre, from } => {
                let d = [reference[0] - centre[0], reference[1] - centre[1]];
                let r = d[0].hypot(d[1]);
                // Far from the centre only the direction matters: scaled
                // down so `f32` holds it.
                let scale = if r > 1e6 { 1.0 / r } else { 1.0 };
                (
                    CONIC,
                    [
                        (d[0] * scale) as f32,
                        (d[1] * scale) as f32,
                        from as f32,
                        scale as f32,
                    ],
                    0.0,
                    180.0,
                )
            }
            _ => return self.push_solid(weight, ramp.after),
        };
        if !(offset.is_finite() && anchor.is_finite()) {
            let fill = if ramp.period.is_some() {
                ramp.period_avg
            } else if offset.is_sign_negative() {
                ramp.before
            } else {
                ramp.after
            };
            return self.push_solid(weight, fill);
        }
        // Positions become `(u − first) + shift`: the first stop moved by
        // the whole periods that bring it nearest the anchor. Without a
        // period, `u − offset`, one rounding: through a distant first stop
        // (`(u − first) + (first − offset)`) a stop near the anchor would
        // be rounded to the first stop's spacing (128 units at 1e18).
        let (shift, period) = match ramp.period {
            Some((first, length)) => {
                let k = ((anchor - first) / length).floor();
                let k = if k.is_finite() { k } else { 0.0 };
                (k.mul_add(length, first - offset), Some(length))
            }
            None => (ramp.first - offset, None),
        };
        let place = |u: f64| {
            if period.is_some() {
                (u - ramp.first) + shift
            } else {
                u - offset
            }
        };
        // A long period cannot be wrapped in `f32`: moving a position by a
        // whole period rounds it to the period's spacing (8 units at 1e8),
        // and the detail just past the seam is lost. Such a store holds the
        // anchor's period and the neighbouring one nearer the anchor, so
        // nothing within half a period of the anchor is wrapped.
        let long = period.is_some_and(|length| length > LONG_PERIOD);
        let room = if long { max_segments / 2 } else { max_segments };
        let decimated;
        let segments = if ramp.segments.len() > room {
            decimated = decimate(&ramp.segments, room);
            &decimated
        } else {
            &ramp.segments
        };
        // Prefix sums of `∫ colour`, in `f64`, from the anchor: small near
        // what is drawn however long the line before it.
        let local_anchor = match period {
            Some(length) => shift + (anchor - offset - shift).rem_euclid(length),
            None => (anchor - offset).clamp(place(ramp.first), place(ramp.last)),
        };
        let extended: Vec<BakedSegment>;
        let (segments, first, last, period) = match period {
            Some(length) if long => {
                let earlier = local_anchor - shift < 0.5 * length;
                let delta = if earlier { -length } else { length };
                let neighbour = segments.iter().map(|s| BakedSegment {
                    start: s.start + delta,
                    end: s.end + delta,
                    ..*s
                });
                extended = if earlier {
                    neighbour.chain(segments.iter().copied()).collect()
                } else {
                    segments.iter().copied().chain(neighbour).collect()
                };
                let first = if earlier {
                    ramp.first - length
                } else {
                    ramp.first
                };
                (&extended, first, first + 2.0 * length, Some(2.0 * length))
            }
            _ => (segments, ramp.first, ramp.last, period),
        };
        // `∫ colour` from the anchor to each segment's start, summed outward
        // from the anchor: never a difference of two sums from a distant
        // first stop, which would round to that stop's spacing.
        let bounds: Vec<(f64, f64)> = segments
            .iter()
            .map(|s| (place(s.start), place(s.end)))
            .collect();
        let integral = |s: &BakedSegment, (a, b): (f64, f64), lo: f64, hi: f64| {
            let at = |x: f64| {
                let f = if b > a { (x - a) / (b - a) } else { 0.0 };
                std::array::from_fn::<f64, 4, _>(|i| {
                    let c0 = f64::from(s.c0[i]);
                    c0 + (f64::from(s.c1[i]) - c0) * f
                })
            };
            let (c_lo, c_hi) = (at(lo), at(hi));
            std::array::from_fn::<f64, 4, _>(|i| (hi - lo) * 0.5 * (c_lo[i] + c_hi[i]))
        };
        let mut prefix = vec![[0.0_f64; 4]; segments.len()];
        let mut running = [0.0_f64; 4];
        for (k, s) in segments.iter().enumerate() {
            let (a, b) = bounds[k];
            if a >= local_anchor {
                prefix[k] = running;
            }
            if b > local_anchor {
                let part = integral(s, bounds[k], a.max(local_anchor), b);
                for i in 0..4 {
                    running[i] += part[i];
                }
            }
        }
        let mut running = [0.0_f64; 4];
        for (k, s) in segments.iter().enumerate().rev() {
            let (a, b) = bounds[k];
            if a < local_anchor {
                let part = integral(s, bounds[k], a, b.min(local_anchor));
                for i in 0..4 {
                    running[i] += part[i];
                }
                prefix[k] = running.map(|v| -v);
            }
        }
        let seg_base = base + self.data.len();
        let mut count = 0_u32;
        for (s, p) in segments.iter().zip(&prefix) {
            let (a, b) = (narrow(place(s.start)), narrow(place(s.end)));
            if b <= a {
                // Collapsed by `f32` far from the reference: never shown,
                // and the prefix sums still count it.
                continue;
            }
            self.data.push([a, b, 1.0 / (b - a), 0.0]);
            self.data.push(s.c0);
            self.data.push(s.c1);
            self.data.push(p.map(narrow));
            count += 1;
        }
        let span = [
            narrow(place(first)),
            narrow(place(last)),
            period.map_or(0.0, |l| l as f32),
            if period.is_some() { 1.0 } else { 0.0 },
        ];
        self.header([
            [kind, count as f32, seg_base as f32, weight],
            geom,
            span,
            ramp.before,
            ramp.after,
            ramp.period_avg,
        ]);
    }
}

/// At most `max` segments of `segments`: runs of neighbours merged into
/// one, from the first's start colour to the last's end colour, never
/// across a jump of colour (a hard stop), so a stripe stays a stripe.
pub(crate) fn decimate(segments: &[BakedSegment], max: usize) -> Vec<BakedSegment> {
    if max == 0 {
        return Vec::new();
    }
    // Continuous runs.
    let mut runs = Vec::new();
    let mut start = 0;
    for k in 1..=segments.len() {
        if k == segments.len() || segments[k].c0 != segments[k - 1].c1 {
            runs.push(start..k);
            start = k;
        }
    }
    let mut out = Vec::with_capacity(max);
    if runs.len() > max {
        // More jumps than room: merge across them as well.
        let step = segments.len().div_ceil(max);
        for chunk in segments.chunks(step) {
            out.push(merge(chunk));
        }
        return out;
    }
    // Share the room among the runs by length in segments, one each at
    // least.
    let spare = max - runs.len();
    let total = segments.len();
    for run in runs {
        let n = run.len();
        let room = 1 + spare * (n - 1) / total.max(1);
        let step = n.div_ceil(room.min(n));
        for chunk in segments[run].chunks(step) {
            out.push(merge(chunk));
        }
    }
    out
}

fn merge(chunk: &[BakedSegment]) -> BakedSegment {
    let (first, last) = (chunk[0], chunk[chunk.len() - 1]);
    BakedSegment {
        start: first.start,
        end: last.end,
        c0: first.c0,
        c1: last.c1,
    }
}

/// The parameters one draw shares between its pixels (the shader's
/// uniform block).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Params {
    /// Device pixels per logical pixel, inverted.
    pub(crate) inv_scale: f32,
    /// The painted area's straight edges (shape ∩ box) and the shape's
    /// own rounded rectangle, relative to the reference pixel.
    pub(crate) rect: [f32; 4],
    pub(crate) corners: RoundedRect,
    pub(crate) opacity: f32,
}

/// One term's colour over a footprint, and whether it is one flat colour
/// there (nothing to dither).
#[derive(Debug, Clone, Copy)]
struct Eval {
    color: [f32; 4],
    flat: bool,
}

#[derive(Debug, Clone, Copy)]
struct Term {
    kind: u32,
    seg_count: u32,
    seg_base: u32,
    weight: f32,
    geom: [f32; 4],
    span: [f32; 4],
    before: [f32; 4],
    after: [f32; 4],
    avg: [f32; 4],
}

fn mix(a: [f32; 4], b: [f32; 4], f: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] * (1.0 - f) + b[i] * f)
}

fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: [f32; 4], k: f32) -> [f32; 4] {
    a.map(|v| v * k)
}

impl Store {
    fn fetch(&self, index: u32) -> [f32; 4] {
        self.data[index as usize]
    }

    fn load_term(&self, idx: usize) -> Term {
        let b = (idx * TERM_HEADER_LEN) as u32;
        let h0 = self.fetch(b);
        Term {
            kind: (h0[0] + 0.5) as u32,
            seg_count: (h0[1] + 0.5) as u32,
            seg_base: (h0[2] + 0.5) as u32,
            weight: h0[3],
            geom: self.fetch(b + 1),
            span: self.fetch(b + 2),
            before: self.fetch(b + 3),
            after: self.fetch(b + 4),
            avg: self.fetch(b + 5),
        }
    }

    fn find_seg(&self, seg_base: u32, seg_count: u32, t: f32) -> u32 {
        let (mut lo, mut hi) = (0_u32, seg_count - 1);
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if t >= self.fetch(seg_base + mid * SEG_LEN as u32)[1] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn seg_color(&self, seg_base: u32, k: u32, u: f32) -> [f32; 4] {
        let b = seg_base + k * SEG_LEN as u32;
        let s0 = self.fetch(b);
        mix(
            self.fetch(b + 1),
            self.fetch(b + 2),
            ((u - s0[0]) * s0[2]).clamp(0.0, 1.0),
        )
    }

    /// The average colour over `[a, b]` of the line (clamped at
    /// `[first, last]`), never multiplied by the width.
    #[allow(clippy::many_single_char_names)]
    #[allow(
        clippy::too_many_lines,
        reason = "one function of the WGSL evaluator, kept whole to mirror it"
    )]
    fn avg_clamped(&self, t: &Term, a: f32, b: f32) -> Eval {
        let (first, last) = (t.span[0], t.span[1]);
        let w = b - a;
        let seg = SEG_LEN as u32;
        if w <= 1e-7 {
            let u = 0.5 * (a + b);
            if u < first {
                return Eval {
                    color: t.before,
                    flat: true,
                };
            }
            if t.seg_count == 0 || u > last || (u >= last && t.span[3] <= 0.5) {
                return Eval {
                    color: t.after,
                    flat: true,
                };
            }
            let base = t.seg_base + self.find_seg(t.seg_base, t.seg_count, u) * seg;
            let s0 = self.fetch(base);
            let (c0, c1) = (self.fetch(base + 1), self.fetch(base + 2));
            return Eval {
                color: mix(c0, c1, ((u - s0[0]) * s0[2]).clamp(0.0, 1.0)),
                flat: c0 == c1,
            };
        }
        if b <= first {
            return Eval {
                color: t.before,
                flat: true,
            };
        }
        if a >= last {
            return Eval {
                color: t.after,
                flat: true,
            };
        }
        let mut sum = [0.0_f32; 4];
        if a < first {
            sum = add(sum, scale(t.before, first - a));
        }
        if b > last {
            sum = add(sum, scale(t.after, b - last));
        }
        let (u0, u1) = (a.max(first), b.min(last));
        if u1 > u0 && t.seg_count > 0 {
            let ka = self.find_seg(t.seg_base, t.seg_count, u0);
            let kb = self.find_seg(t.seg_base, t.seg_count, u1);
            if ka == kb {
                let base = t.seg_base + ka * seg;
                let s0 = self.fetch(base);
                let (c0, c1) = (self.fetch(base + 1), self.fetch(base + 2));
                let f = ((0.5 * (u0 + u1) - s0[0]) * s0[2]).clamp(0.0, 1.0);
                sum = add(sum, scale(mix(c0, c1, f), u1 - u0));
                return Eval {
                    color: scale(sum, 1.0 / w),
                    flat: a >= first && b <= last && c0 == c1,
                };
            } else if kb - ka <= 8 {
                for k in ka..=kb {
                    let base = t.seg_base + k * seg;
                    let s0 = self.fetch(base);
                    let (lo, hi) = (u0.max(s0[0]), u1.min(s0[1]));
                    if hi > lo {
                        let f = ((0.5 * (lo + hi) - s0[0]) * s0[2]).clamp(0.0, 1.0);
                        sum = add(
                            sum,
                            scale(mix(self.fetch(base + 1), self.fetch(base + 2), f), hi - lo),
                        );
                    }
                }
            } else {
                let sa = self.fetch(t.seg_base + ka * seg);
                if sa[1] > u0 {
                    let c = self.seg_color(t.seg_base, ka, 0.5 * (u0 + sa[1]));
                    sum = add(sum, scale(c, sa[1] - u0));
                }
                let sb = self.fetch(t.seg_base + kb * seg);
                let p_hi = self.fetch(t.seg_base + kb * seg + 3);
                let p_lo = self.fetch(t.seg_base + (ka + 1) * seg + 3);
                let max_p = (0..4)
                    .map(|i| p_hi[i].abs() + p_lo[i].abs())
                    .fold(0.0_f32, f32::max);
                if max_p * 2e-4 > (sb[0] - sa[1]).max(0.0) {
                    for k in ka + 1..kb {
                        let base = t.seg_base + k * seg;
                        let s0 = self.fetch(base);
                        let seg_w = s0[1] - s0[0];
                        if seg_w > 0.0 {
                            let c = scale(add(self.fetch(base + 1), self.fetch(base + 2)), 0.5);
                            sum = add(sum, scale(c, seg_w));
                        }
                    }
                } else {
                    sum = add(sum, sub(p_hi, p_lo));
                }
                if u1 > sb[0] {
                    let c = self.seg_color(t.seg_base, kb, 0.5 * (sb[0] + u1));
                    sum = add(sum, scale(c, u1 - sb[0]));
                }
            }
        }
        Eval {
            color: scale(sum, 1.0 / w),
            flat: false,
        }
    }

    // Names as in `gradient.wgsl`, which this mirrors line by line.
    #[allow(clippy::many_single_char_names)]
    fn integrate_line(&self, t: &Term, a: f32, b: f32) -> Eval {
        let w = b - a;
        if t.span[3] <= 0.5 {
            return self.avg_clamped(t, a, b);
        }
        let period = t.span[2];
        if w >= 1024.0 * period {
            return Eval {
                color: t.avg,
                flat: false,
            };
        }
        if w <= 1e-7 {
            let u0 = 0.5 * (a + b);
            let u = (u0 - period * ((u0 - t.span[0]) / period).floor()).clamp(t.span[0], t.span[1]);
            return self.avg_clamped(t, u, u);
        }
        let n_full = (w / period).floor();
        let rem = w - n_full * period;
        let mut sum = scale(t.avg, n_full * period);
        let mut flat = n_full == 0.0;
        if rem > 0.0 {
            let ka = ((a - t.span[0]) / period).floor();
            let a0 = (a - period * ka).clamp(t.span[0], t.span[1]);
            let dist = if ka == -1.0 {
                t.span[0] - a
            } else if ka == 0.0 {
                t.span[1] - a
            } else {
                t.span[1] - a0
            }
            .max(0.0);
            let wraps = rem > dist;
            let w0 = if wraps { dist } else { rem };
            let n_pieces = if wraps { 2 } else { 1 };
            for p in 0..n_pieces {
                let start = if p == 1 { t.span[0] } else { a0 };
                let want = if p == 1 { rem - w0 } else { w0 };
                if want > 0.0 {
                    let hi = (start + want).clamp(start, t.span[1]);
                    let e = self.avg_clamped(t, start, hi);
                    sum = add(sum, scale(e.color, want));
                    flat = flat && !wraps && e.flat;
                }
            }
        }
        Eval {
            color: scale(sum, 1.0 / w),
            flat,
        }
    }

    /// One term's colour over the footprint `p_rel ± half` (device
    /// pixels from the reference), `full_px` when the footprint is a
    /// whole pixel (not a sub-sample).
    #[allow(clippy::too_many_lines)] // the shader's `eval_term`, as it is
    fn eval_term(
        &self,
        t: &Term,
        p_rel: [f32; 2],
        half_dev: [f32; 2],
        inv_scale: f32,
        snapshot: &mut dyn FnMut([f32; 2]) -> [f32; 4],
    ) -> Eval {
        if t.kind == SOLID as u32 {
            return Eval {
                color: t.before,
                flat: true,
            };
        }
        if t.kind == SNAPSHOT as u32 {
            let uv = [
                p_rel[0] * t.geom[0] + t.geom[2],
                p_rel[1] * t.geom[1] + t.geom[3],
            ];
            return Eval {
                color: snapshot(uv),
                flat: false,
            };
        }
        let p_box = [p_rel[0] * inv_scale, p_rel[1] * inv_scale];
        let h_box = [half_dev[0] * inv_scale, half_dev[1] * inv_scale];
        let full_px = half_dev[0] > 0.25;
        let (mut tc, mut major): (f32, f32);
        let mut minor = 0.0_f32;
        let mut n_slices = 1_u32;
        let (mut clamp_zero, mut is_conic, mut is_fold) = (false, false, false);
        // An oblique radial or conic footprint is sliced into strips along its
        // major axis (`ring_ax`, the unit vector along it; zero otherwise),
        // each measured where it is: the rings' and rays' curvature is kept.
        let mut ring_ax = [0.0_f32; 2];
        let oblique = |major: f32, minor: f32| full_px && minor > 1e-4 * major.max(1e-6);
        if t.kind == LINEAR as u32 {
            let dir = [t.geom[0], t.geom[1]];
            tc = p_box[0] * dir[0] + p_box[1] * dir[1];
            let gx = dir[0].abs() * (2.0 * h_box[0]);
            let gy = dir[1].abs() * (2.0 * h_box[1]);
            major = gx.max(gy);
            minor = gx.min(gy);
            if oblique(major, minor) {
                n_slices = 4;
            }
        } else if t.kind == ZERO_WIDTH as u32 {
            tc = t.geom[0] + p_box[0];
            major = 2.0 * h_box[0];
            is_fold = true;
        } else if t.kind == RADIAL as u32 {
            let ratio = t.geom[2];
            let rel = [t.geom[0] + p_box[0], t.geom[1] + p_box[1]];
            let e = [rel[0], rel[1] * ratio];
            let r = (e[0] * e[0] + e[1] * e[1]).sqrt();
            let g = if r > 1e-12 {
                [e[0] / r, e[1] * ratio / r]
            } else {
                [1.0, 0.0]
            };
            let gx = g[0].abs() * (2.0 * h_box[0]);
            let gy = g[1].abs() * (2.0 * h_box[1]);
            tc = line_pos(t, p_box, 0.0);
            major = gx.max(gy);
            minor = gx.min(gy);
            clamp_zero = true;
            if oblique(major, minor) {
                n_slices = 4;
                ring_ax = if gx >= gy { [1.0, 0.0] } else { [0.0, 1.0] };
            }
        } else {
            is_conic = true;
            let cscale = t.geom[3];
            let rel = [t.geom[0] + p_box[0] * cscale, t.geom[1] + p_box[1] * cscale];
            let hb = [h_box[0] * cscale, h_box[1] * cscale];
            let r2 = rel[0] * rel[0] + rel[1] * rel[1];
            if r2 <= 1e-12 {
                tc = 180.0;
                major = 360.0;
            } else {
                tc = conic_angle(rel, t.geom[2]);
                let g = [-rel[1] * (DEGREES / r2), rel[0] * (DEGREES / r2)];
                let gx = g[0].abs() * (2.0 * hb[0]);
                let gy = g[1].abs() * (2.0 * hb[1]);
                major = gx.max(gy);
                minor = gx.min(gy);
                if major + minor >= 360.0 {
                    tc = 180.0;
                    major = 360.0;
                    minor = 0.0;
                } else if oblique(major, minor) {
                    n_slices = 4;
                    ring_ax = if gx >= gy { [1.0, 0.0] } else { [0.0, 1.0] };
                }
            }
        }
        // A footprint inside one segment of a non-repeating linear or
        // radial ramp: its box filter is the colour at its centre.
        if n_slices > 1 && !is_conic && t.span[3] <= 0.5 {
            let lo = tc - 0.5 * (major + minor);
            let hi = tc + 0.5 * (major + minor);
            if hi <= t.span[0] {
                return Eval {
                    color: t.before,
                    flat: true,
                };
            }
            if lo >= t.span[1] {
                return Eval {
                    color: t.after,
                    flat: true,
                };
            }
            if lo >= t.span[0] && hi <= t.span[1] && t.seg_count > 0 {
                let ka = self.find_seg(t.seg_base, t.seg_count, lo);
                if hi <= self.fetch(t.seg_base + ka * SEG_LEN as u32)[1] {
                    n_slices = 1;
                    major = 0.0;
                }
            }
        }
        // An oblique footprint is integrated across its minor axis by the
        // trapezoid rule over n strips: n + 1 lines, the outer two on the
        // pixel's sides (a sliver at a corner always meets one of them).
        // Where the 4-strip integral may be off by more than an output level
        // once encoded (a stop, a seam or a clamp cuts the lines: the 2-strip
        // one over lines 0, 2, 4 minus it bounds its error, about twice it
        // at a kink, and a smooth ramp keeps it small) the pixel is taken
        // again with 16 (error as 1/n²).
        let (mut acc, mut flat);
        loop {
            let inv_slices = 1.0 / n_slices as f32;
            let lines = if n_slices == 1 { 1 } else { n_slices + 1 };
            (acc, flat) = ([0.0_f32; 4], true);
            let mut bend = [0.0_f32; 4];
            for s in 0..lines {
                let frac = if lines == 1 {
                    0.0
                } else {
                    s as f32 * inv_slices - 0.5
                };
                let center = tc + frac * minor;
                let mut slice = [0.0_f32; 4];
                let halves = if n_slices == 16 && ring_ax[0] + ring_ax[1] > 0.0 {
                    2
                } else {
                    1
                };
                for hf in 0..halves {
                    let (mut lo0, mut hi0, mut w0) =
                        (center - 0.5 * major, center + 0.5 * major, 1.0);
                    let (mut lo1, mut hi1, mut w1) = (0.0_f32, 0.0_f32, 0.0_f32);
                    let mut n_parts = 1;
                    if ring_ax[0] + ring_ax[1] > 0.0 && n_slices > 1 {
                        // Strip `s` across the minor axis, measured at its ends and
                        // its middle. The position bends along it: as a parabola
                        // through the three, its mean is the ends' mean less 2/3 of
                        // their mean's excess over the middle, so the interval is
                        // moved by that much (the strip's box filter of a linear
                        // ramp is then exact to second order). A conic strip is then
                        // moved by whole turns to centre it in `[0, 360)`.
                        // Refined, each half of the line is taken apart (end to
                        // middle), moved by a quarter of the bow: a stop's place
                        // along a curved line errs 4 times less.
                        let qm: [f32; 2] = std::array::from_fn(|i| {
                            p_box[i] + (1.0 - ring_ax[i]) * (frac * (2.0 * h_box[i]))
                        });
                        let mut ra = line_pos(
                            t,
                            std::array::from_fn(|i| qm[i] - ring_ax[i] * h_box[i]),
                            tc,
                        );
                        let mut rb = line_pos(
                            t,
                            std::array::from_fn(|i| qm[i] + ring_ax[i] * h_box[i]),
                            tc,
                        );
                        let rm = line_pos(t, qm, tc);
                        let mut bow = (2.0 / 3.0) * (0.5 * (ra + rb) - rm);
                        if halves == 2 {
                            (ra, rb) = if hf == 1 { (rm, rb) } else { (ra, rm) };
                            bow *= 0.25;
                        }
                        lo0 = ra.min(rb) - bow;
                        hi0 = ra.max(rb) - bow;
                        if is_conic {
                            let k = 360.0 * (0.5 * (lo0 + hi0) / 360.0).floor();
                            lo0 -= k;
                            hi0 -= k;
                        }
                    }
                    if is_fold {
                        if lo0 >= 0.0 {
                            // Wholly on the positive side.
                        } else if hi0 <= 0.0 {
                            (lo0, hi0) = (-hi0, -lo0);
                        } else {
                            let inv_w = 1.0 / (hi0 - lo0).max(1e-12);
                            let (neg, pos) = (-lo0, hi0);
                            (lo0, hi0, w0) = (0.0, neg, neg * inv_w);
                            (lo1, hi1, w1) = (0.0, pos, pos * inv_w);
                            n_parts = 2;
                        }
                    } else if clamp_zero {
                        // The centre: radius 0, `−r0` from the reference's.
                        lo0 = lo0.max(-t.geom[3]);
                        hi0 = hi0.max(lo0);
                    } else if is_conic {
                        if major >= 360.0 {
                            (lo0, hi0) = (0.0, 360.0);
                        } else if lo0 < 0.0 {
                            let (s1, s2) = (-lo0, hi0);
                            let inv_w = 1.0 / (s1 + s2).max(1e-12);
                            (lo0, hi0, w0) = (360.0 - s1, 360.0, s1 * inv_w);
                            (lo1, hi1, w1) = (0.0, s2, s2 * inv_w);
                            n_parts = 2;
                        } else if hi0 > 360.0 {
                            let (s1, s2) = (360.0 - lo0, hi0 - 360.0);
                            let inv_w = 1.0 / (s1 + s2).max(1e-12);
                            (hi0, w0) = (360.0, s1 * inv_w);
                            (lo1, hi1, w1) = (0.0, s2, s2 * inv_w);
                            n_parts = 2;
                        }
                    }
                    for p in 0..n_parts {
                        let (a, b, wt) = if p == 1 {
                            (lo1, hi1, w1)
                        } else {
                            (lo0, hi0, w0)
                        };
                        let e = self.integrate_line(t, a, b);
                        slice = add(slice, scale(e.color, wt / halves as f32));
                        flat = flat && n_parts == 1 && e.flat;
                    }
                }
                let weight = if lines == 1 {
                    1.0
                } else if s == 0 || s == n_slices {
                    0.5 * inv_slices
                } else {
                    inv_slices
                };
                acc = add(acc, scale(slice, weight));
                let two_strip = if s == 0 || s == 4 {
                    0.125
                } else if s % 2 == 1 {
                    -0.25
                } else {
                    0.25
                };
                bend = add(bend, scale(slice, two_strip));
            }
            if n_slices != 4
                || bend.iter().zip(&acc).all(|(b, a)| {
                    let slope = (0.43958 * a.abs().max(1e-6).powf(-0.58333)).min(12.92);
                    b.abs() * slope <= BEND
                })
            {
                break;
            }
            n_slices = 16;
        }
        Eval { color: acc, flat }
    }

    /// Whether a repeating linear or radial term's period is under four of
    /// an 8×8 grid's sub-pixels (half a pixel): a pixel an arc cuts is
    /// then sampled 16×16.
    fn fine_period(&self, inv_scale: f32) -> bool {
        (0..self.terms).any(|i| {
            let t = self.load_term(i);
            (t.kind == LINEAR as u32 || t.kind == RADIAL as u32)
                && t.span[3] > 0.5
                && t.span[2] < 0.5 * inv_scale
        })
    }

    /// Whether the pixel at `p_rel` is near a radial or conic centre,
    /// where its footprint on the line is no band: sampled 4×4.
    fn needs_supersample(&self, p_rel: [f32; 2], inv_scale: f32) -> bool {
        let p_box = [p_rel[0] * inv_scale, p_rel[1] * inv_scale];
        (0..self.terms).any(|i| {
            let t = self.load_term(i);
            if t.kind == RADIAL as u32 {
                let ratio = t.geom[2];
                let rel = [t.geom[0] + p_box[0], t.geom[1] + p_box[1]];
                let r = rel[0].hypot(rel[1] * ratio);
                let step_r = (0.5 * inv_scale).hypot(0.5 * inv_scale * ratio);
                r < 8.0 * step_r
            } else if t.kind == CONIC as u32 {
                let cscale = t.geom[3];
                let rel = [t.geom[0] + p_box[0] * cscale, t.geom[1] + p_box[1] * cscale];
                rel[0].hypot(rel[1]) < 8.0 * 0.707_106_77 * inv_scale * cscale
            } else {
                false
            }
        })
    }

    /// The colour (premultiplied, coverage and opacity applied) of the
    /// device pixel whose centre is `p_rel` from the reference, and
    /// whether it is flat (not dithered). `snapshot` samples a snapshot
    /// term at texel coordinates. A pixel the shape covers in part is the
    /// colour over the covered part, not the whole pixel's: where only
    /// the straight sides cut it, its footprint cut to them (the box
    /// filter over the part inside, exact) times the share covered; where
    /// a corner's arc cuts it, the mean of its 8×8 sub-pixels' colours,
    /// each times the share of it the shape covers.
    pub(crate) fn shade(
        &self,
        params: &Params,
        p_rel: [f32; 2],
        snapshot: &mut dyn FnMut([f32; 2]) -> [f32; 4],
    ) -> Option<([f32; 4], bool)> {
        let straight = RoundedRect {
            rect: params.rect,
            radii: [[0.0; 2]; 4],
        };
        let sides = geometry::coverage(&straight, p_rel, 1.0);
        let cover = sides.min(geometry::coverage(&params.corners, p_rel, 1.0));
        if cover <= 0.0 {
            return None;
        }
        let arc_cover = |sp: [f32; 2], size: f32| {
            geometry::coverage(&straight, sp, size).min(geometry::coverage(
                &params.corners,
                sp,
                size,
            ))
        };
        let side_cover = |sp: [f32; 2], size: f32| geometry::coverage(&straight, sp, size);
        let partial: Option<Partial<'_>> = if cover < sides {
            Some((&arc_cover, true))
        } else if cover < 1.0 {
            Some((&side_cover, false))
        } else {
            None
        };
        let (color, flat) = self.covered_color(
            p_rel,
            params.inv_scale,
            Some(params.rect),
            partial,
            snapshot,
        );
        Some((scale(color, params.opacity), flat))
    }

    /// The terms' weighted colour over the pixel at `p_rel` (no coverage,
    /// no opacity), and whether it is flat.
    pub(crate) fn color(
        &self,
        p_rel: [f32; 2],
        inv_scale: f32,
        snapshot: &mut dyn FnMut([f32; 2]) -> [f32; 4],
    ) -> ([f32; 4], bool) {
        self.covered_color(p_rel, inv_scale, None, None, snapshot)
    }

    /// [`color`](Self::color), each sub-pixel's footprint cut to `clip`
    /// (`[left, top, right, bottom]`: by the shape's straight sides, its
    /// box filter is then over the part inside) and, at a pixel the shape
    /// covers in part, each (sub-)pixel weighted by the share of it
    /// `partial` (a sub-pixel's centre and side) says the shape covers;
    /// sampled 8×8 (16×16 under a fine period) when its flag says a
    /// corner's arc cuts the pixel.
    fn covered_color(
        &self,
        p_rel: [f32; 2],
        inv_scale: f32,
        clip: Option<[f32; 4]>,
        partial: Option<Partial<'_>>,
        snapshot: &mut dyn FnMut([f32; 2]) -> [f32; 4],
    ) -> ([f32; 4], bool) {
        let grid: u32 = if partial.is_some_and(|(_, arc)| arc) {
            if self.fine_period(inv_scale) { 16 } else { 8 }
        } else if self.needs_supersample(p_rel, inv_scale) {
            4
        } else {
            1
        };
        let inv_grid = 1.0 / grid as f32;
        let sub_half = [0.5 * inv_grid; 2];
        let mut acc = [0.0_f32; 4];
        let mut flat = true;
        for idx in 0..grid * grid {
            let (sx, sy) = ((idx % grid) as f32, (idx / grid) as f32);
            let off = |s: f32| (s + 0.5 - 0.5 * grid as f32) * inv_grid;
            let sp = [p_rel[0] + off(sx), p_rel[1] + off(sy)];
            let sc = partial.map_or(1.0, |(cover, _)| cover(sp, inv_grid));
            if sc <= 0.0 {
                continue;
            }
            let (centre, half) = clip.map_or((sp, sub_half), |r| {
                let lo = [
                    (sp[0] - sub_half[0]).max(r[0]),
                    (sp[1] - sub_half[1]).max(r[1]),
                ];
                let hi = [
                    (sp[0] + sub_half[0]).min(r[2]),
                    (sp[1] + sub_half[1]).min(r[3]),
                ];
                (
                    [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])],
                    [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])],
                )
            });
            for ti in 0..self.terms {
                let term = self.load_term(ti);
                let at = if term.kind == SNAPSHOT as u32 {
                    p_rel
                } else {
                    centre
                };
                let e = self.eval_term(&term, at, half, inv_scale, snapshot);
                acc = add(acc, scale(e.color, term.weight * sc));
                flat = flat && e.flat;
            }
        }
        (scale(acc, inv_grid * inv_grid), flat)
    }
}

/// Where `q` (box pixels from the reference) is on a radial or conic
/// term's line. Radial: its radius less the reference's own, `r0`, as
/// `(|d + q|² − |d|²) / (|d + q| + |d|)`, which keeps its precision however
/// far the centre (`|d + q|` alone rounds to `f32`'s spacing at the
/// radius); at the centre itself (`0 / 0`), 0. Conic: its angle, the turn
/// nearest `tc`.
#[allow(clippy::many_single_char_names)] // the names of gradient.wgsl's mirror
fn line_pos(t: &Term, q: [f32; 2], tc: f32) -> f32 {
    let d = [t.geom[0], t.geom[1] * t.geom[2]];
    let p = [q[0], q[1] * t.geom[2]];
    if t.kind == RADIAL as u32 {
        let e = [d[0] + p[0], d[1] + p[1]];
        let length = (e[0] * e[0] + e[1] * e[1]).sqrt();
        return (2.0 * (d[0] * p[0] + d[1] * p[1]) + (p[0] * p[0] + p[1] * p[1]))
            / (length + t.geom[3]).max(1e-30);
    }
    let rel = [t.geom[0] + q[0] * t.geom[3], t.geom[1] + q[1] * t.geom[3]];
    let a = conic_angle(rel, t.geom[2]) - tc;
    tc + (a - 360.0 * (a / 360.0 + 0.5).floor())
}

/// The conic angle of `rel` from the centre, less `from_deg`, in `[0, 360)`.
fn conic_angle(rel: [f32; 2], from_deg: f32) -> f32 {
    let deg = rel[0].atan2(-rel[1]) * DEGREES - from_deg;
    let w = deg - 360.0 * (deg / 360.0).floor();
    if (0.0..360.0).contains(&w) { w } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f64, end: f64, c0: f32, c1: f32) -> BakedSegment {
        BakedSegment {
            start,
            end,
            c0: [c0; 4],
            c1: [c1; 4],
        }
    }

    /// Decimation keeps hard stops: a stripe of a jump inside a
    /// chunk is not smoothed into a ramp.
    #[test]
    fn decimation_keeps_hard_stops() {
        let mut segments = Vec::new();
        for i in 0..40 {
            let x = f64::from(i);
            let c = if (i / 10) % 2 == 0 { 0.0 } else { 1.0 };
            segments.push(seg(x, x + 1.0, c, c));
        }
        let out = decimate(&segments, 8);
        assert!(out.len() <= 8, "{}", out.len());
        for s in &out {
            assert_eq!(s.c0, s.c1, "{s:?} spans a jump");
        }
        assert_eq!(out.first().unwrap().start, 0.0);
        assert_eq!(out.last().unwrap().end, 40.0);
    }

    /// The packed prefix sums are measured from the anchor: small near
    /// it however long the line before it.
    #[test]
    fn prefix_sums_are_measured_from_the_anchor() {
        let segments: Vec<_> = (0..1000)
            .map(|i| seg(f64::from(i) * 1e4, f64::from(i + 1) * 1e4, 1.0, 1.0))
            .collect();
        let ramp = BakedRamp {
            geometry: Geometry::Linear {
                start: [0.0, 0.0],
                direction: [1.0, 0.0],
            },
            empty: false,
            solid: None,
            before: [1.0; 4],
            after: [1.0; 4],
            first: 0.0,
            last: 1e7,
            period: None,
            period_avg: [1.0; 4],
            segments,
        };
        let window = Window {
            reference: [9_000_000.5, 0.0],
        };
        let mut store = Store::with_terms(1);
        store.push_ramp(&ramp, 1.0, &window, 4096, 0);
        let near = store
            .data
            .iter()
            .skip(TERM_HEADER_LEN)
            .step_by(SEG_LEN)
            .position(|s| s[0] <= 0.0 && s[1] > 0.0)
            .unwrap();
        let prefix = store.data[TERM_HEADER_LEN + near * SEG_LEN + 3];
        assert!(prefix[0].abs() <= 1e4, "{prefix:?}");
    }

    use iced_animate::gradient::{
        CircleSize, Encoding, Extent, Gradient, LineOffset, Position, RadialShape, Resolved, Side,
    };
    use iced_core::{Color, Degrees, Size};

    const BOX: f64 = 64.0;

    /// `resolved` (for a 64×64 box at scale 1) packed for a draw measured
    /// from `reference`, and the colour of pixel `(x, y)` it draws.
    fn drawn(resolved: &Resolved, reference: [f64; 2], x: f64, y: f64) -> [f32; 4] {
        let mut store = Store::with_terms(1);
        let window = Window { reference };
        store.push_ramp(
            resolved.baked_ramp(Encoding::Srgb),
            1.0,
            &window,
            usize::MAX,
            0,
        );
        let p_rel = [
            (x + 0.5 - reference[0]) as f32,
            (y + 0.5 - reference[1]) as f32,
        ];
        store.color(p_rel, 1.0, &mut |_| [0.0; 4]).0
    }

    /// The exact box filter over pixel `(x, y)`: the mean of the exact
    /// colour (`f64` sampling) over a 128×128 grid of the pixel.
    fn reference(resolved: &Resolved, x: f64, y: f64) -> [f64; 4] {
        const N: u32 = 128;
        let mut sum = [0.0; 4];
        for j in 0..N {
            for i in 0..N {
                let p = [
                    x + (f64::from(i) + 0.5) / f64::from(N),
                    y + (f64::from(j) + 0.5) / f64::from(N),
                ];
                let c = resolved.sample_at(p, Encoding::Srgb);
                for k in 0..4 {
                    sum[k] += f64::from(c[k]);
                }
            }
        }
        sum.map(|v| v / f64::from(N * N))
    }

    /// The one evaluator (both backends' arithmetic) against the exact box
    /// filter of the exact colour: hard stops, hints, oblique lines,
    /// repeats, rings and wedges, every pixel of a 64×64 box (away from a
    /// radial or conic centre, where the 4×4 supersampling is the
    /// approximation). Tolerance: 2 levels of 255 (the bound for an
    /// output against an `f64` reference; the reference's own 128-sample
    /// grid is within half a level).
    #[test]
    fn the_evaluator_matches_the_exact_box_filter() {
        let (red, blue) = (
            Color::from_rgb(1.0, 0.0, 0.0),
            Color::from_rgb(0.0, 0.0, 1.0),
        );
        let px = LineOffset::px;
        let cases = [
            (
                "hard stop, oblique",
                Gradient::linear(Degrees(17.0))
                    .stop_at(red, px(30.3))
                    .stop_at(blue, px(30.3)),
                None,
            ),
            (
                "steep hint",
                Gradient::linear(Side::Right)
                    .stop(Color::BLACK)
                    .hint(LineOffset::fraction(0.97))
                    .stop(Color::WHITE),
                None,
            ),
            (
                "narrow repeat, oblique",
                Gradient::linear(Degrees(63.0))
                    .stop_at(red, px(0.0))
                    .stop_at(blue, px(1.5))
                    .stop_at(red, px(3.0))
                    .with_repeating(true),
                None,
            ),
            (
                "hard rings",
                Gradient::radial(RadialShape::circle(CircleSize::Extent(
                    Extent::FarthestCorner,
                )))
                .stop_at(red, px(10.0))
                .stop_at(blue, px(10.0))
                .stop_at(Color::WHITE, px(20.7))
                .stop_at(Color::BLACK, px(20.7))
                .with_repeating(true),
                Some([32.0, 32.0]),
            ),
            (
                "conic wedges",
                Gradient::conic(Degrees(10.0), Position::center())
                    .stop_at(red, LineOffset::deg(45.0))
                    .stop_at(blue, LineOffset::deg(45.0))
                    .stop_at(Color::WHITE, LineOffset::deg(200.0))
                    .stop_at(Color::BLACK, LineOffset::deg(200.0)),
                Some([32.0, 32.0]),
            ),
        ];
        for (name, gradient, centre) in cases {
            let resolved = gradient.resolve(Size::new(BOX as f32, BOX as f32)).unwrap();
            let mut worst = (0.0_f64, (0.0, 0.0));
            for y in 0..64 {
                for x in 0..64 {
                    let (x, y) = (f64::from(x), f64::from(y));
                    if let Some([cx, cy]) = centre
                        && (x + 0.5 - cx).hypot(y + 0.5 - cy) < 4.0
                    {
                        continue;
                    }
                    let got = drawn(&resolved, [32.0, 32.0], x, y);
                    let want = reference(&resolved, x, y);
                    for k in 0..4 {
                        let error = (f64::from(got[k]) - want[k]).abs() * 255.0;
                        if error > worst.0 {
                            worst = (error, (x, y));
                        }
                    }
                }
            }
            // Within 2 levels of the f64 reference (GPU-class arithmetic).
            assert!(
                worst.0 <= 2.0,
                "{name}: {} levels at {:?}",
                worst.0,
                worst.1
            );
        }
    }

    /// A period of 1e8 px with its first stop in the box, drawn measured
    /// from inside the box: the pixels before the seam are the previous
    /// period's end (opaque blue, exactly), and the first ramp is drawn
    /// after it (red to green, no blue).
    #[test]
    fn a_huge_period_keeps_its_seam() {
        let resolved = Gradient::linear(Side::Right)
            .stop_at(Color::from_rgb(1.0, 0.0, 0.0), LineOffset::px(52.0))
            .stop_at(Color::from_rgb(0.0, 1.0, 0.0), LineOffset::px(56.0))
            .stop_at(Color::from_rgb(0.0, 0.0, 1.0), LineOffset::px(60.0))
            .stop_at(Color::from_rgb(0.0, 0.0, 1.0), LineOffset::px(52.0 + 1e8))
            .with_repeating(true)
            .resolve(Size::new(96.0, 4.0))
            .unwrap();
        for reference in [[0.0, 2.0], [48.0, 2.0], [128.0, 2.0]] {
            for x in (0..51).chain(61..96) {
                let c = drawn(&resolved, reference, f64::from(x), 1.0);
                assert_eq!(c, [0.0, 0.0, 1.0, 1.0], "from {reference:?}: x = {x}");
            }
            let c = drawn(&resolved, reference, 53.0, 1.0);
            assert!(c[0] > 0.0 && c[1] > 0.0 && c[2] == 0.0, "{c:?}");
        }
    }
}
