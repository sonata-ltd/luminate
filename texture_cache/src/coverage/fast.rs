//! The certified `f64` tier (D82, review round FLAT): every quantity is an
//! `f64` ENCLOSURE of the exact value, so a byte decided here is the exact
//! byte; a pixel whose enclosure straddles a quantiser threshold is handed
//! to the exact evaluator (`run::evaluate_pixel`), never rounded here.
//!
//! - [`F`]: an outward-rounded `f64` interval.
//! - [`decide`]: D99/D85 quantisation of an enclosure, certified (exact
//!   comparisons against the dyadic linear thresholds; inflated products
//!   against the encoded ones).
//! - [`area_in_pixel`]: the area of (polygon ∩ pixel) for a polygon whose
//!   `f64` vertices are each within a stated distance of the exact ones,
//!   with a rigorous bound (see its docs for the argument).
//! - [`Shape`]: a footprint's `f64` outline (its exact device polygon,
//!   rounded once) and its corner arcs as a chord/tangent sandwich, refined
//!   adaptively near the pixel.

use super::run::Space;
use super::table;

/// The unit roundoff, `2^-53`.
const U: f64 = f64::EPSILON / 2.0;

/// A closed interval known to contain an exact value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct F {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
}

impl F {
    pub(crate) const ZERO: Self = Self { lo: 0.0, hi: 0.0 };
    pub(crate) const ONE: Self = Self { lo: 1.0, hi: 1.0 };

    /// An exact `f64`.
    pub(crate) fn point(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    /// `n / d` for exact normal `f64`s: one correctly rounded division, a
    /// point when the fused residual `q·d − n` is zero, else widened by one
    /// step each way.
    pub(crate) fn ratio(n: f64, d: f64) -> Self {
        let q = n / d;
        if q.is_finite() && q.mul_add(d, -n) == 0.0 {
            return Self::point(q);
        }
        Self {
            lo: q.next_down(),
            hi: q.next_up(),
        }
    }

    /// An enclosure of an exact rational.
    pub(crate) fn from_q(q: &super::Q) -> Option<Self> {
        use num_traits::ToPrimitive;
        let v = q.to_f64()?;
        if !v.is_finite() {
            return None;
        }
        if super::q64(v).as_ref() == Some(q) {
            return Some(Self::point(v));
        }
        // `to_f64` is within one step of the exact value; two steps are
        // certainly enough whatever its rounding.
        Some(Self {
            lo: v.next_down().next_down(),
            hi: v.next_up().next_up(),
        })
    }

    pub(crate) fn add(self, o: Self) -> Self {
        Self {
            lo: down(self.lo + o.lo, self.lo, o.lo),
            hi: up(self.hi + o.hi, self.hi, o.hi),
        }
    }

    pub(crate) fn sub(self, o: Self) -> Self {
        Self {
            lo: down(self.lo - o.hi, self.lo, -o.hi),
            hi: up(self.hi - o.lo, self.hi, -o.lo),
        }
    }

    pub(crate) fn mul(self, o: Self) -> Self {
        // An exact zero factor gives an exact zero (an area times a zero
        // coefficient must not widen into a threshold).
        if self == Self::ZERO || o == Self::ZERO {
            return Self::ZERO;
        }
        let p = [
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        ];
        let lo = p.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exact = self.lo == self.hi && o.lo == o.hi && product_exact(self.lo, o.lo);
        if exact {
            return Self { lo, hi };
        }
        Self {
            lo: lo.next_down(),
            hi: hi.next_up(),
        }
    }

    pub(crate) fn is_finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }
}

/// `x·y` is exact in `f64` (checked with the two-product identity).
fn product_exact(x: f64, y: f64) -> bool {
    let p = x * y;
    p.is_finite() && x.mul_add(y, -p) == 0.0
}

/// The rounded sum `s = fl(a + b)` stepped down unless it is exact.
fn down(s: f64, a: f64, b: f64) -> f64 {
    if two_sum_exact(s, a, b) {
        s
    } else {
        s.next_down()
    }
}

fn up(s: f64, a: f64, b: f64) -> f64 {
    if two_sum_exact(s, a, b) {
        s
    } else {
        s.next_up()
    }
}

/// Knuth's `TwoSum`: the rounding error of `s = fl(a + b)` is zero.
fn two_sum_exact(s: f64, a: f64, b: f64) -> bool {
    if !s.is_finite() {
        return false;
    }
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    err == 0.0
}

/// D99's alpha and encoded rule `⌊255·v + ½⌋` (v clamped to `[0, 1]`) of
/// the EXACT `f64` value `v`, or `None` when `f64` cannot certify it.
fn nearest_255(v: f64) -> Option<u8> {
    if v.is_nan() {
        return None;
    }
    if v <= 0.0 {
        return Some(0);
    }
    if v >= 1.0 {
        return Some(255);
    }
    // Byte k ⇔ 2k − 1 ≤ 510·v < 2k + 1 (ties up). `p` is within half a
    // step of 510·v, so [p⁻, p⁺] encloses it.
    let p = v * 510.0;
    // A candidate only: it is verified against the enclosure below.
    let k = f64::midpoint(p, 1.0).floor();
    let (lo, hi) = (p.next_down(), p.next_up());
    let exact = product_exact(v, 510.0);
    let (lo, hi) = if exact { (p, p) } else { (lo, hi) };
    if lo >= 2.0 * k - 1.0 && hi < 2.0 * k + 1.0 {
        u8::try_from(k as i64).ok()
    } else {
        None
    }
}

/// D99's linear rule of the exact `f64` value `v`: the count of midpoints
/// `≤ v·2^24` (exact: a power-of-two scaling and integer comparisons).
fn nearest_linear(v: f64) -> Option<u8> {
    if v.is_nan() {
        return None;
    }
    let x = v.clamp(0.0, 1.0) * 16_777_216.0;
    let count = table::MIDPOINT[..255].partition_point(|&m| f64::from(m) <= x);
    u8::try_from(count).ok()
}

fn stored(space: Space, v: f64, alpha: u8) -> Option<u8> {
    Some(match space {
        Space::Linear => iced_animate::premultiplied::srgb_store(nearest_linear(v)?, alpha),
        Space::Encoded => nearest_255(v)?.min(alpha),
    })
}

/// The stored texel of a value known only by enclosures: `Some` exactly
/// when every value in the enclosures stores the same bytes (the
/// quantiser is monotone, so both ends decide it), which is then the
/// exact value's texel.
pub(crate) fn decide(space: Space, v: &[F; 4]) -> Option<[u8; 4]> {
    let a = nearest_255(v[3].lo)?;
    if nearest_255(v[3].hi)? != a {
        return None;
    }
    let mut out = [0, 0, 0, a];
    for c in 0..3 {
        let lo = stored(space, v[c].lo, a)?;
        if stored(space, v[c].hi, a)? != lo {
            return None;
        }
        out[c] = lo;
    }
    Some(out)
}

/// The certified area of `polygon ∩ [px, px+1]×[py, py+1]`, as `(lo, hi)`.
///
/// `pts[i]` is within Euclidean distance `err[i]` of vertex `i` of the
/// exact (simple) polygon `P`. The argument, each part an inequality on
/// the integral of the winding number over the pixel `S`:
/// 1. moving every vertex linearly from exact to computed, a point's
///    winding changes only when an edge passes it; edge `i` stays inside
///    the `e`-neighbourhood of its computed segment (`e` the larger of its
///    end errors) and passes a point at most twice (a quadratic in the
///    motion), so the change is at most `Σ 2·area(N_e(seg) ∩ S) ≤
///    Σ 2·(2e·min(len + 2e, √2(1 + 2e)) + πe²)` over edges near `S`;
/// 2. rebasing to the pixel (`x − px`) rounds once: folded into `err`;
/// 3. clipping by the pixel's sides decides inside/outside EXACTLY (`f64`
///    comparisons with 0 and 1); a created vertex lies exactly on the side
///    and its other coordinate is within `η = 4u(|a| + |b| + |r|)` of the
///    exact intersection of the computed edge, moving at most two edges'
///    worth of area in `S`: `≤ 6η + 8η²`;
/// 4. the shoelace sum of `m` terms on coordinates in `[0, 1]`: within
///    `(m + 4)·2u·Σ(|x_i·y_j| + |x_j·y_i|)` of exact, halved.
pub(crate) fn area_in_pixel(pts: &[(f64, f64)], err: &[f64], px: i32, py: i32) -> Option<F> {
    let n = pts.len();
    if n < 3 || err.len() != n {
        return None;
    }
    let (ox, oy) = (f64::from(px), f64::from(py));
    let mut local = Vec::with_capacity(n);
    let mut e = Vec::with_capacity(n);
    for (&(x, y), &er) in pts.iter().zip(err) {
        let (lx, ly) = (x - ox, y - oy);
        if !(lx.is_finite() && ly.is_finite() && er.is_finite()) {
            return None;
        }
        local.push((lx, ly));
        e.push(er + U * (lx.abs() + ly.abs()));
    }
    let mut bound = 0.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        let ee = e[i].max(e[j]);
        let (a, b) = (local[i], local[j]);
        if a.0.max(b.0) + ee < 0.0
            || a.0.min(b.0) - ee > 1.0
            || a.1.max(b.1) + ee < 0.0
            || a.1.min(b.1) - ee > 1.0
        {
            continue;
        }
        let len = (b.0 - a.0).hypot(b.1 - a.1) * (1.0 + 4.0 * U);
        let span = (len + 2.0 * ee).min(std::f64::consts::SQRT_2 * (1.0 + 2.0 * ee));
        bound += 2.0 * (2.0 * ee * span + 4.0 * ee * ee);
    }
    let mut created = 0.0_f64;
    let mut poly = local;
    for (axis, side, keep_ge) in [
        (0, 0.0, true),
        (0, 1.0, false),
        (1, 0.0, true),
        (1, 1.0, false),
    ] {
        poly = clip_axis(&poly, axis, side, keep_ge, &mut created);
        if poly.is_empty() {
            break;
        }
    }
    let m = poly.len();
    let mut s = 0.0_f64;
    let mut sabs = 0.0_f64;
    for i in 0..m {
        let (p, q) = (poly[i], poly[(i + 1) % m]);
        let (l, r) = (p.0 * q.1, q.0 * p.1);
        s += l - r;
        sabs += l.abs() + r.abs();
    }
    let shoelace = (m as f64 + 4.0) * 2.0 * U * sabs;
    let area = s.abs() / 2.0;
    let b = (bound + created + shoelace / 2.0) * (1.0 + 64.0 * U) + f64::MIN_POSITIVE;
    if !(area.is_finite() && b.is_finite()) {
        return None;
    }
    Some(F {
        lo: (area - b).max(0.0),
        hi: (area + b).min(1.0),
    })
}

/// One Sutherland–Hodgman pass against the axis line `coord(axis) = side`,
/// keeping `≥` (or `≤`) — decisions exact; created vertices' errors added
/// to `created` as area (see `area_in_pixel`, step 3).
fn clip_axis(
    poly: &[(f64, f64)],
    axis: usize,
    side: f64,
    keep_ge: bool,
    created: &mut f64,
) -> Vec<(f64, f64)> {
    let n = poly.len();
    let c = |p: (f64, f64)| if axis == 0 { p.0 } else { p.1 };
    let o = |p: (f64, f64)| if axis == 0 { p.1 } else { p.0 };
    let inside = |v: f64| if keep_ge { v >= side } else { v <= side };
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (ca, cb) = (c(a), c(b));
        if inside(ca) {
            out.push(a);
        }
        if (ca < side && cb > side) || (ca > side && cb < side) {
            let t = (side - ca) / (cb - ca);
            let (oa, ob) = (o(a), o(b));
            let r = oa + (ob - oa) * t;
            let eta = 4.0 * U * (oa.abs() + ob.abs() + r.abs());
            *created += 6.0 * eta + 8.0 * eta * eta;
            out.push(if axis == 0 { (side, r) } else { (r, side) });
        }
    }
    out
}

/// One corner arc's `f64` data: `P(t) = centre + (sx·rx·(1−t²)/(1+t²),
/// sy·ry·2t/(1+t²))` in plane space.
#[derive(Debug, Clone)]
pub(crate) struct ArcF {
    pub(crate) centre: (f64, f64),
    /// Bound on `|centre − exact centre|` per coordinate.
    pub(crate) centre_err: f64,
    pub(crate) radii: (f64, f64),
    pub(crate) signs: (f64, f64),
    /// Index into `Footprint::arcs` (for the certified `misses` test).
    pub(crate) index: usize,
}

/// A box corner of the plane and its arc, if rounded.
#[derive(Debug, Clone)]
pub(crate) struct CornerF {
    /// The box corner (exact `f32` coordinates).
    pub(crate) point: (f64, f64),
    pub(crate) arc: Option<ArcF>,
}

/// A footprint's `f64` data for the certified tier.
#[derive(Debug, Clone)]
pub(crate) struct Shape {
    /// The exact device polygon `box ∩ near ∩ clips`, rounded once.
    pub(crate) outline: Vec<(f64, f64)>,
    pub(crate) outline_err: Vec<f64>,
    /// The device rows `(X, Y, W)` over `(u, v, 1)`, EXACTLY the exact
    /// homography's (`None` when they are not representable).
    pub(crate) rows: Option<[[f64; 3]; 3]>,
    /// TL, TR, BR, BL.
    pub(crate) corners: [CornerF; 4],
    /// The device orientation of the outline (TL, TR, BR, BL): the sign
    /// of the homography's determinant (`W > 0` on the footprint).
    pub(crate) orientation: f64,
}

/// The deepest `t` halving of an arc refinement.
const MAX_DEPTH: u32 = 48;

/// A device point and its error bound (Euclidean).
type DPt = ((f64, f64), f64);

/// Maps a plane point known within `e` (per coordinate) through exact
/// rows: `None` when `W` is not certainly positive (or the bound is
/// useless). `|X/W − X*/W*| ≤ (e_X + |x|·e_W)/(W − e_W) + u|x|`.
fn map(rows: &[[f64; 3]; 3], u: f64, v: f64, e: f64) -> Option<DPt> {
    let r = rows;
    let comp = |k: usize| {
        let val = r[k][0] * u + r[k][1] * v + r[k][2];
        let mag = (r[k][0] * u).abs() + (r[k][1] * v).abs() + r[k][2].abs();
        let err = 4.0 * U * mag + (r[k][0].abs() + r[k][1].abs()) * e * (1.0 + 4.0 * U);
        (val, err)
    };
    let (xw, ex) = comp(0);
    let (yw, ey) = comp(1);
    let (w, ew) = comp(2);
    if !(w > 0.0 && ew < w / 4.0) {
        return None;
    }
    let (x, y) = (xw / w, yw / w);
    let wl = (w - ew) * (1.0 - 4.0 * U);
    let dx = (ex + x.abs() * ew) / wl + U * x.abs();
    let dy = (ey + y.abs() * ew) / wl + U * y.abs();
    let d = (dx + dy) * (1.0 + 16.0 * U);
    (x.is_finite() && y.is_finite() && d.is_finite()).then_some(((x, y), d))
}

impl ArcF {
    /// `P(t)` and its error per coordinate (the unit point is within `6u`
    /// per coordinate: a square, a sum and a division on values ≤ 1).
    fn point(&self, t: f64) -> ((f64, f64), f64) {
        let t2 = t * t;
        let d = 1.0 + t2;
        let (ec, es) = ((1.0 - t2) / d, (2.0 * t) / d);
        let u = self.centre.0 + self.signs.0 * self.radii.0 * ec;
        let v = self.centre.1 + self.signs.1 * self.radii.1 * es;
        let r = self.radii.0.max(self.radii.1);
        let e = 8.0 * U * r + U * (u.abs() + v.abs()) + self.centre_err;
        ((u, v), e)
    }

    /// The tangents' intersection over `[ta, tb]`, `(e_a + e_b)/(1 + e_a·e_b)`
    /// on the unit circle (within `48u` per coordinate), and its error.
    fn tangent(&self, ta: f64, tb: f64) -> ((f64, f64), f64) {
        let unit = |t: f64| {
            let t2 = t * t;
            let d = 1.0 + t2;
            ((1.0 - t2) / d, (2.0 * t) / d)
        };
        let (a, b) = (unit(ta), unit(tb));
        let den = 1.0 + a.0 * b.0 + a.1 * b.1;
        let (tx, ty) = ((a.0 + b.0) / den, (a.1 + b.1) / den);
        let u = self.centre.0 + self.signs.0 * self.radii.0 * tx;
        let v = self.centre.1 + self.signs.1 * self.radii.1 * ty;
        let r = self.radii.0.max(self.radii.1);
        let e = 52.0 * U * r + U * (u.abs() + v.abs()) + self.centre_err;
        ((u, v), e)
    }
}

/// `σ·cross(b − a, p − a)` and a bound on its distance from the value at
/// the exact vertices (`|a − a*| ≤ e_a`, `|b − b*| ≤ e_b`, `p` exact):
/// `|B|·e_a + |P|·(e_a + e_b) + (e_a + e_b)·e_a`, plus `6u` of the terms
/// for the `f64` evaluation.
fn side(a: &DPt, b: &DPt, p: (f64, f64), sigma: f64) -> (f64, f64) {
    let (bx, by) = (b.0.0 - a.0.0, b.0.1 - a.0.1);
    let (qx, qy) = (p.0 - a.0.0, p.1 - a.0.1);
    let (l, r) = (bx * qy, by * qx);
    let c = sigma * (l - r);
    let (ea, eb) = (a.1, b.1);
    let e = bx.hypot(by) * ea + qx.hypot(qy) * (ea + eb) + (ea + eb) * ea;
    let e = (e + 6.0 * U * (l.abs() + r.abs())) * (1.0 + 16.0 * U);
    (c, e)
}

fn square(px: f64, py: f64) -> [(f64, f64); 4] {
    [
        (px, py),
        (px + 1.0, py),
        (px + 1.0, py + 1.0),
        (px, py + 1.0),
    ]
}

/// Whether the closed convex polygon (orientation `σ`) certainly contains
/// the pixel: its four corners are inside every edge.
fn contains_square(poly: &[DPt], sigma: f64, px: f64, py: f64) -> bool {
    let n = poly.len();
    n >= 3
        && square(px, py).iter().all(|&p| {
            (0..n).all(|i| {
                let (c, e) = side(&poly[i], &poly[(i + 1) % n], p, sigma);
                c - e >= 0.0
            })
        })
}

/// Whether the convex polygon certainly misses the open pixel: a
/// separating line, either a pixel side or one of the polygon's edges.
fn misses_square(poly: &[DPt], sigma: f64, px: f64, py: f64) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let all = |f: &dyn Fn(&DPt) -> bool| poly.iter().all(f);
    if all(&|p| p.0.0 + p.1 <= px)
        || all(&|p| p.0.0 - p.1 >= px + 1.0)
        || all(&|p| p.0.1 + p.1 <= py)
        || all(&|p| p.0.1 - p.1 >= py + 1.0)
    {
        return true;
    }
    (0..n).any(|i| {
        square(px, py).iter().all(|&p| {
            let (c, e) = side(&poly[i], &poly[(i + 1) % n], p, sigma);
            c + e <= 0.0
        })
    })
}

/// Whether the device triangle of three points certainly misses the pixel.
fn misses(points: &[DPt], px: f64, py: f64) -> bool {
    let e = points.iter().map(|p| p.1).fold(0.0, f64::max) + 1e-9;
    let xs = points.iter().map(|p| p.0.0);
    let ys = points.iter().map(|p| p.0.1);
    let (x0, x1) = xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
        (a.min(v), b.max(v))
    });
    let (y0, y1) = ys.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
        (a.min(v), b.max(v))
    });
    x1 + e < px || x0 - e > px + 1.0 || y1 + e < py || y0 - e > py + 1.0
}

fn triangle_area(p: &[DPt; 3]) -> f64 {
    let (a, b, c) = (p[0].0, p[1].0, p[2].0);
    ((b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)).abs() / 2.0
}

/// Inner (chords) and outer (tangents) polylines of one arc, in increasing
/// `t`, both starting at `P(0)` and ending at `P(1)`.
struct Sandwich {
    inner: Vec<DPt>,
    outer: Vec<DPt>,
}

#[allow(clippy::too_many_arguments)]
fn refine(
    arc: &ArcF,
    rows: &[[f64; 3]; 3],
    (ta, pa): (f64, DPt),
    (tb, pb): (f64, DPt),
    depth: u32,
    tol: f64,
    px: f64,
    py: f64,
    out: &mut Sandwich,
) -> Option<()> {
    let (tp, te) = arc.tangent(ta, tb);
    let t = map(rows, tp.0, tp.1, te)?;
    let cap = [pa, t, pb];
    if misses(&cap, px, py) {
        out.inner.push(pb);
        out.outer.push(pb);
        return Some(());
    }
    if depth >= MAX_DEPTH || triangle_area(&cap) <= tol {
        out.inner.push(pb);
        out.outer.push(t);
        out.outer.push(pb);
        return Some(());
    }
    let tm = f64::midpoint(ta, tb);
    let (mp, me) = arc.point(tm);
    let pm = map(rows, mp.0, mp.1, me)?;
    refine(arc, rows, (ta, pa), (tm, pm), depth + 1, tol, px, py, out)?;
    refine(arc, rows, (tm, pm), (tb, pb), depth + 1, tol, px, py, out)
}

impl Shape {
    /// The enclosure of the rounded box's area in pixel `(px, py)` when
    /// `reaching[k]` says which corners' squares may meet it (the others
    /// certainly miss it, so their box corner stands in for the arc), at
    /// sandwich tolerance `tol` (device px² per cap). `None`: a `W` not
    /// certainly positive, or no representable rows.
    pub(crate) fn rounded_area(
        &self,
        reaching: [bool; 4],
        px: i32,
        py: i32,
        tol: f64,
    ) -> Option<F> {
        let rows = self.rows.as_ref()?;
        let (fx, fy) = (f64::from(px), f64::from(py));
        let mut inner: Vec<DPt> = Vec::new();
        let mut outer: Vec<DPt> = Vec::new();
        for (k, corner) in self.corners.iter().enumerate() {
            if let (Some(arc), true) = (&corner.arc, reaching[k]) {
                {
                    let (p0, e0) = arc.point(0.0);
                    let (p1, e1) = arc.point(1.0);
                    let a = map(rows, p0.0, p0.1, e0)?;
                    let b = map(rows, p1.0, p1.1, e1)?;
                    let mut s = Sandwich {
                        inner: vec![a],
                        outer: vec![a],
                    };
                    refine(arc, rows, (0.0, a), (1.0, b), 0, tol, fx, fy, &mut s)?;
                    // TL and BR run t = 0 → 1 along the outline (TL, TR,
                    // BR, BL); TR and BL the other way.
                    if k % 2 == 1 {
                        s.inner.reverse();
                        s.outer.reverse();
                    }
                    inner.extend(s.inner);
                    outer.extend(s.outer);
                }
            } else {
                {
                    let p = map(rows, corner.point.0, corner.point.1, 0.0)?;
                    inner.push(p);
                    outer.push(p);
                }
            }
        }
        // Exact answers first: the pixel inside the inner polygon (⊆ the
        // region within the pixel) is covered exactly; outside the outer
        // one (⊇ it there), not at all. An enclosure could never decide a
        // whole or empty pixel whose value sits on a threshold.
        if contains_square(&inner, self.orientation, fx, fy) {
            return Some(F::ONE);
        }
        if misses_square(&outer, self.orientation, fx, fy) {
            return Some(F::ZERO);
        }
        let split = |v: Vec<DPt>| -> (Vec<(f64, f64)>, Vec<f64>) { v.into_iter().unzip() };
        let (ip, ie) = split(inner);
        let (op, oe) = split(outer);
        let lo = area_in_pixel(&ip, &ie, px, py)?;
        let hi = area_in_pixel(&op, &oe, px, py)?;
        Some(F {
            lo: lo.lo,
            hi: hi.hi.max(lo.lo),
        })
    }

    /// The enclosure of the outline's area in pixel `(px, py)`.
    pub(crate) fn straight_area(&self, px: i32, py: i32) -> Option<F> {
        area_in_pixel(&self.outline, &self.outline_err, px, py)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coverage::Q;

    #[test]
    fn the_f64_quantiser_is_the_exact_one_wherever_it_decides() {
        // Every threshold, just below, at and just above (D99 ties up).
        let mut decided = 0;
        let mut check = |v: f64| {
            let q = Q::from_float(v).unwrap();
            if let Some(k) = nearest_255(v) {
                assert_eq!(k, table::nearest_255(&q), "255 at {v:e}");
                decided += 1;
            }
            assert_eq!(
                nearest_linear(v),
                Some(table::nearest_linear(&q)),
                "linear at {v:e}"
            );
        };
        for k in 0..256_u32 {
            let t = (2.0 * f64::from(k) - 1.0) / 510.0;
            for v in [t, t.next_down(), t.next_up(), t - 1e-12, t + 1e-12] {
                check(v);
            }
        }
        for &m in &table::MIDPOINT[..255] {
            let t = f64::from(m) / 16_777_216.0;
            for v in [t, t.next_down(), t.next_up()] {
                check(v);
            }
        }
        assert!(decided > 1000, "{decided}");
    }

    #[test]
    fn a_threshold_exactly_representable_ties_up_or_defers() {
        // 1/510 is not an f64, so the tie is never certified at f64 level;
        // the values next to it decide or defer, never round wrongly.
        let t: f64 = 1.0 / 510.0;
        for v in [t, t.next_down(), t.next_up()] {
            if let Some(k) = nearest_255(v) {
                assert_eq!(k, table::nearest_255(&Q::from_float(v).unwrap()));
            }
        }
    }

    #[test]
    fn interval_arithmetic_encloses_the_exact_results() {
        let mut x = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1_u64 << 53) as f64 * 4.0 - 2.0
        };
        for _ in 0..2000 {
            let (a, b) = (next(), next());
            let (qa, qb) = (Q::from_float(a).unwrap(), Q::from_float(b).unwrap());
            let (fa, fb) = (F::point(a), F::point(b));
            for (r, exact) in [
                (fa.add(fb), &qa + &qb),
                (fa.sub(fb), &qa - &qb),
                (fa.mul(fb), &qa * &qb),
            ] {
                assert!(Q::from_float(r.lo).unwrap() <= exact);
                assert!(Q::from_float(r.hi).unwrap() >= exact);
            }
            let d = b.abs() + 0.5;
            let r = F::ratio(a, d);
            let exact = &qa / Q::from_float(d).unwrap();
            assert!(Q::from_float(r.lo).unwrap() <= exact && Q::from_float(r.hi).unwrap() >= exact);
        }
    }
}
