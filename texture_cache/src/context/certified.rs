//! Finish pass (A1, A2): a 3D context's pixels from D71-CORE's exact
//! geometry, valued by a certified `f64` tier and decided exactly when that
//! tier cannot (`coverage::run::evaluate_pixel`). Dense arrangements use
//! the fixed stratified coverage rule in `coverage::sampled`.
//!
//! **Geometry.** Each plane is a `coverage::geometry::Footprint`: its exact
//! box, near line and clips as exact device half-planes, and its rounded
//! corners as the exact conics (D79), no chords. Depth is the exact
//! supporting plane `Π` (D110) carried into device pixels; planes of one `Π`
//! tie and go by painting order.
//!
//! **The certified tier (D82).** A pixel is cut by every boundary that
//! crosses it: footprint lines, and for a corner arc that reaches the pixel,
//! chords (whose half-planes hold only points of the footprint) and tangents
//! (whose half-planes hold the whole footprint), at sample parameters
//! refined near the pixel; then by the exact lines where two planes of
//! different `Π` are at equal depth (the depth cells, design §5.1). Every
//! cell of that arrangement has one membership and one order: a plane is in
//! it (inside all its lines and chords), out of it (outside a line or a
//! tangent), or undecided between its chords and tangents (then both
//! outcomes are enclosed). The analytic walk bounds joint areas of up to
//! three distinct partial curves.
//!
//! **Why the enclosure holds.**
//! - Every line is known in `f64` with a bound `δ` on its value over the
//!   pixel square `S` (pixel coordinates, `[0, 1]²`), from the exact
//!   rational line. It is then rounded to fixed point (`2^-36`, the bound
//!   grows by the rounding). A point of `S` whose side differs between the
//!   exact and the rounded line lies in the strip `|f| ≤ δ` of the rounded
//!   line (normalised `max(|a|, |b|) = 1`), whose area in `S` is at most
//!   `2δ·√2`. So a cell's exact area differs from its rounded cell's by at
//!   most the sum of its lines' strips.
//! - The rounded cells are clipped EXACTLY (vertices as `i128` homogeneous
//!   intersections of two lines: every inside/outside decision is exact),
//!   and their areas taken from those vertices rounded once to `f64`
//!   (`fast::area_in_pixel`'s bound).
//! - A cell's membership and order follow from the signs that define it, so
//!   no point is ever classified by a rounded test. A rounded cell found
//!   empty bounds its exact cell's area by its strips; its value is at most
//!   one per channel (premultiplied values over a premultiplied
//!   destination), which is added to the upper end.
//! - Values fold back to front in outward-rounded intervals (`fast::F`); an
//!   undecided plane takes the hull of "in" and "out" (the value is linear
//!   in its cover). The byte is decided by `fast::decide` only when every
//!   value in the enclosure stores the same bytes.

#![allow(
    clippy::many_single_char_names, // lines and points: a, b, c, x, y
    clippy::cast_possible_truncation, // fixed-point coefficients, checked
    clippy::similar_names,
    clippy::too_many_lines,         // one pixel's procedure, read top to bottom
    clippy::unnecessary_wraps       // `arc_lines` keeps `?` at its call
)]

use std::collections::HashMap;

use num_traits::{ToPrimitive, Zero};

use crate::coverage::Q;
use crate::coverage::fast::{self, F};
use crate::coverage::geometry::{Class, DLine, Footprint};
#[cfg(feature = "tiny-skia")]
use crate::coverage::run::Space;

/// The unit roundoff, `2^-53`.
const U: f64 = f64::EPSILON / 2.0;

/// Fixed-point scale of the clipped lines: `2^36`.
const SCALE: f64 = (1_u64 << 36) as f64;

/// The deepest halving of a corner arc's parameter near a pixel.
const MAX_DEPTH: u32 = 40;

/// The cap tolerances (device px² per cap) tried in turn before the exact
/// evaluator decides the pixel.
/// (Finer than ~1e-9 gains nothing: each crossing line's fixed-point strip
/// is ~1e-10 px².)
pub(crate) const TOLERANCES: [f64; 2] = [1e-7, 1e-9];

/// An exact device line `a·x + b·y + c ≥ 0` held in `f64`, with bounds on
/// each coefficient's distance from the exact line scaled by the same
/// positive factor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wide {
    a: f64,
    b: f64,
    c: f64,
    ea: f64,
    eb: f64,
    ec: f64,
}

/// `v` rounded to `f64` (`to_f64` is within one step), and its error.
fn to_f64(v: &Q) -> Option<(f64, f64)> {
    let f = v.to_f64()?;
    f.is_finite()
        .then_some((f, 2.0 * U * f.abs() + f64::MIN_POSITIVE))
}

impl Wide {
    /// An exact line, scaled by a power of two so that its larger direction
    /// coefficient is near one, then rounded.
    pub(crate) fn of(line: &DLine) -> Option<Self> {
        let big = line.a.abs().max(line.b.abs());
        let big = if big.is_zero() { line.c.abs() } else { big };
        if big.is_zero() {
            return None;
        }
        let shift =
            i64::try_from(big.numer().bits()).ok()? - i64::try_from(big.denom().bits()).ok()?;
        let k = if shift >= 0 {
            Q::new(1.into(), crate::coverage::backend::BigInt::from(1) << shift)
        } else {
            Q::from_integer(crate::coverage::backend::BigInt::from(1) << (-shift))
        };
        let (a, ea) = to_f64(&(&line.a * &k))?;
        let (b, eb) = to_f64(&(&line.b * &k))?;
        let (c, ec) = to_f64(&(&line.c * &k))?;
        Some(Self {
            a,
            b,
            c,
            ea,
            eb,
            ec,
        })
    }

    /// The `f64` coefficients `(a, b, c)` (finish pass GPUK: the GPU's
    /// interior tests, which hold only where a line is far from the pixel,
    /// see `gpu_plan.rs`).
    pub(crate) fn coefficients(&self) -> [f64; 3] {
        [self.a, self.b, self.c]
    }

    /// The line in the coordinates of pixel `(px, py)`, with its bound.
    fn at(&self, px: i32, py: i32) -> Pixel {
        let (x, y) = (f64::from(px), f64::from(py));
        let (ax, by) = (self.a * x, self.b * y);
        let c = self.c + ax + by;
        let mag = self.c.abs() + ax.abs() + by.abs();
        let err = self.ea * (x.abs() + 1.0) + self.eb * (y.abs() + 1.0) + self.ec + 4.0 * U * mag;
        Pixel {
            a: self.a,
            b: self.b,
            c,
            err: err * (1.0 + 8.0 * U) + f64::MIN_POSITIVE,
        }
    }
}

/// A line in pixel coordinates and a bound on its value's error over `S`.
#[derive(Debug, Clone, Copy)]
struct Pixel {
    a: f64,
    b: f64,
    c: f64,
    err: f64,
}

/// Where a line lies against the pixel square.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    /// The exact half-plane holds all of `S`.
    In,
    /// It misses the closed `S`.
    Out,
    /// It may cross `S`.
    Cross,
}

impl Pixel {
    fn side(&self) -> Side {
        let values = [
            self.c,
            self.a + self.c,
            self.b + self.c,
            self.a + self.b + self.c,
        ];
        let r = 2.0 * U * (self.a.abs() + self.b.abs() + self.c.abs());
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min) - self.err - r;
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max) + self.err + r;
        if !(lo.is_finite() && hi.is_finite()) {
            Side::Cross
        } else if lo >= 0.0 {
            Side::In
        } else if hi < 0.0 {
            Side::Out
        } else {
            Side::Cross
        }
    }

    /// The fixed-point line and the area bound of its strip in `S`; `None`
    /// when it cannot be represented (the exact evaluator decides).
    fn fixed(&self) -> Option<([i64; 3], f64)> {
        let m = self.a.abs().max(self.b.abs());
        if m == 0.0 || !m.is_finite() {
            return None;
        }
        let (a, b, c) = (self.a / m, self.b / m, self.c / m);
        if c.abs() > 8.0 || !self.err.is_finite() {
            return None;
        }
        let round = |v: f64| (v * SCALE).round();
        let line = [round(a) as i64, round(b) as i64, round(c) as i64];
        // `err/m` (a positive scaling), the divisions' roundings, then half
        // a fixed-point step per coefficient (|x|, |y| ≤ 1).
        let delta =
            self.err / m * (1.0 + 4.0 * U) + 2.0 * U * (a.abs() + b.abs() + c.abs()) + 1.5 / SCALE;
        let grad = (line[0].unsigned_abs().max(line[1].unsigned_abs())) as f64 / SCALE;
        if grad < 0.5 {
            return None;
        }
        let strip = 2.0 * delta / grad * std::f64::consts::SQRT_2 * (1.0 + 1e-9);
        Some((line, strip))
    }
}

/// A homogeneous point `(X, Y, W)`, `W > 0`.
type Vertex = [i128; 3];

/// Where two fixed lines meet; `None` when parallel.
fn meet(l: [i64; 3], m: [i64; 3]) -> Option<Vertex> {
    let [a, b, c] = l.map(i128::from);
    let [d, e, f] = m.map(i128::from);
    let w = a * e - b * d;
    if w == 0 {
        return None;
    }
    let (x, y) = (b * f - c * e, c * d - a * f);
    Some(if w < 0 { [-x, -y, -w] } else { [x, y, w] })
}

fn value(l: [i64; 3], v: Vertex) -> i128 {
    i128::from(l[0]) * v[0] + i128::from(l[1]) * v[1] + i128::from(l[2]) * v[2]
}

/// A convex polygon as its edges' lines, in order: vertex `i` is where
/// edges `i − 1` and `i` meet.
type Poly = Vec<[i64; 3]>;

fn square() -> Poly {
    let s = SCALE as i64;
    vec![[0, s, 0], [-s, 0, s], [0, -s, s], [s, 0, 0]]
}

fn vertices(poly: &Poly) -> Option<Vec<Vertex>> {
    let n = poly.len();
    (0..n)
        .map(|i| meet(poly[(i + n - 1) % n], poly[i]))
        .collect()
}

/// `poly` cut to `l ≥ 0`, exactly: `Ok(None)` when nothing of area is left;
/// `Err` on a degenerate polygon (the exact evaluator decides).
fn clip(poly: &Poly, l: [i64; 3]) -> Result<Option<Poly>, ()> {
    let n = poly.len();
    let verts = vertices(poly).ok_or(())?;
    let vals: Vec<i128> = verts.iter().map(|v| value(l, *v)).collect();
    if vals.iter().all(|v| *v >= 0) {
        return Ok(Some(poly.clone()));
    }
    if vals.iter().all(|v| *v <= 0) {
        return Ok(None);
    }
    let exit = (0..n)
        .find(|&i| vals[i] > 0 && vals[(i + 1) % n] <= 0)
        .ok_or(())?;
    let entry = (0..n)
        .find(|&j| vals[j] <= 0 && vals[(j + 1) % n] > 0)
        .ok_or(())?;
    let mut out = Vec::with_capacity(n + 1);
    let mut k = entry;
    loop {
        out.push(poly[k]);
        if k == exit {
            break;
        }
        k = (k + 1) % n;
    }
    out.push(l);
    Ok((out.len() >= 3).then_some(out))
}

/// The certified area of a polygon from [`clip`].
fn area(poly: &Poly) -> Option<F> {
    let verts = vertices(poly)?;
    // Each coordinate: two conversions and a division, on values ≤ ~1.
    let pts: Vec<(f64, f64)> = verts
        .iter()
        .map(|v| (v[0] as f64 / v[2] as f64, v[1] as f64 / v[2] as f64))
        .collect();
    let err: Vec<f64> = pts
        .iter()
        .map(|p| 8.0 * U * (1.0 + p.0.abs() + p.1.abs()))
        .collect();
    fast::area_in_pixel(&pts, &err, 0, 0)
}

/// One plane of the context as the certified tier reads it.
#[derive(Debug, Clone)]
pub(crate) struct Element {
    /// Its plane, in the planes given.
    pub(crate) plane: usize,
    pub(crate) footprint: Footprint,
    /// Its tie class: elements of one class have exactly the same `Π`
    /// (or none at all: pieces in drawing order).
    pub(crate) class: usize,
    /// Its painting-order block (A4): compared before depth.
    pub(crate) block: u32,
    /// Original semantic painting rank, shared by synthetic group roles.
    pub(crate) painting: usize,
    /// `footprint.lines` held in `f64`.
    lines: Vec<Wide>,
    /// The adjugate (device → plane) in `f64`, its errors, and the sign of
    /// the determinant.
    adj: [[f64; 3]; 3],
    adj_err: [[f64; 3]; 3],
    sign: f64,
    /// The device rows, rounded (used only to choose where to refine).
    rows: [[f64; 3]; 3],
}

impl Element {
    pub(crate) fn new(plane: usize, footprint: Footprint, class: usize) -> Option<Self> {
        let lines = footprint
            .lines
            .iter()
            .map(Wide::of)
            .collect::<Option<Vec<_>>>()?;
        let mut adj = [[0.0; 3]; 3];
        let mut adj_err = [[0.0; 3]; 3];
        let mut rows = [[0.0; 3]; 3];
        for j in 0..3 {
            for k in 0..3 {
                (adj[j][k], adj_err[j][k]) = to_f64(&footprint.h.adj[j][k])?;
                rows[j][k] = to_f64(&footprint.h.rows[j][k])?.0;
            }
        }
        Some(Self {
            plane,
            class,
            block: 0,
            painting: plane,
            lines,
            adj,
            adj_err,
            sign: f64::from(footprint.h.det_sign),
            rows,
            footprint,
        })
    }

    /// The device line of the plane-space half-plane `l·(u, v, 1) ≥ 0`
    /// (`el`: bounds on its coefficients' errors), valid where `W > 0`.
    fn device(&self, l: [f64; 3], el: [f64; 3]) -> Wide {
        let mut out = [0.0; 3];
        let mut err = [0.0; 3];
        for k in 0..3 {
            let (mut v, mut mag, mut e) = (0.0, 0.0, 0.0);
            for j in 0..3 {
                let t = l[j] * self.adj[j][k];
                v += t;
                mag += t.abs();
                e += l[j].abs() * self.adj_err[j][k]
                    + el[j] * (self.adj[j][k].abs() + self.adj_err[j][k]);
            }
            out[k] = self.sign * v;
            err[k] = (e + 4.0 * U * mag) * (1.0 + 8.0 * U) + f64::MIN_POSITIVE;
        }
        Wide {
            a: out[0],
            b: out[1],
            c: out[2],
            ea: err[0],
            eb: err[1],
            ec: err[2],
        }
    }

    /// The footprint's straight lines (box, near, clips), held in `f64`.
    pub(crate) fn lines(&self) -> &[Wide] {
        &self.lines
    }

    /// `W` of the plane point `(u, v)`, roughly.
    pub(crate) fn rough_w(&self, u: f64, v: f64) -> f64 {
        let r = &self.rows;
        r[2][0] * u + r[2][1] * v + r[2][2]
    }

    /// Finish pass GPUK: `arc` as chords for the GPU's interior test, each
    /// with its cap in plane space (the triangle of the chord's ends and
    /// the meeting point of their tangents, which holds the arc between
    /// them). The parameter is halved while a cap's device height is over
    /// `sagitta` pixels (at most 16 times; a cap seen partly behind the
    /// eye is refined only where it may reach positive `W`).
    pub(crate) fn chords(&self, arc: &fast::ArcF, sagitta: f64) -> Vec<Chord> {
        let (sx, sy) = arc.signs;
        let (rx, ry) = arc.radii;
        let (cu, cv) = arc.centre;
        let plane = |p: (f64, f64)| (cu + sx * rx * p.0, cv + sy * ry * p.1);
        let cap = |ta: f64, tb: f64| {
            let (a, b) = (unit(ta), unit(tb));
            let den = 1.0 + a.0 * b.0 + a.1 * b.1;
            [
                plane(a),
                plane(((a.0 + b.0) / den, (a.1 + b.1) / den)),
                plane(b),
            ]
        };
        // In unit-circle coordinates W = c + x·cos + y·sin. The tangent
        // intersection of parameters s,t is ((1−st)/(1+st), (s+t)/(1+st)).
        // Taking s=t gives the endpoint. Build the exact W polynomial only
        // if a cap cannot project.
        let eye = std::cell::LazyCell::new(|| {
            let exact = &self.footprint.arcs[arc.index];
            let [u, v, w] = &self.footprint.h.rows[2];
            let c = u * &exact.centre.0 + v * &exact.centre.1 + w;
            let x = u * &exact.radii.0 * Q::from_integer(exact.signs.0.into());
            let y = v * &exact.radii.1 * Q::from_integer(exact.signs.1.into());
            [&c + &x, y, c - x]
        });
        let hidden = |ta: f64, tb: f64| {
            let [k, l, m] = &*eye;
            let a = Q::from_float(ta).expect("finite arc parameter");
            let b = Q::from_float(tb).expect("finite arc parameter");
            let behind = |s: &Q, t: &Q| k + l * (s + t) + m * s * t <= Q::zero();
            behind(&a, &a) && behind(&a, &b) && behind(&b, &b)
        };
        let mut out = Vec::new();
        let mut stack = vec![(0.0_f64, 1.0_f64, 0_u32)];
        while let Some((ta, tb, depth)) = stack.pop() {
            let points = cap(ta, tb);
            let mapped: Option<Vec<(f64, f64)>> =
                points.iter().map(|p| self.rough(p.0, p.1)).collect();
            // W is affine over the cap triangle. Replacing its subchords
            // by one chord changes the polygon only inside this cap.
            let behind_eye = mapped.is_none() && hidden(ta, tb);
            let height = mapped.map_or(f64::INFINITY, |m| {
                let (p, t, q) = (m[0], m[1], m[2]);
                let base = (q.0 - p.0).hypot(q.1 - p.1);
                let twice = ((q.0 - p.0) * (t.1 - p.1) - (t.0 - p.0) * (q.1 - p.1)).abs();
                if base > 0.0 { twice / base } else { 0.0 }
            });
            // (NaN: refine.)
            let small = matches!(
                height.partial_cmp(&sagitta),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            );
            if depth < 16 && !small && !behind_eye {
                let mid = f64::midpoint(ta, tb);
                // Depth first, in increasing parameter order.
                stack.push((mid, tb, depth + 1));
                stack.push((ta, mid, depth + 1));
                continue;
            }
            out.push(Chord {
                line: self.chord_line(arc, ta, tb),
                cap: points,
            });
        }
        out
    }

    /// The chord of `arc` over `[ta, tb]` as an inward device line (see
    /// [`arc_lines`]: `n·(U, V) ≤ 1 + a·b` in the circle's coordinates).
    fn chord_line(&self, arc: &fast::ArcF, ta: f64, tb: f64) -> Wide {
        let (sx, sy) = arc.signs;
        let (rx, ry) = arc.radii;
        let (cu, cv) = arc.centre;
        let ce = arc.centre_err;
        let (a, b) = (unit(ta), unit(tb));
        let (n0, n1) = (a.0 + b.0, a.1 + b.1);
        let rhs = 1.0 + a.0 * b.0 + a.1 * b.1;
        let l = [
            -n0 * sx * ry,
            -n1 * sy * rx,
            n0 * sx * ry * cu + n1 * sy * rx * cv + rx * ry * rhs,
        ];
        let en = 2.0 * UNIT_ERR + 2.0 * U;
        let er = 5.0 * UNIT_ERR + 4.0 * U;
        let el = [
            en * ry + U * l[0].abs(),
            en * rx + U * l[1].abs(),
            (en + 8.0 * U) * (ry * cu.abs() + rx * cv.abs())
                + (er + 8.0 * U) * rx * ry * 2.0
                + 2.0 * (rx + ry) * ce * (1.0 + en),
        ];
        self.device(l, el.map(|e| e * 1.0001))
    }

    /// The device polygon of the plane-space polygon `points` where `W` is
    /// at least `w_min` (`> 0`), roughly (for marking pixels with a margin).
    pub(crate) fn device_polygon(&self, points: &[(f64, f64)], w_min: f64) -> Vec<(f64, f64)> {
        let n = points.len();
        let w = |p: (f64, f64)| self.rough_w(p.0, p.1) - w_min;
        let mut cut = Vec::with_capacity(n + 1);
        for i in 0..n {
            let (p, q) = (points[i], points[(i + 1) % n]);
            let (fp, fq) = (w(p), w(q));
            if fp >= 0.0 {
                cut.push(p);
            }
            if (fp >= 0.0) != (fq >= 0.0) {
                let t = fp / (fp - fq);
                cut.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
            }
        }
        cut.iter().filter_map(|p| self.rough(p.0, p.1)).collect()
    }

    /// A plane point in device pixels, roughly (only to choose where to
    /// refine); `None` behind the eye.
    fn rough(&self, u: f64, v: f64) -> Option<(f64, f64)> {
        let r = &self.rows;
        let w = r[2][0] * u + r[2][1] * v + r[2][2];
        let x = (r[0][0] * u + r[0][1] * v + r[0][2]) / w;
        let y = (r[1][0] * u + r[1][1] * v + r[1][2]) / w;
        (w > 0.0 && x.is_finite() && y.is_finite()).then_some((x, y))
    }
}

/// The unit circle at the rational parameter `t`: `((1 − t²), 2t)/(1 + t²)`,
/// each within `6u`.
fn unit(t: f64) -> (f64, f64) {
    let t2 = t * t;
    let d = 1.0 + t2;
    ((1.0 - t2) / d, (2.0 * t) / d)
}

/// The error of [`unit`]'s coordinates.
const UNIT_ERR: f64 = 6.0 * U;

/// What a cut of the arrangement is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A straight boundary: the footprint is inside it.
    Straight,
    /// A chord (arc lines are not cuts: see [`Arcs`]).
    Inner,
    /// A tangent.
    Outer,
    /// `d_i − d_j ≥ 0`: element `i` is in front of `j`.
    Pair(usize, usize),
}

#[derive(Debug, Clone, Copy)]
struct Cut {
    line: [i64; 3],
    strip: f64,
    /// The element (a position in the pixel's present list), or for a
    /// pair, unused.
    element: usize,
    kind: Kind,
}

/// An element's reaching arcs in one pixel: its chords (inside all of them
/// and its straight lines lies only footprint) and tangents (the footprint
/// lies inside all of them), those crossing the pixel as fixed lines with
/// their strips. A cell is never cut by them: the footprint's area in a cell
/// is bracketed by clipping the cell to each set (no branching, so a
/// finely refined arc costs lines, not cells).
#[derive(Debug, Clone, Default)]
struct Arcs {
    inner: Vec<([i64; 3], f64)>,
    outer: Vec<([i64; 3], f64)>,
    /// Some chord holds none of the pixel: the inner set is empty in it.
    inner_empty: bool,
}

/// One present element of a pixel.
struct Present {
    element: usize,
    straight: std::ops::Range<usize>,
    /// Its arcs, when some reach the pixel and some chord or tangent
    /// crosses it.
    arcs: Option<Arcs>,
}

/// The most elements of one cell whose arcs are bracketed together (their
/// joint areas, `2^n` of them); more, and the exact evaluator decides the
/// pixel (not a cap: an exact fallback, D82).
const MAX_ARC_PARTIAL: usize = crate::coverage::sampled::MAX_ANALYTIC_CURVES;

/// A context's elements, ready to value pixels.
#[derive(Debug, Clone)]
pub(crate) struct Context {
    pub(crate) elements: Vec<Element>,
    /// `d_i − d_j` for elements `i < j` of different classes (both with a
    /// supporting plane), in `f64`.
    pairs: HashMap<(usize, usize), Option<Wide>>,
}

/// The order of an element pair at a point of a cell: `Some(true)` when the
/// first is in front.
type Order = Option<bool>;

impl Context {
    #[cfg(feature = "wgpu")]
    pub(crate) fn cloned_heap_bytes(&self) -> usize {
        // This table is cloned immediately after construction, before any
        // removals. At most twice the reported capacity covers all buckets,
        // plus the trailing control group and alignment.
        let buckets = 2 * self.pairs.capacity();
        let table = if buckets == 0 {
            0
        } else {
            buckets * (size_of::<((usize, usize), Option<Wide>)>() + 1) + 64
        };
        self.elements.capacity() * size_of::<Element>()
            + table
            + self
                .elements
                .iter()
                .map(|e| e.lines.capacity() * size_of::<Wide>() + e.footprint.cloned_heap_bytes())
                .sum::<usize>()
    }

    pub(crate) fn new(elements: Vec<Element>) -> Self {
        let mut pairs = HashMap::new();
        let one = Q::from_integer(1.into());
        for i in 0..elements.len() {
            for j in i + 1..elements.len() {
                let (a, b) = (&elements[i], &elements[j]);
                if a.block != b.block {
                    continue;
                }
                if a.class == b.class
                    && a.footprint.nested_order.is_empty()
                    && b.footprint.nested_order.is_empty()
                {
                    continue;
                }
                let (Some(sa), Some(sb)) = a.footprint.order_supports(&b.footprint) else {
                    continue;
                };
                if crate::coverage::coplanar::same_plane(sa, sb) {
                    continue;
                }
                let [ax0, ay0, ax1, ay1] = a.footprint.bbox;
                let [bx0, by0, bx1, by1] = b.footprint.bbox;
                if ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0 {
                    continue;
                }
                let line = sa.difference(sb, &one).and_then(|l| Wide::of(&l));
                let _ = pairs.insert((i, j), line);
            }
        }
        Self { elements, pairs }
    }

    /// The certified byte of pixel `(px, py)` (CPU encoded store, over
    /// transparent), at arc tolerance `tol`; `samples(i)` is element `i`'s
    /// sample there (premultiplied, `0..=1`, enclosed). `None`: not decided
    /// here (the exact evaluator decides).
    #[cfg(feature = "tiny-skia")]
    pub(crate) fn pixel(
        &self,
        px: i32,
        py: i32,
        samples: &dyn Fn(usize) -> [F; 4],
        tol: f64,
    ) -> Option<[u8; 4]> {
        let regions = self.regions(px, py, tol)?;
        let mut total = [F::ZERO; 4];
        for (area, members) in &regions.list {
            let mut s = [F::ZERO; 4];
            for &e in members.iter().rev() {
                let x = samples(e);
                let keep = F::ONE.sub(x[3]);
                s = std::array::from_fn(|c| x[c].add(keep.mul(s[c])));
            }
            for c in 0..4 {
                total[c] = total[c].add(area.mul(s[c]));
            }
        }
        for t in &mut total {
            *t = t.add(regions.slack);
        }
        if !total.iter().all(|v| v.is_finite()) {
            return None;
        }
        fast::decide(Space::Encoded, &total)
    }

    fn sampled_regions(&self, px: i32, py: i32, check_cuts: bool) -> Option<Regions> {
        use crate::coverage::{partition::Visible, sampled};
        let visible: Vec<_> = self
            .elements
            .iter()
            .map(|e| Visible {
                footprint: &e.footprint,
                block: e.block,
                painting: Some(e.painting),
            })
            .collect();
        if check_cuts && !sampled::dense_cuts(&visible, px, py) {
            // The conservative tier counted tangent lines. Exact clipping
            // can discard them without walking through redundant cuts.
            return None;
        }
        let list = sampled::regions(&visible, px, py)
            .into_iter()
            .map(|(members, count)| {
                (
                    F::point(f64::from(count) / f64::from(sampled::SAMPLES)),
                    members,
                )
            })
            .collect();
        Some(Regions {
            list,
            slack: F::ZERO,
        })
    }

    /// The pixel `(px, py)` cut into regions of one covering set and one
    /// order, independent of any sample (finish pass GPUK: what the GPU
    /// folds): each region's area enclosed, its elements (indices into
    /// `elements`) front to back; `slack` encloses the area of cells found
    /// empty after rounding (`[0, Σ strips]`, valued at most one per
    /// channel). Dense arrangements return exact sample counts divided by
    /// the fixed number of strata. `None` defers to the exact partition.
    pub(crate) fn regions(&self, px: i32, py: i32, tol: f64) -> Option<Regions> {
        use crate::coverage::sampled;
        if sampled::dense(self.elements.iter().map(|e| &e.footprint), px, py) {
            return self.sampled_regions(px, py, false);
        }
        let mut present: Vec<Present> = Vec::new();
        let mut cuts: Vec<Cut> = Vec::new();
        for (index, element) in self.elements.iter().enumerate() {
            let footprint = &element.footprint;
            let class = footprint.classify(px, py);
            if class == Class::Outside {
                continue;
            }
            if footprint.support.as_ref().is_some_and(|s| s.n[2].is_zero()) {
                continue;
            }
            let at = present.len();
            let mut own = Vec::new();
            let mut arcs = Arcs::default();
            if class == Class::Edge {
                let mut absent = false;
                for line in &element.lines {
                    let line = line.at(px, py);
                    match line.side() {
                        Side::In => {}
                        Side::Out => absent = true,
                        Side::Cross => {
                            let (line, strip) = line.fixed()?;
                            own.push(Cut {
                                line,
                                strip,
                                element: at,
                                kind: Kind::Straight,
                            });
                        }
                    }
                }
                for corner in &footprint.shape.corners {
                    let Some(arc) = &corner.arc else { continue };
                    if footprint.arcs[arc.index].misses(px, py) {
                        continue;
                    }
                    for (line, kind) in arc_lines(element, arc, px, py, tol)? {
                        let line = line.at(px, py);
                        match (line.side(), kind) {
                            (Side::In, _) => {}
                            (Side::Out, Kind::Outer) => absent = true,
                            (Side::Out, _) => arcs.inner_empty = true,
                            (Side::Cross, Kind::Outer) => arcs.outer.push(line.fixed()?),
                            (Side::Cross, _) => arcs.inner.push(line.fixed()?),
                        }
                    }
                }
                if absent {
                    continue;
                }
            }
            let first = cuts.len();
            cuts.extend(own);
            if cuts.len() > sampled::MAX_CUTS {
                return self.sampled_regions(px, py, true);
            }
            let bracketed = arcs.inner_empty || !arcs.inner.is_empty() || !arcs.outer.is_empty();
            present.push(Present {
                element: index,
                straight: first..cuts.len(),
                arcs: bracketed.then_some(arcs),
            });
        }
        if present.is_empty() {
            // The whole pixel, no element: the destination alone.
            return Some(Regions {
                list: vec![(F::ONE, Vec::new())],
                slack: F::ZERO,
            });
        }
        // The pairs' constant orders, and their cuts where they cross.
        let n = present.len();
        let mut fixed_wins = vec![0; n];
        let first_pair = cuts.len();
        let mut constant: Vec<Vec<Order>> = vec![vec![None; n]; n];
        for i in 0..n {
            for j in i + 1..n {
                let (ei, ej) = (present[i].element, present[j].element);
                let front = match self.pairs.get(&(ei, ej)) {
                    None => {
                        let (a, b) = (&self.elements[ei], &self.elements[ej]);
                        (a.block, a.painting) > (b.block, b.painting)
                    }
                    Some(line) => {
                        let line = (*line)?.at(px, py);
                        match line.side() {
                            Side::In => true,
                            Side::Out => false,
                            Side::Cross => {
                                let (line, strip) = line.fixed()?;
                                cuts.push(Cut {
                                    line,
                                    strip,
                                    element: 0,
                                    kind: Kind::Pair(i, j),
                                });
                                if cuts.len() > sampled::MAX_CUTS {
                                    return self.sampled_regions(px, py, true);
                                }
                                continue;
                            }
                        }
                    }
                };
                fixed_wins[if front { i } else { j }] += 1;
                constant[i][j] = Some(front);
            }
        }
        let walk = Walk {
            fixed_wins: &fixed_wins,
            first_pair,
            present: &present,
            cuts: &cuts,
            constant: &constant,
        };
        let mut out = Regions::default();
        let mut signs = vec![0_i8; cuts.len()];
        walk.walk(0, &square(), &mut signs, 0.0, &mut out)?;
        for (area, members) in &mut out.list {
            if !area.is_finite() {
                return None;
            }
            for m in members.iter_mut() {
                *m = present[*m].element;
            }
        }
        out.slack.is_finite().then_some(out)
    }

    /// `d_i − d_j` (`i < j`, elements of one block and different supporting
    /// planes whose boxes meet): `i` is in front where it is `≥ 0`.
    pub(crate) fn pair(&self, i: usize, j: usize) -> Option<Wide> {
        self.pairs.get(&(i, j)).copied().flatten()
    }

    /// Whether `i < j` have a pair entry at all (one block, different
    /// supporting planes, meeting boxes), and so are ordered by depth.
    pub(crate) fn has_pair(&self, i: usize, j: usize) -> bool {
        self.pairs.contains_key(&(i, j))
    }

    /// The prepared depth pairs, each with its optional representable line.
    pub(crate) fn depth_pairs(
        &self,
    ) -> impl ExactSizeIterator<Item = (usize, usize, Option<Wide>)> + '_ {
        self.pairs.iter().map(|(&(i, j), &line)| (i, j, line))
    }
}

/// A pixel's regions (see [`Context::regions`]).
#[derive(Debug, Clone)]
pub(crate) struct Regions {
    /// Each region's area and its elements, front to back.
    pub(crate) list: Vec<(F, Vec<usize>)>,
    pub(crate) slack: F,
}

impl Default for Regions {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            slack: F::ZERO,
        }
    }
}

/// The chords and tangents of `arc` for pixel `(px, py)`, as device lines:
/// its parameter halved wherever a cap may meet the pixel and is larger
/// than `tol`.
fn arc_lines(
    element: &Element,
    arc: &fast::ArcF,
    px: i32,
    py: i32,
    tol: f64,
) -> Option<Vec<(Wide, Kind)>> {
    let (sx, sy) = arc.signs;
    let (rx, ry) = arc.radii;
    let (cu, cv) = arc.centre;
    let ce = arc.centre_err;
    let point = |t: f64| {
        let (c, s) = unit(t);
        element.rough(cu + sx * rx * c, cv + sy * ry * s)
    };
    let (fx, fy) = (f64::from(px), f64::from(py));
    // Parameters, refined depth first: intervals `[last, end]` in
    // increasing order (the stack holds the ends still to reach).
    let mut ts = vec![0.0];
    let mut stack = vec![(1.0_f64, 0_u32)];
    let mut last = 0.0;
    while let Some((end, depth)) = stack.pop() {
        let (ta, tb) = (last, end);
        let refine = depth < MAX_DEPTH && {
            let (a, b) = (unit(ta), unit(tb));
            let den = 1.0 + a.0 * b.0 + a.1 * b.1;
            let tangent = ((a.0 + b.0) / den, (a.1 + b.1) / den);
            match (
                point(ta),
                point(tb),
                element.rough(cu + sx * rx * tangent.0, cv + sy * ry * tangent.1),
            ) {
                (Some(p), Some(q), Some(t)) => {
                    let xs = [p.0, q.0, t.0];
                    let ys = [p.1, q.1, t.1];
                    let (x0, x1) = (
                        xs.iter().copied().fold(f64::INFINITY, f64::min),
                        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    );
                    let (y0, y1) = (
                        ys.iter().copied().fold(f64::INFINITY, f64::min),
                        ys.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    );
                    let meets = x1 + 1e-6 >= fx
                        && x0 - 1e-6 <= fx + 1.0
                        && y1 + 1e-6 >= fy
                        && y0 - 1e-6 <= fy + 1.0;
                    let cap = ((q.0 - p.0) * (t.1 - p.1) - (t.0 - p.0) * (q.1 - p.1)).abs() / 2.0;
                    meets && cap > tol
                }
                // This corner square reaches the pixel. A cap crossing the
                // eye can project an unbounded visible branch. Use the
                // exact clipped conic for this pixel.
                _ => return None,
            }
        };
        if refine {
            let mid = f64::midpoint(ta, tb);
            stack.push((end, depth + 1));
            stack.push((mid, depth + 1));
        } else {
            ts.push(end);
            last = end;
        }
    }
    let mut out = Vec::with_capacity(2 * ts.len());
    let mag = ry * cu.abs() + rx * cv.abs() + rx * ry;
    // Tangents at the inner parameters (at 0 and 1 they are box sides).
    for &t in &ts[1..ts.len() - 1] {
        let (c, s) = unit(t);
        let l = [
            -c * sx * ry,
            -s * sy * rx,
            c * sx * ry * cu + s * sy * rx * cv + rx * ry,
        ];
        let el = [
            UNIT_ERR * ry + U * l[0].abs(),
            UNIT_ERR * rx + U * l[1].abs(),
            (UNIT_ERR + 4.0 * U) * mag + (rx + ry) * ce * (1.0 + UNIT_ERR),
        ];
        out.push((element.device(l, el.map(|e| e * 1.0001)), Kind::Outer));
    }
    // Chords between consecutive parameters.
    for pair in ts.windows(2) {
        out.push((element.chord_line(arc, pair[0], pair[1]), Kind::Inner));
    }
    Some(out)
}

/// One chord of a corner arc for the GPU (see [`Element::chords`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Chord {
    /// Inward: the footprint side, as a device line.
    pub(crate) line: Wide,
    /// The cap: the chord's ends and their tangents' meeting point, in
    /// plane space.
    pub(crate) cap: [(f64, f64); 3],
}

/// The depth-first walk over the arrangement of one pixel's cuts.
struct Walk<'a> {
    fixed_wins: &'a [usize],
    first_pair: usize,
    present: &'a [Present],
    cuts: &'a [Cut],
    constant: &'a [Vec<Order>],
}

impl Walk<'_> {
    /// Whether present element `i` is certainly outside the cell `signs`
    /// defines (so far).
    fn absent(&self, signs: &[i8], i: usize) -> bool {
        signs[self.present[i].straight.clone()].contains(&-1)
    }

    fn walk(
        &self,
        k: usize,
        poly: &Poly,
        signs: &mut Vec<i8>,
        bound: f64,
        total: &mut Regions,
    ) -> Option<()> {
        if k == self.cuts.len() {
            return self.leaf(signs, poly, bound, total);
        }
        let cut = self.cuts[k];
        let skip = match cut.kind {
            Kind::Pair(i, j) => self.absent(signs, i) || self.absent(signs, j),
            _ => self.absent(signs, cut.element),
        };
        if skip {
            signs[k] = 0;
            return self.walk(k + 1, poly, signs, bound, total);
        }
        let bound = bound + cut.strip;
        for side in [1_i8, -1] {
            let line = cut.line.map(|v| v * i64::from(side));
            match clip(poly, line).ok()? {
                None => {
                    // Its exact cell has at most `bound` of area, valued
                    // at most one per channel.
                    total.slack = total.slack.add(F { lo: 0.0, hi: bound });
                }
                Some(next) => {
                    signs[k] = side;
                    self.walk(k + 1, &next, signs, bound, total)?;
                }
            }
        }
        signs[k] = 0;
        Some(())
    }

    /// Adds a cell's regions to `total`: the cell `poly` (its exact cell's
    /// area within `bound` of it), one region per subset of the elements
    /// whose arcs cross it (Möbius inversion of their bracketed joint
    /// areas), each with its members front to back.
    fn leaf(&self, signs: &[i8], poly: &Poly, bound: f64, total: &mut Regions) -> Option<()> {
        let n = self.present.len();
        let member: Vec<bool> = (0..n).map(|i| !self.absent(signs, i)).collect();
        // Fixed pairs contribute the same wins to every face unless one
        // member drops out. Recount only those losses and the crossing pairs.
        let mut wins = self.fixed_wins.to_vec();
        for (absent, _) in member.iter().enumerate().filter(|(_, inside)| !**inside) {
            for (other, _) in member.iter().enumerate().filter(|(_, inside)| **inside) {
                let (i, j) = (absent.min(other), absent.max(other));
                if self.constant[i][j] == Some(i == other) {
                    wins[other] -= 1;
                }
            }
        }
        for (cut, &sign) in self.cuts[self.first_pair..]
            .iter()
            .zip(&signs[self.first_pair..])
        {
            if let Kind::Pair(i, j) = cut.kind
                && member[i]
                && member[j]
            {
                wins[if sign > 0 { i } else { j }] += 1;
            }
        }
        let mut order: Vec<usize> = (0..n).filter(|&i| member[i]).collect();
        order.sort_by(|&i, &j| wins[j].cmp(&wins[i]).then(j.cmp(&i)));
        let partial: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| self.present[i].arcs.is_some())
            .collect();
        if partial.len() > MAX_ARC_PARTIAL {
            return None;
        }
        let whole = bound == 0.0 && *poly == square();
        let measure = |p: Option<&Poly>, b: f64, upper: bool| -> Option<F> {
            if whole && b == 0.0 {
                return Some(F::ONE);
            }
            let a = match p {
                Some(p) => area(p)?,
                None => F::ZERO,
            };
            Some(if upper {
                F {
                    lo: 0.0,
                    hi: (a.hi + b).min(1.0),
                }
            } else {
                F {
                    lo: (a.lo - b).max(0.0),
                    hi: 0.0,
                }
            })
        };
        let k = partial.len();
        let size = 1_usize << k;
        // The joint areas: `inter[mask]` encloses area(cell ∩ ⋂ footprints).
        let mut inter: Vec<F> = Vec::with_capacity(size);
        for mask in 0..size {
            let mut sets: [(Option<Poly>, f64); 2] =
                [(Some(poly.clone()), bound), (Some(poly.clone()), bound)];
            for (b, &i) in partial.iter().enumerate() {
                if mask & (1 << b) == 0 {
                    continue;
                }
                let arcs = self.present[i].arcs.as_ref()?;
                if arcs.inner_empty {
                    sets[0].0 = None;
                }
                for (set, lines) in sets.iter_mut().zip([&arcs.inner, &arcs.outer]) {
                    for &(line, strip) in lines {
                        set.1 += strip;
                        if let Some(p) = &set.0 {
                            set.0 = clip(p, line).ok()?;
                        }
                    }
                }
            }
            let lo = measure(sets[0].0.as_ref(), sets[0].1, false)?;
            let hi = measure(sets[1].0.as_ref(), sets[1].1, true)?;
            inter.push(F {
                lo: lo.lo,
                hi: hi.hi.max(lo.lo),
            });
        }
        for t in 0..size {
            // Möbius: the region covered by exactly `t` of them.
            let rest = !t & (size - 1);
            let mut region = F::ZERO;
            let mut sub = rest;
            loop {
                let a = inter[t | sub];
                region = if sub.count_ones().is_multiple_of(2) {
                    region.add(a)
                } else {
                    region.sub(a)
                };
                if sub == 0 {
                    break;
                }
                sub = (sub - 1) & rest;
            }
            let region = F {
                lo: region.lo.max(0.0),
                hi: region.hi.min(1.0),
            };
            if region.hi < region.lo {
                return None;
            }
            let members: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&i| {
                    partial
                        .iter()
                        .position(|&p| p == i)
                        .is_none_or(|b| t & (1 << b) != 0)
                })
                .collect();
            total.list.push((region, members));
        }
        Some(())
    }
}
