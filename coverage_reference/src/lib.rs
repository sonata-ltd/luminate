//! An independent EXACT reference for luminate's per-plane pixel coverage,
//! visibility and composition runs (D71, design v4 §3–§5), for tests only.
//!
//! Written from the design, not from the renderer, and by a different
//! method:
//! - every quantity is an exact rational (`BigRational`) derived from the
//!   declared `f32`/`f64` inputs;
//! - straight boundaries are exact half-planes in each plane's own space,
//!   mapped to the device exactly (a homography keeps lines straight and
//!   convex regions convex where `W > 0`);
//! - corner arcs are never integrated: the footprint is bounded between a
//!   rational INNER polygon (chords through rational points of the ellipse)
//!   and a rational OUTER one (tangents at those points), refined
//!   adaptively where the arc meets the pixel. Without arcs both are the
//!   footprint and every value is exact;
//! - visibility per point (D78): the pixel is cut by every line where two
//!   non-coplanar planes' depths are equal, so each cell has one order;
//!   coplanarity per D110 (proportional supporting planes), ties by
//!   painting order;
//! - the composite per cell by the inclusion–exclusion expansion of the
//!   fold over footprint intersections (every footprint is convex), area
//!   weighted, then ONE quantisation per store (D99 table v1, D85).
//!
//! A byte is returned only when the enclosure decides it; otherwise
//! [`Decision::Undecided`] with the enclosure (never a guess).

#![allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::cast_lossless,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::collapsible_if,
    clippy::cast_possible_wrap,
    clippy::manual_is_multiple_of,
    clippy::unnecessary_to_owned
)]

mod geom;
mod plane;
mod quantise;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

pub use geom::Q;
pub use plane::{NEAR_W, near_w};
pub use quantise::{
    Space, alpha_byte, cap_linear, colour_byte, nearest_255, nearest_linear, quantise, table_v1,
    valid_linear,
};

use geom::{Line, P, q64};
use plane::Prepared;

/// A column-major 4×4 `f32` matrix (`Matrix3d::to_array`'s layout), from a
/// box's layout space to the context's logical space.
pub type Mat = [f32; 16];

/// A clip: the convex region of `rect` under `matrix` (cut at its own near).
#[derive(Debug, Clone)]
pub struct Clip {
    /// The clip's matrix.
    pub matrix: Mat,
    /// `x, y, width, height` in its layout space.
    pub rect: [f32; 4],
}

/// One plane's declared inputs (design v4 §4.2).
#[derive(Debug, Clone)]
pub struct Plane {
    /// The accumulated matrix (footprint and sampling).
    pub matrix: Mat,
    /// The complete effective matrix of the plane-defining ancestor (D110):
    /// depth comes from its `z = 0` plane. Equal to `matrix` for a plane
    /// that defines its own plane.
    pub support: Mat,
    /// `x, y, width, height`; the far corner is `x + width` in `f32`.
    pub bounds: [f32; 4],
    /// `(rx, ry)` for top-left, top-right, bottom-right, bottom-left,
    /// fitted to the box here when they overshoot it (CSS §5.5).
    pub radii: [[f32; 2]; 4],
    /// Clips, intersected.
    pub clips: Vec<Clip>,
}

impl Plane {
    /// A plane with no radii and no clips, its own support.
    #[must_use]
    pub fn new(matrix: Mat, bounds: [f32; 4]) -> Self {
        Self {
            matrix,
            support: matrix,
            bounds,
            radii: [[0.0; 2]; 4],
            clips: Vec::new(),
        }
    }
}

/// How an element combines with what is behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// `S ← s + S(1 − s_a)` where covered.
    Over,
    /// D94/D108's replacement `S ← o·C + (1 − o)·S` where covered, with
    /// `C` the element's sample (`over(picture, filtered)`, exact).
    Replace {
        /// The glass opacity `o`.
        opacity: f64,
    },
}

/// One element of a run.
#[derive(Debug, Clone)]
pub struct Element {
    /// Its geometry.
    pub plane: Plane,
    /// Its one canonical sample at this pixel: premultiplied, in the
    /// backend's space, opacity applied (an exact dyadic).
    pub sample: [f64; 4],
    /// Its operator.
    pub op: Op,
}

/// A composition run into one target (D93).
#[derive(Debug, Clone)]
pub struct Run {
    /// Device pixels per logical unit.
    pub scale: f32,
    /// The elements in painting order.
    pub elements: Vec<Element>,
    /// The destination's value at the pixel (premultiplied, backend space).
    pub destination: [f64; 4],
}

/// What the reference could not evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A declared input is not finite.
    NonFinite,
    /// Radii are negative or NaN (oversized radii are fitted, CSS §5.5).
    Radii,
    /// More planes partly present in one cell than the reference expands
    /// (2^n subsets): an explicit limit of the reference, never silent.
    TooManyPlanes,
}

/// The result of deciding one pixel.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    /// The stored texel, decided exactly.
    Byte([u8; 4]),
    /// The enclosure still straddles a rounding boundary after the levels
    /// allowed (`lo`, `hi` rounded outward to `f64` for display).
    Undecided {
        /// Lower ends.
        lo: [f64; 4],
        /// Upper ends.
        hi: [f64; 4],
        /// Refinement levels used.
        levels: u32,
    },
}

/// The supporting plane `(α, β, γ, δ)` of the `z = 0` plane under `m`:
/// `αX + βY + γZ + δW = 0` (signed 3×3 minors of its x, y, w columns).
#[must_use]
pub fn supporting_plane(m: &Mat) -> Option<[Q; 4]> {
    let mut a = vec![vec![Q::zero(); 3]; 4];
    for (c, col) in [0_usize, 1, 3].into_iter().enumerate() {
        for r in 0..4 {
            a[r][c] = geom::q32(m[col * 4 + r])?;
        }
    }
    let minor = |skip: usize| {
        let rows: Vec<&Vec<Q>> = (0..4).filter(|&r| r != skip).map(|r| &a[r]).collect();
        &rows[0][0] * (&rows[1][1] * &rows[2][2] - &rows[1][2] * &rows[2][1])
            - &rows[0][1] * (&rows[1][0] * &rows[2][2] - &rows[1][2] * &rows[2][0])
            + &rows[0][2] * (&rows[1][0] * &rows[2][1] - &rows[1][1] * &rows[2][0])
    };
    Some([minor(0), -minor(1), minor(2), -minor(3)])
}

/// D110: whether two supporting planes are the same plane (proportional,
/// both non-zero).
#[must_use]
pub fn same_plane(a: &Mat, b: &Mat) -> bool {
    match (supporting_plane(a), supporting_plane(b)) {
        (Some(p), Some(q)) => proportional(&p, &q),
        _ => false,
    }
}

fn proportional(p: &[Q; 4], q: &[Q; 4]) -> bool {
    if p.iter().all(Zero::is_zero) || q.iter().all(Zero::is_zero) {
        return false;
    }
    (0..4).all(|i| (0..4).all(|j| (&p[i] * &q[j] - &p[j] * &q[i]).is_zero()))
}

/// The device-space depth `z/w` of a supporting plane as the line
/// `a·x + b·y + c` (larger is nearer); `None` when `γ = 0` (seen edge on).
fn depth(n: &[Q; 4], scale: &Q) -> Option<Line> {
    if n[2].is_zero() {
        return None;
    }
    // z/w = −(α x/s + β y/s + δ)/γ
    let g = &n[2];
    Some(Line {
        a: -(&n[0] / (scale * g)),
        b: -(&n[1] / (scale * g)),
        c: -(&n[3] / g),
    })
}

/// A closed interval of rationals.
#[derive(Debug, Clone)]
struct Iv {
    lo: Q,
    hi: Q,
}

impl Iv {
    fn zero() -> Self {
        Self {
            lo: Q::zero(),
            hi: Q::zero(),
        }
    }

    fn add_scaled(&mut self, c: &Q, lo: &Q, hi: &Q) {
        if c.is_negative() {
            self.lo += c * hi;
            self.hi += c * lo;
        } else {
            self.lo += c * lo;
            self.hi += c * hi;
        }
    }
}

struct Ready {
    prepared: Prepared,
    depth: Option<Line>,
    normal: Option<[Q; 4]>,
    s: [Q; 4],
    k: Q,
}

fn prepare(run: &Run) -> Result<Vec<Option<Ready>>, Error> {
    let scale = geom::q32(run.scale).ok_or(Error::NonFinite)?;
    run.elements
        .iter()
        .map(|e| {
            let Some(prepared) = Prepared::new(&e.plane, run.scale)? else {
                return Ok(None);
            };
            let normal = supporting_plane(&e.plane.support);
            let depth = normal.as_ref().and_then(|n| depth(n, &scale));
            let sample = e.sample.map(q64);
            if sample.iter().any(Option::is_none) {
                return Err(Error::NonFinite);
            }
            let sample = sample.map(Option::unwrap);
            let (s, k) = match e.op {
                Op::Over => {
                    let k = sample[3].clone();
                    (sample, k)
                }
                Op::Replace { opacity } => {
                    let o = q64(opacity).ok_or(Error::NonFinite)?;
                    (sample.map(|c| c * &o), o)
                }
            };
            Ok(Some(Ready {
                prepared,
                depth,
                normal,
                s,
                k,
            }))
        })
        .collect()
}

fn pixel_square(px: i32, py: i32) -> Vec<P> {
    let i = |v: i32| Q::from_integer(v.into());
    vec![
        (i(px), i(py)),
        (i(px + 1), i(py)),
        (i(px + 1), i(py + 1)),
        (i(px), i(py + 1)),
    ]
}

/// The run's value at the pixel, enclosed, at the current refinement.
fn enclose(ready: &[Option<Ready>], dst: &[Q; 4], px: i32, py: i32) -> Result<[Iv; 4], Error> {
    // Footprint bounds per plane.
    let mut present: Vec<(usize, Vec<P>, Vec<P>)> = Vec::new();
    for (i, r) in ready.iter().enumerate() {
        let Some(r) = r else { continue };
        if r.depth.is_none() {
            continue; // seen edge on: no area
        }
        let (inner, outer) = r.prepared.bounds(px, py);
        if geom::area(&outer).is_positive() {
            present.push((i, inner, outer));
        }
    }
    // Depth cells.
    let mut cells = vec![pixel_square(px, py)];
    for a in 0..present.len() {
        for b in a + 1..present.len() {
            let (ra, rb) = (
                ready[present[a].0].as_ref().expect("present"),
                ready[present[b].0].as_ref().expect("present"),
            );
            if let (Some(na), Some(nb)) = (&ra.normal, &rb.normal) {
                if proportional(na, nb) {
                    continue;
                }
            }
            let (da, db) = (
                ra.depth.as_ref().expect("depth"),
                rb.depth.as_ref().expect("depth"),
            );
            let line = Line {
                a: &da.a - &db.a,
                b: &da.b - &db.b,
                c: &da.c - &db.c,
            };
            if line.a.is_zero() && line.b.is_zero() {
                continue;
            }
            let mut next = Vec::new();
            for cell in cells {
                for side in [line.clone(), line.negated()] {
                    let part = geom::clip(&cell, &side);
                    if geom::area(&part).is_positive() {
                        next.push(part);
                    }
                }
            }
            cells = next;
        }
    }
    let mut total = [Iv::zero(), Iv::zero(), Iv::zero(), Iv::zero()];
    for cell in &cells {
        let centre = geom::centroid(cell);
        // Members in this cell, front to back.
        let mut members: Vec<usize> = (0..present.len())
            .filter(|&m| geom::area(&geom::clip_convex(&present[m].2, cell)).is_positive())
            .collect();
        let key = |m: usize| {
            let r = ready[present[m].0].as_ref().expect("present");
            r.depth.as_ref().expect("depth").eval(&centre)
        };
        members.sort_by(|&x, &y| {
            // nearer (larger depth) first; equal depth only for coplanar
            // planes (the cell is cut by every other crossing): later
            // painting order first.
            key(y).cmp(&key(x)).then(present[y].0.cmp(&present[x].0))
        });
        let n = members.len();
        if n > 12 {
            return Err(Error::TooManyPlanes);
        }
        // Inner/outer intersections over subsets (bit i = members[i]).
        let size = 1_usize << n;
        let mut inner: Vec<Vec<P>> = vec![Vec::new(); size];
        let mut outer: Vec<Vec<P>> = vec![Vec::new(); size];
        let mut bounds: Vec<(Q, Q)> = vec![(Q::zero(), Q::zero()); size];
        inner[0].clone_from(cell);
        outer[0].clone_from(cell);
        bounds[0] = (geom::area(cell), geom::area(cell));
        for mask in 1..size {
            let top = usize::BITS - 1 - mask.leading_zeros();
            let rest = mask & !(1 << top);
            let m = members[top as usize];
            inner[mask] = if inner[rest].is_empty() {
                Vec::new()
            } else {
                geom::clip_convex(&inner[rest], &present[m].1)
            };
            outer[mask] = if outer[rest].is_empty() {
                Vec::new()
            } else {
                geom::clip_convex(&outer[rest], &present[m].2)
            };
            bounds[mask] = (geom::area(&inner[mask]), geom::area(&outer[mask]));
        }
        let rd = |i: usize| ready[present[members[i]].0].as_ref().expect("present");
        let coefficient = |mask: usize| {
            let mut c = Q::one();
            for i in 0..n {
                if mask & (1 << i) != 0 {
                    c = -(c * &rd(i).k);
                }
            }
            c
        };
        for ch in 0..4 {
            let iv = &mut total[ch];
            for m in 0..n {
                let s = &rd(m).s[ch];
                if s.is_zero() {
                    continue;
                }
                for j in 0..(1_usize << m) {
                    let mask = j | (1 << m);
                    let c = coefficient(j) * s;
                    let (lo, hi) = &bounds[mask];
                    iv.add_scaled(&c, lo, hi);
                }
            }
            if !dst[ch].is_zero() {
                for mask in 0..size {
                    let c = coefficient(mask) * &dst[ch];
                    let (lo, hi) = &bounds[mask];
                    iv.add_scaled(&c, lo, hi);
                }
            }
        }
    }
    Ok(total)
}

fn decide(space: Space, v: &[Iv; 4]) -> Option<[u8; 4]> {
    let (a_lo, a_hi) = (alpha_byte(&v[3].lo), alpha_byte(&v[3].hi));
    if a_lo != a_hi {
        return None;
    }
    let mut out = [0, 0, 0, a_lo];
    for ch in 0..3 {
        let (lo, hi) = (
            colour_byte(space, &v[ch].lo, a_lo),
            colour_byte(space, &v[ch].hi, a_lo),
        );
        if lo != hi {
            return None;
        }
        out[ch] = lo;
    }
    Some(out)
}

fn to_f64(q: &Q) -> f64 {
    q.to_f64().unwrap_or(f64::NAN)
}

/// Decides the stored texel of `run` at device pixel `(px, py)`: refines
/// the arcs near the pixel up to `max_levels` times.
///
/// # Errors
/// [`Error`] for inputs the reference does not evaluate.
pub fn pixel(
    run: &Run,
    space: Space,
    px: i32,
    py: i32,
    max_levels: u32,
) -> Result<Decision, Error> {
    let mut ready = prepare(run)?;
    let dst = run.destination.map(q64);
    if dst.iter().any(Option::is_none) {
        return Err(Error::NonFinite);
    }
    let dst = dst.map(Option::unwrap);
    let mut level = 0;
    loop {
        let v = enclose(&ready, &dst, px, py)?;
        if let Some(bytes) = decide(space, &v) {
            return Ok(Decision::Byte(bytes));
        }
        let mut refined = false;
        for r in ready.iter_mut().flatten() {
            refined |= r.prepared.refine(px, py);
        }
        if level >= max_levels || !refined {
            return Ok(Decision::Undecided {
                lo: std::array::from_fn(|c| to_f64(&v[c].lo)),
                hi: std::array::from_fn(|c| to_f64(&v[c].hi)),
                levels: level,
            });
        }
        level += 1;
    }
}

/// The run's exact value at a pixel whose elements have no arcs near it
/// (`None` when an arc keeps it from being exact at level 0).
///
/// # Errors
/// [`Error`] for inputs the reference does not evaluate.
pub fn exact_value(run: &Run, px: i32, py: i32) -> Result<Option<[Q; 4]>, Error> {
    let ready = prepare(run)?;
    let dst = run.destination.map(q64);
    if dst.iter().any(Option::is_none) {
        return Err(Error::NonFinite);
    }
    let v = enclose(&ready, &dst.map(Option::unwrap), px, py)?;
    Ok(v.iter().all(|iv| iv.lo == iv.hi).then(|| v.map(|iv| iv.lo)))
}

/// One plane's covered area of a device pixel, enclosed after `levels`
/// refinements: `(lo, hi)`, equal when no arc is near.
///
/// # Errors
/// [`Error`] for inputs the reference does not evaluate.
pub fn coverage(plane: &Plane, scale: f32, px: i32, py: i32, levels: u32) -> Result<(Q, Q), Error> {
    let Some(mut prepared) = Prepared::new(plane, scale)? else {
        return Ok((Q::zero(), Q::zero()));
    };
    for _ in 0..levels {
        if !prepared.refine(px, py) {
            break;
        }
    }
    let (inner, outer) = prepared.bounds(px, py);
    Ok((geom::area(&inner), geom::area(&outer)))
}

/// D78 hit test: of the planes whose exact footprint contains the device
/// point, the nearest by its supporting plane; ties (D110 coplanar) by
/// painting order, the last painted first.
///
/// # Errors
/// [`Error`] for inputs the reference does not evaluate.
pub fn front_most(planes: &[Plane], scale: f32, x: f64, y: f64) -> Result<Option<usize>, Error> {
    let s = geom::q32(scale).ok_or(Error::NonFinite)?;
    let d = (
        q64(x).ok_or(Error::NonFinite)?,
        q64(y).ok_or(Error::NonFinite)?,
    );
    let mut best: Option<(usize, Q)> = None;
    for (i, plane) in planes.iter().enumerate() {
        let Some(prepared) = Prepared::new(plane, scale)? else {
            continue;
        };
        let Some(line) = supporting_plane(&plane.support).and_then(|n| depth(&n, &s)) else {
            continue;
        };
        if !prepared.contains(&d) {
            continue;
        }
        let z = line.eval(&d);
        if best.as_ref().is_none_or(|(_, bz)| z >= *bz) {
            best = Some((i, z));
        }
    }
    Ok(best.map(|(i, _)| i))
}

/// Exact conversion of a finite `f64` to the reference's rational.
#[must_use]
pub fn rational(x: f64) -> Option<BigRational> {
    q64(x)
}

#[cfg(test)]
mod tests;
