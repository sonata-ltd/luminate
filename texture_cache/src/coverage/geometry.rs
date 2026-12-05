//! Exact canonical geometry from the declared inputs (design v4 §4.2, D97):
//! each plane's homography, its straight boundaries as exact DEVICE-space
//! half-planes (box edges and the near line through the adjugate, clip
//! edges), its corner arcs, and a certified `f64` pixel classifier.

use num_traits::{One, ToPrimitive, Zero};

use super::coplanar::{SupportPlane, supporting_plane};
use super::{Q, q32, q64};

/// `NEAR_W` of `iced_animate`'s homography: the near cut is this fraction of
/// the largest corner `w` (computed in `f64` as there: a declared input).
pub(crate) const NEAR_W: f64 = 1e-6;

/// A clip's declared inputs: the convex image of `rect` under `matrix`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ClipInput {
    pub(crate) matrix: [f32; 16],
    pub(crate) rect: [f32; 4],
}

/// One plane's declared inputs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlaneInput {
    /// Accumulated column-major matrix into the context's logical space.
    pub(crate) matrix: [f32; 16],
    /// The plane-defining ancestor's complete effective matrix (D110).
    pub(crate) support: [f32; 16],
    /// `x, y, width, height` (far corner `x + width` in `f32`).
    pub(crate) bounds: [f32; 4],
    /// `(rx, ry)` TL, TR, BR, BL, fitted to the box when they overshoot it (CSS §5.5, F-R6).
    pub(crate) radii: [[f32; 2]; 4],
    pub(crate) clips: Vec<ClipInput>,
}

impl PlaneInput {
    /// A plain box: its own support, no radii, no clips.
    pub(crate) fn plain(matrix: [f32; 16], bounds: [f32; 4]) -> Self {
        Self {
            matrix,
            support: matrix,
            bounds,
            radii: [[0.0; 2]; 4],
            clips: Vec::new(),
        }
    }
}

/// Why a plane's geometry was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeometryError {
    NonFinite,
    Radii,
}

/// The device half-plane `a·x + b·y + c ≥ 0`, exact.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DLine {
    pub(crate) a: Q,
    pub(crate) b: Q,
    pub(crate) c: Q,
}

impl DLine {
    pub(crate) fn eval(&self, x: &Q, y: &Q) -> Q {
        &self.a * x + &self.b * y + &self.c
    }

    /// Strict signs at the affine extrema exclude tangencies along pixel sides.
    pub(crate) fn crosses(&self, px: i32, py: i32) -> bool {
        let corner = |x: bool, y: bool| {
            self.eval(
                &Q::from_integer((i64::from(px) + i64::from(x)).into()),
                &Q::from_integer((i64::from(py) + i64::from(y)).into()),
            )
        };
        corner(self.a.is_negative(), self.b.is_negative()).is_negative()
            && corner(self.a.is_positive(), self.b.is_positive()).is_positive()
    }

    pub(crate) fn negated(&self) -> Self {
        Self {
            a: -self.a.clone(),
            b: -self.b.clone(),
            c: -self.c.clone(),
        }
    }

    /// Whether `other` is the same half-plane (a positive multiple).
    pub(crate) fn same(&self, other: &Self) -> Option<bool> {
        let cross = |p: &Q, q: &Q, r: &Q, s: &Q| (p * s - q * r).is_zero();
        let parallel = cross(&self.a, &self.b, &other.a, &other.b)
            && cross(&self.a, &self.c, &other.a, &other.c)
            && cross(&self.b, &self.c, &other.b, &other.c);
        if !parallel {
            return None;
        }
        let dot = &self.a * &other.a + &self.b * &other.b + &self.c * &other.c;
        Some(dot.is_positive())
    }

    /// Whether the exact line is `≤ 0` at every corner of pixel `(x, y)`,
    /// so over the whole pixel.
    pub(crate) fn at_most_zero_on(&self, x: i32, y: i32) -> bool {
        let q = |v: i32| Q::from_integer(v.into());
        [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            .iter()
            .all(|&(cx, cy)| !self.eval(&q(cx), &q(cy)).is_positive())
    }

    /// An `f64` copy with a bound on the evaluation error at `|x|, |y| ≤ m`.
    fn fast(&self) -> FastLine {
        // Normalise by a power of two so the largest of |a|, |b| is near 1
        // (exact), then round each to f64 (½ ulp each).
        let big = self.a.abs().max(self.b.abs());
        let shift = if big.is_zero() {
            0
        } else {
            i64::try_from(big.numer().bits()).unwrap_or(0)
                - i64::try_from(big.denom().bits()).unwrap_or(0)
        };
        let k = if shift >= 0 {
            Q::one() / Q::from_integer(crate::coverage::backend::BigInt::one() << shift)
        } else {
            Q::from_integer(crate::coverage::backend::BigInt::one() << (-shift))
        };
        let f = |v: &Q| (v * &k).to_f64().unwrap_or(f64::NAN);
        FastLine {
            a: f(&self.a),
            b: f(&self.b),
            c: f(&self.c),
        }
    }
}

/// An `f64` line for certified classification.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastLine {
    a: f64,
    b: f64,
    c: f64,
}

impl FastLine {
    /// `(lo, hi)` bounds of the exact (normalised) value at an integer point:
    /// three roundings of the inputs plus four of the evaluation, each at
    /// most `ε` relative to the sum of magnitudes; bounded by `8ε·Σ|·|`.
    fn bounds(&self, x: f64, y: f64) -> (f64, f64) {
        let v = self.a * x + self.b * y + self.c;
        let m = (self.a * x).abs() + (self.b * y).abs() + self.c.abs();
        let e = 8.0 * f64::EPSILON * m + f64::MIN_POSITIVE;
        (v - e, v + e)
    }

    /// Whether the line may be `≤ 0` over the whole pixel: no corner is
    /// certainly positive (only then is the exact test worth running).
    fn may_touch(&self, x: i32, y: i32) -> bool {
        if !(self.a.is_finite() && self.b.is_finite() && self.c.is_finite()) {
            return true;
        }
        [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            .iter()
            .all(|&(cx, cy)| self.bounds(f64::from(cx), f64::from(cy)).0 <= 0.0)
    }

    /// Where the pixel `[x, x+1]×[y, y+1]` lies: `Some(true)` inside the
    /// half-plane entirely, `Some(false)` outside entirely (open), `None`
    /// crossed or undecided.
    pub(crate) fn classify(&self, x: i32, y: i32) -> Option<bool> {
        if !(self.a.is_finite() && self.b.is_finite() && self.c.is_finite()) {
            return None;
        }
        let corners = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)];
        let mut all_in = true;
        let mut all_out = true;
        for (cx, cy) in corners {
            let (lo, hi) = self.bounds(f64::from(cx), f64::from(cy));
            all_in &= lo >= 0.0;
            all_out &= hi < 0.0;
        }
        if all_in {
            Some(true)
        } else if all_out {
            Some(false)
        } else {
            None
        }
    }
}

/// A homography's rows over `(u, v, 1)`: device `(X, Y, W)`, scaled.
#[derive(Debug, Clone)]
pub(crate) struct Homography {
    pub(crate) rows: [[Q; 3]; 3],
    /// The adjugate: `adj·(x, y, 1) = (U, V, S)`, the plane point `(U/S, V/S)`.
    pub(crate) adj: [[Q; 3]; 3],
    /// The sign of the determinant (`S` has it wherever `W > 0`).
    pub(crate) det_sign: i8,
}

impl Homography {
    pub(crate) fn new(m: &[f32; 16], scale: f32) -> Result<Self, GeometryError> {
        let s = q32(scale).ok_or(GeometryError::NonFinite)?;
        let e = |i: usize| q32(m[i]).ok_or(GeometryError::NonFinite);
        let rows = [
            [&s * e(0)?, &s * e(4)?, &s * e(12)?],
            [&s * e(1)?, &s * e(5)?, &s * e(13)?],
            [e(3)?, e(7)?, e(15)?],
        ];
        Ok(Self::from_rows(rows))
    }

    /// From exact device rows.
    pub(crate) fn from_rows(rows: [[Q; 3]; 3]) -> Self {
        let cof = |i: usize, j: usize| {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            &rows[i1][j1] * &rows[i2][j2] - &rows[i1][j2] * &rows[i2][j1]
        };
        let adj: [[Q; 3]; 3] = std::array::from_fn(|j| std::array::from_fn(|i| cof(i, j)));
        let det = (0..3).fold(Q::zero(), |acc, j| acc + &rows[0][j] * cof(0, j));
        let det_sign = if det.is_positive() {
            1
        } else if det.is_negative() {
            -1
        } else {
            0
        };
        Self {
            rows,
            adj,
            det_sign,
        }
    }

    fn row(&self, r: usize, u: &Q, v: &Q) -> Q {
        &self.rows[r][0] * u + &self.rows[r][1] * v + &self.rows[r][2]
    }

    /// Device point of a plane point with `W ≠ 0`.
    pub(crate) fn map(&self, u: &Q, v: &Q) -> (Q, Q) {
        let w = self.row(2, u, v);
        (self.row(0, u, v) / &w, self.row(1, u, v) / w)
    }

    /// `W` at a plane point.
    pub(crate) fn w(&self, u: &Q, v: &Q) -> Q {
        self.row(2, u, v)
    }

    /// The plane point under a device point; `None` on the singular line.
    pub(crate) fn unmap(&self, x: &Q, y: &Q) -> Option<(Q, Q)> {
        let comp = |j: usize| &self.adj[j][0] * x + &self.adj[j][1] * y + &self.adj[j][2];
        let s = comp(2);
        if s.is_zero() {
            return None;
        }
        Some((comp(0) / &s, comp(1) / s))
    }

    /// The device half-plane equal (where `W > 0`) to the plane half-plane
    /// `l·(u, v, 1) ≥ 0`: `sign(det)·l·adj·(x, y, 1)`.
    pub(crate) fn device_line(&self, l: [Q; 3]) -> DLine {
        let sign = Q::from_integer(self.det_sign.into());
        let comb =
            |k: usize| (0..3).fold(Q::zero(), |acc, j| acc + &l[j] * &self.adj[j][k]) * &sign;
        DLine {
            a: comb(0),
            b: comb(1),
            c: comb(2),
        }
    }
}

/// One corner arc of a plane: `P(t) = centre + (sx·rx·(1−t²)/(1+t²),
/// sy·ry·2t/(1+t²))`, `t ∈ [0, 1]`, in plane space.
#[derive(Debug, Clone)]
pub(crate) struct Arc {
    pub(crate) centre: (Q, Q),
    pub(crate) radii: (Q, Q),
    pub(crate) signs: (i8, i8),
    /// The corner square's two inner sides, device lines (signs arbitrary).
    pub(crate) square: [DLine; 2],
    /// The corner square as inward device lines (box sides + inner sides),
    /// for the fast classifier.
    fast_square: [FastLine; 4],
    /// The same four lines, exact: a pixel that only touches the square (a
    /// side through a pixel corner or along a pixel side, where `f64` cannot
    /// tell `0` from a crossing) is decided exactly.
    exact_square: [DLine; 4],
}

impl Arc {
    /// Whether plane point `(u, v)` lies in the open corner square.
    pub(crate) fn in_square(&self, u: &Q, v: &Q) -> bool {
        let sx = Q::from_integer(self.signs.0.into());
        let sy = Q::from_integer(self.signs.1.into());
        (u - &self.centre.0) * sx > Q::zero() && (v - &self.centre.1) * sy > Q::zero()
    }

    /// Whether plane point `(u, v)` lies in the closed ellipse.
    pub(crate) fn in_ellipse(&self, u: &Q, v: &Q) -> bool {
        let dx = (u - &self.centre.0) / &self.radii.0;
        let dy = (v - &self.centre.1) / &self.radii.1;
        &dx * &dx + &dy * &dy <= Q::one()
    }

    /// Whether the device pixel misses the OPEN corner square: some side of
    /// it is `≤ 0` over the whole pixel, so the arc meets the pixel in at
    /// most a point or a segment of its sides (no area). Certified in `f64`;
    /// a side that may be exactly `0` at a pixel corner (finish pass RUNSON:
    /// an arc ending on a pixel side) is evaluated exactly.
    pub(crate) fn misses(&self, x: i32, y: i32) -> bool {
        if self
            .fast_square
            .iter()
            .any(|l| l.classify(x, y) == Some(false))
        {
            return true;
        }
        self.fast_square
            .iter()
            .zip(&self.exact_square)
            .any(|(fast, exact)| fast.may_touch(x, y) && exact.at_most_zero_on(x, y))
    }
}

/// A plane's exact footprint and depth.
#[derive(Debug, Clone)]
pub(crate) struct Footprint {
    pub(crate) h: Homography,
    /// Inward device half-planes: box edges, near, clip edges.
    pub(crate) lines: Vec<DLine>,
    fast: Vec<FastLine>,
    pub(crate) arcs: Vec<Arc>,
    /// Device pixels `x0..x1`, `y0..y1` that may be touched.
    pub(crate) bbox: [i32; 4],
    /// Π (D110); `None` when the support is degenerate.
    pub(crate) support: Option<SupportPlane>,
    /// Depth supports in nested contexts below a flat geometric boundary.
    pub(crate) nested_order: Vec<(u64, SupportPlane)>,
    /// The bits of the declared inputs it was built from (identity for
    /// de-duplication: equal keys are equal footprints).
    pub(crate) key: Vec<u64>,
    pub(crate) scale: f32,
    /// The certified `f64` tier's data (`fast::Shape`).
    pub(crate) shape: super::fast::Shape,
    /// Prepared only when this footprint participates in a dense overlap.
    pub(crate) sampled: std::sync::OnceLock<Box<super::sampled::Shape>>,
}

#[cfg(feature = "wgpu")]
impl Footprint {
    /// The geometry in a cached plan is a fresh clone. Its rationals own
    /// compact digit slices and its sampled predicates may be filled later.
    pub(crate) fn cloned_heap_bytes(&self) -> usize {
        fn line_bytes(line: &DLine) -> usize {
            [&line.a, &line.b, &line.c]
                .into_iter()
                .map(Q::cloned_heap_bytes)
                .sum()
        }
        let allocated = self.lines.capacity() * size_of::<DLine>()
            + self.fast.capacity() * size_of::<FastLine>()
            + self.arcs.capacity() * size_of::<Arc>()
            + self.nested_order.capacity() * size_of::<(u64, SupportPlane)>()
            + self.key.capacity() * size_of::<u64>()
            + self.shape.outline.capacity() * size_of::<(f64, f64)>()
            + self.shape.outline_err.capacity() * size_of::<f64>()
            + super::sampled::Shape::heap_bytes_for(self);
        let coefficients = self
            .h
            .rows
            .iter()
            .chain(&self.h.adj)
            .flatten()
            .chain(
                self.support
                    .iter()
                    .chain(self.nested_order.iter().map(|(_, s)| s))
                    .flat_map(|s| &s.n),
            )
            .map(Q::cloned_heap_bytes)
            .sum::<usize>();
        let curves = self
            .arcs
            .iter()
            .map(|arc| {
                [&arc.centre.0, &arc.centre.1, &arc.radii.0, &arc.radii.1]
                    .into_iter()
                    .map(Q::cloned_heap_bytes)
                    .sum::<usize>()
                    + arc
                        .square
                        .iter()
                        .chain(&arc.exact_square)
                        .map(line_bytes)
                        .sum::<usize>()
            })
            .sum::<usize>();
        allocated + coefficients + curves + self.lines.iter().map(line_bytes).sum::<usize>()
    }
}

/// The near `w` of a rect under `m`, as `iced_animate` computes it.
pub(crate) fn near_w(m: &[f32; 16], rect: [f32; 4]) -> Option<f64> {
    let [x, y, w, h] = rect;
    let (x1, y1) = (x + w, y + h);
    let largest = [(x, y), (x1, y), (x1, y1), (x, y1)]
        .iter()
        .map(|&(cx, cy)| {
            f64::from(m[3]) * f64::from(cx) + f64::from(m[7]) * f64::from(cy) + f64::from(m[15])
        })
        .fold(0.0_f64, f64::max);
    (largest > 0.0).then_some(NEAR_W * largest)
}

type Pt = (Q, Q);

fn rect_corners(rect: [f32; 4]) -> Result<Option<[Pt; 4]>, GeometryError> {
    let [x, y, w, h] = rect;
    let (x1, y1) = (x + w, y + h);
    let f = |v: f32| q32(v).ok_or(GeometryError::NonFinite);
    let (x0, y0, x1, y1) = (f(x)?, f(y)?, f(x1)?, f(y1)?);
    if x1 <= x0 || y1 <= y0 {
        return Ok(None);
    }
    Ok(Some([
        (x0.clone(), y0.clone()),
        (x1.clone(), y0),
        (x1, y1.clone()),
        (x0, y1),
    ]))
}

/// Plane-space convex clipping by `l·(u, v, 1) ≥ 0`.
fn clip_plane(poly: &[Pt], l: &[Q; 3]) -> Vec<Pt> {
    let n = poly.len();
    let val: Vec<Q> = poly
        .iter()
        .map(|(u, v)| &l[0] * u + &l[1] * v + &l[2])
        .collect();
    let mut out = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        if !val[i].is_negative() {
            out.push(poly[i].clone());
        }
        if (val[i].is_negative() && val[j].is_positive())
            || (val[i].is_positive() && val[j].is_negative())
        {
            let t = &val[i] / (&val[i] - &val[j]);
            out.push((
                &poly[i].0 + (&poly[j].0 - &poly[i].0) * &t,
                &poly[i].1 + (&poly[j].1 - &poly[i].1) * &t,
            ));
        }
    }
    out
}

/// The inward device lines of a convex device polygon (`None`: no area).
fn polygon_lines(poly: &[Pt]) -> Option<Vec<DLine>> {
    let n = poly.len();
    if n < 3 {
        return None;
    }
    let mut twice = Q::zero();
    for i in 0..n {
        let (p, q) = (&poly[i], &poly[(i + 1) % n]);
        twice += &p.0 * &q.1 - &q.0 * &p.1;
    }
    if twice.is_zero() {
        return None;
    }
    let positive = twice.is_positive();
    let mut out = Vec::new();
    for i in 0..n {
        let (p, q) = (&poly[i], &poly[(i + 1) % n]);
        let a = -(&q.1 - &p.1);
        let b = &q.0 - &p.0;
        if a.is_zero() && b.is_zero() {
            continue;
        }
        let c = -(&a * &p.0 + &b * &p.1);
        let l = DLine { a, b, c };
        out.push(if positive { l } else { l.negated() });
    }
    Some(out)
}

/// Exact positive-area intersection of a subject and a nonempty convex
/// clip. A degenerate subject, shared edge or point has no coverage.
#[cfg(feature = "wgpu")]
pub(crate) fn convex_overlap(a: &[(Q, Q)], b: &[(Q, Q)]) -> Option<bool> {
    let b_lines = polygon_lines(b)?;
    let Some(a_lines) = polygon_lines(a) else {
        return Some(false);
    };
    let separated = |lines: &[DLine], polygon: &[Pt]| {
        lines
            .iter()
            .any(|line| polygon.iter().all(|(x, y)| !line.eval(x, y).is_positive()))
    };
    Some(!separated(&a_lines, b) && !separated(&b_lines, a))
}

const LATTICE_MIN: i32 = i32::MIN / 4;
const LATTICE_MAX: i32 = i32::MAX / 4;

fn pixel_range(points: &[Pt]) -> [i32; 4] {
    let lattice_coordinate = |q: Q| {
        // Floor and ceil round in opposite directions, but an out-of-range
        // endpoint always saturates toward its own sign.
        q.to_integer()
            .to_i32()
            .unwrap_or_else(|| if q.is_negative() { i32::MIN } else { i32::MAX })
            .clamp(LATTICE_MIN, LATTICE_MAX)
    };
    let x0 = points.iter().map(|p| &p.0).min();
    let x1 = points.iter().map(|p| &p.0).max();
    let y0 = points.iter().map(|p| &p.1).min();
    let y1 = points.iter().map(|p| &p.1).max();
    [
        x0.map_or(0, |q| lattice_coordinate(q.floor())),
        y0.map_or(0, |q| lattice_coordinate(q.floor())),
        x1.map_or(0, |q| lattice_coordinate(q.ceil())),
        y1.map_or(0, |q| lattice_coordinate(q.ceil())),
    ]
}

#[cfg(test)]
mod pixel_range_tests {
    use super::*;

    #[test]
    fn endpoints_saturate_on_their_own_side_of_the_lattice() {
        let coordinate = Q::from_integer(i128::from(i64::MAX).checked_add(2).unwrap().into());
        let points = [(coordinate.clone(), -coordinate)];

        assert_eq!(
            pixel_range(&points),
            [i32::MAX / 4, i32::MIN / 4, i32::MAX / 4, i32::MIN / 4]
        );
    }

    #[test]
    fn fractional_endpoints_round_outwards() {
        let quarter = |numerator: i32| Q::new(numerator.into(), 4.into());
        let points = [(quarter(-7), quarter(2)), (quarter(10), quarter(11))];

        assert_eq!(pixel_range(&points), [-2, 0, 3, 3]);
    }
}

/// The device region of a clip: its rect cut at its own near, mapped.
fn clip_region(clip: &ClipInput, scale: f32) -> Result<Vec<Pt>, GeometryError> {
    let Some(near) = near_w(&clip.matrix, clip.rect) else {
        return Ok(Vec::new());
    };
    let Some(corners) = rect_corners(clip.rect)? else {
        return Ok(Vec::new());
    };
    let h = Homography::new(&clip.matrix, scale)?;
    let near = q64(near).ok_or(GeometryError::NonFinite)?;
    let l = [
        h.rows[2][0].clone(),
        h.rows[2][1].clone(),
        &h.rows[2][2] - near,
    ];
    let poly = clip_plane(&corners, &l);
    Ok(poly.iter().map(|(u, v)| h.map(u, v)).collect())
}

/// Builds a plane's exact footprint; `None` when it draws nothing (no
/// corner in front of the eye, an empty box or clip, a singular map).
pub(crate) fn footprint(p: &PlaneInput, scale: f32) -> Result<Option<Footprint>, GeometryError> {
    let Some(near) = near_w(&p.matrix, p.bounds) else {
        return Ok(None);
    };
    let Some(corners) = rect_corners(p.bounds)? else {
        return Ok(None);
    };
    let h = Homography::new(&p.matrix, scale)?;
    let mut clips = Vec::new();
    for clip in &p.clips {
        let region = clip_region(clip, scale)?;
        let Some(cl) = polygon_lines(&region) else {
            return Ok(None);
        };
        clips.push(cl);
    }
    // Every declared input, the support included (review GATE F-R12):
    // equal keys are equal footprints AND equal depth.
    let mut key: Vec<u64> = p.matrix.iter().map(|v| u64::from(v.to_bits())).collect();
    key.extend(
        p.bounds
            .iter()
            .chain(p.radii.iter().flatten())
            .chain(p.support.iter())
            .map(|v| u64::from(v.to_bits())),
    );
    for c in &p.clips {
        key.extend(
            c.matrix
                .iter()
                .chain(c.rect.iter())
                .map(|v| u64::from(v.to_bits())),
        );
    }
    key.push(u64::from(scale.to_bits()));
    build(
        h,
        near,
        corners,
        p.radii,
        clips,
        supporting_plane(&p.support),
        key,
        scale,
    )
}

/// A footprint from a DEVICE map given in `f64` (row-major, local units to
/// device pixels, scale included: the `f32` maps composed in `f64`), the
/// local rect, its radii, and clip half-planes already in device pixels
/// (`[a, b, c]`, inside `≥ 0`). The near cut is `NEAR_W` of the largest
/// corner `w`, in `f64`. Depth: none (a flat element; painting order).
pub(crate) fn footprint_mapped(
    rows: [f64; 9],
    rect: [f32; 4],
    radii: [[f32; 2]; 4],
    clip: &[[f32; 3]],
) -> Result<Option<Footprint>, GeometryError> {
    let Some(corners) = rect_corners(rect)? else {
        return Ok(None);
    };
    let [x, y, w, hh] = rect;
    let (x1, y1) = (x + w, y + hh);
    let largest = [(x, y), (x1, y), (x1, y1), (x, y1)]
        .iter()
        .map(|&(cx, cy)| rows[6] * f64::from(cx) + rows[7] * f64::from(cy) + rows[8])
        .fold(0.0_f64, f64::max);
    if largest <= 0.0 {
        return Ok(None);
    }
    let near = NEAR_W * largest;
    let e = |i: usize| q64(rows[i]).ok_or(GeometryError::NonFinite);
    let h = Homography::from_rows([
        [e(0)?, e(1)?, e(2)?],
        [e(3)?, e(4)?, e(5)?],
        [e(6)?, e(7)?, e(8)?],
    ]);
    let mut lines = Vec::new();
    for [a, b, c] in clip {
        let f = |v: f32| q32(v).ok_or(GeometryError::NonFinite);
        lines.push(DLine {
            a: f(*a)?,
            b: f(*b)?,
            c: f(*c)?,
        });
    }
    let mut key: Vec<u64> = rows.iter().map(|v| v.to_bits()).collect();
    key.extend(
        rect.iter()
            .chain(radii.iter().flatten())
            .map(|v| u64::from(v.to_bits())),
    );
    key.extend(clip.iter().flatten().map(|v| u64::from(v.to_bits())));
    let clips = if lines.is_empty() {
        Vec::new()
    } else {
        vec![lines]
    };
    build(h, near, corners, radii, clips, None, key, 1.0)
}

/// A footprint from EXACT device rows (`(X, Y, W)` over `(u, v, 1)`, local
/// units to device pixels), the near `w` (`near_w` of the declared matrix
/// and box), the box, its fitted radii, exact device clip half-planes, and
/// its supporting plane already in device pixels (depth at scale 1).
/// (Finish pass CONTEXT: a 3D context's planes under any 2D device map.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn footprint_device(
    rows: [[Q; 3]; 3],
    near: f64,
    rect: [f32; 4],
    radii: [[f32; 2]; 4],
    clips: Vec<Vec<DLine>>,
    support: Option<SupportPlane>,
    key: Vec<u64>,
) -> Result<Option<Footprint>, GeometryError> {
    let Some(corners) = rect_corners(rect)? else {
        return Ok(None);
    };
    build(
        Homography::from_rows(rows),
        near,
        corners,
        radii,
        clips,
        support,
        key,
        1.0,
    )
}

/// A partition-only glass marker covering an integer device region. Its
/// support is copied exactly from the pane, while its own homography is
/// identity: reader reach must not be clipped to the pane's visible box.
pub(crate) fn reader_marker(
    bounds: [i32; 4],
    pane: &Footprint,
) -> Result<Option<Footprint>, GeometryError> {
    let [x0, y0, x1, y1] = bounds;
    if x1 <= x0 || y1 <= y0 {
        return Ok(None);
    }
    let q = |v: i32| Q::from_integer(v.into());
    let corners = [
        (q(x0), q(y0)),
        (q(x1), q(y0)),
        (q(x1), q(y1)),
        (q(x0), q(y1)),
    ];
    let rows = std::array::from_fn(|r| std::array::from_fn(|c| q(i32::from(r == c))));
    let mut key = vec![0x474c_4153_534d_4152, pane.key.len() as u64];
    key.extend_from_slice(&pane.key);
    key.extend(bounds.map(|v| u64::from(v as u32)));
    let result = build(
        Homography::from_rows(rows),
        0.0,
        corners,
        [[0.0; 2]; 4],
        Vec::new(),
        pane.support.clone(),
        key,
        pane.scale,
    )?;
    Ok(result.map(|mut marker| {
        marker.nested_order.clone_from(&pane.nested_order);
        marker
    }))
}

#[allow(clippy::too_many_arguments)]
fn build(
    h: Homography,
    near: f64,
    corners: [Pt; 4],
    radii_in: [[f32; 2]; 4],
    clips: Vec<Vec<DLine>>,
    support: Option<SupportPlane>,
    key: Vec<u64>,
    scale: f32,
) -> Result<Option<Footprint>, GeometryError> {
    if h.det_sign == 0 {
        return Ok(None);
    }
    let near = q64(near).ok_or(GeometryError::NonFinite)?;
    let (x0, y0) = corners[0].clone();
    let (x1, y1) = corners[2].clone();
    let one = Q::one;
    let zero = Q::zero;
    let near_l = [
        h.rows[2][0].clone(),
        h.rows[2][1].clone(),
        &h.rows[2][2] - &near,
    ];
    let plane_lines = [
        [one(), zero(), -x0.clone()],
        [-one(), zero(), x1.clone()],
        [zero(), one(), -y0.clone()],
        [zero(), -one(), y1.clone()],
        near_l.clone(),
    ];
    let mut lines: Vec<DLine> = plane_lines
        .iter()
        .map(|l| h.device_line(l.clone()))
        .collect();
    // The visible box, for the pixel range.
    let visible = clip_plane(&corners, &near_l);
    if visible.len() < 3 {
        return Ok(None);
    }
    let mut device: Vec<Pt> = visible.iter().map(|(u, v)| h.map(u, v)).collect();
    for cl in clips {
        // Cut the visible device polygon too, so the range shrinks.
        for l in &cl {
            device = clip_device(&device, l);
        }
        lines.extend(cl);
    }
    if device.len() < 3 {
        return Ok(None);
    }
    let mut bbox = pixel_range(&device);
    bbox[2] = bbox[2].max(bbox[0]);
    bbox[3] = bbox[3].max(bbox[1]);
    // Radii.
    let (bw, bh) = (&x1 - &x0, &y1 - &y0);
    let mut radii = Vec::with_capacity(4);
    for [rx, ry] in radii_in {
        if rx.is_nan() || ry.is_nan() || rx < 0.0 || ry < 0.0 {
            return Err(GeometryError::Radii);
        }
        radii.push((
            q32(rx).ok_or(GeometryError::NonFinite)?,
            q32(ry).ok_or(GeometryError::NonFinite)?,
        ));
    }
    // GATE F-R6 (finish pass RUNSON): CSS radius fitting (CSS Backgrounds
    // 3 §5.5), exactly: when two radii on one side sum past it, every radius
    // is scaled by the least `side / sum`. The declared f32 radii come
    // fitted in f32 (`geometry::clamp_radii`), which may still overshoot a
    // side by an ulp; that refused the plane (`Err(Radii)`) and the drawing
    // dropped it.
    let sums = [
        (&radii[0].0 + &radii[1].0, &bw),
        (&radii[3].0 + &radii[2].0, &bw),
        (&radii[0].1 + &radii[3].1, &bh),
        (&radii[1].1 + &radii[2].1, &bh),
    ];
    let mut factor: Option<Q> = None;
    for (sum, side) in sums {
        if sum > *side {
            let f = if side.is_positive() {
                side / &sum
            } else {
                Q::zero()
            };
            if factor.as_ref().is_none_or(|g| f < *g) {
                factor = Some(f);
            }
        }
    }
    if let Some(f) = factor {
        for r in &mut radii {
            r.0 = &r.0 * &f;
            r.1 = &r.1 * &f;
        }
    }
    let signs: [(i8, i8); 4] = [(-1, -1), (1, -1), (1, 1), (-1, 1)];
    let mut arcs = Vec::new();
    let to64 = |q: &Q| q.to_f64().unwrap_or(f64::NAN);
    let mut corners64: [super::fast::CornerF; 4] = std::array::from_fn(|i| super::fast::CornerF {
        point: (to64(&corners[i].0), to64(&corners[i].1)),
        arc: None,
    });
    for i in 0..4 {
        let (rx, ry) = radii[i].clone();
        if rx.is_zero() || ry.is_zero() {
            continue;
        }
        let (sx, sy) = signs[i];
        let (bx, by) = &corners[i];
        let cx = if sx < 0 { bx + &rx } else { bx - &rx };
        let cy = if sy < 0 { by + &ry } else { by - &ry };
        let sxq = Q::from_integer(sx.into());
        let syq = Q::from_integer(sy.into());
        // inward: sx·(u − cx) ≥ 0, sy·(v − cy) ≥ 0; box sides toward the centre
        let inner_x = h.device_line([sxq.clone(), zero(), -(&sxq * &cx)]);
        let inner_y = h.device_line([zero(), syq.clone(), -(&syq * &cy)]);
        let side_x = h.device_line([-sxq.clone(), zero(), &sxq * bx]);
        let side_y = h.device_line([zero(), -syq.clone(), &syq * by]);
        let fast_square = [inner_x.fast(), inner_y.fast(), side_x.fast(), side_y.fast()];
        let exact_square = [
            inner_x.clone(),
            inner_y.clone(),
            side_x.clone(),
            side_y.clone(),
        ];
        let (cxf, cyf) = (to64(&cx), to64(&cy));
        corners64[i].arc = Some(super::fast::ArcF {
            centre: (cxf, cyf),
            // `to_f64` is within one step of the exact centre.
            centre_err: 2.0 * f64::EPSILON * (cxf.abs() + cyf.abs()),
            radii: (to64(&rx), to64(&ry)),
            signs: (f64::from(sx), f64::from(sy)),
            index: arcs.len(),
        });
        arcs.push(Arc {
            centre: (cx, cy),
            radii: (rx, ry),
            signs: (sx, sy),
            square: [inner_x, inner_y],
            fast_square,
            exact_square,
        });
    }
    let fast = lines.iter().map(DLine::fast).collect();
    // The radii are exact f32 values; a non-representable one (impossible
    // for f32 inputs) would only make the arc tier refuse.
    let rows = {
        let r: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| to64(&h.rows[i][j])));
        let exact = (0..3).all(|i| (0..3).all(|j| q64(r[i][j]).as_ref() == Some(&h.rows[i][j])));
        exact.then_some(r)
    };
    // The outline: the exact device polygon, each coordinate rounded once
    // (`to_f64` is within one step: two steps of slack per coordinate).
    let outline: Vec<(f64, f64)> = device.iter().map(|(x, y)| (to64(x), to64(y))).collect();
    let outline_err = outline
        .iter()
        .map(|p| 2.0 * f64::EPSILON * (p.0.abs() + p.1.abs()))
        .collect();
    let shape = super::fast::Shape {
        outline,
        outline_err,
        rows,
        corners: corners64,
        orientation: f64::from(h.det_sign),
    };
    Ok(Some(Footprint {
        h,
        lines,
        fast,
        arcs,
        bbox,
        support,
        nested_order: Vec::new(),
        key,
        scale,
        shape,
        sampled: std::sync::OnceLock::new(),
    }))
}

fn clip_device(poly: &[Pt], l: &DLine) -> Vec<Pt> {
    clip_plane(poly, &[l.a.clone(), l.b.clone(), l.c.clone()])
}

/// How a pixel relates to a footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    /// Not touched (area 0).
    Outside,
    /// Entirely covered.
    Inside,
    /// Crossed by a boundary (or undecided by the fast test).
    Edge,
}

impl Footprint {
    /// The deepest shared context decides this pair's depth. Outside that
    /// context, its descendants all occupy their flat ancestor's plane.
    pub(crate) fn order_supports<'a>(
        &'a self,
        other: &'a Self,
    ) -> (Option<&'a SupportPlane>, Option<&'a SupportPlane>) {
        let mut result = (self.support.as_ref(), other.support.as_ref());
        for ((a, sa), (b, sb)) in self.nested_order.iter().zip(&other.nested_order) {
            if a != b {
                break;
            }
            result = (Some(sa), Some(sb));
        }
        result
    }

    /// Certified classification of the device pixel `(x, y)`.
    pub(crate) fn classify(&self, x: i32, y: i32) -> Class {
        if x < self.bbox[0] || x >= self.bbox[2] || y < self.bbox[1] || y >= self.bbox[3] {
            return Class::Outside;
        }
        let mut inside = true;
        for (fast, line) in self.fast.iter().zip(&self.lines) {
            match fast.classify(x, y) {
                Some(false) => return Class::Outside,
                Some(true) => {}
                None => {
                    // A tile or box side often lies exactly on a pixel edge.
                    // The affine minimum at a corner certifies full coverage
                    // even when the floating-point enclosure straddles zero.
                    let cx = x + i32::from(line.a.is_negative());
                    let cy = y + i32::from(line.b.is_negative());
                    if line
                        .eval(&Q::from_integer(cx.into()), &Q::from_integer(cy.into()))
                        .is_negative()
                    {
                        inside = false;
                    }
                }
            }
        }
        if inside && self.arcs.iter().all(|a| a.misses(x, y)) {
            Class::Inside
        } else {
            Class::Edge
        }
    }

    /// The certified `f64` enclosure of the covered area of pixel `(x, y)`
    /// (`fast::area_in_pixel` states the bound): exact `0`/`1` for outside
    /// and inside pixels; the rounded outline where no arc reaches; the
    /// chord/tangent sandwich at cap tolerance `tol` where arcs do and the
    /// near and clip lines do not cross. `None` hands the pixel to the
    /// exact area (`area::Region`).
    pub(crate) fn area_enclosure(&self, x: i32, y: i32, tol: f64) -> Option<super::fast::F> {
        use super::fast::F;
        match self.classify(x, y) {
            Class::Outside => return Some(F::ZERO),
            Class::Inside => return Some(F::ONE),
            Class::Edge => {}
        }
        let reaching: [bool; 4] = std::array::from_fn(|k| {
            self.shape.corners[k]
                .arc
                .as_ref()
                .is_some_and(|a| !self.arcs[a.index].misses(x, y))
        });
        if !reaching.iter().any(|&r| r) {
            return self.shape.straight_area(x, y);
        }
        // Lines 0..4 are the box's sides (part of the rounded outline);
        // the near line and the clips must leave the pixel whole.
        if self.fast[4..]
            .iter()
            .any(|l| l.classify(x, y) != Some(true))
        {
            return None;
        }
        self.shape.rounded_area(reaching, x, y, tol)
    }

    /// The exact clipped polygon's outward-rounded bounds. Hits include
    /// the upper edge. A saturated endpoint leaves its side unbounded.
    pub(crate) fn may_contain_point(&self, point: iced_core::Point) -> bool {
        let [x0, y0, x1, y1] = self.bbox;
        let inside = |v: f32, lo, hi| {
            (lo == LATTICE_MIN || f64::from(v) >= f64::from(lo))
                && (hi == LATTICE_MAX || f64::from(v) <= f64::from(hi))
        };
        inside(point.x, x0, x1) && inside(point.y, y0, y1)
    }

    /// Whether device point `(x, y)` lies in the closed footprint (exact).
    pub(crate) fn contains(&self, x: &Q, y: &Q) -> bool {
        if !self.lines.iter().all(|l| !l.eval(x, y).is_negative()) {
            return false;
        }
        if self.arcs.is_empty() {
            return true;
        }
        let Some((u, v)) = self.h.unmap(x, y) else {
            return false;
        };
        !self
            .arcs
            .iter()
            .any(|a| a.in_square(&u, &v) && !a.in_ellipse(&u, &v))
    }
}
