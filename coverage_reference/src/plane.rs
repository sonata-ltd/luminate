//! One plane's exact footprint: box ∩ near half-space ∩ rounded rectangle
//! ∩ clips, bounded in each pixel between rational inner and outer convex
//! polygons (the corner arcs approximated by chords and by tangents at
//! rational points of the ellipse), refined adaptively near the pixel.

use num_traits::{One, Signed, Zero};

use crate::geom::{self, Line, P, Q, q32, q64};
use crate::{Clip, Error, Mat, Plane};

/// `NEAR_W` of `iced_animate`'s homography: the near cut is this fraction
/// of the largest corner `w` (computed in `f64`, a declared input).
pub const NEAR_W: f64 = 1e-6;

/// The near `w` of a box under `m`, as `iced_animate` computes it: `None`
/// when no corner is in front of the eye.
#[must_use]
pub fn near_w(m: &Mat, rect: [f32; 4]) -> Option<f64> {
    let [x, y, w, h] = rect;
    let (x1, y1) = (x + w, y + h);
    let corners = [(x, y), (x1, y), (x1, y1), (x, y1)];
    let largest = corners
        .iter()
        .map(|&(cx, cy)| {
            f64::from(m[3]) * f64::from(cx) + f64::from(m[7]) * f64::from(cy) + f64::from(m[15])
        })
        .fold(0.0_f64, f64::max);
    (largest > 0.0).then_some(NEAR_W * largest)
}

/// A homography's rows `(X, Y, W)` over `(u, v, 1)`, device scaled.
#[derive(Debug, Clone)]
pub(crate) struct Homography {
    pub(crate) rows: [[Q; 3]; 3],
}

impl Homography {
    pub(crate) fn new(m: &Mat, scale: f32) -> Result<Self, Error> {
        let s = q32(scale).ok_or(Error::NonFinite)?;
        let e = |i: usize| q32(m[i]).ok_or(Error::NonFinite);
        Ok(Self {
            rows: [
                [&s * e(0)?, &s * e(4)?, &s * e(12)?],
                [&s * e(1)?, &s * e(5)?, &s * e(13)?],
                [e(3)?, e(7)?, e(15)?],
            ],
        })
    }

    fn row(&self, r: usize, p: &P) -> Q {
        &self.rows[r][0] * &p.0 + &self.rows[r][1] * &p.1 + &self.rows[r][2]
    }

    /// The device point of plane point `p` (its `W` must be positive).
    pub(crate) fn map(&self, p: &P) -> P {
        let w = self.row(2, p);
        (self.row(0, p) / &w, self.row(1, p) / w)
    }

    /// The plane-space half-plane `k·W − X ≥ 0`-style line `coef·(X, Y, W)`.
    fn line(&self, coef: [Q; 3]) -> Line {
        let comb = |j: usize| {
            &coef[0] * &self.rows[0][j] + &coef[1] * &self.rows[1][j] + &coef[2] * &self.rows[2][j]
        };
        Line {
            a: comb(0),
            b: comb(1),
            c: comb(2),
        }
    }

    /// The plane-space half-planes of the device pixel `[px, px+1]×[py, py+1]`
    /// (valid where `W > 0`).
    pub(crate) fn pixel_lines(&self, px: i32, py: i32) -> [Line; 4] {
        let i = |v: i32| Q::from_integer(v.into());
        let (o, z) = (Q::one(), Q::zero());
        [
            self.line([o.clone(), z.clone(), -i(px)]),
            self.line([-o.clone(), z.clone(), i(px + 1)]),
            self.line([z.clone(), o.clone(), -i(py)]),
            self.line([z, -o, i(py + 1)]),
        ]
    }

    /// The plane-space half-plane `W ≥ near`.
    pub(crate) fn near_line(&self, near: &Q) -> Line {
        Line {
            a: self.rows[2][0].clone(),
            b: self.rows[2][1].clone(),
            c: &self.rows[2][2] - near,
        }
    }

    /// The plane point under device point `d`, and its `W`; `None` when the
    /// map is singular there.
    pub(crate) fn unmap(&self, d: &P) -> Option<(P, Q)> {
        let r = &self.rows;
        let cof = |i: usize, j: usize| {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            &r[i1][j1] * &r[i2][j2] - &r[i1][j2] * &r[i2][j1]
        };
        // adj(H)[j][i] = cof(i, j)
        let v = [d.0.clone(), d.1.clone(), Q::one()];
        let comp = |j: usize| (0..3).fold(Q::zero(), |acc, i| acc + cof(i, j) * &v[i]);
        let (u, vv, s) = (comp(0), comp(1), comp(2));
        if s.is_zero() {
            return None;
        }
        let p = (u / &s, vv / s);
        let w = self.row(2, &p);
        Some((p, w))
    }
}

/// The rational point of the unit circle at parameter `t`.
fn unit(t: &Q) -> P {
    let t2 = t * t;
    let d = Q::one() + &t2;
    ((Q::one() - t2) / &d, (t + t) / d)
}

/// One corner arc: centre, radii, quadrant signs, and the parameters of the
/// current refinement (sorted, from 0 to 1).
#[derive(Debug, Clone)]
pub(crate) struct Corner {
    centre: P,
    radii: (Q, Q),
    signs: (i8, i8),
    reverse: bool,
    ts: Vec<Q>,
}

impl Corner {
    fn at(&self, u: &P) -> P {
        let sx = Q::from_integer(self.signs.0.into());
        let sy = Q::from_integer(self.signs.1.into());
        (
            &self.centre.0 + sx * &self.radii.0 * &u.0,
            &self.centre.1 + sy * &self.radii.1 * &u.1,
        )
    }

    fn point(&self, t: &Q) -> P {
        self.at(&unit(t))
    }

    /// Where the tangents at `ta` and `tb` meet.
    fn meet(&self, ta: &Q, tb: &Q) -> P {
        let (ca, sa) = unit(ta);
        let (cb, sb) = unit(tb);
        let det = &ca * &sb - &sa * &cb;
        self.at(&((&sb - &sa) / &det, (ca - cb) / det))
    }

    fn inner(&self) -> Vec<P> {
        let mut v: Vec<P> = self.ts.iter().map(|t| self.point(t)).collect();
        if self.reverse {
            v.reverse();
        }
        v
    }

    fn outer(&self) -> Vec<P> {
        let n = self.ts.len();
        let mut v = vec![self.point(&self.ts[0])];
        for i in 0..n - 1 {
            v.push(self.meet(&self.ts[i], &self.ts[i + 1]));
        }
        v.push(self.point(&self.ts[n - 1]));
        if self.reverse {
            v.reverse();
        }
        v
    }

    /// Halves every segment whose cap (chord to tangents) meets `region`'s
    /// half-planes; whether any was halved.
    fn refine(&mut self, region: &[Line]) -> bool {
        let mut out = vec![self.ts[0].clone()];
        let mut any = false;
        for i in 0..self.ts.len() - 1 {
            let (ta, tb) = (&self.ts[i], &self.ts[i + 1]);
            let mut cap = vec![self.point(ta), self.meet(ta, tb), self.point(tb)];
            for line in region {
                cap = geom::clip(&cap, line);
            }
            if geom::area(&cap).is_positive() {
                out.push((ta + tb) / Q::from_integer(2.into()));
                any = true;
            }
            out.push(tb.clone());
        }
        self.ts = out;
        any
    }

    /// Whether plane point `p` in this corner's square is inside the ellipse.
    fn inside(&self, p: &P) -> bool {
        let dx = (&p.0 - &self.centre.0) / &self.radii.0;
        let dy = (&p.1 - &self.centre.1) / &self.radii.1;
        dx.clone() * dx + dy.clone() * dy <= Q::one()
    }

    fn in_square(&self, p: &P) -> bool {
        let sx = Q::from_integer(self.signs.0.into());
        let sy = Q::from_integer(self.signs.1.into());
        (&p.0 - &self.centre.0) * sx > Q::zero() && (&p.1 - &self.centre.1) * sy > Q::zero()
    }
}

/// A plane prepared for exact evaluation.
#[derive(Debug, Clone)]
pub(crate) struct Prepared {
    pub(crate) h: Homography,
    near: Q,
    pub(crate) bbox: Vec<P>,
    corners: [Option<Corner>; 4],
    box_corners: [P; 4],
    clips: Vec<Vec<P>>,
}

/// A clip's device region: its rect, cut at its own near, mapped.
fn clip_region(clip: &Clip, scale: f32) -> Result<Vec<P>, Error> {
    let Some(near) = near_w(&clip.matrix, clip.rect) else {
        return Ok(Vec::new());
    };
    let h = Homography::new(&clip.matrix, scale)?;
    let poly = rect_poly(clip.rect)?;
    let poly = geom::clip(&poly, &h.near_line(&q64(near).ok_or(Error::NonFinite)?));
    Ok(poly.iter().map(|p| h.map(p)).collect())
}

fn rect_poly(rect: [f32; 4]) -> Result<Vec<P>, Error> {
    let [x, y, w, h] = rect;
    let (x1, y1) = (x + w, y + h);
    let f = |v: f32| q32(v).ok_or(Error::NonFinite);
    let (x0, y0, x1, y1) = (f(x)?, f(y)?, f(x1)?, f(y1)?);
    if x1 <= x0 || y1 <= y0 {
        return Ok(Vec::new());
    }
    Ok(vec![
        (x0.clone(), y0.clone()),
        (x1.clone(), y0),
        (x1, y1.clone()),
        (x0, y1),
    ])
}

impl Prepared {
    /// `None` when the plane draws nothing (no corner in front, empty box).
    pub(crate) fn new(plane: &Plane, scale: f32) -> Result<Option<Self>, Error> {
        let Some(near) = near_w(&plane.matrix, plane.bounds) else {
            return Ok(None);
        };
        let bbox = rect_poly(plane.bounds)?;
        if bbox.is_empty() {
            return Ok(None);
        }
        let h = Homography::new(&plane.matrix, scale)?;
        let near = q64(near).ok_or(Error::NonFinite)?;
        let [x, y, w, hh] = plane.bounds;
        let (bw, bh) = (
            q32(w).ok_or(Error::NonFinite)?,
            q32(hh).ok_or(Error::NonFinite)?,
        );
        let r = |i: usize| -> Result<(Q, Q), Error> {
            let [rx, ry] = plane.radii[i];
            if rx.is_nan() || ry.is_nan() || rx < 0.0 || ry < 0.0 {
                return Err(Error::Radii);
            }
            Ok((
                q32(rx).ok_or(Error::NonFinite)?,
                q32(ry).ok_or(Error::NonFinite)?,
            ))
        };
        let mut radii = [r(0)?, r(1)?, r(2)?, r(3)?];
        // CSS Backgrounds 3 §5.5 (GATE F-R6): f = min(1, side / sum) over
        // the four sides, every radius scaled by f, in exact rationals.
        let mut f = Q::one();
        for (a, b, side) in [
            (&radii[0].0, &radii[1].0, &bw),
            (&radii[3].0, &radii[2].0, &bw),
            (&radii[0].1, &radii[3].1, &bh),
            (&radii[1].1, &radii[2].1, &bh),
        ] {
            let sum = a + b;
            if sum.is_positive() {
                let ratio = if side.is_negative() {
                    Q::zero()
                } else {
                    side / &sum
                };
                if ratio < f {
                    f = ratio;
                }
            }
        }
        for (rx, ry) in &mut radii {
            *rx = &*rx * &f;
            *ry = &*ry * &f;
        }
        let _ = (x, y);
        let (x0, y0) = bbox[0].clone();
        let (x1, y1) = bbox[2].clone();
        let box_corners = [
            (x0.clone(), y0.clone()),
            (x1.clone(), y0.clone()),
            (x1.clone(), y1.clone()),
            (x0.clone(), y1.clone()),
        ];
        // TL, TR, BR, BL: centre, signs, traversal (clockwise in y-down).
        let spec: [(i8, i8, bool); 4] =
            [(-1, -1, false), (1, -1, true), (1, 1, false), (-1, 1, true)];
        let mut corners: [Option<Corner>; 4] = [None, None, None, None];
        for i in 0..4 {
            let (rx, ry) = radii[i].clone();
            if rx.is_zero() || ry.is_zero() {
                continue;
            }
            let (sx, sy, reverse) = spec[i];
            let (bx, by) = &box_corners[i];
            let cx = if sx < 0 { bx + &rx } else { bx - &rx };
            let cy = if sy < 0 { by + &ry } else { by - &ry };
            corners[i] = Some(Corner {
                centre: (cx, cy),
                radii: (rx, ry),
                signs: (sx, sy),
                reverse,
                ts: vec![Q::zero(), Q::one()],
            });
        }
        let clips = plane
            .clips
            .iter()
            .map(|c| clip_region(c, scale))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(Self {
            h,
            near,
            bbox,
            corners,
            box_corners,
            clips,
        }))
    }

    fn rounded(&self, outer: bool) -> Vec<P> {
        let mut v = Vec::new();
        for i in 0..4 {
            match &self.corners[i] {
                Some(c) => v.extend(if outer { c.outer() } else { c.inner() }),
                None => v.push(self.box_corners[i].clone()),
            }
        }
        v
    }

    fn region(&self, px: i32, py: i32) -> Vec<Line> {
        let mut lines: Vec<Line> = self.h.pixel_lines(px, py).into_iter().collect();
        lines.push(self.h.near_line(&self.near));
        lines
    }

    /// The device polygons `inner ⊆ footprint ⊆ outer`, cut to the pixel.
    pub(crate) fn bounds(&self, px: i32, py: i32) -> (Vec<P>, Vec<P>) {
        let mut base = self.bbox.clone();
        for line in &self.region(px, py) {
            base = geom::clip(&base, line);
        }
        let one = |outer: bool| {
            let rr = self.rounded(outer);
            let mut poly = geom::clip_convex(&base, &rr);
            if self.corners.iter().all(Option::is_none) {
                poly.clone_from(&base);
            }
            let mut dev: Vec<P> = poly.iter().map(|p| self.h.map(p)).collect();
            for clip in &self.clips {
                dev = geom::clip_convex(&dev, clip);
            }
            dev
        };
        (one(false), one(true))
    }

    /// Refines every corner near the pixel; whether anything changed.
    pub(crate) fn refine(&mut self, px: i32, py: i32) -> bool {
        let region = self.region(px, py);
        let mut any = false;
        for c in self.corners.iter_mut().flatten() {
            any |= c.refine(&region);
        }
        any
    }

    /// Whether device point `d` lies in the exact footprint (closed).
    pub(crate) fn contains(&self, d: &P) -> bool {
        let Some((p, w)) = self.h.unmap(d) else {
            return false;
        };
        if w < self.near {
            return false;
        }
        if !geom::contains(&self.bbox, &p) {
            return false;
        }
        if self
            .corners
            .iter()
            .flatten()
            .any(|c| c.in_square(&p) && !c.inside(&p))
        {
            return false;
        }
        self.clips.iter().all(|c| geom::contains(c, d))
    }
}
