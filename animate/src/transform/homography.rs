//! [`Homography`]: the projective map of a plane drawn flat.

use std::ops::Mul;

use iced_core::{Point, Rectangle};

use super::affine::{Affine, enclosing};
use super::matrix3d::determinant3;

/// How close to the eye's plane a vertex may come before the part of a box
/// behind it is cut away, as a fraction of the largest positive `w` among
/// the box's corners — corners behind the eye never raise it: CSS cuts at `w = 0` (Transforms 2 §4.2); a vertex exactly
/// there is infinitely far away, so the cut is taken a hair in front of it
/// and whatever lands that far out is left to the clip. Relative, because
/// a homogeneous matrix scaled by any positive factor is the same map.
pub(super) const NEAR_W: f64 = 1e-6;

/// A projective map of the plane: what a [`Matrix3d`](super::Matrix3d)
/// draws the plane `z = 0` as, once depth is dropped.
///
/// A point `(x, y)` maps to `(X / W, Y / W)` where `(X, Y, W)` is the
/// matrix times `(x, y, 1)`. Only points with `W > 0` are in front of the
/// eye; a point with `W ≤ 0` has no image (CSS Transforms 2 §4.2), so
/// [`map_point`](Self::map_point) returns an `Option`.
///
/// The nine values are stored by rows: `X` is the first row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Homography {
    h: [f32; 9],
}

impl From<Affine> for Homography {
    #[allow(clippy::many_single_char_names)] // CSS's `matrix(a, b, c, d, e, f)`
    fn from(affine: Affine) -> Self {
        let [a, b, c, d, e, f] = affine.to_array();
        Self::new([a, c, e, b, d, f, 0.0, 0.0, 1.0])
    }
}

impl From<iced_core::Transformation> for Homography {
    /// The 2D part of an iced transformation; see [`Affine`]'s.
    fn from(transformation: iced_core::Transformation) -> Self {
        Self::from(Affine::from(transformation))
    }
}

impl Homography {
    /// The map that changes nothing.
    pub const IDENTITY: Self = Self::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    /// The map with these nine values, by rows: `X`, `Y`, then `W`.
    #[must_use]
    pub const fn new(rows: [f32; 9]) -> Self {
        Self { h: rows }
    }

    /// The nine values, by rows.
    #[must_use]
    pub const fn to_array(self) -> [f32; 9] {
        self.h
    }

    /// Whether every value is a finite number.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.h.iter().all(|value| value.is_finite())
    }

    /// The same map scaled so its `w` row is at most one in size: every
    /// positive multiple of a homography is the same map, and this one keeps
    /// what is computed from it (products, inverses, per-pixel gradients)
    /// within `f32`. Exact — unchanged — when the largest `w`-row
    /// coefficient is one already, as for every affine map; a map whose `w`
    /// row is zero is returned as it is.
    #[must_use]
    pub fn normalised(self) -> Self {
        let size = self.h[6].abs().max(self.h[7].abs()).max(self.h[8].abs());
        if size == 1.0 || !(size > 0.0 && size.is_finite()) {
            return self;
        }
        let size = f64::from(size);
        Self::new(self.wide().map(|v| (v / size) as f32))
    }

    /// This map, then `next`: the product `next * self`.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        next * self
    }

    fn wide(self) -> [f64; 9] {
        self.h.map(f64::from)
    }

    fn wide_determinant(self) -> f64 {
        determinant3(&self.wide())
    }

    /// The same map as an [`Affine`], when it is one: its `W` row is
    /// `(0, 0, w)` with `w > 0` and every scaled entry fits in `f32`. Exact
    /// when `w` is one, which every map built from a 2D matrix has.
    #[must_use]
    pub fn to_affine(self) -> Option<Affine> {
        let h = &self.h;
        if !(h[6] == 0.0 && h[7] == 0.0 && h[8] > 0.0 && self.is_finite()) {
            return None;
        }
        let w = h[8];
        let affine = if w == 1.0 {
            Affine::new(h[0], h[3], h[1], h[4], h[2], h[5])
        } else {
            Affine::new(h[0] / w, h[3] / w, h[1] / w, h[4] / w, h[2] / w, h[5] / w)
        };
        affine.is_finite().then_some(affine)
    }

    /// `W` at `point`: positive in front of the eye.
    #[must_use]
    pub fn w_at(self, point: Point) -> f32 {
        self.h[6] * point.x + self.h[7] * point.y + self.h[8]
    }

    fn homogeneous(self, point: Point) -> [f64; 3] {
        let h = self.wide();
        let (x, y) = (f64::from(point.x), f64::from(point.y));
        [
            h[0] * x + h[1] * y + h[2],
            h[3] * x + h[4] * y + h[5],
            h[6] * x + h[7] * y + h[8],
        ]
    }

    /// Where `point` goes; `None` when it lies behind the eye (`W ≤ 0`) or
    /// lands somewhere `f32` cannot hold.
    #[must_use]
    pub fn map_point(self, point: Point) -> Option<Point> {
        let [x, y, w] = self.homogeneous(point);
        if w.is_nan() || w <= 0.0 {
            return None;
        }
        let mapped = Point::new((x / w) as f32, (y / w) as f32);
        (mapped.x.is_finite() && mapped.y.is_finite()).then_some(mapped)
    }

    /// The map that undoes this one: a point's preimage, with `W > 0`
    /// exactly when that preimage lies in front of the eye. `None` when the
    /// map collapses the plane (a determinant of exactly zero), a value is
    /// not finite, or its inverse cannot be held in `f32`, as
    /// [`Affine::inverse`].
    ///
    /// The inverse is the true one, not merely one up to scale: `H⁻¹·(x, y,
    /// 1)` is `(u, v, 1) / W(u, v)`, so the sign of its `W` says on which
    /// side of the eye the point it finds lies.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let det = self.wide_determinant();
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let h = self.wide();
        let cofactor = |r0: usize, r1: usize, c0: usize, c1: usize| {
            h[r0 * 3 + c0] * h[r1 * 3 + c1] - h[r0 * 3 + c1] * h[r1 * 3 + c0]
        };
        let adjugate = [
            cofactor(1, 2, 1, 2),
            -cofactor(0, 2, 1, 2),
            cofactor(0, 1, 1, 2),
            -cofactor(1, 2, 0, 2),
            cofactor(0, 2, 0, 2),
            -cofactor(0, 1, 0, 2),
            cofactor(1, 2, 0, 1),
            -cofactor(0, 2, 0, 1),
            cofactor(0, 1, 0, 1),
        ];
        let inverse = Self::new(adjugate.map(|value| (value / det) as f32));
        let undoes = (inverse.wide_determinant() * det - 1.0).abs() < 1e-3;
        (inverse.is_finite() && undoes).then_some(inverse)
    }

    /// The map's Jacobian at `point`, `[a, b, c, d]` in [`Affine`]'s layout
    /// (`a = ∂x'/∂x`, `b = ∂y'/∂x`, `c = ∂x'/∂y`, `d = ∂y'/∂y`): the linear
    /// map a small neighbourhood of `point` goes through. Constant for an
    /// affine map; it changes from point to point under perspective, which
    /// is why every one-device-pixel ramp is measured with it per pixel.
    /// Not finite when `point` is at the eye's plane.
    #[must_use]
    pub fn jacobian_at(self, point: Point) -> [f32; 4] {
        let h = self.wide();
        let [x, y, w] = self.homogeneous(point);
        let w2 = w * w;
        [
            (h[0] * w - x * h[6]) / w2,
            (h[3] * w - y * h[6]) / w2,
            (h[1] * w - x * h[7]) / w2,
            (h[4] * w - y * h[7]) / w2,
        ]
        .map(|value| value as f32)
    }

    /// The part of `rect` in front of the eye, mapped: its corners cut
    /// against `W > 0` (CSS Transforms 2 §4.2), as a convex polygon of three
    /// to five vertices in order, or empty when the whole box is behind the
    /// eye. A vertex the cut makes lies just in front of the eye's plane and
    /// so very far out; callers intersect with a clip before sizing anything
    /// from it.
    #[must_use]
    pub fn clip_quad(self, rect: Rectangle) -> Vec<Point> {
        let corners = [
            Point::new(rect.x, rect.y),
            Point::new(rect.x + rect.width, rect.y),
            Point::new(rect.x + rect.width, rect.y + rect.height),
            Point::new(rect.x, rect.y + rect.height),
        ]
        .map(|corner| self.homogeneous(corner));
        clip_near(&corners)
            .into_iter()
            .map(|([x, y, w], _)| Point::new((x / w) as f32, (y / w) as f32))
            .collect()
    }

    /// The smallest axis-aligned rectangle containing the part of `rect` in
    /// front of the eye, mapped; `None` when nothing is in front or a vertex
    /// lands somewhere non-finite.
    #[must_use]
    pub fn map_bounds(self, rect: Rectangle) -> Option<Rectangle> {
        enclosing(&self.clip_quad(rect))
    }

    /// Which point of `local` lies under `point`, in the space this map
    /// draws into: the inverse map, for hit-testing. `None` when the point's
    /// preimage is behind the eye, outside `local`, or the map collapses the
    /// plane.
    #[must_use]
    pub fn to_local(self, local: Rectangle, point: Point) -> Option<Point> {
        let inverse = self.inverse()?;
        // Only what is drawn is hit: the part in front of the cut
        // `clip_quad` makes.
        if !in_front(inverse, self.near_cut_wide(local), point) {
            return None;
        }
        let inside = inverse.map_point(point)?;
        local.contains(inside).then_some(inside)
    }

    /// Whether `point`, in the space this map draws into, shows a point of
    /// the plane `rect` lies in that is in front of the cut at the eye's
    /// plane [`clip_quad`](Self::clip_quad), [`map_bounds`](Self::map_bounds)
    /// and [`to_local`](Self::to_local) make for `rect`: whose `w` reaches
    /// [`near_cut`](Self::near_cut). The one near-plane condition; a point
    /// that fails it is neither drawn nor hit.
    ///
    /// It is judged on the screen's side, through the inverse, as a
    /// renderer judges a pixel: the inverse's `w` there is `1 / w` of the
    /// point it finds, and must be positive and at most `1 / near_cut`.
    /// Near the cut `w` itself is a millionth of its largest, and measuring
    /// it from the point found — a point rounded to `f32` — would lose most
    /// of its digits; its reciprocal, measured from the screen point, keeps
    /// them.
    #[must_use]
    pub fn is_in_front(self, rect: Rectangle, point: Point) -> bool {
        self.inverse()
            .is_some_and(|inverse| in_front(inverse, self.near_cut_wide(rect), point))
    }

    /// The `w` a point of `rect` must reach to be drawn or hit: the cut in
    /// front of the eye that [`clip_quad`](Self::clip_quad),
    /// [`map_bounds`](Self::map_bounds) and [`to_local`](Self::to_local) all
    /// make, a millionth of the largest positive `w` among the corners.
    /// Positive infinity when no corner is in front of the eye.
    ///
    /// A renderer that samples through this map's inverse applies the same
    /// cut per pixel, as [`is_in_front`](Self::is_in_front) does: the
    /// inverse's `w` at a pixel is `1 / w` of the point it finds, so the
    /// pixel is drawn exactly when that `w` is positive and at most
    /// `1 / near_cut`.
    #[must_use]
    pub fn near_cut(self, rect: Rectangle) -> f32 {
        self.near_cut_wide(rect) as f32
    }

    fn near_cut_wide(self, rect: Rectangle) -> f64 {
        let corners = [
            Point::new(rect.x, rect.y),
            Point::new(rect.x + rect.width, rect.y),
            Point::new(rect.x + rect.width, rect.y + rect.height),
            Point::new(rect.x, rect.y + rect.height),
        ];
        near_w(corners.iter().map(|c| self.homogeneous(*c)[2]))
    }

    /// Whether `point` is over `local` mapped; see
    /// [`to_local`](Self::to_local).
    #[must_use]
    pub fn hits(self, local: Rectangle, point: Point) -> bool {
        self.to_local(local, point).is_some()
    }

    /// The affine map that draws `extent` closest to this one in the sense
    /// below, and an upper bound on how far apart the two put any point of
    /// `extent`.
    ///
    /// The affine map agrees with this one at the centre `c` of `extent` and
    /// is `(N(p) − H(c)·W(p)) / W(c) + H(c)`, where `N` is the map's
    /// numerator. The two differ by `|N(p) − H(c)·W(p)| · |W(c) − W(p)| /
    /// (W(p)·W(c))`, and each factor takes its extreme at a corner (the
    /// first is the norm of an affine function, the others are affine), so
    /// the bound is computed from the four corners alone. To that is added
    /// the rounding of drawing either map from `f32` — the affine map's
    /// coefficients narrowed and evaluated there, the projective one
    /// evaluated there — bounded by the sums of the magnitudes of their
    /// terms, which cancellation far from the origin can make far larger
    /// than any result. It is an upper bound, never an estimate: a map
    /// judged close enough by it is.
    /// Infinite when any corner is behind the eye or anything overflows.
    #[must_use]
    pub fn affine_approximation(self, extent: Rectangle) -> (Affine, f32) {
        let infinite = (Affine::IDENTITY, f32::INFINITY);
        if let Some(affine) = self.to_affine() {
            return (affine, 0.0);
        }
        let centre = extent.center();
        let [cx, cy, cw] = self.homogeneous(centre);
        if cw.is_nan() || cw <= 0.0 {
            return infinite;
        }
        let (hx, hy) = (cx / cw, cy / cw);
        let h = self.wide();
        // N'(p) = N(p) − H(c)·W(p), affine in p; A(p) = N'(p)/W(c) + H(c).
        let row = |r: usize, offset: f64| {
            [
                h[r * 3] - offset * h[6],
                h[r * 3 + 1] - offset * h[7],
                h[r * 3 + 2] - offset * h[8],
            ]
        };
        let (nx, ny) = (row(0, hx), row(1, hy));
        let affine = Affine::new(
            (nx[0] / cw) as f32,
            (ny[0] / cw) as f32,
            (nx[1] / cw) as f32,
            (ny[1] / cw) as f32,
            (nx[2] / cw + hx) as f32,
            (ny[2] / cw + hy) as f32,
        );

        let corners = [
            (extent.x, extent.y),
            (extent.x + extent.width, extent.y),
            (extent.x + extent.width, extent.y + extent.height),
            (extent.x, extent.y + extent.height),
        ]
        .map(|(x, y)| (f64::from(x), f64::from(y)));
        let (mut numerator, mut spread, mut nearest) = (0.0_f64, 0.0_f64, f64::INFINITY);
        for (x, y) in corners {
            let n = (nx[0] * x + nx[1] * y + nx[2]).hypot(ny[0] * x + ny[1] * y + ny[2]);
            let w = h[6] * x + h[7] * y + h[8];
            numerator = numerator.max(n);
            spread = spread.max((cw - w).abs());
            nearest = nearest.min(w);
        }
        if nearest.is_nan() || nearest <= 0.0 {
            return infinite;
        }
        // Plus rounding, which the two maps' large terms can make far larger
        // than their results: far from the origin `x + e` may be `1e8 − 1e8`.
        // Both are drawn from `f32`: the affine map's coefficients are
        // narrowed to it and evaluated there, and the projective one is
        // evaluated there too (the GPU path). Each evaluation is within a few
        // units of `f32` rounding of the sum of the magnitudes of its terms;
        // those sums are convex (or, over `w`, bounded by the nearest corner)
        // and so take their extremes at the corners.
        let narrow = affine.to_array().map(f64::from);
        let mut affine_terms = 0.0_f64;
        let mut projective_terms = 0.0_f64;
        for (x, y) in corners {
            for row in [
                [narrow[0], narrow[2], narrow[4]],
                [narrow[1], narrow[3], narrow[5]],
            ] {
                affine_terms =
                    affine_terms.max((row[0] * x).abs() + (row[1] * y).abs() + row[2].abs());
            }
            let w = h[6] * x + h[7] * y + h[8];
            let w_terms = (h[6] * x).abs() + (h[7] * y).abs() + h[8].abs();
            for r in [0, 1] {
                let top = h[r * 3] * x + h[r * 3 + 1] * y + h[r * 3 + 2];
                let top_terms =
                    (h[r * 3] * x).abs() + (h[r * 3 + 1] * y).abs() + h[r * 3 + 2].abs();
                projective_terms =
                    projective_terms.max((top_terms + (top / w).abs() * w_terms) / nearest);
            }
        }
        let rounding = 4.0 * f64::from(f32::EPSILON) * (affine_terms + projective_terms);
        let bound = (numerator * spread / (nearest * cw) + rounding) as f32;
        if bound.is_finite() && affine.is_finite() {
            (affine, bound)
        } else {
            infinite
        }
    }
}

impl Mul for Homography {
    type Output = Self;

    /// The product in `f64`, rounded once to `f32`: `rhs` applies first,
    /// then `self`.
    ///
    /// A chain of products whose `w` row drifts far from unit size (past
    /// 2^±32) is brought back by a power of two, in `f64` before the
    /// rounding: every positive multiple is the same map, and a power of
    /// two scales exactly, so the rounded product is the same map rounded
    /// the same way, only nearer one. Inside that range the product is left
    /// as it is: drawing and hit testing both build their maps through this
    /// product and compare `w` against the same near plane, so they must
    /// see the same numbers (a unit normalisation here made them disagree
    /// at the near cut they share; see
    /// `drawing_and_hit_testing_share_the_near_cut` in `transform3d.rs`).
    fn mul(self, rhs: Self) -> Self {
        /// How far the `w` row may drift from unit size before a product
        /// is brought back: 2^32 either way.
        const DRIFT: f64 = 4_294_967_296.0;
        let (a, b) = (self.wide(), rhs.wide());
        let mut out = [0.0_f64; 9];
        for row in 0..3 {
            for column in 0..3 {
                out[row * 3 + column] = (0..3).map(|k| a[row * 3 + k] * b[k * 3 + column]).sum();
            }
        }
        let size = out[6].abs().max(out[7].abs()).max(out[8].abs());
        if size.is_finite() && size > 0.0 && !(1.0 / DRIFT..=DRIFT).contains(&size) {
            // 2^-k with k the exponent of `size`: exact in `f64`.
            let scale = 2.0_f64.powi(-(size.log2().round() as i32));
            out = out.map(|v| v * scale);
        }
        Self::new(out.map(|v| v as f32))
    }
}

/// The part of a convex polygon of homogeneous points in front of the
/// eye's plane: Sutherland–Hodgman against `w ≥ near`, `near` from
/// [`near_w`], before any division. The one cut the clip, the bounds, the
/// scene's fragments and (through `near_w`) the hit test share. The last
/// coordinate of each point is its `w`.
///
/// A vertex the cut makes is placed from the endpoint of its edge nearer
/// the plane, `t = (near − w_n) / (w_f − w_n)` in `f64`, and given exactly
/// `w = near`: interpolating `w` itself from a far endpoint, deep behind
/// the eye, would cancel it to zero and send the vertex to infinity.
///
/// Hands on the vertices in order, each with the edge of `polygon` the edge
/// from it to the next runs along (`Some(i)`: from vertex `i` to the next),
/// or `None` for the cut.
fn clip_near_with<const N: usize>(
    polygon: &[[f64; N]],
    mut push: impl FnMut([f64; N], Option<usize>),
) {
    let w = N - 1;
    let near = near_w(polygon.iter().map(|p| p[w]));
    if !near.is_finite() {
        return;
    }
    for (i, current) in polygon.iter().enumerate() {
        let next = polygon[(i + 1) % polygon.len()];
        let (inside, next_inside) = (current[w] >= near, next[w] >= near);
        if inside {
            push(*current, Some(i));
        }
        if inside != next_inside {
            let (nearer, farther) = if (current[w] - near).abs() <= (next[w] - near).abs() {
                (current, &next)
            } else {
                (&next, current)
            };
            let t = (near - nearer[w]) / (farther[w] - nearer[w]);
            let mut cut = *nearer;
            for k in 0..w {
                cut[k] = nearer[k] + (farther[k] - nearer[k]) * t;
            }
            cut[w] = near;
            // Leaving, the edge from here runs along the cut; entering, it
            // is the rest of the edge being entered.
            push(cut, (!inside).then_some(i));
        }
    }
}

/// The part of a convex polygon of homogeneous points (the last coordinate
/// of each is its `w`) in front of the eye: the one near cut the scene's
/// ordering, clips, bounds and hit test all share, cut before any division.
/// Each vertex comes with the edge of `polygon` the edge from it to the next
/// runs along (`Some(i)`: from vertex `i` to the next), or `None` for the
/// cut. Empty when nothing is in front.
#[must_use]
pub fn clip_near_edges<const N: usize>(polygon: &[[f64; N]]) -> Vec<([f64; N], Option<usize>)> {
    let mut out = Vec::with_capacity(polygon.len() + 1);
    clip_near_with(polygon, |v, edge| out.push((v, edge)));
    out
}

pub(super) fn clip_near<const N: usize>(polygon: &[[f64; N]]) -> Vec<([f64; N], bool)> {
    let mut out = Vec::with_capacity(polygon.len() + 1);
    clip_near_with(polygon, |v, edge| out.push((v, edge.is_none())));
    out
}

/// Allocation-free [`clip_near`] for a 4-corner quad: returns the clipped
/// vertices (with whether each outgoing edge is the near cut) and their count.
pub(super) fn clip_near_quad<const N: usize>(
    corners: &[[f64; N]; 4],
) -> ([([f64; N], bool); 8], usize) {
    let mut out = [([0.0; N], false); 8];
    let mut len = 0;
    clip_near_with(corners, |v, edge| {
        out[len] = (v, edge.is_none());
        len += 1;
    });
    (out, len)
}

/// The `w` a point must reach to count as in front of the eye, for a box
/// whose corners have the homogeneous `w`s given: [`NEAR_W`] of the largest
/// positive one, so the cut scales with the map (any positive multiple of
/// it is the same map) and a corner behind the eye, however far, never
/// lifts it above what is in front. Positive infinity when no corner is in
/// front, so that nothing is. The clip, the bounds, the scene's fragments
/// and the hit test all cut here, so whatever hits is drawn.
/// [`Homography::is_in_front`] with the map's `inverse` and the cut `near`
/// in hand.
fn in_front(inverse: Homography, near: f64, point: Point) -> bool {
    let w = inverse.homogeneous(point)[2];
    w > 0.0 && w * near <= 1.0
}

pub(super) fn near_w(ws: impl Iterator<Item = f64>) -> f64 {
    let mut largest = 0.0_f64;
    for w in ws {
        if w.is_nan() {
            return f64::INFINITY;
        }
        if w > largest {
            largest = w;
        }
    }
    if largest > 0.0 {
        NEAR_W * largest
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use crate::transform::Matrix3d;
    use iced_core::{Degrees, Size};

    /// A product of maps each scaled far below one is the map itself, not
    /// zero: products are normalised in `f64` (exact: a scaled identity).
    fn square(size: f32) -> Rectangle {
        Rectangle::new(Point::new(-size / 2.0, -size / 2.0), Size::new(size, size))
    }

    /// A chain whose `w` row drifts far from unit size is brought back by
    /// a power of two (exact: the same map); one inside the range is left
    /// bit for bit as the plain product.
    #[test]
    fn a_drifting_product_is_brought_back_exactly() {
        let tiny = Homography::new([1e-14, 0.0, 0.0, 0.0, 1e-14, 0.0, 0.0, 0.0, 1e-14]);
        let tilted = Homography::new([1.0, 0.2, 3.0, -0.1, 1.0, 2.0, 0.001, 0.002, 1.0]);
        let product = tiny * tilted;
        let w = product.to_array();
        let size = w[6].abs().max(w[7].abs()).max(w[8].abs());
        assert!(
            (2.0_f32.powi(-32)..=2.0_f32.powi(32)).contains(&size),
            "w row size {size}"
        );
        let p = Point::new(12.0, -30.0);
        let (got, want) = (product.map_point(p).unwrap(), tilted.map_point(p).unwrap());
        // f32 products: a few ulps apart at most.
        assert!((got.x - want.x).abs() < 1e-4 && (got.y - want.y).abs() < 1e-4);
        // Inside the range: exactly the plain product.
        let near = Homography::new([3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0]) * tilted;
        let plain = tilted.to_array().map(|v| (f64::from(v) * 3.0) as f32);
        assert_eq!(near.to_array(), plain);
    }

    #[test]
    fn an_affine_homography_is_its_affine() {
        let affine = Affine::new(2.0, 0.5, -1.0, 3.0, 7.0, -4.0);
        let h = Homography::from(affine);
        assert_eq!(h.to_affine(), Some(affine));
        let p = Point::new(3.0, -2.0);
        assert_eq!(h.map_point(p), Some(affine.map_point(p)));
        assert_eq!(h.jacobian_at(p), [2.0, 0.5, -1.0, 3.0]);
        assert_eq!(h.affine_approximation(square(10.0)).1, 0.0);
    }

    /// A homogeneous matrix scaled by any positive factor is the same map:
    /// neither the cut at the eye's plane nor the singularity test may
    /// depend on that scale.
    #[test]
    fn a_scaled_homogeneous_matrix_is_the_same_map() {
        let m = Matrix3d::with_perspective(Some(300.0)) * Matrix3d::with_rotation_y(Degrees(30.0));
        for factor in [1e-7_f32, 1e-3, 1e3] {
            let scaled = Matrix3d::new(m.to_array().map(|v| v * factor));
            let (h, k) = (m.flatten(), scaled.flatten());
            let rect = square(100.0);
            assert_eq!(
                k.clip_quad(rect).len(),
                h.clip_quad(rect).len(),
                "×{factor}"
            );
            let inverse = k
                .inverse()
                .unwrap_or_else(|| panic!("×{factor}: invertible"));
            let p = Point::new(10.0, -20.0);
            let drawn = k.map_point(p).expect("in front");
            let back = inverse.map_point(drawn).expect("in front");
            assert!(
                (back.x - p.x).abs() < 1e-2 && (back.y - p.y).abs() < 1e-2,
                "×{factor}"
            );
            assert!(
                scaled.inverse().is_some(),
                "×{factor}: the 4×4 is invertible"
            );
        }
    }

    /// Far from the origin, large terms of the maps
    /// cancel; the bound must cover their rounding — the affine map's
    /// coefficients narrowed to `f32` and evaluated there — not only the
    /// size of the result.
    #[test]
    fn the_bound_covers_cancellation_far_from_the_origin() {
        let h = Homography::new([1.0, 0.0, -1e8, 0.0, 1.0, 0.0, 3e-9, 0.0, 1.0]);
        let extent = Rectangle::new(Point::new(1e8, 0.0), Size::new(32.0, 32.0));
        let (affine, bound) = h.affine_approximation(extent);
        let wide = h.to_array().map(f64::from);
        let mut worst = 0.0_f64;
        for i in 0..=16 {
            for j in 0..=16 {
                let p = Point::new(1e8 + i as f32 * 2.0, j as f32 * 2.0);
                let (x, y) = (f64::from(p.x), f64::from(p.y));
                let w = wide[6] * x + wide[7] * y + wide[8];
                let exact = (
                    (wide[0] * x + wide[1] * y + wide[2]) / w,
                    (wide[3] * x + wide[4] * y + wide[5]) / w,
                );
                let drawn = affine.map_point(p);
                worst =
                    worst.max((f64::from(drawn.x) - exact.0).hypot(f64::from(drawn.y) - exact.1));
            }
        }
        assert!(
            f64::from(bound) >= worst,
            "bound {bound} < measured {worst}"
        );
    }

    #[test]
    fn normalising_keeps_the_map_and_leaves_affine_ones_exact() {
        let affine = Homography::from(Affine::new(2.0, 0.5, -1.0, 3.0, 7.0, -4.0));
        assert_eq!(affine.normalised(), affine);
        let m = (Matrix3d::with_perspective(Some(300.0))
            * Matrix3d::with_rotation_y(Degrees(30.0)))
        .flatten();
        for factor in [1e-20_f32, 1e20] {
            let scaled = Homography::new(m.to_array().map(|v| v * factor)).normalised();
            let w = scaled.to_array();
            assert!((w[6].abs().max(w[7].abs()).max(w[8].abs()) - 1.0).abs() < 1e-6);
            let p = Point::new(12.0, -30.0);
            let (a, b) = (m.map_point(p).unwrap(), scaled.map_point(p).unwrap());
            assert!((a.x - b.x).abs() < 1e-3 && (a.y - b.y).abs() < 1e-3);
        }
    }

    /// Corners behind the eye must not raise the cut
    /// above everything in front of it. A box whose visible sliver is close
    /// to the eye's plane keeps it; what hits is what is drawn.
    #[test]
    fn corners_behind_the_eye_never_erase_what_is_in_front() {
        let h = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1e-5]);
        let rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let point = h.map_point(Point::new(5e-6, 5e-6)).expect("in front");
        assert!(
            (point.x - 1.0).abs() < 1e-3 && (point.y - 1.0).abs() < 1e-3,
            "{point:?}"
        );
        assert!(h.hits(rect, point));
        let polygon = h.clip_quad(rect);
        assert!(polygon.len() >= 3, "the visible part is kept: {polygon:?}");
        let bounds = h.map_bounds(rect).expect("in front");
        assert!(bounds.contains(point), "{bounds:?}");
    }

    /// The intersection with the cut must keep its
    /// `w` — exactly the cut's — however far behind the eye the other end
    /// of the edge is.
    #[test]
    fn the_cut_keeps_its_w_against_a_distant_corner_behind_the_eye() {
        let h = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1e-8]);
        let rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let point = Point::new(1.0, 1.0);
        assert!(h.hits(rect, point));
        let polygon = h.clip_quad(rect);
        assert!(polygon.len() >= 3, "{polygon:?}");
        assert!(
            polygon.iter().all(|p| p.x.is_finite() && p.y.is_finite()),
            "{polygon:?}"
        );
        let bounds = h.map_bounds(rect).expect("in front");
        assert!(bounds.contains(point), "{bounds:?}");
    }

    #[test]
    fn products_compose_like_the_matrices_they_flatten() {
        let a = Matrix3d::with_perspective(Some(300.0)) * Matrix3d::with_rotation_y(Degrees(30.0));
        let b = Homography::from(Affine::new(2.0, 0.0, 0.0, 2.0, 5.0, -3.0));
        let p = Point::new(12.0, -7.0);
        let composed = (b * a.flatten()).map_point(p).unwrap();
        let stepwise = b.map_point(a.flatten().map_point(p).unwrap()).unwrap();
        assert!((composed.x - stepwise.x).abs() < 1e-3 && (composed.y - stepwise.y).abs() < 1e-3);
        assert_eq!(a.flatten().then(b), b * a.flatten());
    }

    /// `rotateX` without perspective draws as an affine map: the 2D fast
    /// path holds for it.
    #[test]
    fn a_turn_without_perspective_draws_affine() {
        let h = Matrix3d::with_rotation_x(Degrees(60.0)).flatten();
        let affine = h.to_affine().expect("no perspective row");
        let p = affine.map_point(Point::new(0.0, 10.0));
        assert!((p.y - 5.0).abs() < 1e-5);
    }

    #[test]
    fn the_inverse_finds_the_preimage_in_front_of_the_eye() {
        let m = Matrix3d::with_perspective(Some(300.0)) * Matrix3d::with_rotation_y(Degrees(50.0));
        let h = m.flatten();
        let inverse = h.inverse().expect("invertible");
        for (x, y) in [(10.0, 20.0), (-90.0, 5.0), (80.0, -60.0)] {
            let p = Point::new(x, y);
            let drawn = h.map_point(p).expect("in front");
            let back = inverse.map_point(drawn).expect("found again");
            assert!(
                (back.x - x).abs() < 1e-2 && (back.y - y).abs() < 1e-2,
                "{back:?}"
            );
        }
    }

    /// CSS Transforms 2 §4.2's last example: a 100 px box rotated 45° about
    /// y (its right edge swinging towards the viewer, `rotateY(-45deg)` by
    /// §16) under `perspective(50px)` loses its right part behind the eye.
    #[test]
    fn the_part_behind_the_eye_is_cut_away() {
        let m = Matrix3d::with_perspective(Some(50.0)) * Matrix3d::with_rotation_y(Degrees(-45.0));
        let h = m.flatten();
        let rect = Rectangle::new(Point::new(-100.0, -50.0), Size::new(200.0, 100.0));
        let polygon = h.clip_quad(rect);
        assert_eq!(polygon.len(), 4, "{polygon:?}");
        // The kept part reaches very far to the right.
        assert!(polygon.iter().any(|p| p.x > 1e4), "{polygon:?}");
        // The point (100, -50) has W < 0: no image.
        assert!(h.w_at(Point::new(100.0, -50.0)) < 0.0);
        assert_eq!(h.map_point(Point::new(100.0, -50.0)), None);
    }

    #[test]
    fn a_box_wholly_behind_the_eye_has_no_image() {
        // translateZ(100px) under perspective(50px): behind the viewer.
        let m =
            Matrix3d::with_perspective(Some(50.0)) * Matrix3d::with_translation(0.0, 0.0, 100.0);
        let h = m.flatten();
        assert_eq!(h.clip_quad(square(100.0)), Vec::<Point>::new());
        assert_eq!(h.map_bounds(square(100.0)), None);
        assert!(!h.hits(square(100.0), Point::new(0.0, 0.0)));
    }

    #[test]
    fn one_corner_behind_makes_a_pentagon_and_three_a_triangle() {
        // W = 1 − 0.01·x − 0.01·y: negative past the line x + y = 100.
        let h = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.01, -0.01, 1.0]);
        let one = Rectangle::new(Point::new(0.0, 0.0), Size::new(80.0, 80.0));
        assert_eq!(h.clip_quad(one).len(), 5);
        let three = Rectangle::new(Point::new(40.0, 40.0), Size::new(80.0, 80.0));
        assert_eq!(h.clip_quad(three).len(), 3);
    }

    #[test]
    fn the_jacobian_matches_finite_differences() {
        let h = (Matrix3d::with_perspective(Some(400.0))
            * Matrix3d::with_rotation([1.0, 1.0, 0.0], Degrees(35.0)))
        .flatten();
        let p = Point::new(30.0, -20.0);
        let [a, b, c, d] = h.jacobian_at(p);
        let step = 1e-2;
        let at = |dx: f32, dy: f32| h.map_point(Point::new(p.x + dx, p.y + dy)).unwrap();
        let (x1, x0) = (at(step, 0.0), at(-step, 0.0));
        let (y1, y0) = (at(0.0, step), at(0.0, -step));
        let fd = [
            (x1.x - x0.x) / (2.0 * step),
            (x1.y - x0.y) / (2.0 * step),
            (y1.x - y0.x) / (2.0 * step),
            (y1.y - y0.y) / (2.0 * step),
        ];
        for (got, want) in [a, b, c, d].iter().zip(fd) {
            assert!((got - want).abs() < 1e-2, "{got} vs {want}");
        }
    }

    /// The bound is an upper bound: never below the deviation actually
    /// sampled over the extent.
    #[test]
    fn the_affine_bound_is_never_below_the_true_deviation() {
        for (distance, angle) in [(2000.0, 5.0), (500.0, 30.0), (1e6, 1.0), (300.0, 60.0)] {
            let h = (Matrix3d::with_perspective(Some(distance))
                * Matrix3d::with_rotation_y(Degrees(angle)))
            .flatten();
            let extent = square(200.0);
            let (affine, bound) = h.affine_approximation(extent);
            let mut worst = 0.0_f32;
            for i in 0..=20 {
                for j in 0..=20 {
                    let p = Point::new(-100.0 + i as f32 * 10.0, -100.0 + j as f32 * 10.0);
                    let (a, b) = (h.map_point(p).unwrap(), affine.map_point(p));
                    worst = worst.max((a.x - b.x).hypot(a.y - b.y));
                }
            }
            assert!(
                bound >= worst * 0.999,
                "{distance} {angle}: {bound} < {worst}"
            );
            assert!(bound.is_finite());
        }
        // A very distant eye is within a 64th of a pixel over a small box.
        let far = (Matrix3d::with_perspective(Some(1e7)) * Matrix3d::with_rotation_y(Degrees(1.0)))
            .flatten();
        assert!(far.affine_approximation(square(100.0)).1 < 1.0 / 64.0);
    }

    #[test]
    fn behind_the_eye_or_broken_is_never_nearly_affine() {
        let m = Matrix3d::with_perspective(Some(50.0)) * Matrix3d::with_rotation_y(Degrees(-45.0));
        let rect = Rectangle::new(Point::new(-100.0, -50.0), Size::new(200.0, 100.0));
        assert_eq!(m.flatten().affine_approximation(rect).1, f32::INFINITY);
        let broken = Homography::new([f32::NAN, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(broken.affine_approximation(rect).1, f32::INFINITY);
        assert_eq!(broken.inverse(), None);
        assert_eq!(broken.map_point(Point::ORIGIN), None);
    }

    #[test]
    fn to_affine_returns_none_when_division_by_w_overflows_f32() {
        let overflowing = Homography::new([10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 1e-38]);
        assert!(overflowing.is_finite());
        assert_eq!(overflowing.to_affine(), None);

        let scaled = Homography::new([4.0, 0.0, 6.0, 0.0, 8.0, -2.0, 0.0, 0.0, 2.0]);
        assert_eq!(
            scaled.to_affine(),
            Some(Affine::new(2.0, 0.0, 0.0, 4.0, 3.0, -1.0))
        );
    }

    #[test]
    fn near_w_and_clip_quad_reject_nan_corners() {
        assert_eq!(near_w([1.0, f64::NAN, 2.0, 1.0].into_iter()), f64::INFINITY);
        assert_eq!(near_w([f64::NAN].into_iter()), f64::INFINITY);

        // A perspective homography with a NaN corner in the rect produces a
        // NaN `w` for some corners and finite `w = 1` for others; `clip_quad`
        // must reject the quad cleanly rather than emitting NaN vertices.
        let h = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.01, 0.0, 1.0]);
        let rect_with_nan_width = Rectangle::new(Point::new(0.0, 0.0), Size::new(f32::NAN, 10.0));
        assert_eq!(h.clip_quad(rect_with_nan_width), Vec::<Point>::new());
        assert_eq!(h.map_bounds(rect_with_nan_width), None);
        assert!(!h.hits(rect_with_nan_width, Point::ORIGIN));

        // A homography with NaN in its W row also rejects cleanly.
        let nan_w = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, f32::NAN, 0.0, 1.0]);
        assert_eq!(nan_w.clip_quad(square(10.0)), Vec::<Point>::new());
    }
}
