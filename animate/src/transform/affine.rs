//! [`Affine`]: a 2D affine map and the arithmetic every backend shares.

use std::ops::Mul;

use iced_core::{Point, Radians, Rectangle, Transformation, Vector};

use super::decompose::Decomposed;

/// The smallest axis-aligned rectangle containing `points`; `None` for no
/// points, or when a point or the size is not finite (`f32::min` and
/// `f32::max` would drop a NaN and leave a point out).
pub(super) fn enclosing(points: &[Point]) -> Option<Rectangle> {
    let first = *points.first()?;
    if !points.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return None;
    }
    let (mut min, mut max) = (first, first);
    for p in &points[1..] {
        min = Point::new(min.x.min(p.x), min.y.min(p.y));
        max = Point::new(max.x.max(p.x), max.y.max(p.y));
    }
    let size = iced_core::Size::new(max.x - min.x, max.y - min.y);
    (size.width.is_finite() && size.height.is_finite()).then(|| Rectangle::new(min, size))
}

/// A 2D affine map: CSS's `matrix(a, b, c, d, e, f)`.
///
/// A point `(x, y)` maps to `(a·x + c·y + e, b·x + d·y + f)`. The y axis
/// points down, as on screen, so a positive [`with_rotation`] turns
/// clockwise, exactly as CSS's `rotate()` does.
///
/// Products follow the usual matrix convention and iced's own
/// [`Transformation`]: in `outer * inner`, `inner` applies first.
/// [`then`](Self::then) reads in application order instead.
///
/// [`with_rotation`]: Self::with_rotation
// The coefficients carry CSS's own single-letter names throughout.
#[allow(clippy::many_single_char_names)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}

impl Default for Affine {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[allow(clippy::many_single_char_names)] // CSS's `matrix(a, b, c, d, e, f)`
impl Affine {
    /// The map that changes nothing.
    pub const IDENTITY: Self = Self::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);

    /// CSS `matrix(a, b, c, d, e, f)`.
    #[must_use]
    pub const fn new(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Self {
        Self { a, b, c, d, e, f }
    }

    /// A translation by `offset`: CSS `translate()`.
    #[must_use]
    pub const fn with_translation(offset: Vector) -> Self {
        Self::new(1.0, 0.0, 0.0, 1.0, offset.x, offset.y)
    }

    /// A scale by `x` and `y` about the origin: CSS `scale(x, y)`. Negative
    /// factors mirror; zero collapses.
    #[must_use]
    pub const fn with_scale(x: f32, y: f32) -> Self {
        Self::new(x, 0.0, 0.0, y, 0.0, 0.0)
    }

    /// A rotation about the origin, clockwise on screen: CSS `rotate()`.
    #[must_use]
    pub fn with_rotation(angle: impl Into<Radians>) -> Self {
        let (sin, cos) = angle.into().0.sin_cos();
        Self::new(cos, sin, -sin, cos, 0.0, 0.0)
    }

    /// A skew by `x` along the x axis and `y` along the y axis: CSS
    /// `skew(x, y)`, the matrix `[1, tan(y), tan(x), 1, 0, 0]`.
    #[must_use]
    pub fn with_skew(x: impl Into<Radians>, y: impl Into<Radians>) -> Self {
        Self::new(1.0, y.into().0.tan(), x.into().0.tan(), 1.0, 0.0, 0.0)
    }

    /// The six coefficients, in `matrix()` order: `[a, b, c, d, e, f]`.
    #[must_use]
    pub const fn to_array(self) -> [f32; 6] {
        [self.a, self.b, self.c, self.d, self.e, self.f]
    }

    /// The translation part: where the origin goes.
    #[must_use]
    pub const fn translation(self) -> Vector {
        Vector::new(self.e, self.f)
    }

    /// This map, then `next`: the product `next * self`.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        next * self
    }

    /// This map applied about `origin` rather than about `(0, 0)`:
    /// `T(origin) · self · T(−origin)`, which leaves `origin` where it is.
    #[must_use]
    pub fn around(self, origin: Point) -> Self {
        let to = Self::with_translation(Vector::new(origin.x, origin.y));
        let back = Self::with_translation(Vector::new(-origin.x, -origin.y));
        to * self * back
    }

    /// The determinant of the linear part: the factor areas scale by,
    /// negative when the map mirrors.
    ///
    /// Computed in `f64`, so coefficients whose products overflow `f32`
    /// still give the right sign and size (an infinite one past `f32::MAX`)
    /// rather than `NaN`.
    #[must_use]
    pub fn determinant(self) -> f32 {
        self.wide_determinant() as f32
    }

    /// [`determinant`](Self::determinant) at full width: no product of two
    /// `f32`s overflows `f64`, and each is exact there.
    fn wide_determinant(self) -> f64 {
        f64::from(self.a) * f64::from(self.d) - f64::from(self.b) * f64::from(self.c)
    }

    /// Whether every coefficient is a finite number.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.to_array().iter().all(|value| value.is_finite())
    }

    /// Whether the map has no [inverse](Self::inverse): it collapses the
    /// plane onto a line or a point (determinant exactly zero), has a
    /// non-finite coefficient, or its inverse is past `f32`. However small,
    /// a map that can be undone is not singular: CSS falls back to a
    /// discrete blend only for a matrix with no inverse.
    #[must_use]
    pub fn is_singular(self) -> bool {
        self.inverse().is_none()
    }

    /// The map that undoes this one; `None` when the determinant is zero or
    /// a coefficient is not finite, and when the inverse cannot be held in
    /// `f32`: a coefficient past `f32::MAX`, or so small that it rounds away
    /// and leaves a map that undoes nothing.
    ///
    /// Solved in `f64`, so a map as large as `scale(1e20)` (whose
    /// determinant overflows `f32`) still finds its exact inverse.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        let det = self.wide_determinant();
        if !self.is_finite() || det == 0.0 || !det.is_finite() {
            return None;
        }
        let [a, b, c, d, e, f] = self.to_array().map(f64::from);
        let (ia, ib, ic, id) = (d / det, -b / det, -c / det, a / det);
        let ie = -(ia * e + ic * f);
        let i_f = -(ib * e + id * f);
        let inverse = Self::new(
            ia as f32, ib as f32, ic as f32, id as f32, ie as f32, i_f as f32,
        );

        // Narrowed to `f32`, the inverse must still be one: finite, and
        // with the reciprocal determinant, which a coefficient that
        // overflowed or underflowed would break.
        let undoes = (inverse.wide_determinant() * det - 1.0).abs() < 1e-3;
        (inverse.is_finite() && undoes).then_some(inverse)
    }

    /// Where `point` goes.
    #[must_use]
    pub fn map_point(self, point: Point) -> Point {
        Point::new(
            self.a * point.x + self.c * point.y + self.e,
            self.b * point.x + self.d * point.y + self.f,
        )
    }

    /// Where `vector` goes: the linear part only, a direction has no
    /// position to translate.
    #[must_use]
    pub fn map_vector(self, vector: Vector) -> Vector {
        Vector::new(
            self.a * vector.x + self.c * vector.y,
            self.b * vector.x + self.d * vector.y,
        )
    }

    /// The four corners of `rect` mapped, in the order top-left, top-right,
    /// bottom-right, bottom-left of the rectangle before the map.
    #[must_use]
    pub fn map_quad(self, rect: Rectangle) -> [Point; 4] {
        [
            Point::new(rect.x, rect.y),
            Point::new(rect.x + rect.width, rect.y),
            Point::new(rect.x + rect.width, rect.y + rect.height),
            Point::new(rect.x, rect.y + rect.height),
        ]
        .map(|corner| self.map_point(corner))
    }

    /// The smallest axis-aligned rectangle containing `rect` mapped; `None`
    /// when a corner lands at a non-finite point (the map overflowed `f32`
    /// on finite input, or was not finite to begin with).
    #[must_use]
    pub fn map_bounds(self, rect: Rectangle) -> Option<Rectangle> {
        enclosing(&self.map_quad(rect))
    }

    /// Whether the linear part is exactly the identity: the map only moves
    /// things.
    ///
    /// Exact, with no tolerance: a coefficient a hair off moves content by
    /// that hair times its distance from the origin, which across a large
    /// layer is no hair at all. To ask whether a map is *close enough* to a
    /// simpler one, measure the difference where it matters with
    /// [`deviation_from`](Self::deviation_from).
    #[must_use]
    pub fn is_translation(self) -> bool {
        self.a == 1.0 && self.d == 1.0 && self.b == 0.0 && self.c == 0.0
    }

    /// Whether the map keeps horizontal lines exactly horizontal and
    /// vertical ones vertical: no rotation and no skew. Scales, including
    /// negative ones, qualify. Exact, like [`is_translation`](Self::is_translation):
    /// a half turn computed in floating point is not.
    #[must_use]
    pub fn is_axis_aligned(self) -> bool {
        self.b == 0.0 && self.c == 0.0
    }

    /// The same map as an iced [`Transformation`], which can express a
    /// translation and a uniform, positive scale only; `None` for anything
    /// else (a rotation, a skew, a mirror, a non-uniform scale), however
    /// slight. Exact: the transformation returned is this map.
    #[must_use]
    pub fn to_transformation(self) -> Option<Transformation> {
        let uniform =
            self.is_axis_aligned() && self.a == self.d && self.a > 0.0 && self.is_finite();

        uniform.then(|| Transformation::translate(self.e, self.f) * Transformation::scale(self.a))
    }

    /// The farthest any point of `rect` lands under this map from where
    /// `other` puts it.
    ///
    /// The difference of two affine maps is affine, so the farthest point is
    /// a corner. This is how to decide whether a map can stand in for
    /// another over content of a given extent: in the units the maps draw
    /// into, typically logical or device pixels.
    ///
    /// Infinite when either map sends a corner to a non-finite point, or the
    /// two disagree by more than `f32` holds: two maps that cannot be
    /// compared are never close.
    #[must_use]
    pub fn deviation_from(self, other: Self, rect: Rectangle) -> f32 {
        self.map_quad(rect)
            .iter()
            .zip(other.map_quad(rect))
            .map(|(mine, theirs)| (mine.x - theirs.x).hypot(mine.y - theirs.y))
            .fold(0.0, |farthest, distance| {
                // Not `f32::max`, which would drop a NaN.
                if distance.is_finite() {
                    farthest.max(distance)
                } else {
                    f32::INFINITY
                }
            })
    }

    /// Which point of `local` lies under `point`, a point in the space this
    /// map draws into: the inverse map, for hit-testing a transformed box.
    ///
    /// `None` when `point` is outside the mapped rectangle, and when the map
    /// is singular, since a collapsed box covers nothing that can be hit.
    /// The edges count as inside, like [`Rectangle::contains`].
    #[must_use]
    pub fn to_local(self, local: Rectangle, point: Point) -> Option<Point> {
        let inside = self.inverse()?.map_point(point);
        local.contains(inside).then_some(inside)
    }

    /// Whether `point`, in the space this map draws into, is over `local`
    /// mapped. The same test as [`to_local`](Self::to_local).
    #[must_use]
    pub fn hits(self, local: Rectangle, point: Point) -> bool {
        self.to_local(local, point).is_some()
    }

    /// The decomposition CSS interpolates a matrix through (CSS Transforms 1
    /// §11.2.1, "unmatrix"). Exact: [`Decomposed::recompose`] gives this map
    /// back, up to rounding.
    #[must_use]
    pub fn decompose(self) -> Decomposed {
        Decomposed::of(self)
    }
}

impl Mul for Affine {
    type Output = Self;

    /// The matrix product: `rhs` applies first, then `self`.
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.a * rhs.a + self.c * rhs.b,
            self.b * rhs.a + self.d * rhs.b,
            self.a * rhs.c + self.c * rhs.d,
            self.b * rhs.c + self.d * rhs.d,
            self.a * rhs.e + self.c * rhs.f + self.e,
            self.b * rhs.e + self.d * rhs.f + self.f,
        )
    }
}

impl From<Transformation> for Affine {
    /// The 2D part of an iced transformation. iced builds only translations
    /// and uniform scales, but a product with an orthographic projection
    /// need not be uniform, so each coefficient is read on its own.
    fn from(transformation: Transformation) -> Self {
        let m: &[f32; 16] = transformation.as_ref();
        Self::new(m[0], m[1], m[4], m[5], m[12], m[13])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::{Degrees, Size};

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-4 && (a.y - b.y).abs() < 1e-4
    }

    fn close_affine(a: Affine, b: Affine) -> bool {
        a.to_array()
            .iter()
            .zip(b.to_array())
            .all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn a_quarter_turn_is_clockwise_on_screen() {
        // y points down: the x axis turns onto the y axis.
        let quarter = Affine::with_rotation(Degrees(90.0));
        assert!(close(
            quarter.map_point(Point::new(1.0, 0.0)),
            Point::new(0.0, 1.0)
        ));
        assert!(close(
            quarter.map_point(Point::new(0.0, 1.0)),
            Point::new(-1.0, 0.0)
        ));
    }

    #[test]
    fn skews_match_their_css_matrices() {
        // skewX(45deg) is matrix(1, 0, 1, 1, 0, 0): the bottom slides right.
        let x = Affine::with_skew(Degrees(45.0), Radians(0.0));
        assert!(close(
            x.map_point(Point::new(0.0, 1.0)),
            Point::new(1.0, 1.0)
        ));
        assert!(close(
            x.map_point(Point::new(1.0, 0.0)),
            Point::new(1.0, 0.0)
        ));
        // skewY(45deg) is matrix(1, 1, 0, 1, 0, 0): the right side drops.
        let y = Affine::with_skew(Radians(0.0), Degrees(45.0));
        assert!(close(
            y.map_point(Point::new(1.0, 0.0)),
            Point::new(1.0, 1.0)
        ));
    }

    #[test]
    fn then_applies_in_reading_order_and_mul_right_to_left() {
        let move_right = Affine::with_translation(Vector::new(10.0, 0.0));
        let double = Affine::with_scale(2.0, 2.0);
        let p = Point::new(1.0, 1.0);

        // Move, then double: (11, 1) * 2.
        assert!(close(
            move_right.then(double).map_point(p),
            Point::new(22.0, 2.0)
        ));
        // `double * move_right` is the same product.
        assert_eq!(move_right.then(double), double * move_right);
        // Double, then move.
        assert!(close(
            double.then(move_right).map_point(p),
            Point::new(12.0, 2.0)
        ));
    }

    #[test]
    fn a_map_around_an_origin_leaves_the_origin_fixed() {
        let origin = Point::new(30.0, 40.0);
        for map in [
            Affine::with_rotation(Degrees(37.0)),
            Affine::with_scale(-2.0, 0.5),
            Affine::with_skew(Degrees(20.0), Degrees(-10.0)),
        ] {
            assert!(close(map.around(origin).map_point(origin), origin));
        }
    }

    #[test]
    fn the_inverse_undoes_the_map_on_a_grid() {
        let map = Affine::with_translation(Vector::new(5.0, -3.0))
            * Affine::with_rotation(Degrees(33.0))
            * Affine::with_skew(Degrees(12.0), Degrees(-7.0))
            * Affine::with_scale(-1.5, 0.75);
        let inverse = map.inverse().expect("invertible");
        assert!(close_affine(inverse * map, Affine::IDENTITY));
        assert!(close_affine(map * inverse, Affine::IDENTITY));

        for y in -3..=3 {
            for x in -3..=3 {
                let p = Point::new(x as f32 * 7.0, y as f32 * 5.0);
                assert!(close(inverse.map_point(map.map_point(p)), p));
            }
        }
    }

    #[test]
    fn a_collapsed_or_broken_map_has_no_inverse() {
        assert_eq!(Affine::with_scale(0.0, 1.0).inverse(), None);
        // Tiny but invertible: CSS falls back only for no inverse at all.
        assert!(Affine::with_scale(5e-5, 5e-5).inverse().is_some());
        assert!(Affine::with_scale(1e-20, 1e-20).inverse().is_some());
        // An inverse past `f32`.
        assert_eq!(Affine::with_scale(1e-39, 1.0).inverse(), None);
        // Rank one: both columns parallel.
        assert_eq!(Affine::new(1.0, 2.0, 2.0, 4.0, 0.0, 0.0).inverse(), None);
        assert_eq!(
            Affine::new(f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0).inverse(),
            None
        );
        assert!(Affine::new(1.0, 0.0, 0.0, f32::INFINITY, 0.0, 0.0).is_singular());
    }

    /// A determinant past `f32::MAX` must not divide the inverse down to
    /// zeros that only look finite.
    #[test]
    fn a_huge_invertible_map_has_a_true_inverse() {
        let huge =
            Affine::with_translation(Vector::new(3.0, -2.0)) * Affine::with_scale(1e20, 1e20);
        let inverse = huge.inverse().expect("a uniform scale is invertible");
        let [x_scale, b, c, y_scale, _, _] = inverse.to_array();
        assert!((x_scale * 1e20 - 1.0).abs() < 1e-6, "{inverse:?}");
        assert!((y_scale * 1e20 - 1.0).abs() < 1e-6, "{inverse:?}");
        assert_eq!((b, c), (0.0, 0.0));
        let point = Point::new(7.0, -5.0);
        assert!(close(inverse.map_point(huge.map_point(point)), point));
    }

    /// Products that overflow `f32` must not hide a collapsed map: both
    /// columns here are parallel, whatever their size.
    #[test]
    fn a_huge_collapsed_map_is_still_singular() {
        let flat = Affine::new(1e20, 1e20, 1e20, 1e20, 0.0, 0.0);
        assert!(flat.is_singular());
        assert_eq!(flat.inverse(), None);
    }

    #[test]
    fn a_mirror_round_trips() {
        let mirror = Affine::with_scale(-1.0, 1.0).around(Point::new(50.0, 0.0));
        assert!(close(
            mirror.map_point(Point::new(0.0, 7.0)),
            Point::new(100.0, 7.0)
        ));
        assert!(mirror.determinant() < 0.0);
        let back = mirror.inverse().expect("a mirror is invertible");
        assert!(close(
            back.map_point(Point::new(100.0, 7.0)),
            Point::new(0.0, 7.0)
        ));
    }

    #[test]
    fn the_bounds_of_a_square_turned_by_45_degrees() {
        let square = Rectangle::new(Point::new(-10.0, -10.0), Size::new(20.0, 20.0));
        let bounds = Affine::with_rotation(Degrees(45.0))
            .map_bounds(square)
            .expect("finite");
        let half = 10.0 * std::f32::consts::SQRT_2;
        assert!((bounds.x + half).abs() < 1e-4);
        assert!((bounds.y + half).abs() < 1e-4);
        assert!((bounds.width - 2.0 * half).abs() < 1e-3);
        assert!((bounds.height - 2.0 * half).abs() < 1e-3);
    }

    #[test]
    fn to_local_agrees_with_map_point_and_rejects_points_outside() {
        let local = Rectangle::new(Point::new(0.0, 0.0), Size::new(20.0, 10.0));
        let map = (Affine::with_translation(Vector::new(100.0, 50.0))
            * Affine::with_rotation(Degrees(90.0)))
        .around(Point::new(10.0, 5.0));

        for (x, y) in [(1.0, 1.0), (19.0, 9.0), (10.0, 5.0), (3.0, 8.0)] {
            let inside = Point::new(x, y);
            let on_screen = map.map_point(inside);
            let found = map.to_local(local, on_screen).expect("inside the box");
            assert!(close(found, inside));
            assert!(map.hits(local, on_screen));
        }

        // Inside the box's unrotated footprint, outside the rotated one.
        let unrotated_corner = Point::new(100.0 + 19.0, 50.0 + 1.0);
        assert!(!map.hits(local, unrotated_corner));
        assert_eq!(map.to_local(local, Point::new(-500.0, 0.0)), None);
    }

    #[test]
    fn a_singular_map_hits_nothing() {
        let local = Rectangle::new(Point::ORIGIN, Size::new(10.0, 10.0));
        let flat = Affine::with_scale(1.0, 0.0);
        assert!(!flat.hits(local, Point::new(5.0, 0.0)));
    }

    #[test]
    fn only_translations_and_positive_uniform_scales_are_iced_transformations() {
        let both = Affine::with_translation(Vector::new(3.0, 4.0)) * Affine::with_scale(2.0, 2.0);
        let transformation = both.to_transformation().expect("expressible");
        assert_eq!(Affine::from(transformation), both);

        assert!(Affine::IDENTITY.to_transformation().is_some());
        assert!(Affine::with_scale(2.0, 3.0).to_transformation().is_none());
        assert!(Affine::with_scale(-1.0, -1.0).to_transformation().is_none());
        assert!(
            Affine::with_rotation(Degrees(10.0))
                .to_transformation()
                .is_none()
        );
        assert!(
            Affine::with_skew(Degrees(10.0), Radians(0.0))
                .to_transformation()
                .is_none()
        );
    }

    #[test]
    fn the_classification_predicates_are_exact() {
        assert!(Affine::with_translation(Vector::new(3.0, 1.0)).is_translation());
        assert!(!Affine::with_scale(2.0, 2.0).is_translation());
        assert!(Affine::with_scale(-2.0, 0.5).is_axis_aligned());
        assert!(!Affine::with_rotation(Degrees(1.0)).is_axis_aligned());
        // A skew of 0.000 09 moves a point 16 000 px down by 1.44 px: not
        // axis-aligned, not a translation, and no iced transformation.
        let skew = Affine::new(1.0, 0.0, 0.000_09, 1.0, 0.0, 0.0);
        assert!(!skew.is_axis_aligned());
        assert!(!skew.is_translation());
        assert!(skew.to_transformation().is_none());
        assert!(!Affine::with_scale(1.000_01, 1.0).is_translation());
    }

    /// `f32::max` and `f32::min` drop a NaN operand, so a fold over corners
    /// that overflowed would report a finite answer. It must not.
    #[test]
    fn overflowing_corners_are_never_hidden() {
        let huge = Affine::with_scale(1e20, 2e20);
        let rect = Rectangle::new(Point::ORIGIN, Size::new(4e18, 40.0));
        // `x` lands past `f32::MAX`.
        assert!(!huge.map_point(Point::new(4e18, 0.0)).x.is_finite());
        assert_eq!(huge.map_bounds(rect), None);
        assert_eq!(huge.deviation_from(Affine::IDENTITY, rect), f32::INFINITY);

        // Two maps that both overflow at a corner: `inf - inf` is NaN.
        let other = Affine::with_scale(2e20, 1e20);
        assert_eq!(huge.deviation_from(other, rect), f32::INFINITY);
        let broken = Affine::new(f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0);
        assert_eq!(broken.deviation_from(Affine::IDENTITY, rect), f32::INFINITY);
    }

    /// The decomposition decides which axis mirrors by the determinant's
    /// sign, which an `f32` product that overflows loses.
    #[test]
    fn a_huge_mirror_decomposes_with_its_mirror() {
        // a·d = 1e40 and b·c = 1.5e40 both overflow to +∞ in `f32`, whose
        // difference is NaN; the true determinant, −5e39, mirrors.
        let mirror = Affine::new(1e20, 1.5e20, 1e20, 1e20, 0.0, 0.0);
        assert!(mirror.determinant() < 0.0);
        let parts = mirror.decompose();
        assert!(
            parts.scale.x < 0.0 || parts.scale.y < 0.0,
            "a mirror keeps a negative scale: {parts:?}"
        );
    }

    #[test]
    fn the_deviation_is_the_farthest_corner() {
        let skew = Affine::new(1.0, 0.0, 0.000_09, 1.0, 0.0, 0.0);
        let tall = Rectangle::new(Point::ORIGIN, Size::new(40.0, 16_000.0));
        assert!((skew.deviation_from(Affine::IDENTITY, tall) - 1.44).abs() < 1e-4);
        let small = Rectangle::new(Point::ORIGIN, Size::new(40.0, 40.0));
        assert!(skew.deviation_from(Affine::IDENTITY, small) < 0.004);
        assert_eq!(skew.deviation_from(skew, tall), 0.0);
    }
}
