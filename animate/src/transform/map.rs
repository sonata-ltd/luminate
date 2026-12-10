//! [`Transform`]: how a composite is placed, 2D or 3D.

use iced_core::{Point, Rectangle};

use super::affine::Affine;
use super::homography::Homography;
use super::matrix3d::Matrix3d;

/// The map a composite is drawn under, from the space its content was laid
/// out in to the space it is drawn into: a 2D [`Affine`] map, or a 3D
/// [`Matrix3d`].
///
/// A matrix that is exactly a 2D one is kept as an [`Affine`], so 2D
/// placements take the same arithmetic they always have. Drawn, the box's
/// plane is [flattened](Self::flatten) into the space it is drawn into; a
/// point of the box may then lie behind the eye and have no image, which is
/// why [`map_point`](Self::map_point) returns an `Option`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    repr: Repr,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Repr {
    Affine(Affine),
    /// Never exactly a 2D matrix: those are kept as `Affine`.
    Matrix(Matrix3d),
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// The map that changes nothing.
    pub const IDENTITY: Self = Self {
        repr: Repr::Affine(Affine::IDENTITY),
    };

    /// The transform as a 2D affine map, when it is exactly one: `None`
    /// whenever depth or perspective would be lost. Lossless — a 3D
    /// transform whose drawing happens to be affine (`rotateX` without
    /// perspective) is still `None` here; ask its [`flatten`](Self::flatten)
    /// for the map it draws with. A singular 2D map is still `Some`.
    #[must_use]
    pub fn to_affine(self) -> Option<Affine> {
        match self.repr {
            Repr::Affine(affine) => Some(affine),
            Repr::Matrix(_) => None,
        }
    }

    /// The transform as a 4×4 matrix: exact, always.
    #[must_use]
    pub fn to_matrix(self) -> Matrix3d {
        match self.repr {
            Repr::Affine(affine) => Matrix3d::from(affine),
            Repr::Matrix(matrix) => matrix,
        }
    }

    /// Whether this is exactly a 2D map.
    #[must_use]
    pub fn is_2d(self) -> bool {
        matches!(self.repr, Repr::Affine(_))
    }

    /// The plane of the box drawn flat: the projective map points of the
    /// box land through. Affine (its own `to_affine` is `Some`) for every 2D
    /// transform and for 3D ones without perspective.
    #[must_use]
    pub fn flatten(self) -> Homography {
        match self.repr {
            Repr::Affine(affine) => Homography::from(affine),
            Repr::Matrix(matrix) => matrix.flatten(),
        }
    }

    /// This transform, then `next`.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        match (self.repr, next.repr) {
            (Repr::Affine(a), Repr::Affine(b)) => Self::from(a.then(b)),
            _ => Self::from(self.to_matrix().then(next.to_matrix())),
        }
    }

    /// The transform that undoes this one; `None` when it has no inverse.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        match self.repr {
            Repr::Affine(affine) => affine.inverse().map(Self::from),
            Repr::Matrix(matrix) => matrix.inverse().map(Self::from),
        }
    }

    /// Where `point` of the box is drawn; `None` when it lies behind the
    /// eye. Always `Some` for a 2D transform.
    #[must_use]
    pub fn map_point(self, point: Point) -> Option<Point> {
        match self.repr {
            Repr::Affine(affine) => Some(affine.map_point(point)),
            Repr::Matrix(matrix) => matrix.flatten().map_point(point),
        }
    }

    /// The smallest axis-aligned rectangle containing the part of `rect`
    /// that is drawn (in front of the eye); `None` when nothing is, or the
    /// map overflows `f32`.
    #[must_use]
    pub fn map_bounds(self, rect: Rectangle) -> Option<Rectangle> {
        match self.repr {
            Repr::Affine(affine) => affine.map_bounds(rect),
            Repr::Matrix(matrix) => matrix.flatten().map_bounds(rect),
        }
    }

    /// Which point of `local` lies under `point`: the hit test, through
    /// perspective. `None` outside the box, behind the eye, or when the box
    /// is drawn collapsed.
    #[must_use]
    pub fn to_local(self, local: Rectangle, point: Point) -> Option<Point> {
        match self.repr {
            Repr::Affine(affine) => affine.to_local(local, point),
            Repr::Matrix(matrix) => matrix.flatten().to_local(local, point),
        }
    }

    /// Whether `point` is over `local` as drawn; see
    /// [`to_local`](Self::to_local).
    #[must_use]
    pub fn hits(self, local: Rectangle, point: Point) -> bool {
        self.to_local(local, point).is_some()
    }

    /// Whether `point` is over `local` as drawn and inside `clip`.
    ///
    /// Maps `point` back into `local` via [`to_local`](Self::to_local) and
    /// tests the resulting point against `clip` relative to `local`'s bounds.
    #[must_use]
    pub fn hits_clipped(
        self,
        local: Rectangle,
        point: Point,
        clip: &crate::compositing::ClipPath,
    ) -> bool {
        self.to_local(local, point)
            .is_some_and(|p| clip.contains_in(p, local))
    }

    /// Whether the front of a box drawn under this transform faces the
    /// viewer; see [`Matrix3d::is_front_facing`]. Always for a 2D
    /// transform, mirrors included.
    #[must_use]
    pub fn is_front_facing(self) -> bool {
        match self.repr {
            Repr::Affine(_) => true,
            Repr::Matrix(matrix) => matrix.is_front_facing(),
        }
    }
}

impl From<Affine> for Transform {
    fn from(affine: Affine) -> Self {
        Self {
            repr: Repr::Affine(affine),
        }
    }
}

impl From<Matrix3d> for Transform {
    fn from(matrix: Matrix3d) -> Self {
        Self {
            repr: match matrix.to_affine() {
                Some(affine) => Repr::Affine(affine),
                None => Repr::Matrix(matrix),
            },
        }
    }
}

impl From<iced_core::Transformation> for Transform {
    fn from(transformation: iced_core::Transformation) -> Self {
        Self::from(Affine::from(transformation))
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use iced_core::{Degrees, Size, Vector};

    #[test]
    fn a_transform_is_its_affine_map() {
        let affine =
            Affine::with_translation(Vector::new(3.0, 0.0)) * Affine::with_rotation(Degrees(90.0));
        let transform = Transform::from(affine);
        assert_eq!(transform.to_affine(), Some(affine));
        assert_eq!(
            transform
                .map_point(Point::new(1.0, 0.0))
                .map(|p| (p.x.round(), p.y.round())),
            Some((3.0, 1.0))
        );
        let local = Rectangle::new(Point::ORIGIN, Size::new(2.0, 2.0));
        assert!(transform.hits(local, Point::new(2.0, 1.0)));
        let round_trip = transform
            .then(transform.inverse().expect("invertible"))
            .to_affine()
            .expect("affine");
        assert!(round_trip.deviation_from(Affine::IDENTITY, local) < 1e-5);
    }

    #[test]
    fn a_2d_matrix_is_kept_affine_and_a_3d_one_is_not() {
        let two_d = Transform::from(Matrix3d::with_rotation_z(Degrees(30.0)));
        assert!(two_d.is_2d());
        let turned = Transform::from(Matrix3d::with_rotation_x(Degrees(30.0)));
        assert_eq!(turned.to_affine(), None, "depth is never dropped");
        // …but it draws as an affine map.
        assert!(turned.flatten().to_affine().is_some());
        // Composing back to 2D returns to the affine form.
        let back = turned.then(Transform::from(Matrix3d::with_rotation_x(Degrees(-30.0))));
        assert!(back.to_matrix().to_array()[6].abs() < 1e-6);
    }

    #[test]
    fn hit_testing_goes_through_perspective() {
        let local = Rectangle::new(Point::new(-50.0, -50.0), Size::new(100.0, 100.0));
        let m = Matrix3d::with_perspective(Some(300.0)) * Matrix3d::with_rotation_y(Degrees(40.0));
        let transform = Transform::from(m);
        for (x, y) in [(-40.0, 10.0), (45.0, -45.0), (0.0, 0.0)] {
            let drawn = transform.map_point(Point::new(x, y)).expect("in front");
            let found = transform.to_local(local, drawn).expect("hit");
            assert!((found.x - x).abs() < 1e-2 && (found.y - y).abs() < 1e-2);
        }
        assert!(!transform.hits(local, Point::new(400.0, 0.0)));
    }

    #[test]
    fn a_turned_away_box_shows_its_back() {
        let flipped = Transform::from(Matrix3d::with_rotation_y(Degrees(180.0)));
        assert!(!flipped.is_front_facing());
        assert!(Transform::from(Affine::with_scale(-1.0, 1.0)).is_front_facing());
    }
}
