//! [`Transform`]: how a composite is placed, in a form that can grow beyond
//! two dimensions.

use iced_core::{Point, Rectangle};

use super::affine::Affine;

/// The map a composite is drawn under, from the space its content was laid
/// out in to the space it is drawn into.
///
/// Every transform today is a 2D [`Affine`]. The type is kept apart from it
/// so that a projective (4×4) transform can be added later without breaking
/// the renderers and hosts that place composites with this one: everything
/// here is phrased so that it still means something under perspective — a
/// point may have no image, so [`map_point`](Self::map_point) returns an
/// `Option`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Transform {
    affine: Affine,
}

impl Transform {
    /// The map that changes nothing.
    pub const IDENTITY: Self = Self {
        affine: Affine::IDENTITY,
    };

    /// The transform as a 2D affine map, which every transform is today.
    /// `None` is reserved for a projective transform, which has no affine
    /// form.
    #[must_use]
    pub fn to_affine(self) -> Option<Affine> {
        Some(self.affine)
    }

    /// This transform, then `next`.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        Self {
            affine: self.affine.then(next.affine),
        }
    }

    /// The transform that undoes this one; `None` when it collapses the
    /// plane.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        self.affine.inverse().map(Self::from)
    }

    /// Where `point` goes. Always `Some` for a 2D transform.
    #[must_use]
    pub fn map_point(self, point: Point) -> Option<Point> {
        Some(self.affine.map_point(point))
    }

    /// The smallest axis-aligned rectangle containing `rect` mapped.
    #[must_use]
    pub fn bounds_of(self, rect: Rectangle) -> Rectangle {
        self.affine.bounds_of(rect)
    }

    /// Which point of `local` lies under `point`; see [`Affine::to_local`].
    #[must_use]
    pub fn to_local(self, local: Rectangle, point: Point) -> Option<Point> {
        self.affine.to_local(local, point)
    }

    /// Whether `point` is over `local` mapped; see [`Affine::hits`].
    #[must_use]
    pub fn hits(self, local: Rectangle, point: Point) -> bool {
        self.affine.hits(local, point)
    }
}

impl From<Affine> for Transform {
    fn from(affine: Affine) -> Self {
        Self { affine }
    }
}

impl From<iced_core::Transformation> for Transform {
    fn from(transformation: iced_core::Transformation) -> Self {
        Self::from(Affine::from(transformation))
    }
}

#[cfg(test)]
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
}
