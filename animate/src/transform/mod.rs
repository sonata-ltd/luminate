//! Transforms the way CSS defines them, 2D and 3D: the arithmetic, the
//! functions, their interpolation, and the inverse mapping a host hit-tests
//! through.
//!
//! Everything here is plain arithmetic on `iced_core` types and depends on
//! no renderer, so a host that draws through something other than
//! `iced_texture_cache` can still place and hit-test transformed boxes
//! with the very maps that crate composites with:
//!
//! ```
//! use iced_animate::transform::{Matrix3d, Transform, TransformList, TransformOrigin};
//! use iced_core::{Degrees, Point, Rectangle, Size};
//!
//! let bounds = Rectangle::new(Point::new(0.0, 0.0), Size::new(20.0, 10.0));
//! let list = TransformList::new().rotate(Degrees(90.0));
//! let origin = TransformOrigin::CENTER.resolve(bounds);
//! let map = list.to_affine(bounds.size()).expect("a 2D list").around(origin);
//!
//! // The bar now stands upright about its centre, (10, 5).
//! assert!(map.hits(bounds, Point::new(10.0, -3.0)));
//! assert!(!map.hits(bounds, Point::new(18.0, 5.0)));
//!
//! // In 3D, through perspective: a card turned about its vertical axis.
//! let card = TransformList::new().perspective(400.0).rotate_y(Degrees(50.0));
//! let centre = bounds.center();
//! let placed = Transform::from(card.to_matrix(bounds.size()).around([centre.x, centre.y, 0.0]));
//! let drawn = placed.map_point(Point::new(2.0, 5.0)).expect("in front of the eye");
//! assert!(placed.hits(bounds, drawn));
//! ```
//!
//! * [`Affine`] is a 2D map, [`Matrix3d`] a 3D one (CSS `matrix3d()`), and
//!   [`Homography`] the plane of a box as a 3D map draws it: composition,
//!   inverse, bounds and the hit test, through perspective.
//! * [`TransformFunction`] and [`TransformList`] are CSS's
//!   `<transform-function>` and `<transform-list>`, with percentages kept
//!   as [`Offset`]s until a box is known.
//! * [`TransformOrigin`] is `transform-origin`.
//! * [`Decomposed`] and [`Decomposed3d`] are the decompositions matrices
//!   interpolate through (CSS Transforms 1 §11.2, Transforms 2 §13), and
//!   [`Quaternion`] the rotation the latter slerps.
//! * [`Transform`] is how a composite is placed; see its docs.
//! * [`scene`] is a 3D rendering context's geometry: the order planes are
//!   drawn in, cut where they intersect, and which plane a point is over.
//! * [`TransformPose`] is a transform transition at one instant, resolved
//!   against the box it transforms: what
//!   [`Motion::to`](crate::Motion::to) animates for a [`TransformList`].
//! * [`Interpolate`] is how other structured values are animated:
//!   [`Motion::transition`](crate::Motion::transition) drives a progress
//!   from 0 to 1 and the value blends its two ends itself.

mod affine;
mod decompose;
mod decompose3d;
mod function;
mod homography;
mod list;
mod map;
mod matrix3d;
pub(crate) mod pose;
pub mod scene;

pub use affine::Affine;
pub use decompose::Decomposed;
pub use decompose3d::{Decomposed3d, Quaternion};
pub use function::{Offset, TransformFunction, TransformOrigin};
pub use homography::Homography;
pub use list::TransformList;
pub use map::Transform;
pub use matrix3d::Matrix3d;
pub use pose::TransformPose;

/// A value that blends between two of its kind by a progress.
///
/// The engine's tracks animate fixed sets of scalars, component by
/// component. A value with more structure than that — one whose blend is
/// not per number — is animated through one progress instead: it runs from
/// 0 to 1 and the value interpolates its two ends by it. See
/// [`Motion::transition`](crate::Motion::transition).
///
/// `t` may leave `0..=1`: a bouncy spring overshoots, and implementations
/// extrapolate rather than clamp. At exactly `0` and `1` they should return
/// their ends unchanged.
pub trait Interpolate: Clone + Send + Sync + 'static {
    /// The value `t` of the way from `self` to `to`.
    #[must_use]
    fn interpolate(&self, to: &Self, t: f32) -> Self;
}
