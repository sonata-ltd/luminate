//! 2D transforms the way CSS defines them: the arithmetic, the functions,
//! their interpolation, and the inverse mapping a host hit-tests through.
//!
//! Everything here is plain arithmetic on `iced_core` types and depends on
//! no renderer, so a host that draws through something other than
//! `iced_texture_cache` can still place and hit-test transformed boxes
//! with the very maps that crate composites with:
//!
//! ```
//! use iced_animate::transform::{Affine, TransformList, TransformOrigin};
//! use iced_core::{Degrees, Point, Rectangle, Size};
//!
//! let bounds = Rectangle::new(Point::new(0.0, 0.0), Size::new(20.0, 10.0));
//! let list = TransformList::new().rotate(Degrees(90.0));
//! let origin = TransformOrigin::CENTRE.resolve(bounds);
//! let map = list.to_affine(bounds.size()).around(origin);
//!
//! // The bar now stands upright about its centre, (10, 5).
//! assert!(map.hits(bounds, Point::new(10.0, -3.0)));
//! assert!(!map.hits(bounds, Point::new(18.0, 5.0)));
//! ```
//!
//! * [`Affine`] is the map itself: composition, inverse, bounds and the
//!   hit test.
//! * [`TransformFunction`] and [`TransformList`] are CSS's
//!   `<transform-function>` and `<transform-list>`, with percentages kept
//!   as [`Offset`]s until a box is known.
//! * [`TransformOrigin`] is `transform-origin`.
//! * [`Decomposed`] is the decomposition matrices interpolate through
//!   (CSS Transforms 1 §11.2).
//! * [`Transform`] is how a composite is placed; see its docs.
//! * [`Interpolate`] is how a structured value such as a [`TransformList`]
//!   is animated: [`Motion::transition`](crate::Motion::transition) drives a
//!   progress from 0 to 1 and the value blends its two ends itself.

mod affine;
mod decompose;
mod function;
mod list;
mod map;

pub use affine::Affine;
pub use decompose::Decomposed;
pub use function::{Offset, TransformFunction, TransformOrigin};
pub use list::TransformList;
pub use map::Transform;

/// A value that blends between two of its kind by a progress.
///
/// The engine's tracks animate at most
/// [`MAX_COMPONENTS`](crate::MAX_COMPONENTS) scalars. A value with more
/// structure — a list of transform functions — is animated through one of
/// them instead: a progress runs from 0 to 1 and the value interpolates its
/// two ends by it. See [`Motion::transition`](crate::Motion::transition).
///
/// `t` may leave `0..=1`: a bouncy spring overshoots, and implementations
/// extrapolate rather than clamp. At exactly `0` and `1` they should return
/// their ends unchanged.
pub trait Interpolate: Clone + Send + Sync + 'static {
    /// The value `t` of the way from `self` to `to`.
    #[must_use]
    fn interpolate(&self, to: &Self, t: f32) -> Self;
}
