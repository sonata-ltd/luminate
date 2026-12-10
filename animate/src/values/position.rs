//! A 2D CSS `<position>`: horizontal and vertical [`LengthPercentage`]
//! offsets from a reference box's top-left corner.

use std::hash::Hasher;

use iced_core::{Point, Size};

use super::LengthPercentage;
use crate::{Anim, Interpolate, InterpolateContext};

/// A point in a reference box: offsets from its top-left corner, percentages
/// of its width and height (CSS Values 4 `<position>`).
///
/// Defaults to [`center`](Self::center) (`50% 50%`), matching CSS gradients
/// and basic shapes. Properties whose CSS initial value is `0% 0%` (such as
/// `mask-position`) use [`zero`](Self::zero) / [`top_left`](Self::top_left).
#[derive(Debug, Clone, PartialEq)]
pub struct Position {
    /// From the left edge.
    pub x: LengthPercentage,
    /// From the top edge.
    pub y: LengthPercentage,
}

impl Position {
    /// The centre: `50% 50%`.
    #[must_use]
    pub fn center() -> Self {
        Self {
            x: LengthPercentage::fraction(0.5),
            y: LengthPercentage::fraction(0.5),
        }
    }

    /// The top-left corner: `0% 0%`.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            x: LengthPercentage::ZERO,
            y: LengthPercentage::ZERO,
        }
    }

    /// The top-left corner: `0% 0%` (alias for [`zero`](Self::zero)).
    #[must_use]
    pub const fn top_left() -> Self {
        Self::zero()
    }

    /// `x` from the left, `y` from the top.
    #[must_use]
    pub fn new(x: impl Into<LengthPercentage>, y: impl Into<LengthPercentage>) -> Self {
        Self {
            x: x.into(),
            y: y.into(),
        }
    }

    /// Resolves both axes in logical pixels against `size`.
    #[must_use]
    pub fn resolve(&self, size: Size) -> Point {
        Point::new(self.x.resolve(size.width), self.y.resolve(size.height))
    }

    /// Resolves both axes in `f64` against `(width, height)`.
    #[must_use]
    pub(crate) fn resolve_wide(&self, width: f64, height: f64) -> [f64; 2] {
        [self.x.resolve_wide(width), self.y.resolve_wide(height)]
    }

    /// Whether two positions are structurally and bitwise identical
    /// ([`LengthPercentage::exact_eq`]).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.x.exact_eq(&other.x) && self.y.exact_eq(&other.y)
    }

    /// Feeds both axes to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.x.hash_exact(state);
        self.y.hash_exact(state);
    }
}

impl Default for Position {
    fn default() -> Self {
        Self::center()
    }
}

impl Interpolate for Position {
    /// Blends `x` and `y` independently via [`LengthPercentage::interpolate`].
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        Self {
            x: self.x.interpolate(&to.x, t, cx),
            y: self.y.interpolate(&to.y, t, cx),
        }
    }
}

impl crate::Compose for Position {
    fn add(&self, underlying: &Self, cx: &InterpolateContext) -> Self {
        Self {
            x: self.x.add(&underlying.x, cx),
            y: self.y.add(&underlying.y, cx),
        }
    }

    fn accumulate(&self, underlying: &Self, count: u32, cx: &InterpolateContext) -> Self {
        if count == 0 {
            return self.clone();
        }
        Self {
            x: self.x.accumulate(&underlying.x, count, cx),
            y: self.y.accumulate(&underlying.y, count, cx),
        }
    }
}

impl From<Position> for Anim<Position> {
    /// A position that never moves.
    fn from(position: Position) -> Self {
        Self::constant(position)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;

    use iced_core::{Point, Size};

    use super::Position;
    use crate::values::LengthPercentage;
    use crate::{Interpolate, InterpolateContext};

    fn hash_exact(pos: &Position) -> u64 {
        let mut h = DefaultHasher::new();
        pos.hash_exact(&mut h);
        h.finish()
    }

    #[test]
    fn defaults_and_resolve() {
        assert_eq!(Position::default(), Position::center());
        assert_eq!(Position::zero(), Position::top_left());
        let size = Size::new(200.0, 100.0);
        assert_eq!(Position::center().resolve(size), Point::new(100.0, 50.0));
        assert_eq!(Position::zero().resolve(size), Point::new(0.0, 0.0));
        let p = Position::new(LengthPercentage::px(25.0), LengthPercentage::fraction(0.25));
        assert_eq!(p.resolve(size), Point::new(25.0, 25.0));
    }

    #[test]
    fn interpolate_and_exact_eq() {
        let a = Position::zero();
        let b = Position::center();
        let mid = a.interpolate(&b, 0.5, &InterpolateContext::DEFAULT);
        assert_eq!(mid.resolve(Size::new(200.0, 100.0)), Point::new(50.0, 25.0));
        assert!(a.exact_eq(&Position::top_left()));
        assert_eq!(hash_exact(&a), hash_exact(&Position::top_left()));
        assert!(!a.exact_eq(&b));
    }
}
