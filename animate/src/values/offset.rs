//! The affine length: pixels plus a share of a reference side.

use crate::value::Animatable;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// A length along one side of a reference box: `px` logical pixels plus
/// `fraction` of the side, CSS's `calc(px + percentage)`.
///
/// Percentages are kept, not resolved, so they follow the box as its size
/// changes: a `translate(-50%)` stays centred while the box it moves
/// animates its width. [`resolve`](Self::resolve) turns one into pixels
/// against a side's length. Animatable as two components, which
/// interpolates `calc()` exactly.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Offset {
    /// The absolute part, in logical pixels.
    pub px: f32,
    /// The relative part, as a fraction of the side: `0.5` is `50%`.
    pub fraction: f32,
}

impl Offset {
    /// No length at all.
    pub const ZERO: Self = Self::new(0.0, 0.0);

    /// `px` logical pixels plus `fraction` of the side.
    #[must_use]
    pub const fn new(px: f32, fraction: f32) -> Self {
        Self { px, fraction }
    }

    /// An absolute length.
    #[must_use]
    pub const fn with_px(px: f32) -> Self {
        Self::new(px, 0.0)
    }

    /// A length relative to the side: `0.5` is `50%`.
    #[must_use]
    pub const fn with_fraction(fraction: f32) -> Self {
        Self::new(0.0, fraction)
    }

    /// The length in logical pixels along a side `side` long.
    #[must_use]
    pub fn resolve(self, side: f32) -> f32 {
        self.px + self.fraction * side
    }

    /// Whether both parts are finite numbers.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.px.is_finite() && self.fraction.is_finite()
    }

    /// Whether two offsets are bitwise identical in both fields (an
    /// equivalence relation suitable for cache keys; `0.0` and `-0.0` differ).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.px.to_bits() == other.px.to_bits()
            && self.fraction.to_bits() == other.fraction.to_bits()
    }

    /// Feeds both fields' bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.px.to_bits().hash(state);
        self.fraction.to_bits().hash(state);
    }

    /// A size-independent order on nonnegative reference lengths.
    pub(crate) fn cmp_on_line(self, other: Self) -> Option<Ordering> {
        match (
            self.px.partial_cmp(&other.px)?,
            self.fraction.partial_cmp(&other.fraction)?,
        ) {
            (Ordering::Equal, order) | (order, Ordering::Equal) => Some(order),
            (a, b) if a == b => Some(a),
            _ => None,
        }
    }

    /// `self + (to − self)·t`, formed in `f64` and rounded once, saturated
    /// at `±f32::MAX` (see `track::lerp`): ends so far apart that
    /// `to − self` is past `f32` still blend to a finite value, and a `t`
    /// outside `[0, 1]` that extrapolates past `f32` stops at its edge.
    pub(crate) fn lerp(self, to: Self, t: f32) -> Self {
        let lerp = |a: f32, b: f32| crate::track::lerp(a, b, t);
        Self::new(lerp(self.px, to.px), lerp(self.fraction, to.fraction))
    }
}

impl From<f32> for Offset {
    /// An absolute length in logical pixels.
    fn from(px: f32) -> Self {
        Self::with_px(px)
    }
}

impl Animatable for Offset {
    const COMPONENTS: usize = 2;

    fn write(self, out: &mut [f32]) {
        out[0] = self.px;
        out[1] = self.fraction;
    }

    fn read(src: &[f32]) -> Self {
        Self::new(src[0], src[1])
    }
}

#[cfg(test)]
mod tests {
    use super::Offset;

    /// Ends so far apart that `b − a` is past `f32` still blend to a
    /// finite value, the exact one where it is representable.
    #[test]
    fn far_apart_ends_lerp_finite_and_rounded_once() {
        let max = f32::MAX;
        for (a, b, t, want) in [
            (-max, max, 0.5, 0.0),
            (-max, max, 0.25, -max / 2.0),
            (-max, max, 0.75, max / 2.0),
            (max, -max, 0.25, max / 2.0),
            (-max, 0.0, 0.5, -max / 2.0),
            (-max, max, 1.0, max),
            (-max, max, 0.0, -max),
            (-3e38, 3e38, 0.5, 0.0),
        ] {
            let got = Offset::new(a, a).lerp(Offset::new(b, b), t);
            assert_eq!(got.px, want, "px {a} → {b} at {t}");
            assert_eq!(got.fraction, want, "fraction {a} → {b} at {t}");
        }
        // Not representable: the `f64` blend, rounded once to `f32`.
        for (a, b, t) in [(-max, max, 0.1_f32), (-3e38, 2e38, 0.3), (-max, 1e30, 0.7)] {
            let got = Offset::with_px(a).lerp(Offset::with_px(b), t).px;
            let wide = f64::from(a) + (f64::from(b) - f64::from(a)) * f64::from(t);
            assert!(got.is_finite(), "{a} → {b} at {t}: {got}");
            assert_eq!(got, wide as f32, "{a} → {b} at {t}");
        }
    }

    /// A `t` outside `[0, 1]` (a bouncy spring's, an
    /// overshooting easing's) extrapolates, saturated at `±f32::MAX` where
    /// the blend is past `f32`, exact where it is not.
    #[test]
    fn an_overshoot_past_f32_saturates() {
        let max = f32::MAX;
        for (a, b, t, want) in [
            (-max, max, 1.5, max),
            (-max, max, -0.5, -max),
            (max, -max, 3.0, -max),
            (0.0, max, 2.0, max),
            (-1e38, 1e38, 1.25, 1.5e38),
        ] {
            let got = Offset::new(a, a).lerp(Offset::new(b, b), t);
            assert_eq!(got.px, want, "px {a} → {b} at {t}");
            assert_eq!(got.fraction, want, "fraction {a} → {b} at {t}");
        }
    }
}
