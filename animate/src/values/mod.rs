//! CSS value types shared by everything that resolves lengths against a
//! box: transforms, gradients, and whatever comes next.
//!
//! The model is CSS Values 4's: a length is either absolute
//! ([`Length`]) or may also hold a percentage of some reference length
//! ([`LengthPercentage`]). Which reference a percentage is of belongs to
//! the property using the value, never to the value itself, so every
//! resolution takes the reference explicitly: a transform's `translateX`
//! resolves against the box's width, a gradient's circle radius against the
//! box's scaled diagonal, a stop position against the gradient line's
//! length.
//!
//! The constraint "a length, no percentage" (CSS's `<length>`, as for a
//! transform origin's depth) is a type, [`Length`], not a runtime check: a
//! [`LengthPercentage`] cannot be passed where only a [`Length`] is
//! accepted.
//!
//! Relative units other than percentages (`em`, `vw`, …) are the host's to
//! resolve: by the time a value reaches here it is in logical pixels. So
//! every length-only expression folds to a number, and [`Length`] is one.
//!
//! [`LengthPercentage`] keeps the common affine case, `calc(px + %)`, as
//! an allocation-free [`Offset`]; only `min()`, `max()` and `clamp()` of
//! values that mix pixels and percentages need expression nodes, which are
//! shared (`Arc`) and immutable. Interpolation follows CSS Values 4: the
//! blend of two values is their mix, kept as an expression and resolved
//! against whatever reference length is current when it is read, so a
//! resize mid-animation re-evaluates the percentages and the `min()` of
//! both ends rather than interpolating numbers resolved at an old size.

mod length_percentage;
mod offset;

pub use length_percentage::LengthPercentage;
pub(crate) use length_percentage::PrefixValues;
pub use offset::Offset;

/// An absolute length in logical pixels: CSS `<length>` once the host has
/// resolved its relative units.
///
/// Where a property takes no percentage (a transform origin's depth,
/// `translateZ`, `perspective`), the type says so: a
/// [`LengthPercentage`] does not convert into a `Length`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Length(f32);

impl Length {
    /// No length.
    pub const ZERO: Self = Self(0.0);

    /// `px` logical pixels.
    #[must_use]
    pub const fn px(px: f32) -> Self {
        Self(px)
    }

    /// The length in logical pixels.
    #[must_use]
    pub const fn to_px(self) -> f32 {
        self.0
    }

    /// Whether it is a finite number.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

impl From<f32> for Length {
    /// Logical pixels.
    fn from(px: f32) -> Self {
        Self(px)
    }
}

impl crate::value::Animatable for Length {
    const COMPONENTS: usize = 1;

    fn write(self, out: &mut [f32]) {
        out[0] = self.0;
    }

    fn read(src: &[f32]) -> Self {
        Self(src[0])
    }
}

impl crate::transform::Interpolate for Length {
    fn interpolate(&self, to: &Self, t: f32) -> Self {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        // In `f64`, saturated: see `track::lerp`.
        Self(crate::track::lerp(self.0, to.0, t))
    }
}

#[cfg(test)]
mod tests {
    use super::Length;
    use crate::transform::Interpolate;

    /// Review round 6: ends so far apart that `b − a` is past `f32` blend
    /// in `f64`, rounded once, and an overshoot past `f32` saturates at
    /// `±f32::MAX` (it was `Length(inf)` at `t = 0.5`).
    #[test]
    fn far_apart_lengths_blend_finite() {
        let max = f32::MAX;
        for (a, b, t, want) in [
            (-max, max, 0.5, 0.0),
            (-max, max, 0.25, -max / 2.0),
            (max, -max, 0.75, -max / 2.0),
            (-max, max, 1.5, max),
            (-max, max, -0.5, -max),
            (2.0, 4.0, 0.5, 3.0),
        ] {
            let got = Length::px(a).interpolate(&Length::px(b), t);
            assert_eq!(got.to_px(), want, "{a} → {b} at {t}");
        }
    }
}
