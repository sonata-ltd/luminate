//! Pure interpolation: the value a fraction of the way between two others.
//!
//! Every animatable value implements [`Interpolate`]. It is what a
//! transition's progress, a keyframe list ([`Keyframes`](crate::Keyframes))
//! and an externally driven progress (a scroll timeline, see
//! [`Progress`](crate::Progress)) evaluate: a function of the two ends and a
//! progress, with no engine, clock or state behind it.

use iced_core::Size;

use crate::structured::ColorAnimation;
use crate::value::Animatable;

/// What a blend may need besides its two ends and its progress.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct InterpolateContext {
    /// The box percentages resolve against (a transform's reference box), for
    /// a blend that cannot keep them symbolic. `None` when the caller has no
    /// box: such a blend treats a percentage as zero.
    pub reference: Option<Size>,
    /// How colours inside the value (gradient stops, drop-shadow colours)
    /// interpolate.
    pub colors: ColorAnimation,
}

impl InterpolateContext {
    /// No reference box, CSS's default colour interpolation.
    pub const DEFAULT: Self = Self {
        reference: None,
        colors: ColorAnimation::Default,
    };

    /// The same context, with `reference` as the box percentages resolve
    /// against.
    #[must_use]
    pub const fn with_reference(mut self, reference: Size) -> Self {
        self.reference = Some(reference);
        self
    }

    /// The same context, with colours interpolating by `colors`.
    #[must_use]
    pub const fn with_colors(mut self, colors: ColorAnimation) -> Self {
        self.colors = colors;
        self
    }
}

/// A value that blends between two of its kind by a progress.
///
/// `interpolate(to, t, cx)` is the value `t` of the way from `self` to `to`.
/// It is pure: the same arguments always give the same value.
///
/// * `t` may leave `0..=1` (an overshooting spring or easing):
///   implementations extrapolate rather than clamp, except where the type
///   itself has a range (a colour's alpha).
/// * At exactly `t == 0` and `t == 1` they return their ends unchanged.
/// * Values with no blend between them (CSS "discrete" animation) switch at
///   `t = 0.5`: `from` below it, `to` from it on.
///
/// Every [`Animatable`] value implements it, component by component, so a
/// value type implements one or the other, never both.
pub trait Interpolate: Clone + Send + Sync + 'static {
    /// The value `t` of the way from `self` to `to`.
    #[must_use]
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self;
}

impl<T: Animatable + Send + Sync> Interpolate for T {
    /// Component by component, each blended in `f64` and rounded once,
    /// saturated at `±f32::MAX`. [`Color`](iced_core::Color) blends
    /// premultiplied, as CSS does (see its [`Animatable`] implementation).
    fn interpolate(&self, to: &Self, t: f32, _: &InterpolateContext) -> Self {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        let mut from = crate::slots::Slots::zeroed(T::COMPONENTS);
        let mut end = crate::slots::Slots::zeroed(T::COMPONENTS);
        self.write(&mut from);
        to.write(&mut end);
        for (a, b) in from.iter_mut().zip(end.iter()) {
            *a = crate::track::lerp(*a, *b, t);
        }
        T::read(&from)
    }
}

#[cfg(test)]
mod tests {
    use iced_core::Color;

    use super::{Interpolate, InterpolateContext};

    const CX: InterpolateContext = InterpolateContext::DEFAULT;

    #[test]
    fn numbers_blend_and_keep_their_ends() {
        assert_eq!(2.0_f32.interpolate(&4.0, 0.5, &CX), 3.0);
        assert_eq!(2.0_f32.interpolate(&4.0, 1.5, &CX), 5.0, "extrapolates");
        // Exact ends, even where the arithmetic would round.
        let (a, b) = (0.1_f32, 0.7_f32);
        assert_eq!(a.interpolate(&b, 0.0, &CX).to_bits(), a.to_bits());
        assert_eq!(a.interpolate(&b, 1.0, &CX).to_bits(), b.to_bits());
    }

    #[test]
    fn far_apart_numbers_saturate() {
        let max = f32::MAX;
        assert_eq!((-max).interpolate(&max, 0.5, &CX), 0.0);
        assert_eq!((-max).interpolate(&max, 1.5, &CX), max);
    }

    /// CSS interpolates colours premultiplied, so a fade from
    /// transparent black to white never passes through grey.
    #[test]
    fn a_fade_from_transparent_does_not_darken() {
        let mid = Color::TRANSPARENT.interpolate(&Color::WHITE, 0.5, &CX);
        assert_eq!(mid, Color::from_rgba(1.0, 1.0, 1.0, 0.5));
    }
}
