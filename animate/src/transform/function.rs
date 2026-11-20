//! CSS transform functions, the lengths they take and the transform origin.

use iced_core::{Point, Radians, Rectangle, Size, Vector};

use super::affine::Affine;
use crate::value::{Animatable, MAX_COMPONENTS};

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

    pub(super) fn lerp(self, to: Self, t: f32) -> Self {
        Self::new(
            self.px + (to.px - self.px) * t,
            self.fraction + (to.fraction - self.fraction) * t,
        )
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

    fn write(self, out: &mut [f32; MAX_COMPONENTS]) {
        out[0] = self.px;
        out[1] = self.fraction;
    }

    fn read(src: &[f32; MAX_COMPONENTS]) -> Self {
        Self::new(src[0], src[1])
    }
}

/// The point a transform turns, scales and skews about, in the box it
/// transforms: CSS `transform-origin` in two dimensions.
///
/// Each coordinate is an [`Offset`] from the box's top-left corner, so
/// `50% 50%` — [`CENTRE`](Self::CENTRE), the default as in CSS — stays at
/// the centre as the box changes size. Animatable as four components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformOrigin {
    /// From the box's left edge.
    pub x: Offset,
    /// From the box's top edge.
    pub y: Offset,
}

impl TransformOrigin {
    /// The centre of the box: `50% 50%`.
    pub const CENTRE: Self = Self::new(Offset::with_fraction(0.5), Offset::with_fraction(0.5));

    /// The top-left corner of the box: `0 0`.
    pub const TOP_LEFT: Self = Self::new(Offset::ZERO, Offset::ZERO);

    /// `x` from the left edge and `y` from the top.
    #[must_use]
    pub const fn new(x: Offset, y: Offset) -> Self {
        Self { x, y }
    }

    /// The origin as a point in the space `reference` is laid out in.
    #[must_use]
    pub fn resolve(self, reference: Rectangle) -> Point {
        Point::new(
            reference.x + self.x.resolve(reference.width),
            reference.y + self.y.resolve(reference.height),
        )
    }
}

impl Default for TransformOrigin {
    fn default() -> Self {
        Self::CENTRE
    }
}

impl Animatable for TransformOrigin {
    const COMPONENTS: usize = 4;

    fn write(self, out: &mut [f32; MAX_COMPONENTS]) {
        out[0] = self.x.px;
        out[1] = self.y.px;
        out[2] = self.x.fraction;
        out[3] = self.y.fraction;
    }

    fn read(src: &[f32; MAX_COMPONENTS]) -> Self {
        Self::new(Offset::new(src[0], src[2]), Offset::new(src[1], src[3]))
    }
}

/// One CSS 2D transform function.
///
/// A [`TransformList`](super::TransformList) applies them in order, the
/// first outermost, as CSS does. Angles are clockwise on screen. Each
/// variant interpolates against the same variant, and against the other
/// derivatives of its primitive (CSS Transforms 1 §10: `translate` for
/// [`TranslateX`](Self::TranslateX) and [`TranslateY`](Self::TranslateY),
/// `scale` for [`ScaleX`](Self::ScaleX) and [`ScaleY`](Self::ScaleY)).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TransformFunction {
    /// `translate(x, y)`, percentages of the box's width and height.
    Translate(Offset, Offset),
    /// `translateX(x)`, a percentage of the box's width.
    TranslateX(Offset),
    /// `translateY(y)`, a percentage of the box's height.
    TranslateY(Offset),
    /// `scale(x, y)`.
    Scale(f32, f32),
    /// `scaleX(x)`.
    ScaleX(f32),
    /// `scaleY(y)`.
    ScaleY(f32),
    /// `rotate(angle)`.
    Rotate(Radians),
    /// `skew(x, y)`.
    Skew(Radians, Radians),
    /// `skewX(angle)`.
    SkewX(Radians),
    /// `skewY(angle)`.
    SkewY(Radians),
    /// `matrix(a, b, c, d, e, f)`.
    Matrix(Affine),
}

impl TransformFunction {
    /// The function as a map, its percentages resolved against a box of
    /// `reference` size.
    #[must_use]
    pub fn to_affine(self, reference: Size) -> Affine {
        match self {
            Self::Translate(..) | Self::TranslateX(_) | Self::TranslateY(_) => {
                let (x, y) = self.translation();
                Affine::with_translation(Vector::new(
                    x.resolve(reference.width),
                    y.resolve(reference.height),
                ))
            }
            Self::Scale(..) | Self::ScaleX(_) | Self::ScaleY(_) => {
                let (x, y) = self.scale();
                Affine::with_scale(x, y)
            }
            Self::Rotate(angle) => Affine::with_rotation(angle),
            Self::Skew(x, y) => Affine::with_skew(x, y),
            Self::SkewX(x) => Affine::with_skew(x, Radians(0.0)),
            Self::SkewY(y) => Affine::with_skew(Radians(0.0), y),
            Self::Matrix(matrix) => matrix,
        }
    }

    /// The identity function of the same name: CSS's padding for a list
    /// shorter than the one it interpolates against (§9).
    #[must_use]
    pub fn identity(self) -> Self {
        match self {
            Self::Translate(..) => Self::Translate(Offset::ZERO, Offset::ZERO),
            Self::TranslateX(_) => Self::TranslateX(Offset::ZERO),
            Self::TranslateY(_) => Self::TranslateY(Offset::ZERO),
            Self::Scale(..) => Self::Scale(1.0, 1.0),
            Self::ScaleX(_) => Self::ScaleX(1.0),
            Self::ScaleY(_) => Self::ScaleY(1.0),
            Self::Rotate(_) => Self::Rotate(Radians(0.0)),
            Self::Skew(..) => Self::Skew(Radians(0.0), Radians(0.0)),
            Self::SkewX(_) => Self::SkewX(Radians(0.0)),
            Self::SkewY(_) => Self::SkewY(Radians(0.0)),
            Self::Matrix(_) => Self::Matrix(Affine::IDENTITY),
        }
    }

    /// Whether every parameter is a finite number.
    #[must_use]
    pub fn is_finite(self) -> bool {
        match self {
            Self::Translate(x, y) => x.is_finite() && y.is_finite(),
            Self::TranslateX(x) | Self::TranslateY(x) => x.is_finite(),
            Self::Scale(x, y) => x.is_finite() && y.is_finite(),
            Self::ScaleX(x) | Self::ScaleY(x) => x.is_finite(),
            Self::Rotate(angle) | Self::SkewX(angle) | Self::SkewY(angle) => angle.0.is_finite(),
            Self::Skew(x, y) => x.0.is_finite() && y.0.is_finite(),
            Self::Matrix(matrix) => matrix.is_finite(),
        }
    }

    /// The `translate` primitive's arguments, for a translation.
    pub(super) fn translation(self) -> (Offset, Offset) {
        match self {
            Self::Translate(x, y) => (x, y),
            Self::TranslateX(x) => (x, Offset::ZERO),
            Self::TranslateY(y) => (Offset::ZERO, y),
            _ => (Offset::ZERO, Offset::ZERO),
        }
    }

    /// The `scale` primitive's arguments, for a scale.
    pub(super) fn scale(self) -> (f32, f32) {
        match self {
            Self::Scale(x, y) => (x, y),
            Self::ScaleX(x) => (x, 1.0),
            Self::ScaleY(y) => (1.0, y),
            _ => (1.0, 1.0),
        }
    }

    /// The pair interpolated the CSS way (§9, §10): numerically when both
    /// have the same name, through their common primitive when they share
    /// one. `None` when they share neither, or when both are matrices,
    /// which CSS interpolates by decomposition instead.
    pub(super) fn interpolate(self, to: Self, t: f32) -> Option<Self> {
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        let angle = |a: Radians, b: Radians| Radians(lerp(a.0, b.0));

        Some(match (self, to) {
            (Self::TranslateX(a), Self::TranslateX(b)) => Self::TranslateX(a.lerp(b, t)),
            (Self::TranslateY(a), Self::TranslateY(b)) => Self::TranslateY(a.lerp(b, t)),
            (
                Self::Translate(..) | Self::TranslateX(_) | Self::TranslateY(_),
                Self::Translate(..) | Self::TranslateX(_) | Self::TranslateY(_),
            ) => {
                let ((ax, ay), (bx, by)) = (self.translation(), to.translation());
                Self::Translate(ax.lerp(bx, t), ay.lerp(by, t))
            }
            (Self::ScaleX(a), Self::ScaleX(b)) => Self::ScaleX(lerp(a, b)),
            (Self::ScaleY(a), Self::ScaleY(b)) => Self::ScaleY(lerp(a, b)),
            (
                Self::Scale(..) | Self::ScaleX(_) | Self::ScaleY(_),
                Self::Scale(..) | Self::ScaleX(_) | Self::ScaleY(_),
            ) => {
                let ((ax, ay), (bx, by)) = (self.scale(), to.scale());
                Self::Scale(lerp(ax, bx), lerp(ay, by))
            }
            (Self::Rotate(a), Self::Rotate(b)) => Self::Rotate(angle(a, b)),
            (Self::Skew(ax, ay), Self::Skew(bx, by)) => Self::Skew(angle(ax, bx), angle(ay, by)),
            (Self::SkewX(a), Self::SkewX(b)) => Self::SkewX(angle(a, b)),
            (Self::SkewY(a), Self::SkewY(b)) => Self::SkewY(angle(a, b)),
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Degrees;

    #[test]
    fn an_offset_resolves_pixels_plus_a_share_of_the_side() {
        assert_eq!(Offset::new(10.0, 0.5).resolve(200.0), 110.0);
        assert_eq!(Offset::from(7.0).resolve(1000.0), 7.0);
        assert_eq!(Offset::with_fraction(-0.5).resolve(40.0), -20.0);
    }

    #[test]
    fn the_default_origin_is_the_centre_wherever_the_box_is() {
        let reference = Rectangle::new(Point::new(10.0, 20.0), Size::new(100.0, 50.0));
        assert_eq!(
            TransformOrigin::default().resolve(reference),
            Point::new(60.0, 45.0)
        );
        assert_eq!(
            TransformOrigin::TOP_LEFT.resolve(reference),
            Point::new(10.0, 20.0)
        );
    }

    #[test]
    fn the_origin_round_trips_through_its_components() {
        let origin = TransformOrigin::new(Offset::new(1.0, 0.25), Offset::new(-2.0, 0.75));
        let mut slots = [0.0; MAX_COMPONENTS];
        origin.write(&mut slots);
        assert_eq!(TransformOrigin::read(&slots), origin);
    }

    #[test]
    fn percentages_resolve_against_the_reference_size() {
        let shift =
            TransformFunction::Translate(Offset::with_fraction(0.5), Offset::new(3.0, -1.0));
        let map = shift.to_affine(Size::new(200.0, 10.0));
        assert_eq!(map.translation(), Vector::new(100.0, -7.0));
    }

    #[test]
    fn derivatives_interpolate_through_their_primitive() {
        // translateX(100px) to translateY(100px): both are translate().
        let half = TransformFunction::TranslateX(100.0.into())
            .interpolate(TransformFunction::TranslateY(100.0.into()), 0.5)
            .expect("one primitive");
        assert_eq!(half, TransformFunction::Translate(50.0.into(), 50.0.into()));

        let scaled = TransformFunction::ScaleX(3.0)
            .interpolate(TransformFunction::Scale(1.0, 5.0), 0.5)
            .expect("one primitive");
        assert_eq!(scaled, TransformFunction::Scale(2.0, 3.0));
    }

    #[test]
    fn functions_with_the_same_name_keep_it() {
        let rotated = TransformFunction::Rotate(Radians(0.0))
            .interpolate(TransformFunction::Rotate(Degrees(270.0).into()), 0.5)
            .expect("same name");
        let TransformFunction::Rotate(angle) = rotated else {
            panic!("a rotation stays a rotation");
        };
        // 135 degrees, the long way: a matrix blend would have lost the turn.
        assert!((angle.0 - 135_f32.to_radians()).abs() < 1e-5);
    }

    #[test]
    fn unrelated_functions_and_matrices_do_not_pair() {
        let rotate = TransformFunction::Rotate(Radians(1.0));
        let skew = TransformFunction::SkewX(Radians(1.0));
        assert_eq!(rotate.interpolate(skew, 0.5), None);
        // skewX and skew share no primitive in CSS Transforms 1.
        let skew_both = TransformFunction::Skew(Radians(1.0), Radians(0.0));
        assert_eq!(skew.interpolate(skew_both, 0.5), None);
        let matrix = TransformFunction::Matrix(Affine::IDENTITY);
        assert_eq!(matrix.interpolate(matrix, 0.5), None);
    }

    #[test]
    fn identity_functions_change_nothing() {
        let reference = Size::new(30.0, 40.0);
        for function in [
            TransformFunction::Translate(Offset::new(1.0, 0.5), 2.0.into()),
            TransformFunction::ScaleY(3.0),
            TransformFunction::Rotate(Radians(2.0)),
            TransformFunction::Skew(Radians(0.3), Radians(0.2)),
            TransformFunction::Matrix(Affine::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
        ] {
            assert_eq!(function.identity().to_affine(reference), Affine::IDENTITY);
        }
    }
}
