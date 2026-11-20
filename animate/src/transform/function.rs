//! CSS transform functions, the lengths they take and the transform origin.

use iced_core::{Point, Radians, Rectangle, Size};

use super::affine::Affine;
use super::matrix3d::Matrix3d;
use crate::value::Animatable;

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

    fn write(self, out: &mut [f32]) {
        out[0] = self.px;
        out[1] = self.fraction;
    }

    fn read(src: &[f32]) -> Self {
        Self::new(src[0], src[1])
    }
}

/// The point a transform turns, scales and skews about, in the box it
/// transforms: CSS `transform-origin`.
///
/// `x` and `y` are [`Offset`]s from the box's top-left corner, so `50% 50%`
/// — [`CENTRE`](Self::CENTRE), the default as in CSS — stays at the centre
/// as the box changes size. `z` is a depth in logical pixels, towards the
/// viewer; CSS takes no percentage there. Animatable component by component
/// (five numbers: each offset's pixels and fraction, then the depth), so a
/// spring carries every component's velocity across a retarget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformOrigin {
    /// From the box's left edge.
    pub x: Offset,
    /// From the box's top edge.
    pub y: Offset,
    /// Depth, in logical pixels: CSS's third `transform-origin` value.
    pub z: f32,
}

impl TransformOrigin {
    /// The centre of the box: `50% 50%`.
    pub const CENTRE: Self = Self::new(Offset::with_fraction(0.5), Offset::with_fraction(0.5));

    /// The top-left corner of the box: `0 0`.
    pub const TOP_LEFT: Self = Self::new(Offset::ZERO, Offset::ZERO);

    /// `x` from the left edge and `y` from the top, at depth zero.
    #[must_use]
    pub const fn new(x: Offset, y: Offset) -> Self {
        Self { x, y, z: 0.0 }
    }

    /// Sets the depth, in logical pixels.
    #[must_use]
    pub const fn z(mut self, z: f32) -> Self {
        self.z = z;
        self
    }

    /// The origin as a point in the space `reference` is laid out in; the
    /// depth is [`z`](Self::z).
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
    const COMPONENTS: usize = 5;

    fn write(self, out: &mut [f32]) {
        out[0] = self.x.px;
        out[1] = self.y.px;
        out[2] = self.x.fraction;
        out[3] = self.y.fraction;
        out[4] = self.z;
    }

    fn read(src: &[f32]) -> Self {
        Self::new(Offset::new(src[0], src[2]), Offset::new(src[1], src[3])).z(src[4])
    }
}

impl super::Interpolate for TransformOrigin {
    fn interpolate(&self, to: &Self, t: f32) -> Self {
        Self::new(self.x.lerp(to.x, t), self.y.lerp(to.y, t)).z(self.z + (to.z - self.z) * t)
    }
}

/// One CSS transform function, 2D or 3D.
///
/// A [`TransformList`](super::TransformList) applies them in order, the
/// first outermost, as CSS does. Angles are clockwise on screen (about the
/// axis, as one looks from its end towards the origin). Percentages are
/// [`Offset`]s, resolved against the box when the list is.
///
/// Interpolation follows CSS Transforms 2 §14: functions of one name blend
/// numerically; functions sharing a primitive (`translate*`, `scale*`,
/// `rotate*`) blend through it — the 2D primitive when both are 2D, the 3D
/// one otherwise; `matrix`, `matrix3d` and `perspective` blend as matrices,
/// as does a `rotate3d` pair about two different axes with both angles
/// non-zero.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TransformFunction {
    /// `translate(x, y)`, percentages of the box's width and height.
    Translate(Offset, Offset),
    /// `translateX(x)`, a percentage of the box's width.
    TranslateX(Offset),
    /// `translateY(y)`, a percentage of the box's height.
    TranslateY(Offset),
    /// `translateZ(z)`, in logical pixels: depth takes no percentage.
    TranslateZ(f32),
    /// `translate3d(x, y, z)`.
    Translate3d(Offset, Offset, f32),
    /// `scale(x, y)`.
    Scale(f32, f32),
    /// `scaleX(x)`.
    ScaleX(f32),
    /// `scaleY(y)`.
    ScaleY(f32),
    /// `scaleZ(z)`.
    ScaleZ(f32),
    /// `scale3d(x, y, z)`.
    Scale3d(f32, f32, f32),
    /// `rotate(angle)`.
    Rotate(Radians),
    /// `rotateX(angle)`.
    RotateX(Radians),
    /// `rotateY(angle)`.
    RotateY(Radians),
    /// `rotateZ(angle)`.
    RotateZ(Radians),
    /// `rotate3d(x, y, z, angle)`: about the direction `[x, y, z]`, which
    /// need not be normalised; one that cannot be is no rotation.
    Rotate3d([f32; 3], Radians),
    /// `skew(x, y)`.
    Skew(Radians, Radians),
    /// `skewX(angle)`.
    SkewX(Radians),
    /// `skewY(angle)`.
    SkewY(Radians),
    /// `perspective(d)`; `None` is `perspective(none)`. A distance below
    /// one pixel draws as one pixel.
    Perspective(Option<f32>),
    /// `matrix(a, b, c, d, e, f)`.
    Matrix(Affine),
    /// `matrix3d(…)`.
    Matrix3d(Matrix3d),
}

/// How two functions at one position of two lists interpolate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Pairing {
    /// As one function, numerically.
    Function(TransformFunction),
    /// As two matrices, by decomposition, after which matching goes on.
    Matrices,
    /// Not at all: from here on the lists blend as matrices.
    Mismatch,
}

impl TransformFunction {
    /// The function as a matrix, its percentages resolved against a box of
    /// `reference` size.
    #[must_use]
    pub fn to_matrix(self, reference: Size) -> Matrix3d {
        match self {
            Self::Translate(..)
            | Self::TranslateX(_)
            | Self::TranslateY(_)
            | Self::TranslateZ(_)
            | Self::Translate3d(..) => {
                let (x, y, z) = self.translation();
                Matrix3d::with_translation(
                    x.resolve(reference.width),
                    y.resolve(reference.height),
                    z,
                )
            }
            Self::Scale(..)
            | Self::ScaleX(_)
            | Self::ScaleY(_)
            | Self::ScaleZ(_)
            | Self::Scale3d(..) => {
                let (x, y, z) = self.scale();
                Matrix3d::with_scale(x, y, z)
            }
            Self::Rotate(angle) | Self::RotateZ(angle) => {
                Matrix3d::from(Affine::with_rotation(angle))
            }
            Self::RotateX(angle) => Matrix3d::with_rotation_x(angle),
            Self::RotateY(angle) => Matrix3d::with_rotation_y(angle),
            Self::Rotate3d(axis, angle) => Matrix3d::with_rotation(axis, angle),
            Self::Skew(x, y) => Matrix3d::from(Affine::with_skew(x, y)),
            Self::SkewX(x) => Matrix3d::from(Affine::with_skew(x, Radians(0.0))),
            Self::SkewY(y) => Matrix3d::from(Affine::with_skew(Radians(0.0), y)),
            Self::Perspective(distance) => Matrix3d::with_perspective(distance),
            Self::Matrix(matrix) => Matrix3d::from(matrix),
            Self::Matrix3d(matrix) => matrix,
        }
    }

    /// The function as a 2D map, its percentages resolved against a box of
    /// `reference` size; `None` when it is not exactly a 2D affine map
    /// (depth or perspective would be lost). `rotateZ` and a `matrix3d`
    /// that is a 2D matrix are.
    #[must_use]
    pub fn to_affine(self, reference: Size) -> Option<Affine> {
        self.to_matrix(reference).to_affine()
    }

    /// Whether the function is one of CSS's 2D transform functions, whose
    /// interpolation primitives are the 2D ones.
    #[must_use]
    pub fn is_2d(self) -> bool {
        matches!(
            self,
            Self::Translate(..)
                | Self::TranslateX(_)
                | Self::TranslateY(_)
                | Self::Scale(..)
                | Self::ScaleX(_)
                | Self::ScaleY(_)
                | Self::Rotate(_)
                | Self::Skew(..)
                | Self::SkewX(_)
                | Self::SkewY(_)
                | Self::Matrix(_)
        )
    }

    /// Whether any length in it is a percentage of the box, so that its
    /// matrix depends on the box's size.
    pub(super) fn depends_on_size(self) -> bool {
        let (x, y, _) = self.translation();
        x.fraction != 0.0 || y.fraction != 0.0
    }

    /// The identity function of the same name: CSS's padding for a list
    /// shorter than the one it interpolates against (§9).
    #[must_use]
    pub fn identity(self) -> Self {
        let zero = Radians(0.0);
        match self {
            Self::Translate(..) => Self::Translate(Offset::ZERO, Offset::ZERO),
            Self::TranslateX(_) => Self::TranslateX(Offset::ZERO),
            Self::TranslateY(_) => Self::TranslateY(Offset::ZERO),
            Self::TranslateZ(_) => Self::TranslateZ(0.0),
            Self::Translate3d(..) => Self::Translate3d(Offset::ZERO, Offset::ZERO, 0.0),
            Self::Scale(..) => Self::Scale(1.0, 1.0),
            Self::ScaleX(_) => Self::ScaleX(1.0),
            Self::ScaleY(_) => Self::ScaleY(1.0),
            Self::ScaleZ(_) => Self::ScaleZ(1.0),
            Self::Scale3d(..) => Self::Scale3d(1.0, 1.0, 1.0),
            Self::Rotate(_) => Self::Rotate(zero),
            Self::RotateX(_) => Self::RotateX(zero),
            Self::RotateY(_) => Self::RotateY(zero),
            Self::RotateZ(_) => Self::RotateZ(zero),
            Self::Rotate3d(axis, _) => Self::Rotate3d(axis, zero),
            Self::Skew(..) => Self::Skew(zero, zero),
            Self::SkewX(_) => Self::SkewX(zero),
            Self::SkewY(_) => Self::SkewY(zero),
            Self::Perspective(_) => Self::Perspective(None),
            Self::Matrix(_) => Self::Matrix(Affine::IDENTITY),
            Self::Matrix3d(_) => Self::Matrix3d(Matrix3d::IDENTITY),
        }
    }

    /// Whether every parameter is a finite number. `perspective(none)` is.
    #[must_use]
    pub fn is_finite(self) -> bool {
        let finite = |values: &[f32]| values.iter().all(|v| v.is_finite());
        match self {
            Self::Translate(x, y) => x.is_finite() && y.is_finite(),
            Self::TranslateX(x) | Self::TranslateY(x) => x.is_finite(),
            Self::Translate3d(x, y, z) => x.is_finite() && y.is_finite() && z.is_finite(),
            Self::TranslateZ(v) | Self::ScaleX(v) | Self::ScaleY(v) | Self::ScaleZ(v) => {
                v.is_finite()
            }
            Self::Scale(x, y) => finite(&[x, y]),
            Self::Scale3d(x, y, z) => finite(&[x, y, z]),
            Self::Rotate(a)
            | Self::RotateX(a)
            | Self::RotateY(a)
            | Self::RotateZ(a)
            | Self::SkewX(a)
            | Self::SkewY(a) => a.0.is_finite(),
            Self::Rotate3d(axis, a) => finite(&axis) && a.0.is_finite(),
            Self::Skew(x, y) => finite(&[x.0, y.0]),
            Self::Perspective(d) => d.is_none_or(f32::is_finite),
            Self::Matrix(matrix) => matrix.is_finite(),
            Self::Matrix3d(matrix) => matrix.is_finite(),
        }
    }

    /// The `translate3d` primitive's arguments, for a translation.
    pub(super) fn translation(self) -> (Offset, Offset, f32) {
        match self {
            Self::Translate(x, y) => (x, y, 0.0),
            Self::TranslateX(x) => (x, Offset::ZERO, 0.0),
            Self::TranslateY(y) => (Offset::ZERO, y, 0.0),
            Self::TranslateZ(z) => (Offset::ZERO, Offset::ZERO, z),
            Self::Translate3d(x, y, z) => (x, y, z),
            _ => (Offset::ZERO, Offset::ZERO, 0.0),
        }
    }

    /// The `scale3d` primitive's arguments, for a scale.
    pub(super) fn scale(self) -> (f32, f32, f32) {
        match self {
            Self::Scale(x, y) => (x, y, 1.0),
            Self::ScaleX(x) => (x, 1.0, 1.0),
            Self::ScaleY(y) => (1.0, y, 1.0),
            Self::ScaleZ(z) => (1.0, 1.0, z),
            Self::Scale3d(x, y, z) => (x, y, z),
            _ => (1.0, 1.0, 1.0),
        }
    }

    /// The `rotate3d` primitive's arguments, for a rotation.
    fn rotation(self) -> Option<([f32; 3], Radians)> {
        Some(match self {
            Self::Rotate(a) | Self::RotateZ(a) => ([0.0, 0.0, 1.0], a),
            Self::RotateX(a) => ([1.0, 0.0, 0.0], a),
            Self::RotateY(a) => ([0.0, 1.0, 0.0], a),
            Self::Rotate3d(axis, a) => (axis, a),
            _ => return None,
        })
    }

    fn is_matrix(self) -> bool {
        matches!(
            self,
            Self::Matrix(_) | Self::Matrix3d(_) | Self::Perspective(_)
        )
    }

    /// How the pair interpolates the CSS way (Transforms 1 §9, §10;
    /// Transforms 2 §14), and the function `t` of the way when it does so
    /// as one.
    pub(super) fn pair(self, to: Self, t: f32) -> Pairing {
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        let angle = |a: Radians, b: Radians| Radians(lerp(a.0, b.0));
        let both_2d = self.is_2d() && to.is_2d();
        let translations = |f: Self| {
            matches!(
                f,
                Self::Translate(..)
                    | Self::TranslateX(_)
                    | Self::TranslateY(_)
                    | Self::TranslateZ(_)
                    | Self::Translate3d(..)
            )
        };
        let scales = |f: Self| {
            matches!(
                f,
                Self::Scale(..)
                    | Self::ScaleX(_)
                    | Self::ScaleY(_)
                    | Self::ScaleZ(_)
                    | Self::Scale3d(..)
            )
        };

        Pairing::Function(match (self, to) {
            _ if self.is_matrix() && to.is_matrix() => return Pairing::Matrices,
            (Self::TranslateX(a), Self::TranslateX(b)) => Self::TranslateX(a.lerp(b, t)),
            (Self::TranslateY(a), Self::TranslateY(b)) => Self::TranslateY(a.lerp(b, t)),
            (Self::TranslateZ(a), Self::TranslateZ(b)) => Self::TranslateZ(lerp(a, b)),
            _ if translations(self) && translations(to) => {
                let ((ax, ay, az), (bx, by, bz)) = (self.translation(), to.translation());
                if both_2d {
                    Self::Translate(ax.lerp(bx, t), ay.lerp(by, t))
                } else {
                    Self::Translate3d(ax.lerp(bx, t), ay.lerp(by, t), lerp(az, bz))
                }
            }
            (Self::ScaleX(a), Self::ScaleX(b)) => Self::ScaleX(lerp(a, b)),
            (Self::ScaleY(a), Self::ScaleY(b)) => Self::ScaleY(lerp(a, b)),
            (Self::ScaleZ(a), Self::ScaleZ(b)) => Self::ScaleZ(lerp(a, b)),
            _ if scales(self) && scales(to) => {
                let ((ax, ay, az), (bx, by, bz)) = (self.scale(), to.scale());
                if both_2d {
                    Self::Scale(lerp(ax, bx), lerp(ay, by))
                } else {
                    Self::Scale3d(lerp(ax, bx), lerp(ay, by), lerp(az, bz))
                }
            }
            (Self::Rotate(a), Self::Rotate(b)) => Self::Rotate(angle(a, b)),
            (Self::RotateX(a), Self::RotateX(b)) => Self::RotateX(angle(a, b)),
            (Self::RotateY(a), Self::RotateY(b)) => Self::RotateY(angle(a, b)),
            (Self::RotateZ(a), Self::RotateZ(b)) => Self::RotateZ(angle(a, b)),
            _ => match (self.rotation(), to.rotation()) {
                (Some((a_axis, a)), Some((b_axis, b))) => {
                    // §14: normalised axes; different ones with both angles
                    // non-zero blend as matrices.
                    let (na, nb) = (normalised(a_axis), normalised(b_axis));
                    if na != nb && a.0 != 0.0 && b.0 != 0.0 {
                        return Pairing::Matrices;
                    }
                    let axis = if a.0 != 0.0 {
                        na
                    } else if b.0 != 0.0 {
                        nb
                    } else {
                        Some([0.0, 0.0, 1.0])
                    };
                    match axis {
                        Some(axis) => Self::Rotate3d(axis, angle(a, b)),
                        // An axis that cannot be normalised is no rotation,
                        // and a pair holding one blends as matrices.
                        None => return Pairing::Matrices,
                    }
                }
                _ => match (self, to) {
                    (Self::Skew(ax, ay), Self::Skew(bx, by)) => {
                        Self::Skew(angle(ax, bx), angle(ay, by))
                    }
                    (Self::SkewX(a), Self::SkewX(b)) => Self::SkewX(angle(a, b)),
                    (Self::SkewY(a), Self::SkewY(b)) => Self::SkewY(angle(a, b)),
                    _ => return Pairing::Mismatch,
                },
            },
        })
    }
}

/// `axis` normalised, in `f64` and back; `None` when it cannot be.
fn normalised(axis: [f32; 3]) -> Option<[f32; 3]> {
    let wide = axis.map(f64::from);
    let length = (wide[0] * wide[0] + wide[1] * wide[1] + wide[2] * wide[2]).sqrt();
    (length.is_finite() && length > 0.0).then(|| wide.map(|v| (v / length) as f32))
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use iced_core::Degrees;

    /// The pair as one function, when it blends as one.
    fn blend(a: TransformFunction, b: TransformFunction, t: f32) -> Option<TransformFunction> {
        match a.pair(b, t) {
            Pairing::Function(function) => Some(function),
            _ => None,
        }
    }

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
        let origin = TransformOrigin::new(Offset::new(1.0, 0.25), Offset::new(-2.0, 0.75)).z(-9.0);
        let mut slots = [0.0; TransformOrigin::COMPONENTS];
        origin.write(&mut slots);
        assert_eq!(TransformOrigin::read(&slots), origin);
    }

    /// Five components: wider than one engine track, animated in two lanes
    /// under one curve.
    #[test]
    fn a_3d_origin_animates_component_by_component() {
        use crate::testing::FrameClock;
        use crate::{Curve, Easing, Motion, key};
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::ease(Easing::Linear, std::time::Duration::from_millis(100));
        let _ = m.to(k, curve, TransformOrigin::TOP_LEFT);
        let end = TransformOrigin::new(Offset::with_px(10.0), Offset::with_fraction(1.0)).z(40.0);
        let origin = m.to(k, curve, end);
        let _ = clock.run_until_settled();
        assert_eq!(origin.get(), end);
        assert_eq!(
            crate::transform::Interpolate::interpolate(&TransformOrigin::TOP_LEFT, &end, 0.5),
            TransformOrigin::new(Offset::with_px(5.0), Offset::with_fraction(0.5)).z(20.0)
        );
    }

    #[test]
    fn percentages_resolve_against_the_reference_size() {
        let shift =
            TransformFunction::Translate(Offset::with_fraction(0.5), Offset::new(3.0, -1.0));
        let map = shift.to_affine(Size::new(200.0, 10.0)).expect("2D");
        assert_eq!(map.translation(), iced_core::Vector::new(100.0, -7.0));
    }

    #[test]
    fn derivatives_interpolate_through_their_primitive() {
        // translateX(100px) to translateY(100px): both are translate().
        let half = blend(
            TransformFunction::TranslateX(100.0.into()),
            TransformFunction::TranslateY(100.0.into()),
            0.5,
        )
        .expect("one primitive");
        assert_eq!(half, TransformFunction::Translate(50.0.into(), 50.0.into()));

        let scaled = blend(
            TransformFunction::ScaleX(3.0),
            TransformFunction::Scale(1.0, 5.0),
            0.5,
        )
        .expect("one primitive");
        assert_eq!(scaled, TransformFunction::Scale(2.0, 3.0));
    }

    #[test]
    fn functions_with_the_same_name_keep_it() {
        let rotated = blend(
            TransformFunction::Rotate(Radians(0.0)),
            TransformFunction::Rotate(Degrees(270.0).into()),
            0.5,
        )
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
        assert_eq!(rotate.pair(skew, 0.5), Pairing::Mismatch);
        // skewX and skew share no primitive in CSS Transforms 1.
        let skew_both = TransformFunction::Skew(Radians(1.0), Radians(0.0));
        assert_eq!(skew.pair(skew_both, 0.5), Pairing::Mismatch);
        // Matrices, matrix3d and perspective pair as matrices.
        let matrix = TransformFunction::Matrix(Affine::IDENTITY);
        assert_eq!(matrix.pair(matrix, 0.5), Pairing::Matrices);
        let perspective = TransformFunction::Perspective(Some(400.0));
        let matrix3d = TransformFunction::Matrix3d(Matrix3d::IDENTITY);
        assert_eq!(perspective.pair(matrix3d, 0.5), Pairing::Matrices);
    }

    /// CSS Transforms 2 §14's own example: translateX(100px) to
    /// translateZ(100px) goes through translate3d.
    #[test]
    fn a_2d_and_a_3d_function_pair_through_the_3d_primitive() {
        let half = blend(
            TransformFunction::TranslateX(100.0.into()),
            TransformFunction::TranslateZ(100.0),
            0.5,
        );
        assert_eq!(
            half,
            Some(TransformFunction::Translate3d(
                50.0.into(),
                Offset::ZERO,
                50.0
            ))
        );
        let scaled = blend(
            TransformFunction::Scale(2.0, 2.0),
            TransformFunction::ScaleZ(3.0),
            0.5,
        );
        assert_eq!(scaled, Some(TransformFunction::Scale3d(1.5, 1.5, 2.0)));
    }

    #[test]
    fn rotations_follow_the_rotate3d_axis_rule() {
        let quarter = Radians(std::f32::consts::FRAC_PI_2);
        // Same axis once normalised: the angle blends, turns and all.
        let same = blend(
            TransformFunction::Rotate3d([0.0, 2.0, 0.0], Radians(0.0)),
            TransformFunction::RotateY(Radians(4.0 * quarter.0)),
            0.5,
        );
        assert_eq!(
            same,
            Some(TransformFunction::Rotate3d(
                [0.0, 1.0, 0.0],
                Radians(2.0 * quarter.0)
            ))
        );
        // Different axes, both turning: matrices.
        let x = TransformFunction::RotateX(quarter);
        let y = TransformFunction::RotateY(quarter);
        assert_eq!(x.pair(y, 0.5), Pairing::Matrices);
        // Different axes, one angle zero: the turning one's axis.
        assert_eq!(
            blend(TransformFunction::RotateX(Radians(0.0)), y, 0.5),
            Some(TransformFunction::Rotate3d(
                [0.0, 1.0, 0.0],
                Radians(quarter.0 / 2.0)
            ))
        );
        // Both zero: about z.
        assert_eq!(
            blend(
                TransformFunction::RotateX(Radians(0.0)),
                TransformFunction::RotateY(Radians(0.0)),
                0.5
            ),
            Some(TransformFunction::Rotate3d([0.0, 0.0, 1.0], Radians(0.0)))
        );
        // rotate and rotateZ share rotate3d about z.
        assert_eq!(
            blend(
                TransformFunction::Rotate(Radians(0.0)),
                TransformFunction::RotateZ(quarter),
                0.5
            ),
            Some(TransformFunction::Rotate3d(
                [0.0, 0.0, 1.0],
                Radians(quarter.0 / 2.0)
            ))
        );
    }

    #[test]
    fn to_affine_never_drops_depth() {
        let reference = Size::new(10.0, 10.0);
        assert!(
            TransformFunction::RotateZ(Radians(1.0))
                .to_affine(reference)
                .is_some()
        );
        assert!(
            TransformFunction::Matrix3d(Matrix3d::from(Affine::with_scale(0.0, 2.0)))
                .to_affine(reference)
                .is_some()
        );
        for three_d in [
            TransformFunction::RotateX(Radians(0.1)),
            TransformFunction::TranslateZ(1.0),
            TransformFunction::ScaleZ(2.0),
            TransformFunction::Perspective(Some(100.0)),
        ] {
            assert_eq!(three_d.to_affine(reference), None, "{three_d:?}");
        }
        // Identities of 3D functions are the identity matrix.
        assert_eq!(
            TransformFunction::Perspective(Some(5.0))
                .identity()
                .to_matrix(reference),
            Matrix3d::IDENTITY
        );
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
            assert_eq!(
                function.identity().to_affine(reference),
                Some(Affine::IDENTITY)
            );
        }
    }
}
