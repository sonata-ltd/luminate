//! CSS transform functions, the lengths they take and the transform origin.

use iced_core::{Point, Radians, Rectangle, Size};

use super::affine::Affine;
use super::matrix3d::Matrix3d;
use crate::structured::{Leaf, Leaves, Reader, Structure};
pub use crate::values::Offset;
use crate::values::{Length, LengthPercentage};
use crate::{Compose, Interpolate, InterpolateContext};

/// The point a transform turns, scales and skews about, in the box it
/// transforms: CSS `transform-origin`.
///
/// `x` and `y` are [`LengthPercentage`]s from the box's top-left corner, so
/// `50% 50%` — [`CENTER`](Self::CENTER), the default as in CSS — stays at
/// the centre as the box changes size, and `min()`, `max()` and `clamp()`
/// are kept as expressions, resolved against the current box. `z` is a
/// [`Length`] towards the viewer: CSS takes no percentage there, and the
/// type says so.
///
/// [`Motion::to`](crate::Motion::to) animates it leaf by leaf (structured
/// springs): every number — each offset's pixels
/// and fraction, each expression's coefficients and operands, the depth —
/// is its own spring and keeps its velocity across a retarget.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformOrigin {
    /// From the box's left edge.
    pub x: LengthPercentage,
    /// From the box's top edge.
    pub y: LengthPercentage,
    /// Depth: CSS's third `transform-origin` value.
    pub z: Length,
}

impl TransformOrigin {
    /// The centre of the box: `50% 50%`.
    pub const CENTER: Self = Self {
        x: LengthPercentage::fraction(0.5),
        y: LengthPercentage::fraction(0.5),
        z: Length::ZERO,
    };

    /// The top-left corner of the box: `0 0`.
    pub const TOP_LEFT: Self = Self {
        x: LengthPercentage::ZERO,
        y: LengthPercentage::ZERO,
        z: Length::ZERO,
    };

    /// `x` from the left edge and `y` from the top, at depth zero.
    #[must_use]
    pub fn new(x: impl Into<LengthPercentage>, y: impl Into<LengthPercentage>) -> Self {
        Self {
            x: x.into(),
            y: y.into(),
            z: Length::ZERO,
        }
    }

    /// Sets the depth.
    #[must_use]
    pub fn z(mut self, z: impl Into<Length>) -> Self {
        self.z = z.into();
        self
    }

    /// The origin as a point in the space `reference` is laid out in; the
    /// depth is [`z`](Self::z).
    #[must_use]
    pub fn resolve(&self, reference: Rectangle) -> Point {
        Point::new(
            reference.x + self.x.resolve(reference.width),
            reference.y + self.y.resolve(reference.height),
        )
    }
}

impl Default for TransformOrigin {
    fn default() -> Self {
        Self::CENTER
    }
}

impl Interpolate for TransformOrigin {
    /// Each offset as a `<length-percentage>`, the depth as a length.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        Self {
            x: self.x.interpolate(&to.x, t, cx),
            y: self.y.interpolate(&to.y, t, cx),
            z: Length::px(crate::track::lerp(self.z.to_px(), to.z.to_px(), t)),
        }
    }
}

impl Compose for TransformOrigin {
    fn add(&self, underlying: &Self, cx: &InterpolateContext) -> Self {
        Self {
            x: self.x.add(&underlying.x, cx),
            y: self.y.add(&underlying.y, cx),
            z: self.z.add(&underlying.z, cx),
        }
    }

    fn accumulate(&self, underlying: &Self, count: u32, cx: &InterpolateContext) -> Self {
        if count == 0 {
            return self.clone();
        }
        Self {
            x: self.x.accumulate(&underlying.x, count, cx),
            y: self.y.accumulate(&underlying.y, count, cx),
            z: self.z.accumulate(&underlying.z, count, cx),
        }
    }
}

/// An origin's leaves: each offset's, then the depth.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OriginState {
    x: <LengthPercentage as Structure>::State,
    y: <LengthPercentage as Structure>::State,
    z: Leaf,
}

impl Structure for TransformOrigin {
    type State = OriginState;
    type Output = Self;

    fn rest(&self, leaves: &mut Leaves<'_>) -> OriginState {
        OriginState {
            x: self.x.rest(leaves),
            y: self.y.rest(leaves),
            z: leaves.rest(self.z.to_px()),
        }
    }

    fn rest_from_output(&self, output: &Self, leaves: &mut Leaves<'_>) -> OriginState {
        output.rest(leaves)
    }

    fn retarget(&self, state: &mut OriginState, leaves: &mut Leaves<'_>) {
        self.x.retarget(&mut state.x, leaves);
        self.y.retarget(&mut state.y, leaves);
        leaves.retarget(state.z, self.z.to_px());
    }

    fn prune(state: &mut OriginState, leaves: &mut Leaves<'_>) {
        LengthPercentage::prune(&mut state.x, leaves);
        LengthPercentage::prune(&mut state.y, leaves);
    }

    fn read(state: &OriginState, reader: &dyn Reader) -> Self {
        Self {
            x: LengthPercentage::read(&state.x, reader),
            y: LengthPercentage::read(&state.y, reader),
            z: Length::px(reader.at(state.z)),
        }
    }
}

impl crate::Target for TransformOrigin {
    type Output = Self;
    type Options = ();

    fn animate(
        self,
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        (): (),
    ) -> crate::Anim<Self> {
        motion.structured(key, curve, self).0
    }
}

impl crate::Playable for TransformOrigin {
    type Output = Self;

    fn play(
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        from: Self,
        to: Self,
    ) -> crate::Anim<Self> {
        motion.play_structured(key, curve, |_| (from, to))
    }

    fn enter(
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        from: Self,
        to: Self,
    ) -> crate::Anim<Self> {
        motion.enter_structured(key, curve, &from, |_| to)
    }

    fn retire(
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        to: Self,
    ) -> crate::Anim<Self> {
        motion.retire_structured(key, curve, |_| to)
    }

    fn get(motion: &crate::Motion, key: crate::MotionKey) -> Option<crate::Anim<Self>> {
        motion.get_structured::<Self>(key)
    }
}

impl From<TransformOrigin> for crate::Anim<TransformOrigin> {
    /// An origin that never moves.
    fn from(origin: TransformOrigin) -> Self {
        Self::constant(origin)
    }
}

/// One CSS transform function, 2D or 3D.
///
/// A [`TransformList`](super::TransformList) applies them in order, the
/// first outermost, as CSS does. Angles are clockwise on screen (about the
/// axis, as one looks from its end towards the origin). Translations are
/// [`LengthPercentage`]s, resolved against the box when the list is;
/// depths and perspective distances are [`Length`]s, which take no
/// percentage.
///
/// Interpolation follows CSS Transforms 2 §14: functions of one name blend
/// numerically; functions sharing a primitive (`translate*`, `scale*`,
/// `rotate*`) blend through it — the 2D primitive when both are 2D, the 3D
/// one otherwise; matching pairs of `matrix()`, `matrix3d()`, or
/// `perspective()` blend as matrices, as does a `rotate3d` pair about two
/// different axes with both angles non-zero.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TransformFunction {
    /// `translate(x, y)`, percentages of the box's width and height.
    Translate(LengthPercentage, LengthPercentage),
    /// `translateX(x)`, a percentage of the box's width.
    TranslateX(LengthPercentage),
    /// `translateY(y)`, a percentage of the box's height.
    TranslateY(LengthPercentage),
    /// `translateZ(z)`: depth takes no percentage.
    TranslateZ(Length),
    /// `translate3d(x, y, z)`.
    Translate3d(LengthPercentage, LengthPercentage, Length),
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
    Perspective(Option<Length>),
    /// `matrix(a, b, c, d, e, f)`.
    Matrix(Affine),
    /// `matrix3d(…)`.
    Matrix3d(Matrix3d),
}

/// How two functions at one position of two lists interpolate.
#[derive(Debug, Clone, PartialEq)]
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
    pub fn to_matrix(&self, reference: Size) -> Matrix3d {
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
                    z.to_px(),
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
                Matrix3d::from(Affine::with_rotation(*angle))
            }
            Self::RotateX(angle) => Matrix3d::with_rotation_x(*angle),
            Self::RotateY(angle) => Matrix3d::with_rotation_y(*angle),
            Self::Rotate3d(axis, angle) => Matrix3d::with_rotation(*axis, *angle),
            Self::Skew(x, y) => Matrix3d::from(Affine::with_skew(*x, *y)),
            Self::SkewX(x) => Matrix3d::from(Affine::with_skew(*x, Radians(0.0))),
            Self::SkewY(y) => Matrix3d::from(Affine::with_skew(Radians(0.0), *y)),
            Self::Perspective(distance) => Matrix3d::with_perspective(distance.map(Length::to_px)),
            Self::Matrix(matrix) => Matrix3d::from(*matrix),
            Self::Matrix3d(matrix) => *matrix,
        }
    }

    /// The function as a 2D map, its percentages resolved against a box of
    /// `reference` size; `None` when it is not exactly a 2D affine map
    /// (depth or perspective would be lost). `rotateZ` and a `matrix3d`
    /// that is a 2D matrix are.
    #[must_use]
    pub fn to_affine(&self, reference: Size) -> Option<Affine> {
        self.to_matrix(reference).to_affine()
    }

    /// Whether the function is one of CSS's 2D transform functions, whose
    /// interpolation primitives are the 2D ones.
    #[must_use]
    pub fn is_2d(&self) -> bool {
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
    pub(super) fn depends_on_size(&self) -> bool {
        let (x, y, _) = self.translation();
        x.has_percentage() || y.has_percentage()
    }

    /// The identity function of the same name: CSS's padding for a list
    /// shorter than the one it interpolates against (§9).
    #[must_use]
    pub fn identity(&self) -> Self {
        let zero = Radians(0.0);
        let none = LengthPercentage::ZERO;
        match self {
            Self::Translate(..) => Self::Translate(none.clone(), none),
            Self::TranslateX(_) => Self::TranslateX(none),
            Self::TranslateY(_) => Self::TranslateY(none),
            Self::TranslateZ(_) => Self::TranslateZ(Length::ZERO),
            Self::Translate3d(..) => Self::Translate3d(none.clone(), none, Length::ZERO),
            Self::Scale(..) => Self::Scale(1.0, 1.0),
            Self::ScaleX(_) => Self::ScaleX(1.0),
            Self::ScaleY(_) => Self::ScaleY(1.0),
            Self::ScaleZ(_) => Self::ScaleZ(1.0),
            Self::Scale3d(..) => Self::Scale3d(1.0, 1.0, 1.0),
            Self::Rotate(_) => Self::Rotate(zero),
            Self::RotateX(_) => Self::RotateX(zero),
            Self::RotateY(_) => Self::RotateY(zero),
            Self::RotateZ(_) => Self::RotateZ(zero),
            Self::Rotate3d(axis, _) => Self::Rotate3d(*axis, zero),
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
    pub fn is_finite(&self) -> bool {
        let finite = |values: &[f32]| values.iter().all(|v| v.is_finite());
        match self {
            Self::Translate(x, y) => x.is_finite() && y.is_finite(),
            Self::TranslateX(x) | Self::TranslateY(x) => x.is_finite(),
            Self::Translate3d(x, y, z) => x.is_finite() && y.is_finite() && z.is_finite(),
            Self::TranslateZ(v) => v.is_finite(),
            Self::ScaleX(v) | Self::ScaleY(v) | Self::ScaleZ(v) => v.is_finite(),
            Self::Scale(x, y) => finite(&[*x, *y]),
            Self::Scale3d(x, y, z) => finite(&[*x, *y, *z]),
            Self::Rotate(a)
            | Self::RotateX(a)
            | Self::RotateY(a)
            | Self::RotateZ(a)
            | Self::SkewX(a)
            | Self::SkewY(a) => a.0.is_finite(),
            Self::Rotate3d(axis, a) => finite(axis) && a.0.is_finite(),
            Self::Skew(x, y) => finite(&[x.0, y.0]),
            Self::Perspective(d) => d.is_none_or(Length::is_finite),
            Self::Matrix(matrix) => matrix.is_finite(),
            Self::Matrix3d(matrix) => matrix.is_finite(),
        }
    }

    /// The `translate3d` primitive's arguments, for a translation.
    pub(super) fn translation(&self) -> (LengthPercentage, LengthPercentage, Length) {
        let none = LengthPercentage::ZERO;
        match self {
            Self::Translate(x, y) => (x.clone(), y.clone(), Length::ZERO),
            Self::TranslateX(x) => (x.clone(), none, Length::ZERO),
            Self::TranslateY(y) => (none, y.clone(), Length::ZERO),
            Self::TranslateZ(z) => (none.clone(), none, *z),
            Self::Translate3d(x, y, z) => (x.clone(), y.clone(), *z),
            _ => (none.clone(), none, Length::ZERO),
        }
    }

    /// The `scale3d` primitive's arguments, for a scale.
    pub(super) fn scale(&self) -> (f32, f32, f32) {
        match *self {
            Self::Scale(x, y) => (x, y, 1.0),
            Self::ScaleX(x) => (x, 1.0, 1.0),
            Self::ScaleY(y) => (1.0, y, 1.0),
            Self::ScaleZ(z) => (1.0, 1.0, z),
            Self::Scale3d(x, y, z) => (x, y, z),
            _ => (1.0, 1.0, 1.0),
        }
    }

    /// The `rotate3d` primitive's arguments, for a rotation.
    fn rotation(&self) -> Option<([f32; 3], Radians)> {
        Some(match *self {
            Self::Rotate(a) | Self::RotateZ(a) => ([0.0, 0.0, 1.0], a),
            Self::RotateX(a) => ([1.0, 0.0, 0.0], a),
            Self::RotateY(a) => ([0.0, 1.0, 0.0], a),
            Self::Rotate3d(axis, a) => (axis, a),
            _ => return None,
        })
    }

    /// How the pair interpolates the CSS way (Transforms 1 §9, §10;
    /// Transforms 2 §14), and the function `t` of the way when it does so
    /// as one.
    pub(super) fn pair(&self, to: &Self, t: f32) -> Pairing {
        // In `f64`, saturated: see `track::lerp`.
        let lerp = |a: f32, b: f32| crate::track::lerp(a, b, t);
        let mix = |a: &LengthPercentage, b: &LengthPercentage| {
            a.interpolate(b, t, &InterpolateContext::DEFAULT)
        };
        let depth = |a: Length, b: Length| Length::px(lerp(a.to_px(), b.to_px()));
        let angle = |a: Radians, b: Radians| Radians(lerp(a.0, b.0));
        let both_2d = self.is_2d() && to.is_2d();
        let translations = |f: &Self| {
            matches!(
                f,
                Self::Translate(..)
                    | Self::TranslateX(_)
                    | Self::TranslateY(_)
                    | Self::TranslateZ(_)
                    | Self::Translate3d(..)
            )
        };
        let scales = |f: &Self| {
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
            (Self::Matrix(_), Self::Matrix(_))
            | (Self::Matrix3d(_), Self::Matrix3d(_))
            | (Self::Perspective(_), Self::Perspective(_)) => return Pairing::Matrices,
            (Self::TranslateX(a), Self::TranslateX(b)) => Self::TranslateX(mix(a, b)),
            (Self::TranslateY(a), Self::TranslateY(b)) => Self::TranslateY(mix(a, b)),
            (Self::TranslateZ(a), Self::TranslateZ(b)) => Self::TranslateZ(depth(*a, *b)),
            _ if translations(self) && translations(to) => {
                let ((ax, ay, az), (bx, by, bz)) = (self.translation(), to.translation());
                if both_2d {
                    Self::Translate(mix(&ax, &bx), mix(&ay, &by))
                } else {
                    Self::Translate3d(mix(&ax, &bx), mix(&ay, &by), depth(az, bz))
                }
            }
            (Self::ScaleX(a), Self::ScaleX(b)) => Self::ScaleX(lerp(*a, *b)),
            (Self::ScaleY(a), Self::ScaleY(b)) => Self::ScaleY(lerp(*a, *b)),
            (Self::ScaleZ(a), Self::ScaleZ(b)) => Self::ScaleZ(lerp(*a, *b)),
            _ if scales(self) && scales(to) => {
                let ((ax, ay, az), (bx, by, bz)) = (self.scale(), to.scale());
                if both_2d {
                    Self::Scale(lerp(ax, bx), lerp(ay, by))
                } else {
                    Self::Scale3d(lerp(ax, bx), lerp(ay, by), lerp(az, bz))
                }
            }
            (Self::Rotate(a), Self::Rotate(b)) => Self::Rotate(angle(*a, *b)),
            (Self::RotateX(a), Self::RotateX(b)) => Self::RotateX(angle(*a, *b)),
            (Self::RotateY(a), Self::RotateY(b)) => Self::RotateY(angle(*a, *b)),
            (Self::RotateZ(a), Self::RotateZ(b)) => Self::RotateZ(angle(*a, *b)),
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
                        Self::Skew(angle(*ax, *bx), angle(*ay, *by))
                    }
                    (Self::SkewX(a), Self::SkewX(b)) => Self::SkewX(angle(*a, *b)),
                    (Self::SkewY(a), Self::SkewY(b)) => Self::SkewY(angle(*a, *b)),
                    _ => return Pairing::Mismatch,
                },
            },
        })
    }

    /// Accumulates `count` copies of `underlying` onto `self` (the effect
    /// function), following CSS Transforms 1/2 function-pairing and 1-based
    /// scale accumulation rules.
    pub(super) fn pair_accumulate(
        &self,
        underlying: &Self,
        count: u32,
        cx: &InterpolateContext,
    ) -> Pairing {
        let n = f64::from(count);
        let add_zero = |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * f64::from(u));
        let add_one =
            |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * (f64::from(u) - 1.0));
        let acc_lp = |e: &LengthPercentage, u: &LengthPercentage| e.accumulate(u, count, cx);
        let acc_depth = |e: Length, u: Length| Length::px(add_zero(e.to_px(), u.to_px()));
        let acc_angle = |e: Radians, u: Radians| Radians(add_zero(e.0, u.0));
        let both_2d = self.is_2d() && underlying.is_2d();
        let translations = |f: &Self| {
            matches!(
                f,
                Self::Translate(..)
                    | Self::TranslateX(_)
                    | Self::TranslateY(_)
                    | Self::TranslateZ(_)
                    | Self::Translate3d(..)
            )
        };
        let scales = |f: &Self| {
            matches!(
                f,
                Self::Scale(..)
                    | Self::ScaleX(_)
                    | Self::ScaleY(_)
                    | Self::ScaleZ(_)
                    | Self::Scale3d(..)
            )
        };

        Pairing::Function(match (self, underlying) {
            (Self::Matrix(_), Self::Matrix(_))
            | (Self::Matrix3d(_), Self::Matrix3d(_))
            | (Self::Perspective(_), Self::Perspective(_)) => return Pairing::Matrices,
            (Self::TranslateX(e), Self::TranslateX(u)) => Self::TranslateX(acc_lp(e, u)),
            (Self::TranslateY(e), Self::TranslateY(u)) => Self::TranslateY(acc_lp(e, u)),
            (Self::TranslateZ(e), Self::TranslateZ(u)) => Self::TranslateZ(acc_depth(*e, *u)),
            _ if translations(self) && translations(underlying) => {
                let ((ex, ey, ez), (ux, uy, uz)) = (self.translation(), underlying.translation());
                if both_2d {
                    Self::Translate(acc_lp(&ex, &ux), acc_lp(&ey, &uy))
                } else {
                    Self::Translate3d(acc_lp(&ex, &ux), acc_lp(&ey, &uy), acc_depth(ez, uz))
                }
            }
            (Self::ScaleX(e), Self::ScaleX(u)) => Self::ScaleX(add_one(*e, *u)),
            (Self::ScaleY(e), Self::ScaleY(u)) => Self::ScaleY(add_one(*e, *u)),
            (Self::ScaleZ(e), Self::ScaleZ(u)) => Self::ScaleZ(add_one(*e, *u)),
            _ if scales(self) && scales(underlying) => {
                let ((ex, ey, ez), (ux, uy, uz)) = (self.scale(), underlying.scale());
                if both_2d {
                    Self::Scale(add_one(ex, ux), add_one(ey, uy))
                } else {
                    Self::Scale3d(add_one(ex, ux), add_one(ey, uy), add_one(ez, uz))
                }
            }
            (Self::Rotate(e), Self::Rotate(u)) => Self::Rotate(acc_angle(*e, *u)),
            (Self::RotateX(e), Self::RotateX(u)) => Self::RotateX(acc_angle(*e, *u)),
            (Self::RotateY(e), Self::RotateY(u)) => Self::RotateY(acc_angle(*e, *u)),
            (Self::RotateZ(e), Self::RotateZ(u)) => Self::RotateZ(acc_angle(*e, *u)),
            _ => match (self.rotation(), underlying.rotation()) {
                (Some((e_axis, e)), Some((u_axis, u))) => {
                    let (ne, nu) = (normalised(e_axis), normalised(u_axis));
                    if ne != nu && e.0 != 0.0 && u.0 != 0.0 {
                        return Pairing::Matrices;
                    }
                    let axis = if e.0 != 0.0 {
                        ne
                    } else if u.0 != 0.0 {
                        nu
                    } else {
                        Some([0.0, 0.0, 1.0])
                    };
                    match axis {
                        Some(axis) => Self::Rotate3d(axis, acc_angle(e, u)),
                        None => return Pairing::Matrices,
                    }
                }
                _ => match (self, underlying) {
                    (Self::Skew(ex, ey), Self::Skew(ux, uy)) => {
                        Self::Skew(acc_angle(*ex, *ux), acc_angle(*ey, *uy))
                    }
                    (Self::SkewX(e), Self::SkewX(u)) => Self::SkewX(acc_angle(*e, *u)),
                    (Self::SkewY(e), Self::SkewY(u)) => Self::SkewY(acc_angle(*e, *u)),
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
    #[allow(clippy::needless_pass_by_value)] // the tests read better with values
    fn blend(a: TransformFunction, b: TransformFunction, t: f32) -> Option<TransformFunction> {
        match a.pair(&b, t) {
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

    /// Five numbers, each its own leaf, under one curve.
    #[test]
    fn a_3d_origin_animates_component_by_component() {
        use crate::testing::FrameClock;
        use crate::{Curve, Motion, TimingFunction, key};
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::ease(
            TimingFunction::Linear,
            std::time::Duration::from_millis(100),
        );
        let _ = m.to(k, &curve, TransformOrigin::TOP_LEFT);
        let end = TransformOrigin::new(Offset::with_px(10.0), Offset::with_fraction(1.0)).z(40.0);
        let origin = m.to(k, &curve, end.clone());
        let _ = clock.run_until_settled();
        assert_eq!(origin.get(), end);
        assert_eq!(
            crate::Interpolate::interpolate(
                &TransformOrigin::TOP_LEFT,
                &end,
                0.5,
                &crate::InterpolateContext::DEFAULT
            ),
            TransformOrigin::new(Offset::with_px(5.0), Offset::with_fraction(0.5)).z(20.0)
        );
    }

    /// An origin is `<length-percentage>`s and a `<length>`
    /// depth; an expression springs leaf by leaf, keeping each leaf's
    /// velocity across a retarget, and resolves against the current box.
    #[test]
    fn an_origin_takes_expressions_and_springs_them_leaf_by_leaf() {
        use crate::testing::FrameClock;
        use crate::values::{Length, LengthPercentage};
        use crate::{Curve, Motion, SpringParams, key};
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::spring(SpringParams::new(
            0.2,
            std::time::Duration::from_millis(300),
        ));
        let _ = m.to(k, &curve, TransformOrigin::TOP_LEFT);
        let end = TransformOrigin::new(
            LengthPercentage::min([LengthPercentage::px(20.0), LengthPercentage::fraction(0.5)]),
            LengthPercentage::fraction(1.0),
        )
        .z(Length::px(10.0));
        let origin = m.to(k, &curve, end.clone());
        let _ = clock.run(6);
        let mid = origin.get();
        assert!(mid != end && mid != TransformOrigin::TOP_LEFT, "{mid:?}");
        let _ = clock.run_until_settled();
        let reference = Rectangle::new(Point::ORIGIN, Size::new(30.0, 8.0));
        assert_eq!(origin.get().resolve(reference), end.resolve(reference));
        assert_eq!(origin.get().resolve(reference), Point::new(15.0, 8.0));
        assert_eq!(origin.get().z, Length::px(10.0));
    }

    /// Audit (3) for origins: expressions of ever-new shapes, settled,
    /// then a simple origin again: exactly that origin's leaves remain.
    #[test]
    fn an_origin_back_at_a_simple_target_holds_only_its_leaves() {
        use crate::testing::FrameClock;
        use crate::values::LengthPercentage;
        use crate::{Curve, Motion, SpringParams, key};
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::spring(SpringParams::new(
            0.2,
            std::time::Duration::from_millis(150),
        ));
        let (_, fresh) = m.structured(k, &curve, TransformOrigin::TOP_LEFT);
        let fresh = fresh.leaf_count();
        for arity in 1..12_usize {
            let x =
                LengthPercentage::min((0..arity).map(|i| {
                    LengthPercentage::px(i as f32 * 3.0) + LengthPercentage::fraction(0.1)
                }));
            let y = LengthPercentage::clamp(
                LengthPercentage::px(arity as f32),
                LengthPercentage::fraction(0.5),
                LengthPercentage::max([LengthPercentage::px(40.0), x.clone()]),
            );
            let _ = m.structured(k, &curve, TransformOrigin::new(x, y));
            let _ = clock.run(arity % 5);
            if arity % 3 == 0 {
                let _ = clock.run_until_settled();
            }
        }
        let _ = m.structured(k, &curve, TransformOrigin::TOP_LEFT);
        let _ = clock.run_until_settled();
        let (_, shared) = m.structured(k, &curve, TransformOrigin::TOP_LEFT);
        assert_eq!(shared.leaf_count(), fresh);
    }

    #[test]
    fn percentages_resolve_against_the_reference_size() {
        let shift = TransformFunction::Translate(
            Offset::with_fraction(0.5).into(),
            Offset::new(3.0, -1.0).into(),
        );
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
        assert_eq!(rotate.pair(&skew, 0.5), Pairing::Mismatch);
        // skewX and skew share no primitive in CSS Transforms 1.
        let skew_both = TransformFunction::Skew(Radians(1.0), Radians(0.0));
        assert_eq!(skew.pair(&skew_both, 0.5), Pairing::Mismatch);
        // `matrix()`, `matrix3d()`, and `perspective()` each pair only with
        // the same function name (Transforms 1 §10, Transforms 2 §14).
        let matrix = TransformFunction::Matrix(Affine::IDENTITY);
        let matrix3d = TransformFunction::Matrix3d(Matrix3d::IDENTITY);
        let perspective = TransformFunction::Perspective(Some(Length::px(400.0)));
        let no_perspective = TransformFunction::Perspective(None);
        assert_eq!(matrix.pair(&matrix, 0.5), Pairing::Matrices);
        assert_eq!(matrix3d.pair(&matrix3d, 0.5), Pairing::Matrices);
        assert_eq!(matrix.pair(&matrix3d, 0.5), Pairing::Mismatch);
        assert_eq!(matrix3d.pair(&matrix, 0.5), Pairing::Mismatch);
        assert_eq!(perspective.pair(&perspective, 0.5), Pairing::Matrices);
        assert_eq!(perspective.pair(&no_perspective, 0.5), Pairing::Matrices);
        assert_eq!(perspective.pair(&matrix, 0.5), Pairing::Mismatch);
        assert_eq!(perspective.pair(&matrix3d, 0.5), Pairing::Mismatch);
        assert_eq!(matrix.pair(&perspective, 0.5), Pairing::Mismatch);
        assert_eq!(matrix3d.pair(&perspective, 0.5), Pairing::Mismatch);
    }

    /// CSS Transforms 2 §14's own example: translateX(100px) to
    /// translateZ(100px) goes through translate3d.
    #[test]
    fn a_2d_and_a_3d_function_pair_through_the_3d_primitive() {
        let half = blend(
            TransformFunction::TranslateX(100.0.into()),
            TransformFunction::TranslateZ(Length::px(100.0)),
            0.5,
        );
        assert_eq!(
            half,
            Some(TransformFunction::Translate3d(
                50.0.into(),
                LengthPercentage::ZERO,
                Length::px(50.0)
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
        assert_eq!(x.pair(&y, 0.5), Pairing::Matrices);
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
            TransformFunction::TranslateZ(Length::px(1.0)),
            TransformFunction::ScaleZ(2.0),
            TransformFunction::Perspective(Some(Length::px(100.0))),
        ] {
            assert_eq!(three_d.to_affine(reference), None, "{three_d:?}");
        }
        // Identities of 3D functions are the identity matrix.
        assert_eq!(
            TransformFunction::Perspective(Some(Length::px(5.0)))
                .identity()
                .to_matrix(reference),
            Matrix3d::IDENTITY
        );
    }

    #[test]
    fn identity_functions_change_nothing() {
        let reference = Size::new(30.0, 40.0);
        for function in [
            TransformFunction::Translate(Offset::new(1.0, 0.5).into(), 2.0.into()),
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
