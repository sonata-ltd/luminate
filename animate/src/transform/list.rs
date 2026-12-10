//! [`TransformList`]: a CSS `<transform-list>` and its interpolation (CSS
//! Transforms 1 §9, Transforms 2 §13–14).

use std::borrow::Cow;
use std::sync::Arc;

use iced_core::{Radians, Size};

use super::affine::Affine;
use super::function::{Pairing, TransformFunction};
use super::matrix3d::Matrix3d;
use crate::values::{Length, LengthPercentage};

/// A CSS `<transform-list>`: transform functions applied in order, the
/// first outermost. Empty is `none`.
///
/// Build one with the unprefixed setters, each of which appends a
/// function, or from an iterator with [`with_functions`]:
///
/// ```
/// use iced_animate::transform::{Offset, TransformList};
/// use iced_core::Degrees;
///
/// // transform: perspective(600px) translate(-50%, 10px) rotateY(30deg)
/// let list = TransformList::new()
///     .perspective(600.0)
///     .translate(Offset::with_fraction(-0.5), 10.0)
///     .rotate_y(Degrees(30.0));
/// assert_eq!(list.len(), 3);
/// assert!(!list.is_2d());
/// ```
///
/// A list is the *authored* value: percentages stay unresolved until
/// [`to_matrix`] is given the size of the box, so a list keeps its meaning
/// while that box changes size.
///
/// # Interpolation
///
/// [`interpolate_at`] follows CSS Transforms 1 §9 and Transforms 2 §14.
/// The shorter list is padded with identity functions matching the longer
/// one. Pairs at the same position blend function by function while they
/// share a name or a primitive (keeping their percentages, and whole turns
/// of a rotation); a matching pair of `matrix()`, `matrix3d()`, or
/// `perspective()` functions (or `rotate3d` about two axes) blends by
/// decomposition and matching goes on; from the first pair that does not
/// match, the rest of each list is multiplied into one matrix, resolved
/// against the reference box, and the two blend by decomposition — 2D (Transforms 1 §11.2) when
/// both are 2D matrices, 3D (Transforms 2 §13) otherwise — into one
/// `matrix()` or `matrix3d()`. When any matrix to be decomposed has no
/// inverse the whole animation is discrete, as §9 requires: the first list
/// below `t = 0.5`, the second from there on.
///
/// One deliberate deviation: a 3D decomposition blends its rotations along
/// the shorter arc ([`Quaternion::slerp`](super::Quaternion::slerp)),
/// where §13.1.2's pseudo-code takes the arc as given, which for
/// quaternions more than a right angle apart turns the long way round.
/// Near a half turn the given arc flips with rounding, so the shorter one
/// is the stable choice. A pair of named rotations (`rotateX(170deg)` to
/// `rotateX(-170deg)`) blends by angle and is not affected.
///
/// [`with_functions`]: Self::with_functions
/// [`to_matrix`]: Self::to_matrix
/// [`interpolate_at`]: Self::interpolate_at
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TransformList {
    functions: Arc<[TransformFunction]>,
}

// Emptiness is asked as `is_none`, CSS's name for an empty list.
#[allow(clippy::len_without_is_empty)]
impl TransformList {
    /// `none`: no transform at all.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The functions of `functions`, in order.
    ///
    /// A function with a non-finite parameter is a programming error: it is
    /// reported (a debug assertion, and an error in the log) and left out.
    #[must_use]
    pub fn with_functions(functions: impl IntoIterator<Item = TransformFunction>) -> Self {
        Self {
            functions: functions.into_iter().filter(accept).collect(),
        }
    }

    /// Appends `function`; see [`with_functions`](Self::with_functions) for
    /// what happens to a non-finite one.
    #[must_use]
    pub fn function(self, function: TransformFunction) -> Self {
        if !accept(&function) {
            return self;
        }
        Self {
            functions: self
                .functions
                .iter()
                .cloned()
                .chain(std::iter::once(function))
                .collect(),
        }
    }

    /// Appends `translate(x, y)`.
    #[must_use]
    pub fn translate(self, x: impl Into<LengthPercentage>, y: impl Into<LengthPercentage>) -> Self {
        self.function(TransformFunction::Translate(x.into(), y.into()))
    }

    /// Appends `translateX(x)`.
    #[must_use]
    pub fn translate_x(self, x: impl Into<LengthPercentage>) -> Self {
        self.function(TransformFunction::TranslateX(x.into()))
    }

    /// Appends `translateY(y)`.
    #[must_use]
    pub fn translate_y(self, y: impl Into<LengthPercentage>) -> Self {
        self.function(TransformFunction::TranslateY(y.into()))
    }

    /// Appends `translateZ(z)`, towards the viewer for a positive `z`.
    #[must_use]
    pub fn translate_z(self, z: impl Into<Length>) -> Self {
        self.function(TransformFunction::TranslateZ(z.into()))
    }

    /// Appends `translate3d(x, y, z)`.
    #[must_use]
    pub fn translate_3d(
        self,
        x: impl Into<LengthPercentage>,
        y: impl Into<LengthPercentage>,
        z: impl Into<Length>,
    ) -> Self {
        self.function(TransformFunction::Translate3d(x.into(), y.into(), z.into()))
    }

    /// Appends `scale(x, y)`. Negative factors mirror.
    #[must_use]
    pub fn scale(self, x: f32, y: f32) -> Self {
        self.function(TransformFunction::Scale(x, y))
    }

    /// Appends `scaleX(x)`.
    #[must_use]
    pub fn scale_x(self, x: f32) -> Self {
        self.function(TransformFunction::ScaleX(x))
    }

    /// Appends `scaleY(y)`.
    #[must_use]
    pub fn scale_y(self, y: f32) -> Self {
        self.function(TransformFunction::ScaleY(y))
    }

    /// Appends `scaleZ(z)`.
    #[must_use]
    pub fn scale_z(self, z: f32) -> Self {
        self.function(TransformFunction::ScaleZ(z))
    }

    /// Appends `scale3d(x, y, z)`.
    #[must_use]
    pub fn scale_3d(self, x: f32, y: f32, z: f32) -> Self {
        self.function(TransformFunction::Scale3d(x, y, z))
    }

    /// Appends `rotate(angle)`, clockwise on screen.
    #[must_use]
    pub fn rotate(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::Rotate(angle.into()))
    }

    /// Appends `rotateX(angle)`.
    #[must_use]
    pub fn rotate_x(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::RotateX(angle.into()))
    }

    /// Appends `rotateY(angle)`.
    #[must_use]
    pub fn rotate_y(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::RotateY(angle.into()))
    }

    /// Appends `rotateZ(angle)`.
    #[must_use]
    pub fn rotate_z(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::RotateZ(angle.into()))
    }

    /// Appends `rotate3d(x, y, z, angle)`.
    #[must_use]
    pub fn rotate_3d(self, axis: [f32; 3], angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::Rotate3d(axis, angle.into()))
    }

    /// Appends `skew(x, y)`.
    #[must_use]
    pub fn skew(self, x: impl Into<Radians>, y: impl Into<Radians>) -> Self {
        self.function(TransformFunction::Skew(x.into(), y.into()))
    }

    /// Appends `skewX(angle)`.
    #[must_use]
    pub fn skew_x(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::SkewX(angle.into()))
    }

    /// Appends `skewY(angle)`.
    #[must_use]
    pub fn skew_y(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::SkewY(angle.into()))
    }

    /// Appends `perspective(distance)`, in logical pixels.
    #[must_use]
    pub fn perspective(self, distance: impl Into<Length>) -> Self {
        self.function(TransformFunction::Perspective(Some(distance.into())))
    }

    /// Appends `matrix(a, b, c, d, e, f)`.
    #[must_use]
    pub fn matrix(self, matrix: Affine) -> Self {
        self.function(TransformFunction::Matrix(matrix))
    }

    /// Appends `matrix3d(…)`.
    #[must_use]
    pub fn matrix_3d(self, matrix: Matrix3d) -> Self {
        self.function(TransformFunction::Matrix3d(matrix))
    }

    /// Whether this is `none`.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.functions.is_empty()
    }

    /// How many functions the list holds; `0` is `none`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.functions.len()
    }

    /// The functions, in order. A list that interpolation produced holds
    /// its blended remainder as one `matrix` or `matrix3d`.
    #[must_use]
    pub fn functions(&self) -> &[TransformFunction] {
        &self.functions
    }

    /// Whether every function is a 2D one.
    #[must_use]
    pub fn is_2d(&self) -> bool {
        self.functions.iter().all(TransformFunction::is_2d)
    }

    /// The whole list as one matrix, its percentages resolved against a box
    /// of `reference` size: the product of its functions, the first
    /// outermost. The identity for `none`.
    #[must_use]
    pub fn to_matrix(&self, reference: Size) -> Matrix3d {
        product(&self.functions, reference)
    }

    /// The whole list as one 2D map, when it is exactly one: `None`
    /// whenever depth or perspective would be lost. A list that collapses
    /// the plane is still a map; invertibility is a separate question.
    #[must_use]
    pub fn to_affine(&self, reference: Size) -> Option<Affine> {
        self.to_matrix(reference).to_affine()
    }

    /// The list `t` of the way to `to`, the CSS way (see the type's docs),
    /// with every percentage a blended remainder needs resolved against a
    /// box of `reference` size.
    ///
    /// The result keeps whatever could be kept authored: functions that
    /// blended as functions keep their percentages, so the result still
    /// follows the box; only the remainder that had to blend as one matrix
    /// is resolved. At exactly `t = 0` and `t = 1` the ends come back
    /// unchanged. `t` outside `0..=1` extrapolates.
    #[must_use]
    pub fn interpolate_at(&self, to: &Self, t: f32, reference: Size) -> Self {
        self.try_interpolate(to, t, Some(reference))
            .unwrap_or_else(|| unreachable!("a reference box was given"))
    }

    /// [`interpolate_at`](Self::interpolate_at), with the box optional:
    /// `None` when the blend needs a box (a remainder blended as a matrix
    /// holds a percentage) and none was given.
    pub(crate) fn try_interpolate(
        &self,
        to: &Self,
        t: f32,
        reference: Option<Size>,
    ) -> Option<Self> {
        if t == 0.0 {
            return Some(self.clone());
        }
        if t == 1.0 {
            return Some(to.clone());
        }
        if self.is_none() && to.is_none() {
            return Some(Self::new());
        }

        let length = self.len().max(to.len());
        // The shorter list padded with the other's identities, borrowed
        // where it has a function: this runs every frame of an animation.
        let from = |i: usize| padded(&self.functions, &to.functions, i);
        let goal = |i: usize| padded(&to.functions, &self.functions, i);

        // A matrix with no inverse cannot be decomposed, and CSS then
        // animates the whole property discretely (Transforms 1 §9).
        let discrete = || Some(if t < 0.5 { self.clone() } else { to.clone() });

        let mut result = Vec::with_capacity(length);
        for index in 0..length {
            let (a, b) = (from(index), goal(index));
            match a.pair(&b, t) {
                Pairing::Function(function) => result.push(function),
                Pairing::Matrices => {
                    // Matrices, perspective and rotations take no
                    // percentage: any box resolves them.
                    let blend = blend_matrices(a.to_matrix(Size::ZERO), b.to_matrix(Size::ZERO), t);
                    let Some(blend) = blend else {
                        return discrete();
                    };
                    result.push(blend);
                }
                Pairing::Mismatch => {
                    let rest = || (index..length).flat_map(|i| [from(i), goal(i)]);
                    let needs_box = rest().any(|f| f.depends_on_size());
                    let reference = match reference {
                        Some(reference) => reference,
                        None if needs_box => return None,
                        None => Size::ZERO,
                    };
                    let product = |of_from: bool| {
                        (index..length).fold(Matrix3d::IDENTITY, |product, i| {
                            let function = if of_from { from(i) } else { goal(i) };
                            product * function.to_matrix(reference)
                        })
                    };
                    let blend = blend_matrices(product(true), product(false), t);
                    let Some(blend) = blend else {
                        return discrete();
                    };
                    result.push(blend);
                    break;
                }
            }
        }

        Some(Self {
            functions: result.into(),
        })
    }

    /// Accumulates `count` copies of `underlying` onto `self` (CSS Transforms
    /// 1/2 `composite: accumulate` and `iterationComposite: accumulate`),
    /// resolving any mismatched remainder percentages against `reference`
    /// (defaulting to [`Size::ZERO`] when `None`).
    ///
    /// Matching function prefixes accumulate component by component (with
    /// 1-based scale accumulation); matching `matrix()` / `matrix3d()` /
    /// `perspective()` pairs, differing-axis `rotate3d()` pairs, and
    /// mismatched remainders decompose and accumulate in 2D or 3D. When a
    /// matrix cannot be decomposed or recomposes non-finitely, falls back to
    /// `self.clone()` (`Replace`).
    #[must_use]
    pub fn accumulate_at(&self, underlying: &Self, count: u32, reference: Option<Size>) -> Self {
        if count == 0 {
            return self.clone();
        }
        if self.is_none() && underlying.is_none() {
            return Self::new();
        }

        let length = self.len().max(underlying.len());
        let eff = |i: usize| padded(&self.functions, &underlying.functions, i);
        let und = |i: usize| padded(&underlying.functions, &self.functions, i);
        let cx = match reference {
            Some(size) => crate::InterpolateContext::DEFAULT.with_reference(size),
            None => crate::InterpolateContext::DEFAULT,
        };

        let mut result = Vec::with_capacity(length);
        for index in 0..length {
            let (e, u) = (eff(index), und(index));
            match e.pair_accumulate(&u, count, &cx) {
                Pairing::Function(function) => result.push(function),
                Pairing::Matrices => {
                    let Some(accumulated) = accumulate_matrices(
                        e.to_matrix(Size::ZERO),
                        u.to_matrix(Size::ZERO),
                        count,
                    ) else {
                        return self.clone();
                    };
                    result.push(accumulated);
                }
                Pairing::Mismatch => {
                    let reference = reference.unwrap_or(Size::ZERO);
                    let product = |of_eff: bool| {
                        (index..length).fold(Matrix3d::IDENTITY, |product, i| {
                            let function = if of_eff { eff(i) } else { und(i) };
                            product * function.to_matrix(reference)
                        })
                    };
                    let Some(accumulated) =
                        accumulate_matrices(product(true), product(false), count)
                    else {
                        return self.clone();
                    };
                    result.push(accumulated);
                    break;
                }
            }
        }

        Self {
            functions: result.into(),
        }
    }
}

impl crate::Interpolate for TransformList {
    /// [`interpolate_at`](Self::interpolate_at) against `cx.reference`; with
    /// no reference box, a remainder that has to blend as one matrix resolves
    /// its percentages against a box of no size (as zero).
    fn interpolate(&self, to: &Self, t: f32, cx: &crate::InterpolateContext) -> Self {
        self.interpolate_at(to, t, cx.reference.unwrap_or(Size::ZERO))
    }
}

impl crate::Compose for TransformList {
    /// CSS Transforms list addition: concatenates `[underlying..., self...]`.
    /// Empty (`none`) is the identity.
    fn add(&self, underlying: &Self, _cx: &crate::InterpolateContext) -> Self {
        if underlying.is_none() {
            return self.clone();
        }
        if self.is_none() {
            return underlying.clone();
        }
        let functions: Arc<[TransformFunction]> = underlying
            .functions
            .iter()
            .chain(self.functions.iter())
            .cloned()
            .collect();
        Self { functions }
    }

    /// Delegates to [`accumulate_at`](Self::accumulate_at) with `cx.reference`.
    fn accumulate(&self, underlying: &Self, count: u32, cx: &crate::InterpolateContext) -> Self {
        self.accumulate_at(underlying, count, cx.reference)
    }
}

/// Function `i` of `items`, or the identity of `other`'s when `items` is
/// the shorter list.
fn padded<'a>(
    items: &'a [TransformFunction],
    other: &[TransformFunction],
    i: usize,
) -> Cow<'a, TransformFunction> {
    items
        .get(i)
        .map_or_else(|| Cow::Owned(other[i].identity()), Cow::Borrowed)
}

/// The product of `functions`, the first outermost.
fn product(functions: &[TransformFunction], reference: Size) -> Matrix3d {
    functions
        .iter()
        .fold(Matrix3d::IDENTITY, |product, function| {
            product * function.to_matrix(reference)
        })
}

/// Two matrices blended by decomposition: in 2D (Transforms 1 §11.2) when
/// both are 2D matrices, in 3D (Transforms 2 §13) otherwise. `None` when
/// either has no inverse, or the blend is past `f32`, which makes the
/// animation discrete.
fn blend_matrices(a: Matrix3d, b: Matrix3d, t: f32) -> Option<TransformFunction> {
    if let (Some(a), Some(b)) = (a.to_affine(), b.to_affine()) {
        if a.is_singular() || b.is_singular() {
            return None;
        }
        let blend = a.decompose().interpolate(b.decompose(), t).recompose();
        // Recomposed past `f32`, it is as discrete as one with no inverse.
        return blend
            .is_finite()
            .then_some(TransformFunction::Matrix(blend));
    }
    if a.inverse().is_none() || b.inverse().is_none() {
        return None;
    }
    let blend = a.decompose()?.interpolate(b.decompose()?, t).recompose();
    blend
        .is_finite()
        .then_some(TransformFunction::Matrix3d(blend))
}

/// Accumulates `count` copies of `underlying` onto `effect` by decomposition:
/// in 2D when both are 2D affine matrices, in 3D otherwise. `None` when either
/// is singular or recomposition overflows `f32`.
fn accumulate_matrices(
    effect: Matrix3d,
    underlying: Matrix3d,
    count: u32,
) -> Option<TransformFunction> {
    if let (Some(e), Some(u)) = (effect.to_affine(), underlying.to_affine()) {
        if e.is_singular() || u.is_singular() {
            return None;
        }
        let acc = e.decompose().accumulate(u.decompose(), count).recompose();
        return acc.is_finite().then_some(TransformFunction::Matrix(acc));
    }
    if effect.inverse().is_none() || underlying.inverse().is_none() {
        return None;
    }
    let acc = effect
        .decompose()?
        .accumulate(underlying.decompose()?, count)
        .recompose();
    acc.is_finite().then_some(TransformFunction::Matrix3d(acc))
}

/// Whether `function` may enter a list: a non-finite parameter is a
/// programming error, reported and dropped.
fn accept(function: &TransformFunction) -> bool {
    let finite = function.is_finite();
    debug_assert!(
        finite,
        "a transform function with a non-finite parameter: {function:?}"
    );
    if !finite {
        log::error!("dropping a transform function with a non-finite parameter: {function:?}");
    }
    finite
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use crate::values::Offset;
    use iced_core::{Degrees, Point, Vector};

    const BOX: Size = Size {
        width: 200.0,
        height: 100.0,
    };

    /// CSS falls back to a discrete blend only for a matrix with no inverse:
    /// a tiny but invertible scale grows smoothly through the blend.
    #[test]
    fn a_tiny_invertible_scale_blends_smoothly() {
        let from = TransformList::new()
            .scale(0.00005, 0.00005)
            .rotate(Degrees(10.0));
        let to = TransformList::new().rotate(Degrees(30.0)).scale(1.0, 1.0);
        let scale_at = |t: f32| {
            let m = from.interpolate_at(&to, t, BOX).to_matrix(BOX);
            f64::from(m.get(0, 0)).hypot(f64::from(m.get(0, 1)))
        };
        // Exact CPU arithmetic is not the point: the scale must rise
        // monotonically, not jump at the halfway point.
        let samples: Vec<f64> = (0..=10).map(|i| scale_at(i as f32 / 10.0)).collect();
        assert!(
            samples.windows(2).all(|w| w[1] > w[0]),
            "not a smooth blend: {samples:?}"
        );
        assert!(samples[4] < 0.9 && samples[6] > 0.1, "{samples:?}");
    }

    /// Functions blended number by number, with ends
    /// so far apart that their difference is past `f32`, blend in `f64`
    /// and saturate at `±f32::MAX` (an overshoot too); a blend through
    /// matrices whose result is past `f32` is discrete, as one with no
    /// inverse is. Every function of every blend is finite.
    #[test]
    fn blends_of_far_apart_ends_are_finite() {
        use iced_core::Radians;
        let m = f32::MAX;
        let pairs = [
            (
                TransformList::new().scale(-m, -m),
                TransformList::new().scale(m, m),
            ),
            (
                TransformList::new().scale_3d(-m, 1.0, m),
                TransformList::new().scale_3d(m, 1.0, -m),
            ),
            (
                TransformList::new().scale_x(-m),
                TransformList::new().scale_x(m),
            ),
            (
                TransformList::new().rotate(Radians(-m)),
                TransformList::new().rotate(Radians(m)),
            ),
            (
                TransformList::new().rotate_3d([1.0, 0.0, 0.0], Radians(-m)),
                TransformList::new().rotate_x(Radians(m)),
            ),
            (
                TransformList::new().skew(Radians(-m), Radians(m)),
                TransformList::new().skew(Radians(m), Radians(-m)),
            ),
            (
                TransformList::new().translate_z(-m),
                TransformList::new().translate_z(m),
            ),
            (
                TransformList::new().translate_3d(1.0, 2.0, -m),
                TransformList::new().translate_3d(3.0, 4.0, m),
            ),
            // Mismatched: blended as matrices.
            (
                TransformList::new().scale(m, m).rotate(Degrees(30.0)),
                TransformList::new().rotate(Degrees(30.0)).scale(-m, -m),
            ),
            (
                TransformList::new().translate_z(m).rotate_x(Degrees(30.0)),
                TransformList::new().rotate_y(Degrees(30.0)).translate_z(-m),
            ),
        ];
        for (a, b) in pairs {
            for t in [0.25, 0.5, 0.75, 1.5, -0.5, 3.0] {
                for (from, to) in [(&a, &b), (&b, &a)] {
                    let blend = from.interpolate_at(to, t, BOX);
                    assert!(
                        blend.functions().iter().all(TransformFunction::is_finite),
                        "{from:?} → {to:?} at {t}: {blend:?}"
                    );
                }
            }
        }
        let origin = |z: f32| {
            crate::transform::TransformOrigin::new(Offset::with_px(0.0), Offset::with_px(0.0)).z(z)
        };
        for t in [0.25, 0.5, 1.5] {
            let blend = crate::Interpolate::interpolate(
                &origin(-m),
                &origin(m),
                t,
                &crate::InterpolateContext::DEFAULT,
            );
            assert!(blend.z.is_finite(), "origin at {t}: {blend:?}");
        }
    }

    fn affine(list: &TransformList, reference: Size) -> Affine {
        list.to_affine(reference).expect("a 2D list")
    }

    fn close(a: Affine, b: Affine) -> bool {
        a.to_array()
            .iter()
            .zip(b.to_array())
            .all(|(x, y)| (x - y).abs() < 1e-3)
    }

    fn close3(a: Matrix3d, b: Matrix3d) -> bool {
        let (a, b) = (a.to_array(), b.to_array());
        a.iter()
            .zip(b)
            .all(|(x, y)| (x / a[15] - y / b[15]).abs() < 1e-3)
    }

    #[test]
    fn functions_compose_in_list_order() {
        // translate(10px) rotate(90deg): the rotation applies first.
        let list = TransformList::new()
            .translate(10.0, 0.0)
            .rotate(Degrees(90.0));
        let p = affine(&list, BOX).map_point(Point::new(1.0, 0.0));
        assert!(
            (p.x - 10.0).abs() < 1e-5 && (p.y - 1.0).abs() < 1e-5,
            "{p:?}"
        );
        assert_eq!(TransformList::new().to_affine(BOX), Some(Affine::IDENTITY));
    }

    #[test]
    fn a_3d_list_has_no_affine_but_a_matrix() {
        let list = TransformList::new()
            .perspective(500.0)
            .rotate_y(Degrees(30.0));
        assert_eq!(list.to_affine(BOX), None);
        let expected =
            Matrix3d::with_perspective(Some(500.0)) * Matrix3d::with_rotation_y(Degrees(30.0));
        assert!(close3(list.to_matrix(BOX), expected));
        // translateZ resolves no percentage; translate3d's x and y do.
        let moved = TransformList::new().translate_3d(Offset::with_fraction(0.5), 0.0, 7.0);
        assert_eq!(
            moved.to_matrix(BOX),
            Matrix3d::with_translation(100.0, 0.0, 7.0)
        );
    }

    #[test]
    fn a_non_finite_function_is_left_out_in_release() {
        if cfg!(debug_assertions) {
            let caught =
                std::panic::catch_unwind(|| TransformList::new().rotate(Radians(f32::NAN)));
            assert!(caught.is_err(), "a debug build asserts");
        } else {
            assert!(TransformList::new().rotate(Radians(f32::NAN)).is_none());
        }
    }

    #[test]
    fn matching_functions_interpolate_one_by_one() {
        // CSS's own case: rotate(0) to rotate(270deg) keeps the turn.
        let from = TransformList::new().rotate(Radians(0.0));
        let to = TransformList::new().rotate(Degrees(270.0));
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(
            half.functions(),
            &[TransformFunction::Rotate(Radians(135_f32.to_radians()))]
        );
    }

    #[test]
    fn none_pads_with_identity_functions() {
        let from = TransformList::new().scale(2.0, 2.0);
        let half = from.interpolate_at(&TransformList::new(), 0.5, BOX);
        assert_eq!(half.functions(), &[TransformFunction::Scale(1.5, 1.5)]);
        assert_eq!(
            TransformList::new().interpolate_at(&TransformList::new(), 0.5, BOX),
            TransformList::new()
        );
    }

    #[test]
    fn the_shorter_list_is_padded_with_the_longer_ones_identities() {
        let from = TransformList::new().scale(1.0, 1.0);
        let to = TransformList::new().scale(2.0, 2.0).rotate(Degrees(50.0));
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(
            half.functions(),
            &[
                TransformFunction::Scale(1.5, 1.5),
                TransformFunction::Rotate(Radians(25_f32.to_radians())),
            ]
        );
    }

    #[test]
    fn the_common_prefix_pairs_and_the_remainder_blends_as_a_matrix() {
        // CSS's example: rotate(0) scale(1) translate(20px) against
        // rotate(270deg) translate(10px) scale(2).
        let from = TransformList::new()
            .rotate(Radians(0.0))
            .scale(1.0, 1.0)
            .translate(20.0, 0.0);
        let to = TransformList::new()
            .rotate(Degrees(270.0))
            .translate(10.0, 0.0)
            .scale(2.0, 2.0);
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(half.len(), 2, "the rotation, then one matrix");
        assert!(matches!(half.functions()[1], TransformFunction::Matrix(_)));

        let remainder_from = Affine::with_translation(Vector::new(20.0, 0.0));
        let remainder_to =
            Affine::with_translation(Vector::new(10.0, 0.0)) * Affine::with_scale(2.0, 2.0);
        let blended = remainder_from
            .decompose()
            .interpolate(remainder_to.decompose(), 0.5)
            .recompose();
        let expected = Affine::with_rotation(Degrees(135.0)) * blended;
        assert!(close(affine(&half, BOX), expected));
    }

    #[test]
    fn lists_with_nothing_in_common_equal_the_matrix_path() {
        let from = TransformList::new()
            .translate(5.0, 0.0)
            .rotate(Degrees(30.0));
        let to = TransformList::new().skew_x(Degrees(20.0)).scale(2.0, 1.0);
        for t in [0.25, 0.5, 0.75] {
            let expected = affine(&from, BOX)
                .decompose()
                .interpolate(affine(&to, BOX).decompose(), t)
                .recompose();
            assert!(close(
                affine(&from.interpolate_at(&to, t, BOX), BOX),
                expected
            ));
        }
    }

    #[test]
    fn matrix_pairs_blend_and_matching_carries_on_after_them() {
        let m = Affine::with_scale(2.0, 2.0);
        let from = TransformList::new()
            .matrix(Affine::IDENTITY)
            .rotate(Radians(0.0));
        let to = TransformList::new().matrix(m).rotate(Degrees(270.0));
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(half.len(), 2);
        let expected = Affine::with_scale(1.5, 1.5) * Affine::with_rotation(Degrees(135.0));
        assert!(close(affine(&half, BOX), expected));
    }

    /// A remainder blended as a matrix is resolved against the box it is
    /// interpolated at: exactly what decomposing the two resolved lists
    /// would give, at any box.
    #[test]
    fn a_blended_remainder_resolves_its_percentages_at_the_box() {
        let from = TransformList::new()
            .translate(Offset::with_fraction(0.5), 0.0)
            .rotate(Degrees(90.0));
        let to = TransformList::new().scale(2.0, 2.0);
        for reference in [BOX, Size::new(40.0, 400.0)] {
            let half = from.interpolate_at(&to, 0.5, reference);
            let expected = affine(&from, reference)
                .decompose()
                .interpolate(affine(&to, reference).decompose(), 0.5)
                .recompose();
            assert!(
                close(affine(&half, reference), expected),
                "at {reference:?}"
            );
        }
        // Without a box, such a blend cannot be made.
        assert_eq!(from.try_interpolate(&to, 0.5, None), None);
        // Matching functions keep their percentages and need no box.
        let shifted = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let half = from.try_interpolate(&shifted.clone().rotate(Degrees(0.0)), 0.5, None);
        assert_eq!(
            half.expect("no matrix remainder").functions()[0],
            TransformFunction::Translate(
                Offset::with_fraction(0.75).into(),
                LengthPercentage::ZERO
            )
        );
    }

    #[test]
    fn interpolated_offsets_stay_exact() {
        let from = TransformList::new().translate(Offset::new(10.0, 0.0), 0.0);
        let to = TransformList::new().translate(Offset::new(0.0, 1.0), 0.0);
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(
            half.functions(),
            &[TransformFunction::Translate(
                Offset::new(5.0, 0.5).into(),
                LengthPercentage::ZERO
            )]
        );
    }

    #[test]
    fn a_singular_remainder_interpolates_discretely() {
        let from = TransformList::new().rotate(Degrees(10.0));
        let to = TransformList::new().scale(0.0, 1.0).skew_x(Degrees(5.0));
        assert_eq!(from.interpolate_at(&to, 0.4, BOX), from);
        assert_eq!(from.interpolate_at(&to, 0.6, BOX), to);
    }

    /// A singular matrix pair makes the *whole* animation discrete (CSS
    /// Transforms 1 §9).
    #[test]
    fn a_singular_matrix_pair_switches_the_whole_list() {
        let from = TransformList::new()
            .translate_x(0.0)
            .matrix(Affine::with_scale(0.0, 0.0));
        let to = TransformList::new()
            .translate_x(100.0)
            .matrix(Affine::IDENTITY);
        assert_eq!(from.interpolate_at(&to, 0.25, BOX), from);
        assert_eq!(from.interpolate_at(&to, 0.75, BOX), to);
        assert_eq!(from.interpolate_at(&to, -0.2, BOX), from);
        assert_eq!(from.interpolate_at(&to, 1.3, BOX), to);
        // A 3D matrix with no inverse too.
        let flat = TransformList::new().matrix_3d(Matrix3d::with_scale(1.0, 1.0, 0.0));
        let deep = TransformList::new().matrix_3d(Matrix3d::with_translation(0.0, 0.0, 9.0));
        assert_eq!(flat.interpolate_at(&deep, 0.25, BOX), flat);
    }

    #[test]
    fn the_ends_are_exact_and_extrapolation_overshoots_finitely() {
        let a = TransformList::new().rotate(Degrees(10.0));
        let b = TransformList::new().skew_x(Degrees(30.0));
        assert_eq!(a.interpolate_at(&b, 0.0, BOX), a);
        assert_eq!(a.interpolate_at(&b, 1.0, BOX), b);
        let from = TransformList::new().scale(1.0, 1.0);
        let to = TransformList::new().scale(2.0, 2.0);
        assert_eq!(
            from.interpolate_at(&to, 1.5, BOX).functions(),
            &[TransformFunction::Scale(2.5, 2.5)]
        );
    }

    /// A 3D remainder blends by the 3D decomposition: halfway from none to
    /// rotateX(90deg) rotateY(90deg) (no common primitive past the padding)
    /// is a single finite matrix3d whose ends are exact.
    #[test]
    fn a_3d_remainder_blends_by_3d_decomposition() {
        let from = TransformList::new().skew_x(Degrees(0.0));
        let to = TransformList::new()
            .perspective(400.0)
            .rotate_x(Degrees(90.0));
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(half.len(), 1);
        let TransformFunction::Matrix3d(m) = half.functions()[0] else {
            panic!("a 3D blend is a matrix3d: {half:?}");
        };
        let expected = Matrix3d::IDENTITY
            .decompose()
            .unwrap()
            .interpolate(to.to_matrix(BOX).decompose().unwrap(), 0.5)
            .recompose();
        assert!(close3(m, expected));
        assert!(m.is_finite());
    }

    /// rotateY(0) to rotateY(360deg) keeps the full turn: matching rotation
    /// functions never go through a matrix.
    #[test]
    fn matching_3d_rotations_keep_their_turns() {
        let from = TransformList::new().rotate_y(Radians(0.0));
        let to = TransformList::new().rotate_y(Degrees(360.0));
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert!(close3(
            half.to_matrix(BOX),
            Matrix3d::with_rotation_y(Degrees(180.0))
        ));
    }

    /// Issue #10: `perspective()` and `matrix()` do not share a primitive, so
    /// the whole remainder must multiply into matrices rather than pairing the
    /// trailing `rotate(0deg)` with `rotate(360deg)` (which would flip 180°).
    #[test]
    fn perspective_and_matrix_mismatch_blends_remainder_upright() {
        let from = TransformList::new().perspective(400.0).rotate(Degrees(0.0));
        let to = TransformList::new()
            .matrix(Affine::IDENTITY)
            .rotate(Degrees(360.0));
        let half = from.interpolate_at(&to, 0.5, BOX);
        assert_eq!(
            half.len(),
            1,
            "mismatched perspective/matrix must collapse the remainder into one matrix: {half:?}"
        );
        let matrix = half.to_matrix(BOX);
        let expected = from
            .to_matrix(BOX)
            .decompose()
            .unwrap()
            .interpolate(to.to_matrix(BOX).decompose().unwrap(), 0.5)
            .recompose();
        assert!(
            close3(matrix, expected),
            "matrix = {matrix:?}, expected = {expected:?}"
        );
        // Must remain upright (0° rotation), not upside-down (180°).
        let x_axis = matrix.map_point([1.0, 0.0, 0.0]);
        let y_axis = matrix.map_point([0.0, 1.0, 0.0]);
        assert!(
            (x_axis[0] / x_axis[3] - 1.0).abs() < 1e-4 && (x_axis[1] / x_axis[3]).abs() < 1e-4,
            "x_axis = {x_axis:?}"
        );
        assert!(
            (y_axis[0] / y_axis[3]).abs() < 1e-4 && (y_axis[1] / y_axis[3] - 1.0).abs() < 1e-4,
            "y_axis = {y_axis:?}"
        );
    }

    /// `matrix()` and `matrix3d()` do not share a primitive
    /// type (CSS Transforms 1 §10 / 2 §14), so `matrix(I) rotate(0deg)` ->
    /// `matrix3d(I) rotate(360deg)` must fall back to matrix interpolation for
    /// the whole remainder and stay upright (identity) at `t = 0.5`, NOT flip
    /// 180° by pairing the trailing rotations.
    #[test]
    fn matrix_and_matrix3d_mismatch_blends_remainder_upright() {
        let m2d = TransformList::new()
            .matrix(Affine::IDENTITY)
            .rotate(Degrees(0.0));
        let m3d = TransformList::new()
            .matrix_3d(Matrix3d::IDENTITY)
            .rotate(Degrees(360.0));

        for (from, to) in [(&m2d, &m3d), (&m3d, &m2d)] {
            let half = from.interpolate_at(to, 0.5, BOX);
            assert_eq!(
                half.len(),
                1,
                "mismatched matrix/matrix3d must collapse the remainder into one matrix: {half:?}"
            );
            let matrix = half.to_matrix(BOX);
            assert!(
                close3(matrix, Matrix3d::IDENTITY),
                "expected identity (upright), not 180° flip: {matrix:?}"
            );
            let x_axis = matrix.map_point([1.0, 0.0, 0.0]);
            let y_axis = matrix.map_point([0.0, 1.0, 0.0]);
            assert!(
                (x_axis[0] / x_axis[3] - 1.0).abs() < 1e-4 && (x_axis[1] / x_axis[3]).abs() < 1e-4,
                "x_axis = {x_axis:?}"
            );
            assert!(
                (y_axis[0] / y_axis[3]).abs() < 1e-4 && (y_axis[1] / y_axis[3] - 1.0).abs() < 1e-4,
                "y_axis = {y_axis:?}"
            );
        }
    }
}
