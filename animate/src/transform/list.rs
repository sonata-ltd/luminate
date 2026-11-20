//! [`TransformList`]: a CSS `<transform-list>` and its interpolation (CSS
//! Transforms 1 §9).

use std::sync::Arc;

use iced_core::{Radians, Size, Vector};

use super::Interpolate;
use super::affine::Affine;
use super::function::{Offset, TransformFunction};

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
/// // transform: translate(-50%, 10px) rotate(30deg) scale(2, 1)
/// let list = TransformList::new()
///     .translate(Offset::with_fraction(-0.5), 10.0)
///     .rotate(Degrees(30.0))
///     .scale(2.0, 1.0);
/// assert_eq!(list.len(), 3);
/// ```
///
/// Percentages stay unresolved until [`to_affine`] is given the size of the
/// box, so a list keeps its meaning while that box changes size.
///
/// # Interpolation
///
/// [`Interpolate`] follows CSS Transforms 1 §9. The shorter list is padded
/// with identity functions matching the longer one; pairs at the same
/// position are interpolated function by function while they share a name
/// or a primitive (§10); from the first pair that does not, the rest of
/// each list is multiplied into one matrix and the two are interpolated by
/// decomposition (§11.2), which loses whole turns. When any matrix to be
/// decomposed is singular the whole animation is discrete, as §9 requires:
/// the first list, every function of it, below `t = 0.5`, and the second
/// from there on.
///
/// The blended matrix keeps its percentages: a translation's share of the
/// box's width and height is interpolated alongside its pixels, which gives
/// exactly what decomposing the two matrices resolved against any box would
/// (rotations, scales and skews do not depend on the box, and the
/// translation interpolates linearly). Blending a list that already holds
/// such a matrix — an interrupted transition — yields one matrix again, so
/// retargeting never deepens the list.
///
/// [`with_functions`]: Self::with_functions
/// [`to_affine`]: Self::to_affine
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TransformList {
    items: Arc<[Item]>,
}

/// One entry of a list: a function as given, or the matrix a mismatched
/// interpolation produced.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Item {
    Function(TransformFunction),
    Blend(Relative),
}

/// An affine map whose translation may depend on the reference box:
/// `x' = L·x + px + F·(width, height)`.
///
/// Closed under composition, since a translation's dependence on the box
/// is linear and the linear part never depends on it, so any run of
/// functions — percentages and all — multiplies into one of these.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Relative {
    /// The linear part, with no translation.
    linear: Affine,
    /// The translation's absolute part.
    px: Vector,
    /// The translation's relative part, `[a, b, c, d]` of a 2×2 matrix
    /// applied to the box's size, in the same layout as [`Affine`]'s.
    per_size: [f32; 4],
}

#[allow(clippy::many_single_char_names)] // CSS's `matrix(a, b, c, d, e, f)`
impl Relative {
    const IDENTITY: Self = Self {
        linear: Affine::IDENTITY,
        px: Vector::ZERO,
        per_size: [0.0; 4],
    };

    fn of(function: TransformFunction) -> Self {
        match function {
            TransformFunction::Translate(..)
            | TransformFunction::TranslateX(_)
            | TransformFunction::TranslateY(_) => {
                let (x, y) = function.translation();
                Self {
                    linear: Affine::IDENTITY,
                    px: Vector::new(x.px, y.px),
                    per_size: [x.fraction, 0.0, 0.0, y.fraction],
                }
            }
            other => {
                let map = other.to_affine(Size::ZERO);
                let [a, b, c, d, e, f] = map.to_array();
                Self {
                    linear: Affine::new(a, b, c, d, 0.0, 0.0),
                    px: Vector::new(e, f),
                    per_size: [0.0; 4],
                }
            }
        }
    }

    /// `inner` first, then `self`.
    fn compose(self, inner: Self) -> Self {
        let map_fractions = |m: [f32; 4]| {
            let column = |x: f32, y: f32| self.linear.map_vector(Vector::new(x, y));
            let (first, second) = (column(m[0], m[1]), column(m[2], m[3]));
            [first.x, first.y, second.x, second.y]
        };
        let carried = map_fractions(inner.per_size);
        Self {
            linear: self.linear * inner.linear,
            px: self.px + self.linear.map_vector(inner.px),
            per_size: [0, 1, 2, 3].map(|i| self.per_size[i] + carried[i]),
        }
    }

    fn resolve(self, reference: Size) -> Affine {
        let [a, b, c, d] = self.per_size;
        let relative = Vector::new(
            a * reference.width + c * reference.height,
            b * reference.width + d * reference.height,
        );
        let translation = self.px + relative;
        let [la, lb, lc, ld, _, _] = self.linear.to_array();
        Affine::new(la, lb, lc, ld, translation.x, translation.y)
    }

    /// §11.2 on the linear parts and a straight blend of the translations;
    /// `None` when either side is singular and has no decomposition, which
    /// makes the whole list's animation discrete (see the list's
    /// [`Interpolate`] impl).
    fn interpolate(self, to: Self, t: f32) -> Option<Self> {
        if self.linear.is_singular() || to.linear.is_singular() {
            return None;
        }
        let linear = self
            .linear
            .decompose()
            .interpolate(to.linear.decompose(), t)
            .recompose();
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        Some(Self {
            linear,
            px: Vector::new(lerp(self.px.x, to.px.x), lerp(self.px.y, to.px.y)),
            per_size: [0, 1, 2, 3].map(|i| lerp(self.per_size[i], to.per_size[i])),
        })
    }
}

impl Item {
    fn relative(self) -> Relative {
        match self {
            Self::Function(function) => Relative::of(function),
            Self::Blend(blend) => blend,
        }
    }

    fn identity(self) -> Self {
        match self {
            Self::Function(function) => Self::Function(function.identity()),
            Self::Blend(_) => Self::Blend(Relative::IDENTITY),
        }
    }

    /// A matrix, given or blended: §9 pairs two of these by decomposition
    /// and carries on with the next pair.
    fn is_matrix(self) -> bool {
        matches!(
            self,
            Self::Blend(_) | Self::Function(TransformFunction::Matrix(_))
        )
    }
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
            items: functions
                .into_iter()
                .filter(|function| accept(*function))
                .map(Item::Function)
                .collect(),
        }
    }

    /// Appends `function`; see [`with_functions`](Self::with_functions) for
    /// what happens to a non-finite one.
    #[must_use]
    pub fn function(self, function: TransformFunction) -> Self {
        if !accept(function) {
            return self;
        }
        Self {
            items: self
                .items
                .iter()
                .copied()
                .chain(std::iter::once(Item::Function(function)))
                .collect(),
        }
    }

    /// Appends `translate(x, y)`.
    #[must_use]
    pub fn translate(self, x: impl Into<Offset>, y: impl Into<Offset>) -> Self {
        self.function(TransformFunction::Translate(x.into(), y.into()))
    }

    /// Appends `translateX(x)`.
    #[must_use]
    pub fn translate_x(self, x: impl Into<Offset>) -> Self {
        self.function(TransformFunction::TranslateX(x.into()))
    }

    /// Appends `translateY(y)`.
    #[must_use]
    pub fn translate_y(self, y: impl Into<Offset>) -> Self {
        self.function(TransformFunction::TranslateY(y.into()))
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

    /// Appends `rotate(angle)`, clockwise on screen.
    #[must_use]
    pub fn rotate(self, angle: impl Into<Radians>) -> Self {
        self.function(TransformFunction::Rotate(angle.into()))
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

    /// Appends `matrix(a, b, c, d, e, f)`.
    #[must_use]
    pub fn matrix(self, matrix: Affine) -> Self {
        self.function(TransformFunction::Matrix(matrix))
    }

    /// Whether this is `none`.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.items.is_empty()
    }

    /// How many functions the list holds. A matrix that interpolation
    /// produced counts as one; `0` is `none`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// The functions as given, in order; `None` once the list holds a
    /// matrix that interpolation blended, which no single CSS function
    /// names (it keeps its percentages, which `matrix()` cannot).
    #[must_use]
    pub fn functions(&self) -> Option<Vec<TransformFunction>> {
        self.items
            .iter()
            .map(|item| match item {
                Item::Function(function) => Some(*function),
                Item::Blend(_) => None,
            })
            .collect()
    }

    /// The whole list as one map, its percentages resolved against a box
    /// of `reference` size: the product of its functions, the first
    /// outermost. The identity for `none`.
    #[must_use]
    pub fn to_affine(&self, reference: Size) -> Affine {
        self.items.iter().fold(Affine::IDENTITY, |product, item| {
            product * item.relative().resolve(reference)
        })
    }
}

/// Whether `function` may enter a list: a non-finite parameter is a
/// programming error, reported and dropped.
fn accept(function: TransformFunction) -> bool {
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

impl From<TransformList> for crate::Anim<TransformList> {
    fn from(list: TransformList) -> Self {
        Self::constant(list)
    }
}

impl Default for crate::Anim<TransformList> {
    fn default() -> Self {
        Self::constant(TransformList::new())
    }
}

impl Interpolate for TransformList {
    fn interpolate(&self, to: &Self, t: f32) -> Self {
        // The ends are the lists themselves, not a recomputation of them.
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if self.is_none() && to.is_none() {
            return Self::new();
        }

        let length = self.items.len().max(to.items.len());
        let pad = |items: &[Item], other: &[Item], index: usize| {
            items
                .get(index)
                .copied()
                .unwrap_or_else(|| other[index].identity())
        };
        let from: Vec<Item> = (0..length)
            .map(|i| pad(&self.items, &to.items, i))
            .collect();
        let goal: Vec<Item> = (0..length)
            .map(|i| pad(&to.items, &self.items, i))
            .collect();

        // A matrix with no decomposition cannot be interpolated, and CSS
        // then animates the whole property discretely (Transforms 1 §9),
        // not just that pair: every function before it flips with it.
        let discrete = || if t < 0.5 { self.clone() } else { to.clone() };

        let mut result = Vec::with_capacity(length);
        for index in 0..length {
            let (a, b) = (from[index], goal[index]);

            if a.is_matrix() && b.is_matrix() {
                let Some(blend) = a.relative().interpolate(b.relative(), t) else {
                    return discrete();
                };
                result.push(Item::Blend(blend));
                continue;
            }

            let pair = match (a, b) {
                (Item::Function(a), Item::Function(b)) => a.interpolate(b, t),
                _ => None,
            };
            if let Some(function) = pair {
                result.push(Item::Function(function));
                continue;
            }

            // The first mismatch: the rest of each list becomes one matrix.
            let product = |items: &[Item]| {
                items.iter().rev().fold(Relative::IDENTITY, |inner, item| {
                    item.relative().compose(inner)
                })
            };
            let Some(blend) = product(&from[index..]).interpolate(product(&goal[index..]), t)
            else {
                return discrete();
            };
            result.push(Item::Blend(blend));
            break;
        }

        Self {
            items: result.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::{Degrees, Point};

    const BOX: Size = Size {
        width: 200.0,
        height: 100.0,
    };

    fn close(a: Affine, b: Affine) -> bool {
        a.to_array()
            .iter()
            .zip(b.to_array())
            .all(|(x, y)| (x - y).abs() < 1e-3)
    }

    #[test]
    fn functions_compose_in_list_order() {
        // translate(10px) rotate(90deg): the rotation applies first.
        let list = TransformList::new()
            .translate(10.0, 0.0)
            .rotate(Degrees(90.0));
        let map = list.to_affine(BOX);
        let p = map.map_point(Point::new(1.0, 0.0));
        assert!(
            (p.x - 10.0).abs() < 1e-5 && (p.y - 1.0).abs() < 1e-5,
            "{p:?}"
        );
        assert_eq!(TransformList::new().to_affine(BOX), Affine::IDENTITY);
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
        let half = from.interpolate(&to, 0.5);
        assert_eq!(
            half.functions(),
            Some(vec![TransformFunction::Rotate(Radians(
                135_f32.to_radians()
            ))])
        );
    }

    #[test]
    fn none_pads_with_identity_functions() {
        // scale(2) against none is scale(2) against scale(1).
        let from = TransformList::new().scale(2.0, 2.0);
        let half = from.interpolate(&TransformList::new(), 0.5);
        assert_eq!(
            half.functions(),
            Some(vec![TransformFunction::Scale(1.5, 1.5)])
        );
        assert_eq!(
            TransformList::new().interpolate(&TransformList::new(), 0.5),
            TransformList::new()
        );
    }

    #[test]
    fn the_shorter_list_is_padded_with_the_longer_ones_identities() {
        // scale(1) against scale(2) rotate(50deg) is as if the first were
        // scale(1) rotate(0).
        let from = TransformList::new().scale(1.0, 1.0);
        let to = TransformList::new().scale(2.0, 2.0).rotate(Degrees(50.0));
        let half = from.interpolate(&to, 0.5);
        assert_eq!(
            half.functions(),
            Some(vec![
                TransformFunction::Scale(1.5, 1.5),
                TransformFunction::Rotate(Radians(25_f32.to_radians())),
            ])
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
        let half = from.interpolate(&to, 0.5);
        assert_eq!(half.len(), 2, "the rotation, then one matrix");
        assert_eq!(half.functions(), None);

        let remainder_from = Affine::with_translation(Vector::new(20.0, 0.0));
        let remainder_to =
            Affine::with_translation(Vector::new(10.0, 0.0)) * Affine::with_scale(2.0, 2.0);
        let blended = remainder_from
            .decompose()
            .interpolate(remainder_to.decompose(), 0.5)
            .recompose();
        let expected = Affine::with_rotation(Degrees(135.0)) * blended;
        assert!(close(half.to_affine(BOX), expected));
    }

    #[test]
    fn lists_with_nothing_in_common_equal_the_matrix_path() {
        let from = TransformList::new()
            .translate(5.0, 0.0)
            .rotate(Degrees(30.0));
        let to = TransformList::new().skew_x(Degrees(20.0)).scale(2.0, 1.0);
        for t in [0.25, 0.5, 0.75] {
            let expected = from
                .to_affine(BOX)
                .decompose()
                .interpolate(to.to_affine(BOX).decompose(), t)
                .recompose();
            assert!(close(from.interpolate(&to, t).to_affine(BOX), expected));
        }
    }

    #[test]
    fn matrix_pairs_blend_and_matching_carries_on_after_them() {
        let m = Affine::with_scale(2.0, 2.0);
        let from = TransformList::new()
            .matrix(Affine::IDENTITY)
            .rotate(Radians(0.0));
        let to = TransformList::new().matrix(m).rotate(Degrees(270.0));
        let half = from.interpolate(&to, 0.5);
        assert_eq!(half.len(), 2);
        let expected = Affine::with_scale(1.5, 1.5) * Affine::with_rotation(Degrees(135.0));
        assert!(close(half.to_affine(BOX), expected));
    }

    #[test]
    fn a_blended_matrix_keeps_its_percentages() {
        // translate(50%) rotate(90deg) against scale(2): mismatched at once.
        let from = TransformList::new()
            .translate(Offset::with_fraction(0.5), 0.0)
            .rotate(Degrees(90.0));
        let to = TransformList::new().scale(2.0, 2.0);
        let half = from.interpolate(&to, 0.5);

        for reference in [BOX, Size::new(40.0, 400.0)] {
            let expected = from
                .to_affine(reference)
                .decompose()
                .interpolate(to.to_affine(reference).decompose(), 0.5)
                .recompose();
            assert!(
                close(half.to_affine(reference), expected),
                "at {reference:?}"
            );
        }
    }

    #[test]
    fn interpolated_offsets_stay_exact() {
        let from = TransformList::new().translate(Offset::new(10.0, 0.0), 0.0);
        let to = TransformList::new().translate(Offset::new(0.0, 1.0), 0.0);
        let half = from.interpolate(&to, 0.5);
        assert_eq!(
            half.functions(),
            Some(vec![TransformFunction::Translate(
                Offset::new(5.0, 0.5),
                Offset::ZERO
            )])
        );
    }

    #[test]
    fn a_singular_remainder_interpolates_discretely() {
        let from = TransformList::new().rotate(Degrees(10.0));
        let to = TransformList::new().scale(0.0, 1.0).skew_x(Degrees(5.0));
        let before = from.interpolate(&to, 0.4).to_affine(BOX);
        let after = from.interpolate(&to, 0.6).to_affine(BOX);
        assert!(close(before, from.to_affine(BOX)));
        assert!(close(after, to.to_affine(BOX)));
    }

    /// A singular matrix pair makes the *whole* animation discrete (CSS
    /// Transforms 1 §9): the translations before it must not go on
    /// interpolating while the matrix flips.
    #[test]
    fn a_singular_matrix_pair_switches_the_whole_list() {
        let from = TransformList::new()
            .translate_x(0.0)
            .matrix(Affine::with_scale(0.0, 0.0));
        let to = TransformList::new()
            .translate_x(100.0)
            .matrix(Affine::IDENTITY);
        assert_eq!(from.interpolate(&to, 0.25), from);
        assert_eq!(from.interpolate(&to, 0.75), to);
        // Overshooting a spring past either end stays discrete too.
        assert_eq!(from.interpolate(&to, -0.2), from);
        assert_eq!(from.interpolate(&to, 1.3), to);
    }

    /// The same for a singular remainder after a matching prefix.
    #[test]
    fn a_singular_remainder_switches_the_matching_prefix_too() {
        let from = TransformList::new().translate_x(0.0).rotate(Degrees(10.0));
        let to = TransformList::new().translate_x(100.0).scale(0.0, 1.0);
        assert_eq!(from.interpolate(&to, 0.75), to);
        assert_eq!(from.interpolate(&to, 0.25), from);
    }

    #[test]
    fn the_ends_are_exact_and_retargeting_never_deepens_the_list() {
        let a = TransformList::new().rotate(Degrees(10.0));
        let b = TransformList::new().skew_x(Degrees(30.0));
        assert_eq!(a.interpolate(&b, 0.0), a);
        assert_eq!(a.interpolate(&b, 1.0), b);

        // Interrupt a mismatched blend again and again.
        let mut current = a.interpolate(&b, 0.5);
        for _ in 0..20 {
            current = current.interpolate(&a, 0.3);
            assert_eq!(current.len(), 1);
        }
        assert!(current.to_affine(BOX).is_finite());
    }

    #[test]
    fn extrapolation_overshoots_finitely() {
        let from = TransformList::new().scale(1.0, 1.0);
        let to = TransformList::new().scale(2.0, 2.0);
        assert_eq!(
            from.interpolate(&to, 1.5).functions(),
            Some(vec![TransformFunction::Scale(2.5, 2.5)])
        );
    }
}
