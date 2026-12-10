//! CSS filter effects as backend-free arithmetic (Filter Effects 1): the
//! `filter` functions — `blur()`, `brightness()`, `contrast()`,
//! `drop-shadow()`, `grayscale()`, `hue-rotate()`, `invert()`,
//! `opacity()`, `saturate()`, `sepia()` — as a [`FilterList`] of used
//! values, and their animation. `iced_texture_cache` resolves a list for a
//! texel grid and runs it, on the CPU directly and on the GPU through a
//! shader that mirrors it.
//!
//! - **Colour.** Every function works on gamma-encoded sRGB, the values
//!   luminate stores, premultiplied (Filter Effects 1 §5: "Filter Functions
//!   must operate in the sRGB color space"). The colour-matrix and transfer
//!   functions act on unpremultiplied values and clamp after each function
//!   (§9.1, §9.6, §9.7); blur and drop-shadow are linear in premultiplied
//!   values.
//! - **Used values.** A list holds its functions at their used values
//!   (negative amounts at 0, the four "UAs must clamp" amounts at 1,
//!   colours in range), so every list is one a backend can run.
//! - **Animation.** A [`FilterList`] animates function by function
//!   (§14.1), every number its own spring or ease ([`motion`]).
//!
//! The semantics are pinned to the drafts named in
//! `docs/design/filter.md`, with every extension and departure listed
//! there.

pub mod motion;

#[cfg(test)]
mod motion_tests;
#[cfg(test)]
mod tests;

pub use motion::FilterAnimation;

use std::sync::Arc;

use iced_core::{Color, Degrees, Vector};

use crate::structured::{self, ColorAnimation};
use crate::values::Length;
use crate::{Anim, Interpolate, InterpolateContext, track};

/// One CSS filter function.
///
/// Arguments are CSS's, with percentages as fractions (`50%` is `0.5`) and
/// lengths in logical pixels. A [`FilterList`] takes the used value of
/// each: see [`FilterList::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Filter {
    /// `blur(σ)`: a Gaussian of standard deviation σ (not a radius). No
    /// percentages.
    Blur(Length),
    /// `brightness(a)`: multiplies colour by `a` (1 leaves it).
    Brightness(f32),
    /// `contrast(a)`: scales colour about one half by `a` (1 leaves it).
    Contrast(f32),
    /// `grayscale(a)`: towards the luminance, `a` of the way (0 leaves it;
    /// over 1 clamps).
    Grayscale(f32),
    /// `hue-rotate(θ)`: the §9.6 hue rotation. Any angle; never normalised.
    HueRotate(Degrees),
    /// `invert(a)`: towards the inverted colour, `a` of the way (0 leaves
    /// it; over 1 clamps).
    Invert(f32),
    /// `opacity(a)`: multiplies alpha by `a` (1 leaves it; over 1 clamps).
    Opacity(f32),
    /// `saturate(a)`: the §9.6 saturation matrix (1 leaves it).
    Saturate(f32),
    /// `sepia(a)`: towards sepia, `a` of the way (0 leaves it; over 1
    /// clamps).
    Sepia(f32),
    /// `drop-shadow(…)`.
    DropShadow(DropShadow),
}

/// Which function a [`Filter`] is, without its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FilterKind {
    /// `blur()`.
    Blur,
    /// `brightness()`.
    Brightness,
    /// `contrast()`.
    Contrast,
    /// `drop-shadow()`.
    DropShadow,
    /// `grayscale()`.
    Grayscale,
    /// `hue-rotate()`.
    HueRotate,
    /// `invert()`.
    Invert,
    /// `opacity()`.
    Opacity,
    /// `saturate()`.
    Saturate,
    /// `sepia()`.
    Sepia,
}

impl FilterKind {
    /// The function's "initial value for interpolation" (Filter Effects 1
    /// §6.1): the argument at which it leaves its input unchanged, and
    /// what a list missing the function interpolates from (§14.1).
    /// `drop-shadow()`'s is a transparent shadow with no offset or blur.
    #[must_use]
    pub fn identity(self) -> Filter {
        match self {
            Self::Blur => Filter::Blur(Length::ZERO),
            Self::Brightness => Filter::Brightness(1.0),
            Self::Contrast => Filter::Contrast(1.0),
            Self::DropShadow => {
                Filter::DropShadow(DropShadow::new(Vector::ZERO, Color::TRANSPARENT))
            }
            Self::Grayscale => Filter::Grayscale(0.0),
            Self::HueRotate => Filter::HueRotate(Degrees(0.0)),
            Self::Invert => Filter::Invert(0.0),
            Self::Opacity => Filter::Opacity(1.0),
            Self::Saturate => Filter::Saturate(1.0),
            Self::Sepia => Filter::Sepia(0.0),
        }
    }

    /// CSS's value for the function written with its argument omitted
    /// (§6.1): `blur()` is `blur(0px)`, `grayscale()`, `invert()` and
    /// `sepia()` are 1 (where their identity is 0), the others their
    /// identity. `None` for `drop-shadow()`, whose offsets are required and
    /// whose omitted colour is the host's `currentcolor`.
    #[must_use]
    pub fn omitted(self) -> Option<Filter> {
        match self {
            Self::Grayscale => Some(Filter::Grayscale(1.0)),
            Self::Invert => Some(Filter::Invert(1.0)),
            Self::Sepia => Some(Filter::Sepia(1.0)),
            Self::DropShadow => None,
            other => Some(other.identity()),
        }
    }
}

impl Filter {
    /// Which function this is.
    #[must_use]
    pub fn kind(&self) -> FilterKind {
        match self {
            Self::Blur(_) => FilterKind::Blur,
            Self::Brightness(_) => FilterKind::Brightness,
            Self::Contrast(_) => FilterKind::Contrast,
            Self::Grayscale(_) => FilterKind::Grayscale,
            Self::HueRotate(_) => FilterKind::HueRotate,
            Self::Invert(_) => FilterKind::Invert,
            Self::Opacity(_) => FilterKind::Opacity,
            Self::Saturate(_) => FilterKind::Saturate,
            Self::Sepia(_) => FilterKind::Sepia,
            Self::DropShadow(_) => FilterKind::DropShadow,
        }
    }

    /// Whether the function, at its used value, leaves every input
    /// unchanged: its identity, a hue rotation by whole turns, or a shadow
    /// of a transparent colour.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let used = used(*self);
        match used {
            Self::HueRotate(Degrees(angle)) => f64::from(angle).rem_euclid(360.0) == 0.0,
            Self::DropShadow(shadow) => shadow.color.a == 0.0,
            other => other == other.kind().identity(),
        }
    }

    /// The function's kind and the bits of every argument, in a fixed
    /// order: the identity [`exact_eq`](Self::exact_eq) and
    /// [`hash_exact`](Self::hash_exact) compare.
    fn bits(&self) -> (FilterKind, [u32; 7]) {
        let one = |a: f32| [a.to_bits(), 0, 0, 0, 0, 0, 0];
        let bits = match *self {
            Self::Blur(length) => one(length.to_px()),
            Self::Brightness(a)
            | Self::Contrast(a)
            | Self::Grayscale(a)
            | Self::Invert(a)
            | Self::Opacity(a)
            | Self::Saturate(a)
            | Self::Sepia(a) => one(a),
            Self::HueRotate(angle) => one(angle.0),
            Self::DropShadow(shadow) => [
                shadow.offset.x.to_bits(),
                shadow.offset.y.to_bits(),
                shadow.blur.to_px().to_bits(),
                shadow.color.r.to_bits(),
                shadow.color.g.to_bits(),
                shadow.color.b.to_bits(),
                shadow.color.a.to_bits(),
            ],
        };
        (self.kind(), bits)
    }

    /// Whether two functions are the same kind with bitwise-equal
    /// arguments: an equivalence relation (unlike `==` on floats), which a
    /// cache key needs. `0.0` and `-0.0` differ.
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }

    /// Feeds the kind and every argument's bits to `state`, consistently
    /// with [`exact_eq`](Self::exact_eq). Every variant is matched here, in
    /// the crate that defines them, so a new function cannot be left out of
    /// a key.
    pub fn hash_exact<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash;
        self.bits().hash(state);
    }

    /// Whether every number is finite.
    fn is_finite(&self) -> bool {
        match self {
            Self::Blur(length) => length.is_finite(),
            Self::Brightness(a)
            | Self::Contrast(a)
            | Self::Grayscale(a)
            | Self::Invert(a)
            | Self::Opacity(a)
            | Self::Saturate(a)
            | Self::Sepia(a) => a.is_finite(),
            Self::HueRotate(angle) => angle.0.is_finite(),
            Self::DropShadow(shadow) => shadow.is_finite(),
        }
    }
}

/// `drop-shadow()`: the content's alpha, blurred, offset and tinted, drawn
/// under it (Filter Effects 1 §13.1.10). No spread, one shadow per
/// function, as CSS has it; chain several for more.
///
/// The colour is explicit: CSS's omitted colour, `currentcolor`, is the
/// host's to resolve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropShadow {
    offset: Vector,
    blur: Length,
    color: Color,
}

impl DropShadow {
    /// A shadow at `offset` (logical pixels) in `color`, unblurred.
    #[must_use]
    pub fn new(offset: Vector, color: Color) -> Self {
        Self {
            offset,
            blur: Length::ZERO,
            color,
        }
    }

    /// The offset, in logical pixels.
    #[must_use]
    pub fn offset(&self) -> Vector {
        self.offset
    }

    /// With another offset.
    #[must_use]
    pub fn with_offset(mut self, offset: Vector) -> Self {
        self.offset = offset;
        self
    }

    /// The blur's standard deviation (not a radius).
    #[must_use]
    pub fn blur(&self) -> Length {
        self.blur
    }

    /// With a blur of standard deviation `std_deviation`: CSS's
    /// `drop-shadow()` length is the Gaussian's σ, unlike `box-shadow`'s
    /// and `text-shadow`'s blur radius, which is 2σ (a radius of `r` is
    /// `with_blur(r / 2)`).
    #[must_use]
    pub fn with_blur(mut self, std_deviation: Length) -> Self {
        self.blur = std_deviation;
        self
    }

    /// The colour.
    #[must_use]
    pub fn color(&self) -> Color {
        self.color
    }

    /// With another colour.
    #[must_use]
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    fn is_finite(&self) -> bool {
        self.offset.x.is_finite()
            && self.offset.y.is_finite()
            && self.blur.is_finite()
            && [self.color.r, self.color.g, self.color.b, self.color.a]
                .iter()
                .all(|c| c.is_finite())
    }
}

/// A `filter` value: `none` or a list of functions, applied in order.
/// Cheap to clone.
///
/// Every function in a list holds its used value ([`new`](Self::new)).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FilterList(Arc<Vec<Filter>>);

impl FilterList {
    /// `none`: no function at all.
    #[must_use]
    pub fn none() -> Self {
        Self(Arc::default())
    }

    /// The functions, in order, each at its used value:
    ///
    /// - `grayscale()`, `invert()`, `opacity()` and `sepia()` above 1
    ///   clamp to 1, as CSS's UAs must (and before any interpolation, as
    ///   browsers do);
    /// - a drop shadow's colour components clamp to `0..=1`;
    /// - a negative amount, length or standard deviation, or a non-finite
    ///   number, is a programming error (CSS rejects them when parsing):
    ///   `debug_assert!` and `log::error!`, then in release a negative
    ///   value clamps to 0 and a function with a non-finite number becomes
    ///   its identity.
    #[must_use]
    pub fn new(filters: impl IntoIterator<Item = Filter>) -> Self {
        Self(Arc::new(filters.into_iter().map(checked).collect()))
    }

    /// Unchecked: values a structured animation reads, already used
    /// values (clamped by [`used`]).
    pub(crate) fn from_used(filters: Vec<Filter>) -> Self {
        Self(Arc::new(filters))
    }

    /// Appends `filter` at its used value (see [`new`](Self::new)).
    #[must_use]
    pub fn push(mut self, filter: Filter) -> Self {
        Arc::make_mut(&mut self.0).push(checked(filter));
        self
    }

    /// Appends `blur(std_deviation)` (logical pixels).
    #[must_use]
    pub fn blur(self, std_deviation: impl Into<Length>) -> Self {
        self.push(Filter::Blur(std_deviation.into()))
    }

    /// Appends `brightness(amount)`.
    #[must_use]
    pub fn brightness(self, amount: f32) -> Self {
        self.push(Filter::Brightness(amount))
    }

    /// Appends `contrast(amount)`.
    #[must_use]
    pub fn contrast(self, amount: f32) -> Self {
        self.push(Filter::Contrast(amount))
    }

    /// Appends `grayscale(amount)`.
    #[must_use]
    pub fn grayscale(self, amount: f32) -> Self {
        self.push(Filter::Grayscale(amount))
    }

    /// Appends `hue-rotate(angle)`.
    #[must_use]
    pub fn hue_rotate(self, angle: impl Into<Degrees>) -> Self {
        self.push(Filter::HueRotate(angle.into()))
    }

    /// Appends `invert(amount)`.
    #[must_use]
    pub fn invert(self, amount: f32) -> Self {
        self.push(Filter::Invert(amount))
    }

    /// Appends `opacity(amount)`.
    #[must_use]
    pub fn opacity(self, amount: f32) -> Self {
        self.push(Filter::Opacity(amount))
    }

    /// Appends `saturate(amount)`.
    #[must_use]
    pub fn saturate(self, amount: f32) -> Self {
        self.push(Filter::Saturate(amount))
    }

    /// Appends `sepia(amount)`.
    #[must_use]
    pub fn sepia(self, amount: f32) -> Self {
        self.push(Filter::Sepia(amount))
    }

    /// Appends `drop-shadow(shadow)`.
    #[must_use]
    pub fn drop_shadow(self, shadow: DropShadow) -> Self {
        self.push(Filter::DropShadow(shadow))
    }

    /// The functions, in order.
    #[must_use]
    pub fn filters(&self) -> &[Filter] {
        &self.0
    }

    /// Whether two lists hold the same functions with bitwise-equal
    /// arguments ([`Filter::exact_eq`]).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.len() == other.0.len()
                && self
                    .0
                    .iter()
                    .zip(other.0.iter())
                    .all(|(a, b)| a.exact_eq(b)))
    }

    /// Feeds the list to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.len());
        for filter in self.0.iter() {
            filter.hash_exact(state);
        }
    }

    /// Whether this is `none`.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the list draws exactly its input: `none`, or identities
    /// only.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.0.iter().all(Filter::is_identity)
    }
}

impl From<Filter> for FilterList {
    fn from(filter: Filter) -> Self {
        Self::new([filter])
    }
}

impl<const N: usize> From<[Filter; N]> for FilterList {
    fn from(filters: [Filter; N]) -> Self {
        Self::new(filters)
    }
}

impl FromIterator<Filter> for FilterList {
    fn from_iter<I: IntoIterator<Item = Filter>>(iter: I) -> Self {
        Self::new(iter)
    }
}

impl From<FilterList> for Anim<FilterList> {
    /// A list that never moves.
    fn from(list: FilterList) -> Self {
        Self::constant(list)
    }
}

impl From<Filter> for Anim<FilterList> {
    /// A one-function list that never moves.
    fn from(filter: Filter) -> Self {
        Self::constant(FilterList::from(filter))
    }
}

/// `filter` as a programming-error check, then [`used`].
fn checked(filter: Filter) -> Filter {
    if !filter.is_finite() {
        debug_assert!(
            false,
            "a filter function with a non-finite number: {filter:?}"
        );
        log::error!(
            "a filter function with a non-finite number is drawn as its identity: {filter:?}"
        );
    } else if is_negative(&filter) {
        debug_assert!(
            false,
            "a filter function with a negative argument: {filter:?}"
        );
        log::error!("a filter function with a negative argument is clamped to 0: {filter:?}");
    }
    used(filter)
}

/// Whether an amount, length or standard deviation is negative (an
/// offset or an angle may be).
fn is_negative(filter: &Filter) -> bool {
    match filter {
        Filter::Blur(length) => length.to_px() < 0.0,
        Filter::Brightness(a)
        | Filter::Contrast(a)
        | Filter::Grayscale(a)
        | Filter::Invert(a)
        | Filter::Opacity(a)
        | Filter::Saturate(a)
        | Filter::Sepia(a) => *a < 0.0,
        Filter::HueRotate(_) => false,
        Filter::DropShadow(shadow) => shadow.blur.to_px() < 0.0,
    }
}

/// The used value of a function: clamped into its range (negatives to 0;
/// the four "UAs must clamp" amounts to 1; shadow colours to `0..=1`). A
/// function with a non-finite number is its identity (only [`checked`]
/// reports it).
pub(crate) fn used(filter: Filter) -> Filter {
    if !filter.is_finite() {
        return filter.kind().identity();
    }
    let at_least_zero = |a: f32| if a > 0.0 { a } else { 0.0 };
    let unit = |a: f32| at_least_zero(a).min(1.0);
    match filter {
        Filter::Blur(length) => Filter::Blur(Length::px(at_least_zero(length.to_px()))),
        Filter::Brightness(a) => Filter::Brightness(at_least_zero(a)),
        Filter::Contrast(a) => Filter::Contrast(at_least_zero(a)),
        Filter::Saturate(a) => Filter::Saturate(at_least_zero(a)),
        Filter::Grayscale(a) => Filter::Grayscale(unit(a)),
        Filter::Invert(a) => Filter::Invert(unit(a)),
        Filter::Opacity(a) => Filter::Opacity(unit(a)),
        Filter::Sepia(a) => Filter::Sepia(unit(a)),
        Filter::HueRotate(angle) => Filter::HueRotate(angle),
        Filter::DropShadow(shadow) => {
            let c = shadow.color;
            Filter::DropShadow(DropShadow {
                offset: shadow.offset,
                blur: Length::px(at_least_zero(shadow.blur.to_px())),
                color: Color {
                    r: unit(c.r),
                    g: unit(c.g),
                    b: unit(c.b),
                    a: unit(c.a),
                },
            })
        }
    }
}

/// The one number of a function that is not a shadow.
pub(crate) fn number(filter: &Filter) -> f32 {
    match *filter {
        Filter::Blur(length) => length.to_px(),
        Filter::Brightness(a)
        | Filter::Contrast(a)
        | Filter::Grayscale(a)
        | Filter::Invert(a)
        | Filter::Opacity(a)
        | Filter::Saturate(a)
        | Filter::Sepia(a) => a,
        Filter::HueRotate(angle) => angle.0,
        Filter::DropShadow(_) => unreachable!("a shadow has more than one number"),
    }
}

/// A function of `kind` (not a shadow) with `value` as its number.
pub(crate) fn with_number(kind: FilterKind, value: f32) -> Filter {
    match kind {
        FilterKind::Blur => Filter::Blur(Length::px(value)),
        FilterKind::Brightness => Filter::Brightness(value),
        FilterKind::Contrast => Filter::Contrast(value),
        FilterKind::Grayscale => Filter::Grayscale(value),
        FilterKind::HueRotate => Filter::HueRotate(Degrees(value)),
        FilterKind::Invert => Filter::Invert(value),
        FilterKind::Opacity => Filter::Opacity(value),
        FilterKind::Saturate => Filter::Saturate(value),
        FilterKind::Sepia => Filter::Sepia(value),
        FilterKind::DropShadow => unreachable!("a shadow has more than one number"),
    }
}

/// Whether two lists interpolate function by function (§14.1): one's
/// kinds a prefix of the other's (`none` is the empty prefix).
pub(crate) fn corresponds(a: &[Filter], b: &[Filter]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.kind() == y.kind())
}

/// Two functions of one kind, `t` of the way (§6.4): numbers as numbers,
/// a shadow's colour as `colors` says (by default premultiplied in
/// gamma-encoded sRGB, CSS Color 4's rule for two legacy colours).
fn blend(a: Filter, b: Filter, t: f32, colors: ColorAnimation) -> Filter {
    match (a, b) {
        (Filter::DropShadow(a), Filter::DropShadow(b)) => Filter::DropShadow(DropShadow {
            offset: Vector::new(
                track::lerp(a.offset.x, b.offset.x, t),
                track::lerp(a.offset.y, b.offset.y, t),
            ),
            blur: Length::px(track::lerp(a.blur.to_px(), b.blur.to_px(), t)),
            color: structured::interpolate_color(a.color, b.color, t, colors),
        }),
        (a, b) => with_number(a.kind(), track::lerp(number(&a), number(&b), t)),
    }
}

impl Interpolate for FilterList {
    /// CSS's interpolation of two filter lists (Filter Effects 1 §14.1):
    /// function by function where one list's kinds are a prefix of the
    /// other's (the shorter padded with identities, `none` as all
    /// identities), otherwise discrete: `self` before `t = 0.5`, `to` from
    /// it. Shadow colours blend as `cx.colors` says. The result holds used
    /// values: an overshoot clamps. At exactly 0 or 1 it preserves the
    /// authored endpoint, including its list length.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        let (from, end) = (self.filters(), to.filters());
        if !corresponds(from, end) {
            return if t < 0.5 { self.clone() } else { to.clone() };
        }
        let blended = (0..from.len().max(end.len()))
            .map(|i| {
                let start = from
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| end[i].kind().identity());
                let stop = end
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| from[i].kind().identity());
                used(blend(start, stop, t, cx.colors))
            })
            .collect();
        Self::from_used(blended)
    }
}

impl crate::Compose for FilterList {
    /// CSS Filter Effects list addition: concatenates `[underlying..., self...]`.
    fn add(&self, underlying: &Self, _cx: &InterpolateContext) -> Self {
        if underlying.is_none() {
            return self.clone();
        }
        if self.is_none() {
            return underlying.clone();
        }
        let combined = underlying
            .filters()
            .iter()
            .chain(self.filters())
            .copied()
            .collect();
        Self::from_used(combined)
    }

    /// CSS Filter Effects list accumulation: pads the shorter prefix with
    /// identity filters and accumulates matching pairs (1-based for
    /// `brightness`, `contrast`, `opacity`, `saturate`; 0-based for `blur`,
    /// `grayscale`, `invert`, `sepia`, `hue-rotate`; component-wise with
    /// premultiplied sRGB colour addition for `drop-shadow`), passing every
    /// clamping every result to its CSS used-value range. Mismatched lists fall
    /// back to `self.clone()`.
    fn accumulate(&self, underlying: &Self, count: u32, _cx: &InterpolateContext) -> Self {
        if count == 0 {
            return self.clone();
        }
        let (eff, und) = (self.filters(), underlying.filters());
        if !corresponds(und, eff) {
            return self.clone();
        }
        let n = f64::from(count);
        let add_zero = |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * f64::from(u));
        let add_one =
            |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * (f64::from(u) - 1.0));
        let accumulated = (0..eff.len().max(und.len()))
            .map(|i| {
                let e = eff
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| und[i].kind().identity());
                let u = und
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| eff[i].kind().identity());
                let combined = match (e, u) {
                    (Filter::DropShadow(es), Filter::DropShadow(us)) => {
                        Filter::DropShadow(DropShadow {
                            offset: Vector::new(
                                add_zero(es.offset.x, us.offset.x),
                                add_zero(es.offset.y, us.offset.y),
                            ),
                            blur: Length::px(add_zero(es.blur.to_px(), us.blur.to_px()).max(0.0)),
                            color: crate::compose::add_srgb_color(es.color, us.color, count),
                        })
                    }
                    (e, u) => {
                        let kind = e.kind();
                        let val = match kind {
                            FilterKind::Brightness
                            | FilterKind::Contrast
                            | FilterKind::Opacity
                            | FilterKind::Saturate => add_one(number(&e), number(&u)),
                            FilterKind::Blur
                            | FilterKind::Grayscale
                            | FilterKind::Invert
                            | FilterKind::Sepia
                            | FilterKind::HueRotate => add_zero(number(&e), number(&u)),
                            FilterKind::DropShadow => unreachable!("handled above"),
                        };
                        with_number(kind, val)
                    }
                };
                used(combined)
            })
            .collect();
        Self::from_used(accumulated)
    }
}
