//! CSS box shadows and text shadows as backend-free arithmetic
//! (CSS Backgrounds 3 §7.1, CSS Text Decoration 3 §4): [`BoxShadow`],
//! [`BoxShadowList`], [`TextShadow`], [`TextShadowList`], their ink-outset
//! and spread-radius geometry, and their Web Animations interpolation.
//!
//! - **Units.** CSS's shadow blur is a *radius* `r`, and the Gaussian it
//!   means has standard deviation `σ = r / 2` (CSS Backgrounds 3 §7.1.1).
//!   The builders take the CSS blur radius via
//!   [`BoxShadow::with_blur_radius`] and [`TextShadow::with_blur_radius`],
//!   and expose `σ` directly through [`BoxShadow::sigma`] and
//!   [`TextShadow::sigma`]. Offsets and spread distances are in logical
//!   pixels.
//! - **Sanitisation.** Every constructor and builder eagerly sanitises
//!   non-finite inputs (and negative blur radii) so `NaN` or negative blur
//!   can never inhabit a shadow value, keeping [`PartialEq`] reflexive for
//!   [`Motion`] idempotency.
//! - **Animation.** Both [`BoxShadowList`] and [`TextShadowList`] implement
//!   [`Interpolate`], [`Target`], and [`Playable`](crate::Playable), so
//!   [`Motion::to`], [`Motion::to_with`] (with [`ColorAnimation`]),
//!   [`Motion::transition`], [`Motion::play`], [`Motion::enter`],
//!   [`Motion::retire`], [`Motion::animate`], and [`Anim::driven`] all work
//!   out of the box.

pub(crate) mod eval;

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use iced_core::{Color, Padding, Vector};

use crate::engine::Target;
use crate::filter::DropShadow;
use crate::geometry::normalise_radii_f64;
use crate::key::MotionKey;
use crate::structured::{self, ColorAnimation};
use crate::track::{self, Curve};
use crate::values::Length;
use crate::{Anim, Interpolate, InterpolateContext, Motion};

/// How many Gaussian standard deviations (`σ`) a shadow's blur extends
/// beyond its spread edge: `3.5σ = 1.75 · blur_radius`, matching
/// `Accuracy::Standard`'s truncation (tail below `0.06 / 255`).
pub const BLUR_OUTSET_SIGMAS: f32 = 3.5;

/// Sanitises a signed scalar (offset or spread): non-finite values become
/// `0.0`, and `-0.0` normalises to `+0.0`.
#[inline]
const fn sanitise_signed(v: f32) -> f32 {
    if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    }
}

/// Sanitises a non-negative scalar (blur radius): non-finite or negative
/// values become `0.0`.
#[inline]
const fn sanitise_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

/// Sanitises a colour channel to `0.0..=1.0`, mapping non-finite values to
/// `0.0`.
#[inline]
const fn sanitise_unit(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        if v > 1.0 { 1.0 } else { v }
    } else {
        0.0
    }
}

/// Sanitises a colour so every channel is finite and within `0.0..=1.0`.
#[inline]
const fn sanitise_color(c: Color) -> Color {
    Color {
        r: sanitise_unit(c.r),
        g: sanitise_unit(c.g),
        b: sanitise_unit(c.b),
        a: sanitise_unit(c.a),
    }
}

/// Sanitises an offset vector component by component.
#[inline]
const fn sanitise_vector(v: Vector) -> Vector {
    Vector {
        x: sanitise_signed(v.x),
        y: sanitise_signed(v.y),
    }
}

/// Directional ink outset for an outer shadow with the given `sigma`,
/// `spread`, and `offset`.
fn directional_outset(sigma: f32, spread: f32, offset: Vector) -> Padding {
    let extent = f64::from(BLUR_OUTSET_SIGMAS) * f64::from(sigma) + f64::from(spread);
    let side = |v: f64| v.clamp(0.0, f64::from(f32::MAX)) as f32;
    Padding {
        top: side(extent - f64::from(offset.y)),
        right: side(extent + f64::from(offset.x)),
        bottom: side(extent + f64::from(offset.y)),
        left: side(extent - f64::from(offset.x)),
    }
}

/// Component-wise maximum of two [`Padding`]s.
fn max_padding(a: Padding, b: Padding) -> Padding {
    Padding {
        top: a.top.max(b.top),
        right: a.right.max(b.right),
        bottom: a.bottom.max(b.bottom),
        left: a.left.max(b.left),
    }
}

/// Computes CSS Backgrounds 3 §7.1.1 spread-adjusted corner radii in `f64`,
/// avoiding `f32` overflow when box spans or spreads exceed [`f32::MAX`].
#[must_use]
pub(crate) fn spread_radii_f64(
    width: f64,
    height: f64,
    radii: [[f64; 2]; 4],
    spread: f64,
    inset: bool,
) -> [[f64; 2]; 4] {
    if !(width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0) {
        return [[0.0; 2]; 4];
    }
    let spread = if spread.is_finite() { spread } else { 0.0 };
    let d = if inset { -spread } else { spread };
    let spread_w = width + 2.0 * d;
    let spread_h = height + 2.0 * d;
    if !(spread_w > 0.0 && spread_h > 0.0) {
        return [[0.0; 2]; 4];
    }
    let base = normalise_radii_f64(width, height, radii);
    let adjust = |r: f64| -> f64 {
        if d > 0.0 {
            if r <= 0.0 {
                0.0
            } else if r < d {
                let ratio = r / d;
                // Algebraically identical to `r + d * (1 + (ratio - 1)^3)`,
                // avoiding catastrophic cancellation when `r << d`.
                (r * (4.0 - ratio * (3.0 - ratio))).min(f64::MAX)
            } else {
                (r + d).min(f64::MAX)
            }
        } else {
            (r + d).max(0.0)
        }
    };
    let adjusted = base.map(|corner| corner.map(adjust));
    normalise_radii_f64(spread_w.min(f64::MAX), spread_h.min(f64::MAX), adjusted)
}

/// Computes the spread-adjusted corner radii of a box shadow according to
/// CSS Backgrounds 3 §7.1.1 ("Shadow Shape, Spread, and Knockout").
///
/// The input `radii` are first normalised against `(width, height)` per
/// CSS Backgrounds 3 ("Overlapping Curves"). With
/// `d = if inset { -spread } else { spread }`:
///
/// - When `d > 0` (outer positive spread or inset negative spread), sharp
///   corners (`r == 0`) remain `0`, radii smaller than `d` follow the cubic
///   ratio rule `r + d · (1 + (r / d − 1)³)`, and radii `r >= d` grow linearly
///   to `r + d`.
/// - When `d <= 0` (outer negative spread or inset positive spread), radii
///   shrink linearly and floor at `0`: `(r + d).max(0)`.
///
/// Finally, the adjusted radii are normalised against the spread box's own
/// dimensions `((width + 2d).max(0), (height + 2d).max(0))`.
#[must_use]
pub fn spread_radii(
    width: f32,
    height: f32,
    radii: [[f32; 2]; 4],
    spread: f32,
    inset: bool,
) -> [[f32; 2]; 4] {
    if !width.is_finite() || width <= 0.0 || !height.is_finite() || height <= 0.0 {
        return [[0.0; 2]; 4];
    }
    let w64 = f64::from(width);
    let h64 = f64::from(height);
    let spread = sanitise_signed(spread);
    let d = f64::from(if inset { -spread } else { spread });
    let spread_w = (w64 + 2.0 * d).max(0.0);
    let spread_h = (h64 + 2.0 * d).max(0.0);
    if spread_w <= 0.0 || spread_h <= 0.0 {
        return [[0.0; 2]; 4];
    }
    let raw = spread_radii_f64(
        w64,
        h64,
        radii.map(|corner| corner.map(f64::from)),
        f64::from(spread),
        inset,
    );
    normalise_radii_f64(
        spread_w.min(f64::from(f32::MAX)),
        spread_h.min(f64::from(f32::MAX)),
        raw,
    )
    .map(|corner| corner.map(|v| v.clamp(0.0, f64::from(f32::MAX)) as f32))
}

/// One CSS `box-shadow` entry (CSS Backgrounds 3 §7.1).
///
/// Offsets, blur radius, and spread distance are in logical pixels. The blur
/// radius is CSS's radius `r = 2σ` (see [`sigma`](Self::sigma)). Every
/// constructor and builder sanitises non-finite numbers and negative blur
/// radii eagerly.
///
/// ```
/// use iced_animate::shadow::BoxShadow;
/// use iced_core::{Color, Vector};
///
/// let shadow = BoxShadow::new(Vector::new(0.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.25))
///     .with_blur_radius(12.0)
///     .with_spread(2.0);
/// assert_eq!(shadow.sigma(), 6.0);
/// assert!(!shadow.is_inset());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxShadow {
    offset: Vector,
    blur_radius: f32,
    spread: f32,
    color: Color,
    inset: bool,
}

impl Default for BoxShadow {
    fn default() -> Self {
        Self::ZERO
    }
}

impl BoxShadow {
    /// A transparent, unblurred, zero-offset, zero-spread outer shadow: the
    /// interpolation identity for outer box shadows.
    pub const ZERO: Self = Self {
        offset: Vector::ZERO,
        blur_radius: 0.0,
        spread: 0.0,
        color: Color::TRANSPARENT,
        inset: false,
    };

    /// Creates an outer box shadow at `offset` (logical pixels) in `color`,
    /// with zero blur radius and zero spread.
    #[must_use]
    pub const fn new(offset: Vector, color: Color) -> Self {
        Self {
            offset: sanitise_vector(offset),
            blur_radius: 0.0,
            spread: 0.0,
            color: sanitise_color(color),
            inset: false,
        }
    }

    /// Replaces the shadow offset (logical pixels).
    #[must_use]
    pub const fn with_offset(mut self, offset: Vector) -> Self {
        self.offset = sanitise_vector(offset);
        self
    }

    /// Sets the CSS blur radius `r = 2σ` (logical pixels). Negative or
    /// non-finite values clamp to `0.0`.
    #[must_use]
    pub const fn with_blur_radius(mut self, blur_radius: f32) -> Self {
        self.blur_radius = sanitise_non_negative(blur_radius);
        self
    }

    /// Sets the spread distance (logical pixels). Positive values expand an
    /// outer shadow or thicken an inset shadow; negative values do the reverse.
    #[must_use]
    pub const fn with_spread(mut self, spread: f32) -> Self {
        self.spread = sanitise_signed(spread);
        self
    }

    /// Replaces the shadow colour (clamped to `0.0..=1.0`).
    #[must_use]
    pub const fn with_color(mut self, color: Color) -> Self {
        self.color = sanitise_color(color);
        self
    }

    /// Marks this shadow as an `inset` (inner) box shadow.
    #[must_use]
    pub const fn inset(mut self) -> Self {
        self.inset = true;
        self
    }

    /// Sets whether this shadow is an `inset` (inner) box shadow.
    #[must_use]
    pub const fn with_inset(mut self, inset: bool) -> Self {
        self.inset = inset;
        self
    }

    /// The offset, in logical pixels.
    #[must_use]
    pub const fn offset(&self) -> Vector {
        self.offset
    }

    /// The CSS blur radius `r = 2σ`, in logical pixels.
    #[must_use]
    pub const fn blur_radius(&self) -> f32 {
        self.blur_radius
    }

    /// The Gaussian standard deviation `σ = blur_radius / 2`, in logical
    /// pixels.
    #[must_use]
    pub const fn sigma(&self) -> f32 {
        0.5 * self.blur_radius
    }

    /// The spread distance, in logical pixels.
    #[must_use]
    pub const fn spread(&self) -> f32 {
        self.spread
    }

    /// The shadow colour.
    #[must_use]
    pub const fn color(&self) -> Color {
        self.color
    }

    /// Whether this is an `inset` (inner) shadow.
    #[must_use]
    pub const fn is_inset(&self) -> bool {
        self.inset
    }

    /// Whether this shadow paints nothing (`color.a == 0.0`).
    #[must_use]
    pub const fn is_invisible(&self) -> bool {
        self.color.a == 0.0
    }

    /// How far this shadow's ink extends outside its box on each side, in
    /// logical pixels.
    ///
    /// Returns [`Padding::ZERO`] for inset shadows (which clip to the box)
    /// and invisible shadows (`color.a == 0.0`).
    #[must_use]
    pub fn outset(&self) -> Padding {
        if self.inset || self.is_invisible() {
            Padding::ZERO
        } else {
            directional_outset(self.sigma(), self.spread, self.offset)
        }
    }

    /// Computes this shadow's spread-adjusted corner radii for a box of size
    /// `(width, height)` with corner `radii` (see [`spread_radii`]).
    #[must_use]
    pub fn spread_radii(&self, width: f32, height: f32, radii: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
        spread_radii(width, height, radii, self.spread, self.inset)
    }

    /// Bitwise representation used by [`exact_eq`](Self::exact_eq) and
    /// [`hash_exact`](Self::hash_exact).
    fn bits(&self) -> ([u32; 8], bool) {
        (
            [
                self.offset.x.to_bits(),
                self.offset.y.to_bits(),
                self.blur_radius.to_bits(),
                self.spread.to_bits(),
                self.color.r.to_bits(),
                self.color.g.to_bits(),
                self.color.b.to_bits(),
                self.color.a.to_bits(),
            ],
            self.inset,
        )
    }

    /// Whether two shadows are bitwise identical in every field (suitable for
    /// cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }

    /// Feeds every field's bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.bits().hash(state);
    }
}

/// A CSS `box-shadow` list: `none` (empty) or a sequence of [`BoxShadow`]s
/// ordered front-to-back as CSS specifies (the first shadow paints on top of
/// the later ones). Cheap to clone.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BoxShadowList(Arc<[BoxShadow]>);

// Emptiness is asked as `is_none`, CSS's name for an empty list.
#[allow(clippy::len_without_is_empty)]
impl BoxShadowList {
    /// `none`: no box shadows.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Creates a list from an iterator of shadows, ordered front-to-back.
    #[must_use]
    pub fn new(shadows: impl IntoIterator<Item = BoxShadow>) -> Self {
        Self(shadows.into_iter().collect())
    }

    /// Appends `shadow` to the back of the list (painted beneath existing
    /// shadows, following CSS order).
    #[must_use]
    pub fn push(self, shadow: BoxShadow) -> Self {
        Self(
            self.0
                .iter()
                .copied()
                .chain(std::iter::once(shadow))
                .collect(),
        )
    }

    /// The shadows, ordered front-to-back (first on top).
    #[must_use]
    pub fn shadows(&self) -> &[BoxShadow] {
        &self.0
    }

    /// How many shadows are in the list.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the list is `none` (empty).
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether every shadow in the list is invisible (including `none`).
    #[must_use]
    pub fn is_invisible(&self) -> bool {
        self.0.iter().all(BoxShadow::is_invisible)
    }

    /// Component-wise maximum ink outset across all shadows in the list, in
    /// logical pixels.
    #[must_use]
    pub fn outset(&self) -> Padding {
        self.0
            .iter()
            .fold(Padding::ZERO, |acc, s| max_padding(acc, s.outset()))
    }

    /// Whether two lists contain bitwise-equal shadows in the same order
    /// ([`BoxShadow::exact_eq`]).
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
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.len());
        for shadow in self.0.iter() {
            shadow.hash_exact(state);
        }
    }
}

impl From<BoxShadow> for BoxShadowList {
    fn from(shadow: BoxShadow) -> Self {
        Self::new([shadow])
    }
}

impl<const N: usize> From<[BoxShadow; N]> for BoxShadowList {
    fn from(shadows: [BoxShadow; N]) -> Self {
        Self::new(shadows)
    }
}

impl FromIterator<BoxShadow> for BoxShadowList {
    fn from_iter<I: IntoIterator<Item = BoxShadow>>(iter: I) -> Self {
        Self::new(iter)
    }
}

impl From<BoxShadowList> for Anim<BoxShadowList> {
    /// A shadow list that never moves.
    fn from(list: BoxShadowList) -> Self {
        Self::constant(list)
    }
}

impl From<BoxShadow> for Anim<BoxShadowList> {
    /// A single box shadow that never moves.
    fn from(shadow: BoxShadow) -> Self {
        Self::constant(BoxShadowList::from(shadow))
    }
}

/// One CSS `text-shadow` entry (CSS Text Decoration 3 §4).
///
/// Offsets and blur radius are in logical pixels. The blur radius is CSS's
/// radius `r = 2σ` (see [`sigma`](Self::sigma) and
/// [`to_drop_shadow`](Self::to_drop_shadow)). Every constructor and builder
/// sanitises non-finite numbers and negative blur radii eagerly.
///
/// ```
/// use iced_animate::shadow::TextShadow;
/// use iced_core::{Color, Vector};
///
/// let shadow = TextShadow::new(Vector::new(1.0, 2.0), Color::BLACK).with_blur_radius(4.0);
/// assert_eq!(shadow.sigma(), 2.0);
/// assert_eq!(shadow.to_drop_shadow().blur().to_px(), 2.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextShadow {
    offset: Vector,
    blur_radius: f32,
    color: Color,
}

impl Default for TextShadow {
    fn default() -> Self {
        Self::ZERO
    }
}

impl TextShadow {
    /// A transparent, unblurred, zero-offset text shadow: the interpolation
    /// identity for text shadows.
    pub const ZERO: Self = Self {
        offset: Vector::ZERO,
        blur_radius: 0.0,
        color: Color::TRANSPARENT,
    };

    /// Creates an unblurred text shadow at `offset` (logical pixels) in
    /// `color`.
    #[must_use]
    pub const fn new(offset: Vector, color: Color) -> Self {
        Self {
            offset: sanitise_vector(offset),
            blur_radius: 0.0,
            color: sanitise_color(color),
        }
    }

    /// Replaces the shadow offset (logical pixels).
    #[must_use]
    pub const fn with_offset(mut self, offset: Vector) -> Self {
        self.offset = sanitise_vector(offset);
        self
    }

    /// Sets the CSS blur radius `r = 2σ` (logical pixels). Negative or
    /// non-finite values clamp to `0.0`.
    #[must_use]
    pub const fn with_blur_radius(mut self, blur_radius: f32) -> Self {
        self.blur_radius = sanitise_non_negative(blur_radius);
        self
    }

    /// Replaces the shadow colour (clamped to `0.0..=1.0`).
    #[must_use]
    pub const fn with_color(mut self, color: Color) -> Self {
        self.color = sanitise_color(color);
        self
    }

    /// The offset, in logical pixels.
    #[must_use]
    pub const fn offset(&self) -> Vector {
        self.offset
    }

    /// The CSS blur radius `r = 2σ`, in logical pixels.
    #[must_use]
    pub const fn blur_radius(&self) -> f32 {
        self.blur_radius
    }

    /// The Gaussian standard deviation `σ = blur_radius / 2`, in logical
    /// pixels.
    #[must_use]
    pub const fn sigma(&self) -> f32 {
        0.5 * self.blur_radius
    }

    /// The shadow colour.
    #[must_use]
    pub const fn color(&self) -> Color {
        self.color
    }

    /// Whether this shadow paints nothing (`color.a == 0.0`).
    #[must_use]
    pub const fn is_invisible(&self) -> bool {
        self.color.a == 0.0
    }

    /// How far this shadow's ink extends outside its glyphs on each side, in
    /// logical pixels. Returns [`Padding::ZERO`] when invisible.
    #[must_use]
    pub fn outset(&self) -> Padding {
        if self.is_invisible() {
            Padding::ZERO
        } else {
            directional_outset(self.sigma(), 0.0, self.offset)
        }
    }

    /// Converts this text shadow into a [`DropShadow`] filter, mapping CSS's
    /// blur radius `r = 2σ` to [`DropShadow`]'s standard deviation `σ`.
    #[must_use]
    pub fn to_drop_shadow(self) -> DropShadow {
        DropShadow::new(self.offset, self.color).with_blur(Length::px(self.sigma()))
    }

    /// Bitwise representation used by [`exact_eq`](Self::exact_eq) and
    /// [`hash_exact`](Self::hash_exact).
    fn bits(&self) -> [u32; 7] {
        [
            self.offset.x.to_bits(),
            self.offset.y.to_bits(),
            self.blur_radius.to_bits(),
            self.color.r.to_bits(),
            self.color.g.to_bits(),
            self.color.b.to_bits(),
            self.color.a.to_bits(),
        ]
    }

    /// Whether two text shadows are bitwise identical in every field (suitable
    /// for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }

    /// Feeds every field's bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.bits().hash(state);
    }
}

/// A CSS `text-shadow` list: `none` (empty) or a sequence of [`TextShadow`]s
/// ordered front-to-back as CSS specifies (the first shadow paints on top of
/// the later ones). Cheap to clone.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TextShadowList(Arc<[TextShadow]>);

// Emptiness is asked as `is_none`, CSS's name for an empty list.
#[allow(clippy::len_without_is_empty)]
impl TextShadowList {
    /// `none`: no text shadows.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Creates a list from an iterator of shadows, ordered front-to-back.
    #[must_use]
    pub fn new(shadows: impl IntoIterator<Item = TextShadow>) -> Self {
        Self(shadows.into_iter().collect())
    }

    /// Appends `shadow` to the back of the list (painted beneath existing
    /// shadows, following CSS order).
    #[must_use]
    pub fn push(self, shadow: TextShadow) -> Self {
        Self(
            self.0
                .iter()
                .copied()
                .chain(std::iter::once(shadow))
                .collect(),
        )
    }

    /// The shadows, ordered front-to-back (first on top).
    #[must_use]
    pub fn shadows(&self) -> &[TextShadow] {
        &self.0
    }

    /// How many shadows are in the list.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the list is `none` (empty).
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether every shadow in the list is invisible (including `none`).
    #[must_use]
    pub fn is_invisible(&self) -> bool {
        self.0.iter().all(TextShadow::is_invisible)
    }

    /// Component-wise maximum ink outset across all shadows in the list, in
    /// logical pixels.
    #[must_use]
    pub fn outset(&self) -> Padding {
        self.0
            .iter()
            .fold(Padding::ZERO, |acc, s| max_padding(acc, s.outset()))
    }

    /// Whether two lists contain bitwise-equal shadows in the same order
    /// ([`TextShadow::exact_eq`]).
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
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.len());
        for shadow in self.0.iter() {
            shadow.hash_exact(state);
        }
    }
}

impl From<TextShadow> for TextShadowList {
    fn from(shadow: TextShadow) -> Self {
        Self::new([shadow])
    }
}

impl<const N: usize> From<[TextShadow; N]> for TextShadowList {
    fn from(shadows: [TextShadow; N]) -> Self {
        Self::new(shadows)
    }
}

impl FromIterator<TextShadow> for TextShadowList {
    fn from_iter<I: IntoIterator<Item = TextShadow>>(iter: I) -> Self {
        Self::new(iter)
    }
}

impl From<TextShadowList> for Anim<TextShadowList> {
    /// A text-shadow list that never moves.
    fn from(list: TextShadowList) -> Self {
        Self::constant(list)
    }
}

impl From<TextShadow> for Anim<TextShadowList> {
    /// A single text shadow that never moves.
    fn from(shadow: TextShadow) -> Self {
        Self::constant(TextShadowList::from(shadow))
    }
}

impl Interpolate for BoxShadow {
    /// Interpolates two box shadows (CSS Backgrounds 3 §7.1): when one is
    /// `inset` and the other is outer, switches discretely at `t = 0.5`;
    /// otherwise blends offset, blur radius (clamping negative overshoot to
    /// `0.0`), spread linearly, and colour in `cx.colors`.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        if self.inset != to.inset {
            return if t < 0.5 { *self } else { *to };
        }
        Self {
            offset: Vector::new(
                sanitise_signed(track::lerp(self.offset.x, to.offset.x, t)),
                sanitise_signed(track::lerp(self.offset.y, to.offset.y, t)),
            ),
            blur_radius: sanitise_non_negative(track::lerp(self.blur_radius, to.blur_radius, t)),
            spread: sanitise_signed(track::lerp(self.spread, to.spread, t)),
            color: sanitise_color(structured::interpolate_color(
                self.color, to.color, t, cx.colors,
            )),
            inset: self.inset,
        }
    }
}

impl Interpolate for BoxShadowList {
    /// CSS / Web Animations shadow-list interpolation: pads the shorter list
    /// with transparent zero shadows matching the opposing shadow's `inset`
    /// flag (so `none <-> inset` fades smoothly), while present shadows with
    /// opposite `inset` flags switch discretely at `t = 0.5`. Exact endpoints
    /// (`t == 0.0`, `t == 1.0`) preserve authored list length.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        let (from, end) = (self.shadows(), to.shadows());
        let len = from.len().max(end.len());
        let shadows: Arc<[BoxShadow]> = (0..len)
            .map(|i| {
                let start = from
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| BoxShadow::ZERO.with_inset(end[i].is_inset()));
                let stop = end
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| BoxShadow::ZERO.with_inset(from[i].is_inset()));
                start.interpolate(&stop, t, cx)
            })
            .collect();
        Self(shadows)
    }
}

impl Interpolate for TextShadow {
    /// Interpolates two text shadows: offset and blur radius (clamping
    /// negative overshoot to `0.0`) linearly, colour in `cx.colors`.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        Self {
            offset: Vector::new(
                sanitise_signed(track::lerp(self.offset.x, to.offset.x, t)),
                sanitise_signed(track::lerp(self.offset.y, to.offset.y, t)),
            ),
            blur_radius: sanitise_non_negative(track::lerp(self.blur_radius, to.blur_radius, t)),
            color: sanitise_color(structured::interpolate_color(
                self.color, to.color, t, cx.colors,
            )),
        }
    }
}

impl Interpolate for TextShadowList {
    /// CSS / Web Animations text-shadow list interpolation: pads the shorter
    /// list with [`TextShadow::ZERO`]. Exact endpoints (`t == 0.0`, `t == 1.0`)
    /// preserve authored list length.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        let (from, end) = (self.shadows(), to.shadows());
        let len = from.len().max(end.len());
        let shadows: Arc<[TextShadow]> = (0..len)
            .map(|i| {
                let start = from.get(i).copied().unwrap_or(TextShadow::ZERO);
                let stop = end.get(i).copied().unwrap_or(TextShadow::ZERO);
                start.interpolate(&stop, t, cx)
            })
            .collect();
        Self(shadows)
    }
}

impl crate::Compose for BoxShadow {
    fn add(&self, underlying: &Self, cx: &InterpolateContext) -> Self {
        self.accumulate(underlying, 1, cx)
    }

    fn accumulate(&self, underlying: &Self, count: u32, _cx: &InterpolateContext) -> Self {
        if count == 0 || self.inset != underlying.inset {
            return *self;
        }
        let n = f64::from(count);
        let add = |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * f64::from(u));
        Self {
            offset: Vector::new(
                sanitise_signed(add(self.offset.x, underlying.offset.x)),
                sanitise_signed(add(self.offset.y, underlying.offset.y)),
            ),
            blur_radius: sanitise_non_negative(add(self.blur_radius, underlying.blur_radius)),
            spread: sanitise_signed(add(self.spread, underlying.spread)),
            color: sanitise_color(crate::compose::add_srgb_color(
                self.color,
                underlying.color,
                count,
            )),
            inset: self.inset,
        }
    }
}

impl crate::Compose for BoxShadowList {
    fn add(&self, underlying: &Self, _cx: &InterpolateContext) -> Self {
        if underlying.is_none() {
            return self.clone();
        }
        if self.is_none() {
            return underlying.clone();
        }
        let shadows: Arc<[BoxShadow]> = underlying
            .shadows()
            .iter()
            .chain(self.shadows())
            .copied()
            .collect();
        Self(shadows)
    }

    fn accumulate(&self, underlying: &Self, count: u32, cx: &InterpolateContext) -> Self {
        if count == 0 {
            return self.clone();
        }
        let (eff, und) = (self.shadows(), underlying.shadows());
        if eff
            .iter()
            .zip(und)
            .any(|(e, u)| e.is_inset() != u.is_inset())
        {
            return self.clone();
        }
        let len = eff.len().max(und.len());
        let shadows: Arc<[BoxShadow]> = (0..len)
            .map(|i| {
                let e = eff
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| BoxShadow::ZERO.with_inset(und[i].is_inset()));
                let u = und
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| BoxShadow::ZERO.with_inset(eff[i].is_inset()));
                e.accumulate(&u, count, cx)
            })
            .collect();
        Self(shadows)
    }
}

impl crate::Compose for TextShadow {
    fn add(&self, underlying: &Self, cx: &InterpolateContext) -> Self {
        self.accumulate(underlying, 1, cx)
    }

    fn accumulate(&self, underlying: &Self, count: u32, _cx: &InterpolateContext) -> Self {
        if count == 0 {
            return *self;
        }
        let n = f64::from(count);
        let add = |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * f64::from(u));
        Self {
            offset: Vector::new(
                sanitise_signed(add(self.offset.x, underlying.offset.x)),
                sanitise_signed(add(self.offset.y, underlying.offset.y)),
            ),
            blur_radius: sanitise_non_negative(add(self.blur_radius, underlying.blur_radius)),
            color: sanitise_color(crate::compose::add_srgb_color(
                self.color,
                underlying.color,
                count,
            )),
        }
    }
}

impl crate::Compose for TextShadowList {
    fn add(&self, underlying: &Self, _cx: &InterpolateContext) -> Self {
        if underlying.is_none() {
            return self.clone();
        }
        if self.is_none() {
            return underlying.clone();
        }
        let shadows: Arc<[TextShadow]> = underlying
            .shadows()
            .iter()
            .chain(self.shadows())
            .copied()
            .collect();
        Self(shadows)
    }

    fn accumulate(&self, underlying: &Self, count: u32, cx: &InterpolateContext) -> Self {
        if count == 0 {
            return self.clone();
        }
        let (eff, und) = (self.shadows(), underlying.shadows());
        let len = eff.len().max(und.len());
        let shadows: Arc<[TextShadow]> = (0..len)
            .map(|i| {
                let e = eff.get(i).copied().unwrap_or(TextShadow::ZERO);
                let u = und.get(i).copied().unwrap_or(TextShadow::ZERO);
                e.accumulate(&u, count, cx)
            })
            .collect();
        Self(shadows)
    }
}

impl Target for BoxShadowList {
    type Output = Self;
    type Options = ColorAnimation;

    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: ColorAnimation,
    ) -> Anim<Self> {
        motion.transition_with(
            key,
            curve,
            self,
            InterpolateContext::DEFAULT.with_colors(options),
        )
    }
}

impl Target for TextShadowList {
    type Output = Self;
    type Options = ColorAnimation;

    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: ColorAnimation,
    ) -> Anim<Self> {
        motion.transition_with(
            key,
            curve,
            self,
            InterpolateContext::DEFAULT.with_colors(options),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::time::Duration;

    use iced_core::{Color, Padding, Vector};

    use super::*;
    use crate::color::{Interpolation, RectangularSpace};
    use crate::testing::FrameClock;
    use crate::{Curve, Keyframe, Keyframes, Motion, Presence, Progress, TimingFunction, key};

    const CX: InterpolateContext = InterpolateContext::DEFAULT;

    fn hash_of_box(list: &BoxShadowList) -> u64 {
        let mut h = DefaultHasher::new();
        list.hash_exact(&mut h);
        h.finish()
    }

    fn hash_of_text(list: &TextShadowList) -> u64 {
        let mut h = DefaultHasher::new();
        list.hash_exact(&mut h);
        h.finish()
    }

    #[test]
    fn sanitisation_prevents_nan_and_negative_blur_and_preserves_idempotency() {
        let dirty = BoxShadow::new(
            Vector::new(f32::NAN, f32::INFINITY),
            Color {
                r: f32::NAN,
                g: -0.5,
                b: 2.5,
                a: f32::NEG_INFINITY,
            },
        )
        .with_blur_radius(-10.0)
        .with_spread(f32::NAN);

        assert_eq!(dirty.offset(), Vector::ZERO);
        assert_eq!(dirty.blur_radius(), 0.0);
        assert_eq!(dirty.sigma(), 0.0);
        assert_eq!(dirty.spread(), 0.0);
        assert_eq!(dirty.color(), Color::from_rgba(0.0, 0.0, 1.0, 0.0));
        assert_eq!(dirty, dirty, "sanitised shadow has reflexive PartialEq");

        let dirty_blur = BoxShadow::new(Vector::new(1.0, 2.0), Color::BLACK)
            .with_blur_radius(f32::NAN)
            .with_spread(f32::NEG_INFINITY);
        assert_eq!(dirty_blur.blur_radius(), 0.0);
        assert_eq!(dirty_blur.spread(), 0.0);
        assert_eq!(dirty_blur, dirty_blur);

        let dirty_text = TextShadow::new(
            Vector::new(f32::NEG_INFINITY, f32::NAN),
            Color {
                r: 1.5,
                g: -1.0,
                b: f32::NAN,
                a: 0.5,
            },
        )
        .with_blur_radius(-3.0);
        assert_eq!(dirty_text.offset(), Vector::ZERO);
        assert_eq!(dirty_text.blur_radius(), 0.0);
        assert_eq!(dirty_text.color(), Color::from_rgba(1.0, 0.0, 0.0, 0.5));
        assert_eq!(dirty_text, dirty_text);

        // Motion idempotency: re-declaring a sanitised target never restarts.
        let m = Motion::new();
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let list = BoxShadowList::from(dirty_blur);
        let a = m.to(k, &curve, list.clone());
        let b = m.to(k, &curve, list);
        assert!(!a.is_animating());
        assert!(!b.is_animating());
    }

    #[test]
    fn outset_and_visibility_rules() {
        // Transparent shadow has zero outset.
        let transparent = BoxShadow::new(Vector::new(10.0, 10.0), Color::TRANSPARENT)
            .with_blur_radius(20.0)
            .with_spread(5.0);
        assert!(transparent.is_invisible());
        assert_eq!(transparent.outset(), Padding::ZERO);

        // Inset shadow has zero outset.
        let inset = BoxShadow::new(Vector::new(10.0, 10.0), Color::BLACK)
            .with_blur_radius(20.0)
            .with_spread(5.0)
            .inset();
        assert!(inset.is_inset());
        assert!(!inset.is_invisible());
        assert_eq!(inset.outset(), Padding::ZERO);

        // Outer shadow directional outset: 3.5 * sigma + spread ± offset.
        // blur_radius = 8 -> sigma = 4 -> 3.5 * 4 = 14; + spread 2 = 16.
        // offset = (10, -20) -> left = max(16 - 10, 0) = 6, right = 26,
        // top = max(16 - (-20), 0) = 36, bottom = max(16 + (-20), 0) = 0.
        let outer = BoxShadow::new(Vector::new(10.0, -20.0), Color::BLACK)
            .with_blur_radius(8.0)
            .with_spread(2.0);
        assert_eq!(
            outer.outset(),
            Padding {
                top: 36.0,
                right: 26.0,
                bottom: 0.0,
                left: 6.0,
            }
        );

        // List takes component-wise max.
        let other = BoxShadow::new(Vector::new(-12.0, 15.0), Color::BLACK).with_blur_radius(4.0);
        // sigma = 2 -> extent = 7: top=0, right=0, bottom=22, left=19.
        let list = BoxShadowList::new([outer, other, inset]);
        assert_eq!(
            list.outset(),
            Padding {
                top: 36.0,
                right: 26.0,
                bottom: 22.0,
                left: 19.0,
            }
        );

        // TextShadow outset and DropShadow conversion (r = 2σ).
        let ts = TextShadow::new(Vector::new(3.0, -4.0), Color::BLACK).with_blur_radius(6.0);
        assert_eq!(ts.sigma(), 3.0);
        // extent = 3.5 * 3 = 10.5
        assert_eq!(
            ts.outset(),
            Padding {
                top: 14.5,
                right: 13.5,
                bottom: 6.5,
                left: 7.5,
            }
        );
        let ds = ts.to_drop_shadow();
        assert_eq!(ds.offset(), Vector::new(3.0, -4.0));
        assert_eq!(ds.blur().to_px(), 3.0);
        assert_eq!(ds.color(), Color::BLACK);
        assert_eq!(TextShadow::ZERO.outset(), Padding::ZERO);
    }

    #[test]
    fn spread_radii_css_backgrounds_3_rules() {
        // 1. Sharp corners (r == 0) stay sharp under positive spread!
        let sharp = spread_radii(100.0, 100.0, [[0.0; 2]; 4], 20.0, false);
        assert_eq!(sharp, [[0.0; 2]; 4]);

        // 2. CSS Backgrounds 3 §7.1.1 worked example: r = 10, spread = 20 ->
        //    ratio = 0.5 -> 10 + 20 * (1 + (-0.5)^3) = 10 + 17.5 = 27.5.
        let small = spread_radii(200.0, 200.0, [[10.0; 2]; 4], 20.0, false);
        for c in small {
            assert!(
                (c[0] - 27.5).abs() < 1e-5 && (c[1] - 27.5).abs() < 1e-5,
                "{c:?}"
            );
        }

        // 3. Large radii (r >= d) grow linearly by d.
        let large = spread_radii(200.0, 200.0, [[30.0, 20.0]; 4], 15.0, false);
        for c in large {
            assert!(
                (c[0] - 45.0).abs() < 1e-5 && (c[1] - 35.0).abs() < 1e-5,
                "{c:?}"
            );
        }

        // 4. Negative outer spread shrinks linearly and clamps at 0.
        let neg = spread_radii(
            200.0,
            200.0,
            [[25.0, 10.0], [5.0, 0.0], [15.0, 15.0], [30.0, 40.0]],
            -15.0,
            false,
        );
        assert_eq!(neg, [[10.0, 0.0], [0.0, 0.0], [0.0, 0.0], [15.0, 25.0]]);

        // 5. Inset shadow inverts the sign of spread:
        //    - positive inset spread shrinks cutout radii (d = -spread);
        //    - negative inset spread expands cutout radii with cubic rule (d = -spread > 0).
        let inset_pos = spread_radii(200.0, 200.0, [[25.0; 2]; 4], 15.0, true);
        assert_eq!(inset_pos, [[10.0; 2]; 4]);
        let inset_neg = spread_radii(200.0, 200.0, [[10.0; 2]; 4], -20.0, true);
        for c in inset_neg {
            assert!(
                (c[0] - 27.5).abs() < 1e-5 && (c[1] - 27.5).abs() < 1e-5,
                "{c:?}"
            );
        }
        // Sharp corner under negative inset spread also stays sharp.
        assert_eq!(
            spread_radii(100.0, 100.0, [[0.0; 2]; 4], -20.0, true),
            [[0.0; 2]; 4]
        );

        // 6. Overlap normalisation on spread box: single 100px corner on 100x100
        //    box with -30px spread -> spread box is 40x40, adjusted 70px clamps to 40px.
        let clamped = spread_radii(
            100.0,
            100.0,
            [[100.0, 100.0], [0.0; 2], [0.0; 2], [0.0; 2]],
            -30.0,
            false,
        );
        assert_eq!(clamped[0], [40.0, 40.0]);

        // 7. Input radii are normalised before spreading: two 80px corners on 100px
        //    side normalise to 50px each, then +10px spread on 120px side -> 60px each.
        let norm_first = spread_radii(
            100.0,
            100.0,
            [[80.0, 80.0], [80.0, 80.0], [80.0, 80.0], [80.0, 80.0]],
            10.0,
            false,
        );
        assert_eq!(norm_first, [[60.0; 2]; 4]);

        // 8. Collapsed spread box yields zero radii.
        let collapsed = spread_radii(100.0, 100.0, [[20.0; 2]; 4], -60.0, false);
        assert_eq!(collapsed, [[0.0; 2]; 4]);

        // Method delegates identically to free function.
        let shadow = BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(20.0);
        assert_eq!(shadow.spread_radii(200.0, 200.0, [[10.0; 2]; 4]), small);
    }

    #[test]
    fn spread_radii_cancellation_free_for_tiny_ratio_and_huge_spread() {
        // When `0 < r << d` (ratio = r / d < f64::EPSILON / 2), the cubic rule
        // `r + d * (1 + (r / d - 1)^3) = r * (4 - ratio * (3 - ratio))` tends
        // to `4 * r = 40.0`, not `r = 10.0`.
        let outer = spread_radii(200.0, 200.0, [[10.0; 2]; 4], 1e19, false);
        for c in outer {
            assert!(
                (c[0] - 40.0).abs() < 1e-4 && (c[1] - 40.0).abs() < 1e-4,
                "expected ~40.0 for r=10, spread=1e19, got {c:?}"
            );
        }

        let inset = spread_radii(200.0, 200.0, [[10.0; 2]; 4], -1e19, true);
        for c in inset {
            assert!(
                (c[0] - 40.0).abs() < 1e-4 && (c[1] - 40.0).abs() < 1e-4,
                "expected ~40.0 for inset r=10, spread=-1e19, got {c:?}"
            );
        }

        // Huge `f32::MAX` spread must stay finite and approach `4 * r`.
        let huge = spread_radii(200.0, 200.0, [[10.0; 2]; 4], f32::MAX, false);
        for c in huge {
            assert!(
                c[0].is_finite()
                    && c[1].is_finite()
                    && (c[0] - 40.0).abs() < 1e-4
                    && (c[1] - 40.0).abs() < 1e-4,
                "expected finite ~40.0 for r=10, spread=f32::MAX, got {c:?}"
            );
        }

        // Extreme dimensions + radii + spread must never yield inf or NaN.
        let extreme = spread_radii(f32::MAX, f32::MAX, [[f32::MAX; 2]; 4], f32::MAX, false);
        for c in extreme {
            assert!(
                c[0].is_finite() && c[1].is_finite() && c[0] >= 0.0 && c[1] >= 0.0,
                "expected finite non-negative radii for extreme inputs, got {c:?}"
            );
        }
    }

    #[test]
    fn exact_eq_and_hash_exact_are_consistent() {
        let a = BoxShadowList::new([
            BoxShadow::new(Vector::new(1.0, 2.0), Color::BLACK).with_blur_radius(4.0),
            BoxShadow::new(Vector::new(0.0, 1.0), Color::WHITE).inset(),
        ]);
        let b = BoxShadowList::new([
            BoxShadow::new(Vector::new(1.0, 2.0), Color::BLACK).with_blur_radius(4.0),
            BoxShadow::new(Vector::new(0.0, 1.0), Color::WHITE).inset(),
        ]);
        let c = BoxShadowList::new([
            BoxShadow::new(Vector::new(1.0, 2.0), Color::BLACK).with_blur_radius(4.0),
            BoxShadow::new(Vector::new(0.0, 1.0), Color::WHITE),
        ]);
        assert!(a.exact_eq(&b));
        assert_eq!(hash_of_box(&a), hash_of_box(&b));
        assert!(!a.exact_eq(&c));

        let ta = TextShadowList::from([TextShadow::new(Vector::new(1.0, 2.0), Color::BLACK)]);
        let tb = TextShadowList::new([TextShadow::new(Vector::new(1.0, 2.0), Color::BLACK)]);
        assert!(ta.exact_eq(&tb));
        assert_eq!(hash_of_text(&ta), hash_of_text(&tb));
    }

    #[test]
    fn list_interpolation_padding_inset_and_negative_blur_clamp() {
        // 1. none <-> inset fades smoothly without discrete snap.
        let inset_shadow =
            BoxShadow::new(Vector::new(4.0, 8.0), Color::from_rgba(0.0, 0.0, 0.0, 0.8))
                .with_blur_radius(10.0)
                .with_spread(4.0)
                .inset();
        let none = BoxShadowList::none();
        let to_inset = BoxShadowList::from(inset_shadow);

        let mid = none.interpolate(&to_inset, 0.5, &CX);
        assert_eq!(mid.len(), 1);
        let s = mid.shadows()[0];
        assert!(s.is_inset(), "padding matches the opposing inset flag");
        assert!((s.offset().x - 2.0).abs() < 1e-5);
        assert!((s.offset().y - 4.0).abs() < 1e-5);
        assert!((s.blur_radius() - 5.0).abs() < 1e-5);
        assert!((s.spread() - 2.0).abs() < 1e-5);
        assert!((s.color().a - 0.4).abs() < 1e-5);

        // Exact endpoints preserve list length (including empty none).
        assert!(none.interpolate(&to_inset, 0.0, &CX).is_none());
        assert_eq!(none.interpolate(&to_inset, 1.0, &CX), to_inset);

        // 2. Opposite-inset present shadows switch discretely at 0.5.
        let outer_shadow =
            BoxShadow::new(Vector::new(2.0, 2.0), Color::BLACK).with_blur_radius(6.0);
        let a = BoxShadowList::from(outer_shadow);
        let b = BoxShadowList::from(inset_shadow);
        assert_eq!(a.interpolate(&b, 0.49, &CX).shadows()[0], outer_shadow);
        assert_eq!(a.interpolate(&b, 0.5, &CX).shadows()[0], inset_shadow);

        // 3. Overshooting below zero clamps blur_radius to 0.0 (spread may go negative).
        let small = BoxShadow::new(Vector::ZERO, Color::BLACK)
            .with_blur_radius(2.0)
            .with_spread(2.0);
        let big = BoxShadow::new(Vector::ZERO, Color::BLACK)
            .with_blur_radius(10.0)
            .with_spread(10.0);
        let under = small.interpolate(&big, -0.5, &CX);
        assert_eq!(
            under.blur_radius(),
            0.0,
            "negative blur overshoot clamps to 0"
        );
        assert!(
            (under.spread() - (-2.0)).abs() < 1e-5,
            "spread extrapolates freely"
        );

        // 4. TextShadowList padding and negative blur clamp.
        let t1 = TextShadow::new(Vector::new(2.0, 4.0), Color::from_rgba(1.0, 0.0, 0.0, 1.0))
            .with_blur_radius(8.0);
        let t_mid = TextShadowList::none().interpolate(&TextShadowList::from(t1), 0.5, &CX);
        assert_eq!(t_mid.len(), 1);
        assert!((t_mid.shadows()[0].blur_radius() - 4.0).abs() < 1e-5);
        assert!((t_mid.shadows()[0].color().a - 0.5).abs() < 1e-5);
        assert_eq!(
            t1.interpolate(&TextShadow::ZERO, 1.5, &CX).blur_radius(),
            0.0
        );
    }

    #[test]
    fn motion_api_full_lifecycle_for_box_and_text_shadows() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));

        let red = BoxShadowList::from(
            BoxShadow::new(Vector::new(0.0, 2.0), Color::from_rgb(1.0, 0.0, 0.0))
                .with_blur_radius(4.0),
        );
        let blue = BoxShadowList::from(
            BoxShadow::new(Vector::new(0.0, 10.0), Color::from_rgb(0.0, 0.0, 1.0))
                .with_blur_radius(20.0),
        );

        // Motion::to
        let k_to = key!();
        let _ = m.to(k_to, &curve, red.clone());
        let h_to = m.to(k_to, &curve, blue.clone());
        assert!(h_to.is_animating());

        // Motion::to_with(ColorAnimation::In(Oklab)) produces a different midpoint
        // colour from default sRGB!
        let k_oklab = key!();
        let oklab = ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Oklab));
        let _ = m.to_with(k_oklab, &curve, red.clone(), oklab);
        let h_oklab = m.to_with(k_oklab, &curve, blue.clone(), oklab);

        // Motion::transition
        let k_trans = key!();
        let _ = m.transition(k_trans, &curve, BoxShadowList::none());
        let h_trans = m.transition(k_trans, &curve, blue.clone());

        // Motion::play / get
        let k_play = key!();
        let _ = m.play(k_play, &curve, red.clone(), blue.clone());
        let h_play = m.get::<BoxShadowList>(k_play).expect("playable key exists");

        // Motion::enter / retire / presence
        let k_life = key!();
        let h_enter = m.enter(k_life, &curve, BoxShadowList::none(), blue.clone());
        assert_eq!(m.presence(k_life), Presence::Entering);

        // Motion::animate (keyframes)
        let k_kf = key!();
        let kf = Keyframes::new([
            Keyframe::new(0.0, red.clone()),
            Keyframe::new(1.0, blue.clone()),
        ]);
        let h_kf = m.animate(k_kf, &curve, kf);

        // TextShadowList via Motion::to_with + play
        let k_text = key!();
        let t_from = TextShadowList::from(TextShadow::new(
            Vector::ZERO,
            Color::from_rgb(1.0, 0.0, 0.0),
        ));
        let t_to = TextShadowList::from(
            TextShadow::new(Vector::new(2.0, 4.0), Color::from_rgb(0.0, 0.0, 1.0))
                .with_blur_radius(6.0),
        );
        let _ = m.to_with(k_text, &curve, t_from, oklab);
        let h_text = m.to_with(k_text, &curve, t_to.clone(), oklab);

        // Advance roughly halfway (~100ms = 6 frames at 60Hz).
        let _ = clock.run(7);
        let mid_srgb = h_to.get().shadows()[0].color();
        let mid_oklab = h_oklab.get().shadows()[0].color();
        assert!(
            (mid_srgb.r - mid_oklab.r).abs() > 0.05 || (mid_srgb.b - mid_oklab.b).abs() > 0.05,
            "Oklab midpoint {mid_oklab:?} should differ from sRGB midpoint {mid_srgb:?}"
        );
        assert!(h_trans.get().shadows()[0].blur_radius() > 0.0);
        assert!(h_play.get().shadows()[0].blur_radius() > 4.0);
        assert!(h_kf.get().shadows()[0].blur_radius() > 4.0);
        assert!(h_text.get().shadows()[0].blur_radius() > 0.0);

        // Settle all.
        let _ = clock.run_until_settled();
        assert_eq!(h_to.get(), blue);
        assert_eq!(h_oklab.get(), blue);
        assert_eq!(h_trans.get(), blue);
        assert_eq!(h_enter.get(), blue);
        assert_eq!(h_text.get(), t_to);
        assert_eq!(m.presence(k_life), Presence::Present);

        // Retire.
        let h_retire = m.retire(k_life, &curve, BoxShadowList::none());
        assert_eq!(m.presence(k_life), Presence::Exiting);
        let _ = clock.run_until_settled();
        assert_eq!(m.presence(k_life), Presence::Gone);
        assert!(h_retire.get().is_none());

        // Anim::driven and Anim::constant.
        let progress = Progress::new(0.5);
        let from_driven = red.clone();
        let to_driven = blue.clone();
        let driven = Anim::driven(&progress, move |t| {
            from_driven.interpolate(&to_driven, t, &CX)
        });
        assert!((driven.get().shadows()[0].blur_radius() - 12.0).abs() < 1e-5);
        progress.set(1.0);
        assert_eq!(driven.get(), blue);

        let constant = Anim::constant(red.clone());
        assert_eq!(constant.get(), red);
        let from_shadow: Anim<BoxShadowList> = BoxShadow::ZERO.into();
        assert_eq!(from_shadow.get().len(), 1);
    }
}
