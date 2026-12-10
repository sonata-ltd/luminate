//! CSS gradients as backend-free arithmetic: CSS Images 3/4 `linear-`,
//! `radial-`, `conic-gradient()` and their `repeating-` forms, with colour
//! stops, transition hints and every CSS Color 4 interpolation space.
//!
//! A [`Gradient`] is the authored value: lengths and percentages kept as
//! [`LengthPercentage`]s, keywords as keywords, missing colour components
//! as missing. [`Gradient::resolve`] turns it, for one gradient box size,
//! into a [`Resolved`] gradient: the geometry and the stop list fixed up
//! (Images 4 §3.5.3) into stop pairs whose colours are ready to
//! interpolate. [`Resolved::sample`] is the exact colour at one point of
//! the line. A renderer bakes a resolved gradient, for the encoding it
//! stores, into a piecewise-linear ramp and box-filters that per pixel:
//! `iced_texture_cache`'s two backends run the same evaluator (its shader,
//! and the shader's Rust port).
//!
//! The semantics are pinned to the CSS drafts named in
//! `docs/design/gradient.md`, with every extension and departure listed
//! there.

pub mod bake;
mod interpolate;
pub mod motion;
pub(crate) mod prefix;
mod resolve;

pub use crate::color::{
    ColorSpace, Component, HueMethod, Interpolation, Invalid, PolarSpace, RectangularSpace,
    StopColor,
};
pub use crate::structured::ColorAnimation;
pub use crate::values::Position;
pub use motion::{GradientAnimation, GradientMix, MixTerm, Snapshot};
pub use resolve::{Encoding, Geometry, Resolved};

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use iced_core::Degrees;

use crate::values::LengthPercentage;

/// The most stops and hints one gradient may hold.
pub const MAX_ITEMS: usize = 65_535;

/// A side of the gradient box, for `to <side>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// `to top`: 0°.
    Top,
    /// `to right`: 90°.
    Right,
    /// `to bottom`: 180°, CSS's default direction.
    Bottom,
    /// `to left`: 270°.
    Left,
}

/// A corner of the gradient box, for `to <corner>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Corner {
    /// `to top left`.
    TopLeft,
    /// `to top right`.
    TopRight,
    /// `to bottom right`.
    BottomRight,
    /// `to bottom left`.
    BottomLeft,
}

/// A linear gradient's direction (CSS Images 3 §3.1.1).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Direction {
    /// An angle: 0° points up, angles turn clockwise.
    Angle(Degrees),
    /// `to <side>`.
    To(Side),
    /// `to <corner>`: perpendicular to the diagonal between the two
    /// neighbouring corners, so a stop at 50% meets them; depends on the
    /// box's aspect.
    ToCorner(Corner),
}

impl From<Degrees> for Direction {
    fn from(angle: Degrees) -> Self {
        Self::Angle(angle)
    }
}

impl From<Side> for Direction {
    fn from(side: Side) -> Self {
        Self::To(side)
    }
}

impl From<Corner> for Direction {
    fn from(corner: Corner) -> Self {
        Self::ToCorner(corner)
    }
}

/// A radial size keyword (CSS `<radial-extent>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Extent {
    /// Meets the closest side (of each axis, for an ellipse).
    ClosestSide,
    /// Passes through the closest corner; an ellipse keeps the
    /// closest-side aspect.
    ClosestCorner,
    /// Meets the farthest side.
    FarthestSide,
    /// Passes through the farthest corner (CSS's default size); an ellipse
    /// keeps the farthest-side aspect.
    FarthestCorner,
}

/// A circle's size.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CircleSize {
    /// A keyword.
    Extent(Extent),
    /// An explicit radius; a percentage is of the box's scaled diagonal,
    /// `sqrt(width² + height²) / sqrt(2)` (CSS Images 4 §3.2.2).
    Radius(LengthPercentage),
}

/// An ellipse's size.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum EllipseSize {
    /// One keyword for both axes.
    Extent(Extent),
    /// A keyword per axis (CSS Images 4 `<radial-extent>{2}`): horizontal,
    /// then vertical. A corner keyword on one axis is √2 times that axis's
    /// matching side distance (Luminate's reading;
    /// the CSS text leaves it undefined).
    Extents(Extent, Extent),
    /// Explicit radii; percentages of the box's width and height.
    Radii(LengthPercentage, LengthPercentage),
}

/// A radial gradient's ending shape and centre.
#[derive(Debug, Clone, PartialEq)]
pub struct RadialShape {
    ending: Ending,
    center: Position,
}

/// A radial gradient's ending shape.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Ending {
    /// `circle`.
    Circle(CircleSize),
    /// `ellipse`.
    Ellipse(EllipseSize),
}

impl RadialShape {
    /// A circle, centred.
    #[must_use]
    pub fn circle(size: CircleSize) -> Self {
        Self {
            ending: Ending::Circle(size),
            center: Position::center(),
        }
    }

    /// An ellipse, centred.
    #[must_use]
    pub fn ellipse(size: EllipseSize) -> Self {
        Self {
            ending: Ending::Ellipse(size),
            center: Position::center(),
        }
    }

    /// The same shape at `center`.
    #[must_use]
    pub fn with_center(mut self, center: Position) -> Self {
        self.center = center;
        self
    }

    /// Its centre.
    #[must_use]
    pub fn center(&self) -> &Position {
        &self.center
    }

    /// Its ending shape.
    #[must_use]
    pub fn ending(&self) -> &Ending {
        &self.ending
    }
}

impl Default for RadialShape {
    /// CSS's default: `ellipse farthest-corner at center`.
    fn default() -> Self {
        Self::ellipse(EllipseSize::Extent(Extent::FarthestCorner))
    }
}

/// What kind of gradient, and its geometry.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Shape {
    /// `linear-gradient()`.
    Linear(Direction),
    /// `radial-gradient()`.
    Radial(RadialShape),
    /// `conic-gradient(from <angle> at <position>)`.
    Conic {
        /// The rotation of the whole gradient, clockwise from up.
        from: Degrees,
        /// Its centre.
        center: Position,
    },
}

/// The unit of a [`LineOffset`]'s absolute part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) enum Unit {
    /// Pixels: a linear or radial gradient's line.
    Px,
    /// Degrees: a conic gradient's line.
    Deg,
    /// Whatever the gradient's line measures (a percentage, or a value
    /// given as a bare [`LengthPercentage`]).
    #[default]
    Line,
}

/// A position on the gradient line: an absolute part (pixels along a
/// linear or radial line, degrees along a conic one) plus a percentage of
/// the line's length.
///
/// [`px`](Self::px) and [`deg`](Self::deg) say which unit they mean: one
/// used on the other kind of line is a programming error (a debug
/// assertion; in a release build it is read in the line's own unit, with
/// an error logged).
#[derive(Debug, Clone, Default)]
pub struct LineOffset {
    pub(crate) length: LengthPercentage,
    pub(crate) unit: Unit,
}

impl PartialEq for LineOffset {
    /// The same position: the unit says only how it was written.
    fn eq(&self, other: &Self) -> bool {
        self.length == other.length
    }
}

impl LineOffset {
    const fn with(length: LengthPercentage, unit: Unit) -> Self {
        Self { length, unit }
    }

    /// A percentage of the line: `0.5` is `50%`.
    #[must_use]
    pub const fn fraction(fraction: f32) -> Self {
        Self::with(LengthPercentage::fraction(fraction), Unit::Line)
    }

    /// A percentage of the gradient line: `50.0` is `50%`.
    #[must_use]
    pub const fn percent(percent: f32) -> Self {
        Self::with(LengthPercentage::fraction(percent / 100.0), Unit::Line)
    }

    /// Pixels along a linear or radial gradient line.
    #[must_use]
    pub const fn px(px: f32) -> Self {
        Self::with(LengthPercentage::px(px), Unit::Px)
    }

    /// Degrees along a conic gradient line.
    #[must_use]
    pub const fn deg(degrees: f32) -> Self {
        Self::with(LengthPercentage::px(degrees), Unit::Deg)
    }

    /// The position as a length-percentage of the line.
    #[must_use]
    pub fn length(&self) -> &LengthPercentage {
        &self.length
    }
}

impl From<LengthPercentage> for LineOffset {
    /// In the line's own unit.
    fn from(value: LengthPercentage) -> Self {
        Self::with(value, Unit::Line)
    }
}

impl From<crate::values::Offset> for LineOffset {
    /// In the line's own unit.
    fn from(value: crate::values::Offset) -> Self {
        Self::with(value.into(), Unit::Line)
    }
}

/// A bare number: pixels along a linear or radial line, degrees along a
/// conic one (the line's own unit, unchecked).
impl From<f32> for LineOffset {
    fn from(amount: f32) -> Self {
        Self::with(LengthPercentage::px(amount), Unit::Line)
    }
}

impl From<Degrees> for LineOffset {
    /// An angle on a conic line.
    fn from(angle: Degrees) -> Self {
        Self::deg(angle.0)
    }
}

/// One entry of a colour stop list.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Item {
    /// A colour stop; `at` is `None` when the position is omitted.
    Stop {
        /// Its colour.
        color: StopColor,
        /// Its position.
        at: Option<LineOffset>,
    },
    /// A transition hint: where the halfway colour between the stops either
    /// side lies.
    Hint(LineOffset),
}

/// A CSS gradient: its shape, its colour stop list, its interpolation
/// method and whether it repeats. See the [module](self).
///
/// ```
/// use iced_animate::gradient::{Gradient, Side, LineOffset};
/// use iced_core::{Color, Size};
///
/// // linear-gradient(to right, red, 25%, blue)
/// let gradient = Gradient::linear(Side::Right)
///     .stop(Color::from_rgb(1.0, 0.0, 0.0))
///     .hint(LineOffset::fraction(0.25))
///     .stop(Color::from_rgb(0.0, 0.0, 1.0));
/// let resolved = gradient.resolve(Size::new(200.0, 100.0)).unwrap();
/// assert_eq!(resolved.line_length(), 200.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Gradient {
    shape: Shape,
    // Clones share the list. A unique builder keeps its spare capacity across appends.
    items: Arc<Vec<Item>>,
    interpolation: Interpolation,
    repeating: bool,
}

impl Gradient {
    fn with_shape(shape: Shape) -> Self {
        Self {
            shape,
            items: Arc::default(),
            interpolation: Interpolation::Default,
            repeating: false,
        }
    }

    /// `linear-gradient(<direction>, …)`.
    #[must_use]
    pub fn linear(direction: impl Into<Direction>) -> Self {
        Self::with_shape(Shape::Linear(direction.into()))
    }

    /// `radial-gradient(<shape> at <position>, …)`.
    #[must_use]
    pub fn radial(shape: RadialShape) -> Self {
        Self::with_shape(Shape::Radial(shape))
    }

    /// `conic-gradient(from <from> at <center>, …)`.
    #[must_use]
    pub fn conic(from: Degrees, center: Position) -> Self {
        Self::with_shape(Shape::Conic { from, center })
    }

    fn push(mut self, item: Item) -> Self {
        Arc::make_mut(&mut self.items).push(item);
        self
    }

    /// Appends a colour stop whose position is omitted.
    #[must_use]
    pub fn stop(self, color: impl Into<StopColor>) -> Self {
        self.push(Item::Stop {
            color: color.into(),
            at: None,
        })
    }

    /// Appends a colour stop at `at`.
    #[must_use]
    pub fn stop_at(self, color: impl Into<StopColor>, at: impl Into<LineOffset>) -> Self {
        let at = at.into();
        self.check_unit(&at);
        self.push(Item::Stop {
            color: color.into(),
            at: Some(at),
        })
    }

    /// Appends a two-position colour stop: two stops of one colour.
    #[must_use]
    pub fn stop_between(
        self,
        color: impl Into<StopColor>,
        from: impl Into<LineOffset>,
        to: impl Into<LineOffset>,
    ) -> Self {
        let color = color.into();
        self.stop_at(color, from).stop_at(color, to)
    }

    /// Appends a transition hint at `at`.
    ///
    /// A hint must follow a colour stop (and a stop must follow it before
    /// the list ends): CSS rejects any other place as a syntax error. Here
    /// a hint after no stop or after another hint is a programming error
    /// (a debug assertion); in a release build, like a trailing hint, it
    /// is ignored with a warning.
    #[must_use]
    pub fn hint(self, at: impl Into<LineOffset>) -> Self {
        let at = at.into();
        self.check_unit(&at);
        debug_assert!(
            matches!(self.items.last(), Some(Item::Stop { .. })),
            "a gradient hint must follow a colour stop"
        );
        self.push(Item::Hint(at))
    }

    /// The same gradient with its items replaced.
    #[must_use]
    pub fn with_items(mut self, items: impl IntoIterator<Item = Item>) -> Self {
        self.items = Arc::new(items.into_iter().collect());
        self
    }

    /// The same gradient, interpolating colours by `method`.
    #[must_use]
    pub fn with_interpolation(mut self, method: Interpolation) -> Self {
        self.interpolation = method;
        self
    }

    /// The same gradient, repeating (`repeating-*-gradient()`) or not.
    #[must_use]
    pub fn with_repeating(mut self, repeating: bool) -> Self {
        self.repeating = repeating;
        self
    }

    /// Its shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Its stops and hints, as authored.
    #[must_use]
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// Its interpolation method, as authored.
    #[must_use]
    pub fn interpolation(&self) -> Interpolation {
        self.interpolation
    }

    /// Whether it repeats.
    #[must_use]
    pub fn repeating(&self) -> bool {
        self.repeating
    }

    /// The interpolation space and hue method actually used: the authored
    /// method, or CSS's default (sRGB when every stop is legacy, Oklab
    /// otherwise).
    #[must_use]
    pub fn used_interpolation(&self) -> (ColorSpace, HueMethod) {
        match self.interpolation {
            Interpolation::Rectangular(space) => (space.into(), HueMethod::Shorter),
            Interpolation::Polar(space, method) => (space.into(), method),
            Interpolation::Default => {
                let legacy = self.items.iter().all(|item| match item {
                    Item::Stop { color, .. } => color.is_legacy(),
                    Item::Hint(_) => true,
                });
                if legacy {
                    (ColorSpace::Srgb, HueMethod::Shorter)
                } else {
                    (ColorSpace::Oklab, HueMethod::Shorter)
                }
            }
        }
    }

    /// Resolves the gradient for a gradient box of `size`. The result does
    /// not depend on how a renderer stores colour: each renderer bakes it
    /// for its own [`Encoding`].
    ///
    /// # Errors
    /// [`Invalid`] for a non-finite or negative length, no stops, or more
    /// than [`MAX_ITEMS`] items.
    pub fn resolve(&self, size: iced_core::Size) -> Result<Resolved, Invalid> {
        resolve::resolve(self, size)
    }

    /// Whether `at`'s unit suits this gradient's line: a misuse is a
    /// programming error.
    fn check_unit(&self, at: &LineOffset) {
        let conic = matches!(self.shape, Shape::Conic { .. });
        let wrong = match at.unit {
            Unit::Px => conic,
            Unit::Deg => !conic,
            Unit::Line => false,
        };
        if wrong && at.length.resolve_wide(0.0) != 0.0 {
            debug_assert!(
                false,
                "a {:?} offset on a {} gradient's line",
                at.unit,
                if conic { "conic" } else { "linear or radial" },
            );
            log::error!(
                "a {:?} offset on a {} gradient's line is read in the line's unit",
                at.unit,
                if conic { "conic" } else { "linear or radial" },
            );
        }
    }

    /// Whether two gradients are structurally and bitwise identical (suitable
    /// for cache keys; `0.0` and `-0.0` differ).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.repeating == other.repeating
            && self.interpolation == other.interpolation
            && self.shape.exact_eq(&other.shape)
            && (Arc::ptr_eq(&self.items, &other.items)
                || (self.items.len() == other.items.len()
                    && self
                        .items
                        .iter()
                        .zip(other.items.iter())
                        .all(|(a, b)| a.exact_eq(b))))
    }

    /// Feeds every part of this gradient to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.shape.hash_exact(state);
        self.items.len().hash(state);
        for item in self.items.iter() {
            item.hash_exact(state);
        }
        self.interpolation.hash(state);
        self.repeating.hash(state);
    }
}

impl Direction {
    fn exact_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Angle(a), Self::Angle(b)) => a.0.to_bits() == b.0.to_bits(),
            (Self::To(a), Self::To(b)) => a == b,
            (Self::ToCorner(a), Self::ToCorner(b)) => a == b,
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(self, state: &mut H) {
        match self {
            Self::Angle(angle) => {
                0_u8.hash(state);
                angle.0.to_bits().hash(state);
            }
            Self::To(side) => {
                1_u8.hash(state);
                side.hash(state);
            }
            Self::ToCorner(corner) => {
                2_u8.hash(state);
                corner.hash(state);
            }
        }
    }
}

impl CircleSize {
    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Extent(a), Self::Extent(b)) => a == b,
            (Self::Radius(a), Self::Radius(b)) => a.exact_eq(b),
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Extent(extent) => {
                0_u8.hash(state);
                extent.hash(state);
            }
            Self::Radius(radius) => {
                1_u8.hash(state);
                radius.hash_exact(state);
            }
        }
    }
}

impl EllipseSize {
    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Extent(a), Self::Extent(b)) => a == b,
            (Self::Extents(ax, ay), Self::Extents(bx, by)) => ax == bx && ay == by,
            (Self::Radii(ax, ay), Self::Radii(bx, by)) => ax.exact_eq(bx) && ay.exact_eq(by),
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Extent(extent) => {
                0_u8.hash(state);
                extent.hash(state);
            }
            Self::Extents(rx, ry) => {
                1_u8.hash(state);
                rx.hash(state);
                ry.hash(state);
            }
            Self::Radii(rx, ry) => {
                2_u8.hash(state);
                rx.hash_exact(state);
                ry.hash_exact(state);
            }
        }
    }
}

impl Ending {
    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Circle(a), Self::Circle(b)) => a.exact_eq(b),
            (Self::Ellipse(a), Self::Ellipse(b)) => a.exact_eq(b),
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Circle(size) => {
                0_u8.hash(state);
                size.hash_exact(state);
            }
            Self::Ellipse(size) => {
                1_u8.hash(state);
                size.hash_exact(state);
            }
        }
    }
}

impl RadialShape {
    fn exact_eq(&self, other: &Self) -> bool {
        self.ending.exact_eq(&other.ending) && self.center.exact_eq(&other.center)
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.ending.hash_exact(state);
        self.center.hash_exact(state);
    }
}

impl Shape {
    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Linear(a), Self::Linear(b)) => a.exact_eq(*b),
            (Self::Radial(a), Self::Radial(b)) => a.exact_eq(b),
            (
                Self::Conic {
                    from: fa,
                    center: ca,
                },
                Self::Conic {
                    from: fb,
                    center: cb,
                },
            ) => fa.0.to_bits() == fb.0.to_bits() && ca.exact_eq(cb),
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Linear(direction) => {
                0_u8.hash(state);
                direction.hash_exact(state);
            }
            Self::Radial(radial) => {
                1_u8.hash(state);
                radial.hash_exact(state);
            }
            Self::Conic { from, center } => {
                2_u8.hash(state);
                from.0.to_bits().hash(state);
                center.hash_exact(state);
            }
        }
    }
}

impl LineOffset {
    fn exact_eq(&self, other: &Self) -> bool {
        self.length.exact_eq(&other.length)
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.length.hash_exact(state);
    }
}

impl Item {
    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Stop { color: ca, at: ata }, Self::Stop { color: cb, at: atb }) => {
                ca.exact_eq(cb)
                    && match (ata, atb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => a.exact_eq(b),
                        _ => false,
                    }
            }
            (Self::Hint(a), Self::Hint(b)) => a.exact_eq(b),
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Stop { color, at } => {
                0_u8.hash(state);
                color.hash_exact(state);
                match at {
                    None => 0_u8.hash(state),
                    Some(offset) => {
                        1_u8.hash(state);
                        offset.hash_exact(state);
                    }
                }
            }
            Self::Hint(offset) => {
                1_u8.hash(state);
                offset.hash_exact(state);
            }
        }
    }
}

#[cfg(test)]
mod tests;

impl From<Gradient> for crate::Anim<Gradient> {
    /// A gradient that never moves.
    fn from(gradient: Gradient) -> Self {
        Self::constant(gradient)
    }
}
