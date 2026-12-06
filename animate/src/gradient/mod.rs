//! CSS gradients as backend-free arithmetic: CSS Images 3/4 `linear-`,
//! `radial-`, `conic-gradient()` and their `repeating-` forms, with colour
//! stops, transition hints and every CSS Color 4 interpolation space.
//!
//! A [`Gradient`] is the authored value: lengths and percentages kept as
//! [`LengthPercentage`]s, keywords as keywords, missing colour components
//! as missing. [`Gradient::resolve`] turns it, for one gradient box size,
//! into a [`Resolved`] gradient: the geometry, the stop list fixed up
//! (Images 4 §3.5.3) and cut into segments whose colours are ready to
//! interpolate, and the integrals the footprint filter needs.
//! [`Resolved::pixel`] is the colour of one destination pixel: the gradient
//! box-filtered over the pixel's footprint, premultiplied, in the storage
//! encoding. Both of `iced_texture_cache`'s backends draw through it — the
//! CPU directly, the GPU through a shader that mirrors it.
//!
//! The semantics are pinned to the CSS drafts named in
//! `docs/design/gradient.md`, with every extension and departure listed
//! there.

mod bake;
mod field;
mod filter;
mod jump;
pub mod motion;
pub(crate) mod prefix;
mod resolve;

pub use crate::color::{
    ColorSpace, Component, HueMethod, Interpolation, Invalid, PolarSpace, RectangularSpace,
    StopColor,
};
pub use crate::structured::{ColorAnimation, Discrete};
#[doc(hidden)]
pub use bake::{BakedGeometry, BakedRamp, BakedSegment};
pub use field::Field;
pub use motion::{GradientAnimation, GradientMix, MixTerm, Snapshot};
pub use resolve::{Encoding, Resolved};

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
pub enum CircleSize {
    /// A keyword.
    Extent(Extent),
    /// An explicit radius; a percentage is of the box's scaled diagonal,
    /// `sqrt(width² + height²) / sqrt(2)` (CSS Images 4 §3.2.2).
    Radius(LengthPercentage),
}

/// An ellipse's size.
#[derive(Debug, Clone, PartialEq)]
pub enum EllipseSize {
    /// One keyword for both axes.
    Extent(Extent),
    /// A keyword per axis (CSS Images 4 `<radial-extent>{2}`): horizontal,
    /// then vertical. A corner keyword on one axis is √2 times that axis's
    /// matching side distance (Luminate's reading, D9 in the design note;
    /// the CSS text leaves it undefined).
    Extents(Extent, Extent),
    /// Explicit radii; percentages of the box's width and height.
    Radii(LengthPercentage, LengthPercentage),
}

/// A point in the gradient box: offsets from its top-left corner,
/// percentages of its width and height.
#[derive(Debug, Clone, PartialEq)]
pub struct Position {
    /// From the left edge.
    pub x: LengthPercentage,
    /// From the top edge.
    pub y: LengthPercentage,
}

impl Position {
    /// The centre: `50% 50%`.
    #[must_use]
    pub fn center() -> Self {
        Self {
            x: LengthPercentage::fraction(0.5),
            y: LengthPercentage::fraction(0.5),
        }
    }

    /// `x` from the left, `y` from the top.
    #[must_use]
    pub fn new(x: impl Into<LengthPercentage>, y: impl Into<LengthPercentage>) -> Self {
        Self {
            x: x.into(),
            y: y.into(),
        }
    }
}

impl Default for Position {
    fn default() -> Self {
        Self::center()
    }
}

/// A radial gradient's ending shape and centre.
#[derive(Debug, Clone, PartialEq)]
pub struct RadialShape {
    ending: Ending,
    center: Position,
}

/// A radial gradient's ending shape.
#[derive(Debug, Clone, PartialEq)]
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

/// A position on the gradient line: pixels (degrees, on a conic
/// gradient's) plus a percentage of the line's length.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LineOffset(pub LengthPercentage);

impl LineOffset {
    /// A percentage of the line: `0.5` is `50%`.
    #[must_use]
    pub const fn fraction(fraction: f32) -> Self {
        Self(LengthPercentage::fraction(fraction))
    }

    /// Pixels along a linear or radial line; degrees along a conic one.
    #[must_use]
    pub const fn amount(amount: f32) -> Self {
        Self(LengthPercentage::px(amount))
    }

    /// Pixels along a linear or radial gradient line.
    #[must_use]
    pub const fn px(px: f32) -> Self {
        Self(LengthPercentage::px(px))
    }

    /// A percentage of the gradient line: `50.0` is `50%`.
    #[must_use]
    pub const fn percent(percent: f32) -> Self {
        Self(LengthPercentage::fraction(percent / 100.0))
    }

    /// Degrees along a conic gradient line.
    #[must_use]
    pub const fn deg(degrees: f32) -> Self {
        Self(LengthPercentage::px(degrees))
    }
}

impl From<LengthPercentage> for LineOffset {
    fn from(value: LengthPercentage) -> Self {
        Self(value)
    }
}

impl From<crate::values::Offset> for LineOffset {
    fn from(value: crate::values::Offset) -> Self {
        Self(value.into())
    }
}

impl From<f32> for LineOffset {
    /// Pixels (degrees on a conic line).
    fn from(amount: f32) -> Self {
        Self::amount(amount)
    }
}

impl From<Degrees> for LineOffset {
    /// An angle on a conic line.
    fn from(angle: Degrees) -> Self {
        Self::amount(angle.0)
    }
}

/// One entry of a colour stop list.
#[derive(Debug, Clone, PartialEq)]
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
        self.push(Item::Stop {
            color: color.into(),
            at: Some(at.into()),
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
    #[must_use]
    pub fn hint(self, at: impl Into<LineOffset>) -> Self {
        self.push(Item::Hint(at.into()))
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

    /// Resolves the gradient for a gradient box of `size`, stored in the
    /// default encoding ([`Encoding::Linear`], matching `wgpu`).
    ///
    /// For backend-independent drawing, pass the renderer's expected encoding
    /// to [`resolve_for`](Self::resolve_for).
    ///
    /// # Errors
    /// [`Invalid`] for a non-finite or negative length, no stops, or more
    /// than [`MAX_ITEMS`] items.
    pub fn resolve(&self, size: iced_core::Size) -> Result<Resolved, Invalid> {
        self.resolve_for(size, Encoding::Linear)
    }

    /// [`resolve`](Self::resolve) for a target storing `encoding`.
    ///
    /// # Errors
    /// As [`resolve`](Self::resolve).
    pub fn resolve_for(
        &self,
        size: iced_core::Size,
        encoding: Encoding,
    ) -> Result<Resolved, Invalid> {
        resolve::resolve(self, size, encoding)
    }
}

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod tests;

impl From<Gradient> for crate::Anim<Gradient> {
    /// A gradient that never moves.
    fn from(gradient: Gradient) -> Self {
        Self::constant(gradient)
    }
}
