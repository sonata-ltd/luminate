//! CSS `clip-path` basic shapes and SVG paths (CSS Masking 1 §5, CSS Shapes 1
//! §2.2 & §6): [`ClipPath`], [`ClipShape`], [`Inset`], [`ShapeRadius`],
//! [`FillRule`], and [`ResolvedClipPath`].
//!
//! A [`ClipPath`] keeps percentages symbolic until resolved against a
//! reference box size via [`ClipPath::resolve`], producing a
//! [`ResolvedClipPath`] that supports exact point-in-shape hit testing
//! ([`ResolvedClipPath::contains`]), bounding-box culling
//! ([`ResolvedClipPath::intersects_rect`]), and zero-dependency analytic
//! anti-aliased alpha rasterisation ([`ResolvedClipPath::rasterise_alpha`],
//! [`ResolvedClipPath::coverage_at`]).

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use iced_core::{Point, Rectangle, Size};

use crate::engine::Target;
use crate::geometry::{Corners, normalise_radii_f64};
use crate::key::MotionKey;
#[cfg(feature = "svg-path")]
use crate::path::PathError;
use crate::path::{Cubic, PathData, Subpath};
use crate::track::Curve;
use crate::values::{Length, LengthPercentage, Offset, Position};
use crate::{Anim, Interpolate, InterpolateContext, Motion};

use super::raster;

/// Winding fill rule for polygonal and vector-path clip shapes (SVG 2, CSS
/// Masking 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FillRule {
    /// Non-zero winding rule (CSS default): points with non-zero signed
    /// winding are inside.
    #[default]
    NonZero,
    /// Even-odd (alternating) rule: points with odd winding parity are inside.
    EvenOdd,
}

/// A radius specification for [`ClipShape::Circle`] and [`ClipShape::Ellipse`]
/// (CSS Shapes 1 `<shape-radius>`).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum ShapeRadius {
    /// Distance from the shape's centre to the closest side of the reference
    /// box (CSS default).
    #[default]
    ClosestSide,
    /// Distance from the shape's centre to the farthest side of the reference
    /// box.
    FarthestSide,
    /// An explicit length or percentage.
    ///
    /// For [`ClipShape::Circle`], percentages resolve against the scaled
    /// diagonal `sqrt(width² + height²) / sqrt(2)`. For
    /// [`ClipShape::Ellipse`], horizontal percentages resolve against width
    /// and vertical percentages against height.
    Length(LengthPercentage),
}

impl ShapeRadius {
    /// An explicit radius in logical pixels.
    #[must_use]
    pub const fn px(px: f32) -> Self {
        Self::Length(LengthPercentage::px(px))
    }

    /// An explicit percentage radius (`0.5` is `50%`).
    #[must_use]
    pub const fn fraction(fraction: f32) -> Self {
        Self::Length(LengthPercentage::fraction(fraction))
    }

    /// Whether two radii are structurally and bitwise identical (suitable for
    /// cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ClosestSide, Self::ClosestSide) | (Self::FarthestSide, Self::FarthestSide) => {
                true
            }
            (Self::Length(a), Self::Length(b)) => a.exact_eq(b),
            _ => false,
        }
    }

    /// Feeds this radius to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::ClosestSide => 0_u8.hash(state),
            Self::FarthestSide => 1_u8.hash(state),
            Self::Length(lp) => {
                2_u8.hash(state);
                lp.hash_exact(state);
            }
        }
    }

    /// Blends two radii when both are [`Length`](Self::Length) or the same
    /// keyword; returns `None` when interpolation must be discrete.
    fn try_interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Option<Self> {
        match (self, to) {
            (Self::ClosestSide, Self::ClosestSide) => Some(Self::ClosestSide),
            (Self::FarthestSide, Self::FarthestSide) => Some(Self::FarthestSide),
            (Self::Length(a), Self::Length(b)) => Some(Self::Length(a.interpolate(b, t, cx))),
            _ => None,
        }
    }
}

impl From<LengthPercentage> for ShapeRadius {
    fn from(value: LengthPercentage) -> Self {
        Self::Length(value)
    }
}

impl From<Length> for ShapeRadius {
    fn from(value: Length) -> Self {
        Self::Length(value.into())
    }
}

impl From<Offset> for ShapeRadius {
    fn from(value: Offset) -> Self {
        Self::Length(value.into())
    }
}

impl From<f32> for ShapeRadius {
    /// Logical pixels.
    fn from(px: f32) -> Self {
        Self::px(px)
    }
}

/// CSS `inset(top right bottom left round radii)` (CSS Shapes 1 §2.2): an
/// axis-aligned rectangle inset from the reference box's edges, with optional
/// elliptical corner radii `[rx, ry]` per corner (top-left, top-right,
/// bottom-right, bottom-left).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Inset {
    top: LengthPercentage,
    right: LengthPercentage,
    bottom: LengthPercentage,
    left: LengthPercentage,
    radii: [[LengthPercentage; 2]; 4],
}

impl Inset {
    /// An inset rectangle with edge offsets `top`, `right`, `bottom`, `left`
    /// and square corners.
    #[must_use]
    pub fn new(
        top: impl Into<LengthPercentage>,
        right: impl Into<LengthPercentage>,
        bottom: impl Into<LengthPercentage>,
        left: impl Into<LengthPercentage>,
    ) -> Self {
        Self {
            top: top.into(),
            right: right.into(),
            bottom: bottom.into(),
            left: left.into(),
            radii: std::array::from_fn(|_| [LengthPercentage::ZERO, LengthPercentage::ZERO]),
        }
    }

    /// A uniform inset on all four sides with square corners.
    #[must_use]
    pub fn uniform(inset: impl Into<LengthPercentage>) -> Self {
        let inset = inset.into();
        Self {
            top: inset.clone(),
            right: inset.clone(),
            bottom: inset.clone(),
            left: inset,
            radii: std::array::from_fn(|_| [LengthPercentage::ZERO, LengthPercentage::ZERO]),
        }
    }

    /// Sets all four corners to a circular radius `radius`.
    #[must_use]
    pub fn with_radius(mut self, radius: impl Into<LengthPercentage>) -> Self {
        let r = radius.into();
        self.radii = std::array::from_fn(|_| [r.clone(), r.clone()]);
        self
    }

    /// Sets the four corners from logical-pixel [`Corners`].
    #[must_use]
    pub fn with_corners(mut self, corners: Corners) -> Self {
        self.radii = corners
            .radii()
            .map(|[rx, ry]| [LengthPercentage::px(rx), LengthPercentage::px(ry)]);
        self
    }

    /// Sets explicit per-corner elliptical radii `[rx, ry]` in top-left,
    /// top-right, bottom-right, bottom-left order.
    #[must_use]
    pub fn with_radii(mut self, radii: [[LengthPercentage; 2]; 4]) -> Self {
        self.radii = radii;
        self
    }

    /// The top edge inset.
    #[must_use]
    pub fn top(&self) -> &LengthPercentage {
        &self.top
    }

    /// The right edge inset.
    #[must_use]
    pub fn right(&self) -> &LengthPercentage {
        &self.right
    }

    /// The bottom edge inset.
    #[must_use]
    pub fn bottom(&self) -> &LengthPercentage {
        &self.bottom
    }

    /// The left edge inset.
    #[must_use]
    pub fn left(&self) -> &LengthPercentage {
        &self.left
    }

    /// The per-corner elliptical radii `[rx, ry]` in top-left, top-right,
    /// bottom-right, bottom-left order.
    #[must_use]
    pub fn radii(&self) -> &[[LengthPercentage; 2]; 4] {
        &self.radii
    }

    /// Whether two insets are structurally and bitwise identical (suitable for
    /// cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.top.exact_eq(&other.top)
            && self.right.exact_eq(&other.right)
            && self.bottom.exact_eq(&other.bottom)
            && self.left.exact_eq(&other.left)
            && self
                .radii
                .iter()
                .zip(&other.radii)
                .all(|([ax, ay], [bx, by])| ax.exact_eq(bx) && ay.exact_eq(by))
    }

    /// Feeds every edge and corner radius to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.top.hash_exact(state);
        self.right.hash_exact(state);
        self.bottom.hash_exact(state);
        self.left.hash_exact(state);
        for [rx, ry] in &self.radii {
            rx.hash_exact(state);
            ry.hash_exact(state);
        }
    }

    fn interpolate_inset(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        Self {
            top: self.top.interpolate(&to.top, t, cx),
            right: self.right.interpolate(&to.right, t, cx),
            bottom: self.bottom.interpolate(&to.bottom, t, cx),
            left: self.left.interpolate(&to.left, t, cx),
            radii: std::array::from_fn(|i| {
                [
                    self.radii[i][0].interpolate(&to.radii[i][0], t, cx),
                    self.radii[i][1].interpolate(&to.radii[i][1], t, cx),
                ]
            }),
        }
    }
}

/// A CSS `<basic-shape>` for [`ClipPath`] (CSS Shapes 1 §2.2, CSS Masking 1
/// §5).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ClipShape {
    /// `inset(…)`: an inset rectangle with optional rounded corners.
    Inset(Inset),
    /// `circle(<shape-radius> at <position>)`.
    Circle {
        /// The circle's radius.
        radius: ShapeRadius,
        /// The circle's centre relative to the reference box.
        center: Position,
    },
    /// `ellipse(<shape-radius> <shape-radius> at <position>)`.
    Ellipse {
        /// Horizontal radius.
        rx: ShapeRadius,
        /// Vertical radius.
        ry: ShapeRadius,
        /// The ellipse's centre relative to the reference box.
        center: Position,
    },
    /// `polygon(<fill-rule>, <length-percentage> <length-percentage>, …)`.
    Polygon {
        /// Winding fill rule.
        fill_rule: FillRule,
        /// Vertices as `(x, y)` pairs relative to the reference box.
        points: Arc<[(LengthPercentage, LengthPercentage)]>,
    },
    /// `path(<fill-rule>, "<svg-path>")`: an arbitrary cubic Bézier vector
    /// path in reference-box logical pixels.
    Path {
        /// Winding fill rule.
        fill_rule: FillRule,
        /// The vector path.
        path: Arc<PathData>,
    },
}

impl ClipShape {
    /// Whether two clip shapes are structurally and bitwise identical
    /// (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Inset(a), Self::Inset(b)) => a.exact_eq(b),
            (
                Self::Circle {
                    radius: ra,
                    center: ca,
                },
                Self::Circle {
                    radius: rb,
                    center: cb,
                },
            ) => ra.exact_eq(rb) && ca.exact_eq(cb),
            (
                Self::Ellipse {
                    rx: rxa,
                    ry: rya,
                    center: ca,
                },
                Self::Ellipse {
                    rx: rxb,
                    ry: ryb,
                    center: cb,
                },
            ) => rxa.exact_eq(rxb) && rya.exact_eq(ryb) && ca.exact_eq(cb),
            (
                Self::Polygon {
                    fill_rule: fa,
                    points: pa,
                },
                Self::Polygon {
                    fill_rule: fb,
                    points: pb,
                },
            ) => {
                fa == fb
                    && (Arc::ptr_eq(pa, pb)
                        || (pa.len() == pb.len()
                            && pa
                                .iter()
                                .zip(pb.iter())
                                .all(|((ax, ay), (bx, by))| ax.exact_eq(bx) && ay.exact_eq(by))))
            }
            (
                Self::Path {
                    fill_rule: fa,
                    path: pa,
                },
                Self::Path {
                    fill_rule: fb,
                    path: pb,
                },
            ) => fa == fb && (Arc::ptr_eq(pa, pb) || pa.exact_eq(pb)),
            _ => false,
        }
    }

    /// Feeds this shape to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Inset(inset) => {
                0_u8.hash(state);
                inset.hash_exact(state);
            }
            Self::Circle { radius, center } => {
                1_u8.hash(state);
                radius.hash_exact(state);
                center.hash_exact(state);
            }
            Self::Ellipse { rx, ry, center } => {
                2_u8.hash(state);
                rx.hash_exact(state);
                ry.hash_exact(state);
                center.hash_exact(state);
            }
            Self::Polygon { fill_rule, points } => {
                3_u8.hash(state);
                fill_rule.hash(state);
                points.len().hash(state);
                for (x, y) in points.iter() {
                    x.hash_exact(state);
                    y.hash_exact(state);
                }
            }
            Self::Path { fill_rule, path } => {
                4_u8.hash(state);
                fill_rule.hash(state);
                path.hash_exact(state);
            }
        }
    }
}

/// A CSS `clip-path` value: `none` or a [`ClipShape`]. Cheap to clone.
///
/// Implements [`Interpolate`], [`Target`], and [`Playable`](crate::Playable)
/// following CSS Shapes 1 §6, so [`Motion::to`], [`Motion::play`],
/// [`Motion::enter`], [`Motion::retire`], and [`Motion::transition`] all work
/// directly.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClipPath(Option<Arc<ClipShape>>);

impl ClipPath {
    /// `none`: no clipping is applied.
    #[must_use]
    pub const fn none() -> Self {
        Self(None)
    }

    /// Wraps an explicit [`ClipShape`].
    #[must_use]
    pub fn from_shape(shape: ClipShape) -> Self {
        Self(Some(Arc::new(shape)))
    }

    /// `inset(…)`: clips to an inset rectangle.
    #[must_use]
    pub fn inset(inset: Inset) -> Self {
        Self::from_shape(ClipShape::Inset(inset))
    }

    /// Shorthand for a uniform `inset(inset round radius)`.
    #[must_use]
    pub fn inset_rounded(
        inset: impl Into<LengthPercentage>,
        radius: impl Into<LengthPercentage>,
    ) -> Self {
        Self::inset(Inset::uniform(inset).with_radius(radius))
    }

    /// `circle(radius at center)`.
    #[must_use]
    pub fn circle(radius: impl Into<ShapeRadius>, center: Position) -> Self {
        Self::from_shape(ClipShape::Circle {
            radius: radius.into(),
            center,
        })
    }

    /// `ellipse(rx ry at center)`.
    #[must_use]
    pub fn ellipse(
        rx: impl Into<ShapeRadius>,
        ry: impl Into<ShapeRadius>,
        center: Position,
    ) -> Self {
        Self::from_shape(ClipShape::Ellipse {
            rx: rx.into(),
            ry: ry.into(),
            center,
        })
    }

    /// `polygon(fill_rule, points…)`.
    #[must_use]
    pub fn polygon(
        fill_rule: FillRule,
        points: impl IntoIterator<Item = (LengthPercentage, LengthPercentage)>,
    ) -> Self {
        Self::from_shape(ClipShape::Polygon {
            fill_rule,
            points: points.into_iter().collect(),
        })
    }

    /// `path(fill_rule, path)`.
    #[must_use]
    pub fn path(fill_rule: FillRule, path: impl Into<Arc<PathData>>) -> Self {
        Self::from_shape(ClipShape::Path {
            fill_rule,
            path: path.into(),
        })
    }

    /// Parses an SVG path `d` attribute into a `path(fill_rule, …)` clip path.
    ///
    /// # Errors
    /// Returns [`PathError`] if `d` is empty, malformed, has non-finite
    /// coordinates, or exceeds [`MAX_PATH_SEGMENTS`](crate::path::MAX_PATH_SEGMENTS).
    #[cfg(feature = "svg-path")]
    pub fn parse_path(fill_rule: FillRule, d: &str) -> Result<Self, PathError> {
        PathData::parse(d).map(|path| Self::path(fill_rule, path))
    }

    /// Whether this clip path is `none`.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.is_none()
    }

    /// The underlying shape, or `None` when `clip-path: none`.
    #[must_use]
    pub fn shape(&self) -> Option<&ClipShape> {
        self.0.as_deref()
    }

    /// Resolves this clip path against a reference box of `box_size` (logical
    /// pixels), producing a [`ResolvedClipPath`] ready for hit testing and
    /// rasterisation.
    #[must_use]
    pub fn resolve(&self, box_size: Size) -> ResolvedClipPath {
        let Some(shape) = self.shape() else {
            return ResolvedClipPath { repr: Repr::None };
        };
        let w = f64::from(box_size.width);
        let h = f64::from(box_size.height);
        if !w.is_finite() || !h.is_finite() || w < 0.0 || h < 0.0 {
            return ResolvedClipPath { repr: Repr::Empty };
        }
        resolve_shape(shape, w, h)
    }

    /// Whether `point` (in box-local coordinates, origin at top-left of
    /// `box_size`) lies inside this clip path.
    ///
    /// Returns `true` for [`ClipPath::none`].
    #[must_use]
    pub fn contains(&self, point: Point, box_size: Size) -> bool {
        self.resolve(box_size).contains(point)
    }

    /// Whether `point` (in the same coordinate space as `bounds`) lies inside
    /// this clip path resolved against `bounds`.
    #[must_use]
    pub fn contains_in(&self, point: Point, bounds: Rectangle) -> bool {
        self.contains(
            Point::new(point.x - bounds.x, point.y - bounds.y),
            bounds.size(),
        )
    }

    /// Whether two clip paths are structurally and bitwise identical (suitable
    /// for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.exact_eq(b),
            _ => false,
        }
    }

    /// Feeds this clip path to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            None => 0_u8.hash(state),
            Some(shape) => {
                1_u8.hash(state);
                shape.hash_exact(state);
            }
        }
    }
}

impl From<ClipShape> for ClipPath {
    fn from(shape: ClipShape) -> Self {
        Self::from_shape(shape)
    }
}

impl From<Inset> for ClipPath {
    fn from(inset: Inset) -> Self {
        Self::inset(inset)
    }
}

impl From<ClipPath> for Anim<ClipPath> {
    /// A clip path that never moves.
    fn from(clip: ClipPath) -> Self {
        Self::constant(clip)
    }
}

impl Interpolate for ClipPath {
    /// CSS Shapes 1 §6 basic-shape interpolation: matching shapes blend
    /// smoothly; incompatible shapes, differing fill rules or vertex/segment
    /// counts, mismatched radius keywords, and `none` ↔ shape transitions
    /// switch discretely at `t = 0.5`.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if let (Some(a), Some(b)) = (self.shape(), to.shape())
            && let Some(blended) = interpolate_shape(a, b, t, cx)
        {
            return blended;
        }
        if t < 0.5 { self.clone() } else { to.clone() }
    }
}

impl crate::Compose for ClipPath {}

fn interpolate_shape(
    a: &ClipShape,
    b: &ClipShape,
    t: f32,
    cx: &InterpolateContext,
) -> Option<ClipPath> {
    match (a, b) {
        (ClipShape::Inset(ia), ClipShape::Inset(ib)) => {
            Some(ClipPath::inset(ia.interpolate_inset(ib, t, cx)))
        }
        (
            ClipShape::Circle {
                radius: ra,
                center: ca,
            },
            ClipShape::Circle {
                radius: rb,
                center: cb,
            },
        ) => Some(ClipPath::circle(
            ra.try_interpolate(rb, t, cx)?,
            ca.interpolate(cb, t, cx),
        )),
        (
            ClipShape::Ellipse {
                rx: rxa,
                ry: rya,
                center: ca,
            },
            ClipShape::Ellipse {
                rx: rxb,
                ry: ryb,
                center: cb,
            },
        ) => Some(ClipPath::ellipse(
            rxa.try_interpolate(rxb, t, cx)?,
            rya.try_interpolate(ryb, t, cx)?,
            ca.interpolate(cb, t, cx),
        )),
        (
            ClipShape::Polygon {
                fill_rule: fa,
                points: pa,
            },
            ClipShape::Polygon {
                fill_rule: fb,
                points: pb,
            },
        ) if fa == fb && pa.len() == pb.len() => {
            let points: Arc<[(LengthPercentage, LengthPercentage)]> = pa
                .iter()
                .zip(pb.iter())
                .map(|((ax, ay), (bx, by))| (ax.interpolate(bx, t, cx), ay.interpolate(by, t, cx)))
                .collect();
            Some(ClipPath::from_shape(ClipShape::Polygon {
                fill_rule: *fa,
                points,
            }))
        }
        (
            ClipShape::Path {
                fill_rule: fa,
                path: pa,
            },
            ClipShape::Path {
                fill_rule: fb,
                path: pb,
            },
        ) if fa == fb
            && pa.subpaths.len() == pb.subpaths.len()
            && pa.subpaths.iter().zip(&pb.subpaths).all(|(sa, sb)| {
                sa.closed == sb.closed && sa.segments.len() == sb.segments.len()
            }) =>
        {
            let subpaths: Vec<Subpath> = pa
                .subpaths
                .iter()
                .zip(&pb.subpaths)
                .map(|(sa, sb)| Subpath {
                    segments: sa
                        .segments
                        .iter()
                        .zip(&sb.segments)
                        .map(|(ca, cb)| Cubic::lerp(ca, cb, t))
                        .collect(),
                    closed: sa.closed,
                })
                .collect();
            Some(ClipPath::path(
                *fa,
                PathData::from_subpaths_unchecked(subpaths),
            ))
        }
        _ => None,
    }
}

impl Target for ClipPath {
    type Output = Self;
    type Options = ();

    fn animate(self, motion: &Motion, key: MotionKey, curve: &Curve, (): ()) -> Anim<Self> {
        motion.transition(key, curve, self)
    }
}

/// Logical-pixel rounded rectangle stored in `f64` inside [`ResolvedClipPath`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedRoundedRect {
    /// `[left, top, right, bottom]` in logical pixels (`left < right`, `top < bottom`).
    pub(crate) rect: [f64; 4],
    /// Normalised `[rx, ry]` per corner (TL, TR, BR, BL) in logical pixels.
    pub(crate) radii: [[f64; 2]; 4],
}

/// One subpath inside a resolved path/polygon clip.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResolvedSubpath {
    Polygon(Vec<[f64; 2]>),
    Cubics(Vec<Cubic>),
}

#[derive(Debug, Clone, PartialEq)]
enum Repr {
    None,
    Empty,
    RoundedRect(ResolvedRoundedRect),
    Path {
        fill_rule: FillRule,
        subpaths: Vec<ResolvedSubpath>,
        /// Exact `f64` axis-aligned bounds `[min_x, min_y, max_x, max_y]`.
        bounds: [f64; 4],
    },
}

/// Converts exact `f64` bounds `[min_x, min_y, max_x, max_y]` into a
/// conservative `f32` [`Rectangle`] that never shrinks inward.
fn f64_bounds_to_f32_rect(bounds: [f64; 4]) -> Rectangle {
    let [min_x, min_y, max_x, max_y] = bounds;
    let mut x = min_x as f32;
    if x.is_finite() && f64::from(x) > min_x {
        x = x.next_down();
    }
    let mut y = min_y as f32;
    if y.is_finite() && f64::from(y) > min_y {
        y = y.next_down();
    }
    let mut w = (max_x - f64::from(x)) as f32;
    if w.is_finite() && f64::from(x) + f64::from(w) < max_x {
        w = w.next_up();
    }
    let mut h = (max_y - f64::from(y)) as f32;
    if h.is_finite() && f64::from(y) + f64::from(h) < max_y {
        h = h.next_up();
    }
    Rectangle::new(Point::new(x, y), Size::new(w, h))
}

/// A [`ClipPath`] resolved against a concrete reference box size.
///
/// Built by [`ClipPath::resolve`]. Supports exact point-in-shape testing
/// ([`contains`](Self::contains)), bounding-box culling
/// ([`bounding_box`](Self::bounding_box),
/// [`intersects_rect`](Self::intersects_rect)), and analytic anti-aliased
/// coverage rasterisation ([`rasterise_alpha`](Self::rasterise_alpha),
/// [`coverage_at`](Self::coverage_at)).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedClipPath {
    repr: Repr,
}

impl ResolvedClipPath {
    /// Whether no clipping is applied (`clip-path: none`).
    #[must_use]
    pub fn is_none(&self) -> bool {
        matches!(self.repr, Repr::None)
    }

    /// Whether the clip region is empty (clips away all content).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self.repr, Repr::Empty)
    }

    /// If this resolved clip is an analytic rounded rectangle (from `inset()`,
    /// `circle()`, or `ellipse()`), returns its logical-pixel bounds
    /// `[left, top, right, bottom]` and normalised corner radii `[[rx, ry]; 4]`
    /// (top-left, top-right, bottom-right, bottom-left).
    #[must_use]
    pub fn as_rounded_rect(&self) -> Option<([f32; 4], [[f32; 2]; 4])> {
        match &self.repr {
            Repr::RoundedRect(rr) => Some((
                rr.rect.map(|v| v as f32),
                rr.radii.map(|c| [c[0] as f32, c[1] as f32]),
            )),
            _ => None,
        }
    }

    /// The axis-aligned bounding box of the clip region in logical box-local
    /// pixels, or `None` when unbounded (`clip-path: none`).
    ///
    /// Returns an empty [`Rectangle::default`] for [`is_empty`](Self::is_empty).
    #[must_use]
    pub fn bounding_box(&self) -> Option<Rectangle> {
        match &self.repr {
            Repr::None => None,
            Repr::Empty => Some(Rectangle::default()),
            Repr::RoundedRect(rr) => Some(f64_bounds_to_f32_rect(rr.rect)),
            Repr::Path { bounds, .. } => Some(f64_bounds_to_f32_rect(*bounds)),
        }
    }

    /// Whether the clip region has any non-empty intersection with `rect`
    /// (in logical box-local coordinates).
    ///
    /// Exact for `None`, `Empty`, and rounded-rectangle shapes (`inset`,
    /// `circle`, `ellipse`); conservative AABB check for polygons and paths
    /// (never returns a false negative, making it sound for culling).
    #[must_use]
    pub fn intersects_rect(&self, rect: Rectangle) -> bool {
        let (rx0, ry0, rw, rh) = (
            f64::from(rect.x),
            f64::from(rect.y),
            f64::from(rect.width),
            f64::from(rect.height),
        );
        if !(rx0.is_finite() && ry0.is_finite() && rw.is_finite() && rh.is_finite())
            || rw <= 0.0
            || rh <= 0.0
        {
            return false;
        }
        let (rx1, ry1) = (rx0 + rw, ry0 + rh);
        match &self.repr {
            Repr::None => true,
            Repr::Empty => false,
            Repr::RoundedRect(rr) => rounded_rect_intersects(rr, [rx0, ry0, rx1, ry1]),
            Repr::Path { bounds, .. } => {
                let [bx0, by0, bx1, by1] = *bounds;
                rx0 < bx1 && rx1 > bx0 && ry0 < by1 && ry1 > by0
            }
        }
    }

    /// Whether `point` (in logical box-local coordinates) lies inside the clip
    /// region.
    #[must_use]
    pub fn contains(&self, point: Point) -> bool {
        if !point.x.is_finite() || !point.y.is_finite() {
            return false;
        }
        let (px, py) = (f64::from(point.x), f64::from(point.y));
        match &self.repr {
            Repr::None => true,
            Repr::Empty => false,
            Repr::RoundedRect(rr) => rounded_rect_contains(rr, px, py),
            Repr::Path {
                fill_rule,
                subpaths,
                bounds,
            } => {
                let [bx0, by0, bx1, by1] = *bounds;
                if px < bx0 || px > bx1 || py < by0 || py > by1 {
                    return false;
                }
                path_contains(*fill_rule, subpaths, px, py)
            }
        }
    }

    /// Rasterises anti-aliased alpha coverage (`0..=255`) into `out` over the
    /// device-pixel rectangle `rect = [x0, y0, x1, y1]` at `scale` device
    /// pixels per logical pixel.
    ///
    /// Does nothing when `rect` is empty or inverted (`x1 <= x0 || y1 <= y0`).
    /// Fills `out` with `255` for `none` and `0` for an empty shape or a
    /// non-positive / non-finite `scale`.
    ///
    /// Guaranteed **bit-exact tile-invariant**: rasterising any sub-rectangle
    /// `[x0, y0, x1, y1]` produces identical bytes to slicing a larger raster.
    ///
    /// # Panics
    /// Panics if `x1 > x0 && y1 > y0` and `out.len() != (x1 - x0) * (y1 - y0)`.
    pub fn rasterise_alpha(&self, rect: [i32; 4], scale: f32, out: &mut [u8]) {
        let [x0, y0, x1, y1] = rect;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let width = (i64::from(x1) - i64::from(x0)) as usize;
        let height = (i64::from(y1) - i64::from(y0)) as usize;
        let expected = width
            .checked_mul(height)
            .expect("clip-path raster dimensions overflow usize");
        assert_eq!(
            out.len(),
            expected,
            "rasterise_alpha buffer length ({}) must equal {}x{} ({expected})",
            out.len(),
            width,
            height,
        );

        match &self.repr {
            Repr::None => out.fill(255),
            Repr::Empty => out.fill(0),
            _ if !scale.is_finite() || scale <= 0.0 => out.fill(0),
            Repr::RoundedRect(rr) => raster::rasterise_rounded_rect(rr, rect, scale, out),
            Repr::Path {
                fill_rule,
                subpaths,
                ..
            } => raster::rasterise_path(*fill_rule, subpaths, rect, scale, out),
        }
    }

    /// Evaluates the analytic anti-aliased coverage (`0.0..=1.0`) of a 1×1
    /// device pixel centred at `device_point` at `scale` device pixels per
    /// logical pixel.
    #[must_use]
    pub fn coverage_at(&self, device_point: [f32; 2], scale: f32) -> f32 {
        match &self.repr {
            Repr::None => 1.0,
            Repr::Empty => 0.0,
            _ if !scale.is_finite() || scale <= 0.0 => 0.0,
            Repr::RoundedRect(rr) => raster::coverage_rounded_rect(rr, device_point, scale),
            Repr::Path {
                fill_rule,
                subpaths,
                ..
            } => raster::coverage_path(*fill_rule, subpaths, device_point, scale),
        }
    }

    /// Extracts target-local device-pixel geometry for direct GPU clip-path
    /// coverage evaluation.
    pub(crate) fn extract_gpu_data(
        &self,
        offset: [f64; 2],
        width: u32,
        height: u32,
        scale: f32,
    ) -> raster::ClipPathGpuData {
        match &self.repr {
            Repr::None => raster::ClipPathGpuData::None,
            Repr::Empty => raster::ClipPathGpuData::Empty,
            _ if width == 0 || height == 0 || !scale.is_finite() || scale <= 0.0 => {
                raster::ClipPathGpuData::Empty
            }
            Repr::RoundedRect(rr) => {
                raster::extract_rounded_rect_gpu(rr, offset, width, height, scale)
            }
            Repr::Path {
                fill_rule,
                subpaths,
                bounds,
            } => raster::extract_path_gpu(
                *fill_rule, subpaths, *bounds, offset, width, height, scale,
            ),
        }
    }
}

fn resolve_shape(shape: &ClipShape, w: f64, h: f64) -> ResolvedClipPath {
    match shape {
        ClipShape::Inset(inset) => resolve_inset(inset, w, h),
        ClipShape::Circle { radius, center } => resolve_circle(radius, center, w, h),
        ClipShape::Ellipse { rx, ry, center } => resolve_ellipse(rx, ry, center, w, h),
        ClipShape::Polygon { fill_rule, points } => resolve_polygon(*fill_rule, points, w, h),
        ClipShape::Path { fill_rule, path } => resolve_path(*fill_rule, path),
    }
}

fn resolve_inset(inset: &Inset, w: f64, h: f64) -> ResolvedClipPath {
    let top = inset.top.resolve_wide(h);
    let right = inset.right.resolve_wide(w);
    let bottom = inset.bottom.resolve_wide(h);
    let left = inset.left.resolve_wide(w);
    if !(top.is_finite() && right.is_finite() && bottom.is_finite() && left.is_finite()) {
        return ResolvedClipPath { repr: Repr::Empty };
    }

    // CSS Shapes 1 §2.2: overlapping opposite insets are proportionally
    // reduced so their sum equals the reference box dimension, producing a
    // zero-width or zero-height (empty) clip rectangle.
    let (x0, x1) = if left + right >= w {
        return ResolvedClipPath { repr: Repr::Empty };
    } else {
        (left, w - right)
    };
    let (y0, y1) = if top + bottom >= h {
        return ResolvedClipPath { repr: Repr::Empty };
    } else {
        (top, h - bottom)
    };

    let rect_w = x1 - x0;
    let rect_h = y1 - y0;
    if !(rect_w > 0.0 && rect_h > 0.0 && rect_w.is_finite() && rect_h.is_finite()) {
        return ResolvedClipPath { repr: Repr::Empty };
    }

    let raw_radii = inset
        .radii
        .each_ref()
        .map(|[rx, ry]| [rx.resolve_wide(w), ry.resolve_wide(h)]);
    let radii = normalise_radii_f64(rect_w, rect_h, raw_radii);
    ResolvedClipPath {
        repr: Repr::RoundedRect(ResolvedRoundedRect {
            rect: [x0, y0, x1, y1],
            radii,
        }),
    }
}

fn resolve_circle(radius: &ShapeRadius, center: &Position, w: f64, h: f64) -> ResolvedClipPath {
    let [cx, cy] = center.resolve_wide(w, h);
    if !cx.is_finite() || !cy.is_finite() {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let r = match radius {
        ShapeRadius::ClosestSide => cx
            .abs()
            .min((w - cx).abs())
            .min(cy.abs())
            .min((h - cy).abs()),
        ShapeRadius::FarthestSide => cx
            .abs()
            .max((w - cx).abs())
            .max(cy.abs())
            .max((h - cy).abs()),
        ShapeRadius::Length(lp) => {
            let diagonal = w.hypot(h) / std::f64::consts::SQRT_2;
            lp.resolve_wide(diagonal)
        }
    };
    if !r.is_finite() || r <= 0.0 {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let x0 = cx - r;
    let y0 = cy - r;
    let x1 = cx + r;
    let y1 = cy + r;
    let rect_w = x1 - x0;
    let rect_h = y1 - y0;
    if !(x0.is_finite()
        && y0.is_finite()
        && x1.is_finite()
        && y1.is_finite()
        && rect_w.is_finite()
        && rect_h.is_finite()
        && rect_w > 0.0
        && rect_h > 0.0)
    {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let radii = normalise_radii_f64(rect_w, rect_h, [[r, r]; 4]);
    ResolvedClipPath {
        repr: Repr::RoundedRect(ResolvedRoundedRect {
            rect: [x0, y0, x1, y1],
            radii,
        }),
    }
}

fn resolve_ellipse(
    rx_spec: &ShapeRadius,
    ry_spec: &ShapeRadius,
    center: &Position,
    w: f64,
    h: f64,
) -> ResolvedClipPath {
    let [cx, cy] = center.resolve_wide(w, h);
    if !cx.is_finite() || !cy.is_finite() {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let rx = match rx_spec {
        ShapeRadius::ClosestSide => cx.abs().min((w - cx).abs()),
        ShapeRadius::FarthestSide => cx.abs().max((w - cx).abs()),
        ShapeRadius::Length(lp) => lp.resolve_wide(w),
    };
    let ry = match ry_spec {
        ShapeRadius::ClosestSide => cy.abs().min((h - cy).abs()),
        ShapeRadius::FarthestSide => cy.abs().max((h - cy).abs()),
        ShapeRadius::Length(lp) => lp.resolve_wide(h),
    };
    if !rx.is_finite() || !ry.is_finite() || rx <= 0.0 || ry <= 0.0 {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let x0 = cx - rx;
    let y0 = cy - ry;
    let x1 = cx + rx;
    let y1 = cy + ry;
    let rect_w = x1 - x0;
    let rect_h = y1 - y0;
    if !(x0.is_finite()
        && y0.is_finite()
        && x1.is_finite()
        && y1.is_finite()
        && rect_w.is_finite()
        && rect_h.is_finite()
        && rect_w > 0.0
        && rect_h > 0.0)
    {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let radii = normalise_radii_f64(rect_w, rect_h, [[rx, ry]; 4]);
    ResolvedClipPath {
        repr: Repr::RoundedRect(ResolvedRoundedRect {
            rect: [x0, y0, x1, y1],
            radii,
        }),
    }
}

fn resolve_polygon(
    fill_rule: FillRule,
    points: &[(LengthPercentage, LengthPercentage)],
    w: f64,
    h: f64,
) -> ResolvedClipPath {
    if points.len() < 3 {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let mut resolved = Vec::with_capacity(points.len());
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (lx, ly) in points {
        let x = lx.resolve_wide(w);
        let y = ly.resolve_wide(h);
        if !x.is_finite() || !y.is_finite() {
            return ResolvedClipPath { repr: Repr::Empty };
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        resolved.push([x, y]);
    }
    if !(max_x > min_x && max_y > min_y) {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    ResolvedClipPath {
        repr: Repr::Path {
            fill_rule,
            subpaths: vec![ResolvedSubpath::Polygon(resolved)],
            bounds: [min_x, min_y, max_x, max_y],
        },
    }
}

/// Expands `[min_v, max_v]` to include the exact analytic extrema of the 1D
/// cubic Bézier `(p0, p1, p2, p3)` over `t ∈ [0, 1]`.
fn include_cubic_1d_bounds(p0: f64, p1: f64, p2: f64, p3: f64, min_v: &mut f64, max_v: &mut f64) {
    *min_v = (*min_v).min(p0).min(p3);
    *max_v = (*max_v).max(p0).max(p3);

    let mut include_t = |t: f64| {
        if t > 0.0 && t < 1.0 {
            let u = 1.0 - t;
            let val = u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3;
            *min_v = (*min_v).min(val);
            *max_v = (*max_v).max(val);
        }
    };

    // B'(t) = 3 * (a * t^2 + 2 * b * t + c) = 0
    let a = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
    let b = p0 - 2.0 * p1 + p2;
    let c = p1 - p0;
    let scale = b.abs().max(c.abs());
    if scale == 0.0 {
        return;
    }

    if a.abs() <= 1e-12 * scale {
        if b != 0.0 {
            include_t(-c / (2.0 * b));
        }
        return;
    }

    let disc = b * b - a * c;
    if disc < 0.0 {
        return;
    }
    let sqrt_disc = disc.sqrt();
    let q = -(b + if b >= 0.0 { sqrt_disc } else { -sqrt_disc });
    include_t(q / a);
    if q != 0.0 {
        include_t(c / q);
    }
}

fn resolve_path(fill_rule: FillRule, path: &PathData) -> ResolvedClipPath {
    if path.subpaths.is_empty() {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for seg in path.subpaths.iter().flat_map(|s| &s.segments) {
        if !seg.is_finite() {
            return ResolvedClipPath { repr: Repr::Empty };
        }
        include_cubic_1d_bounds(
            f64::from(seg.p0.x),
            f64::from(seg.p1.x),
            f64::from(seg.p2.x),
            f64::from(seg.p3.x),
            &mut min_x,
            &mut max_x,
        );
        include_cubic_1d_bounds(
            f64::from(seg.p0.y),
            f64::from(seg.p1.y),
            f64::from(seg.p2.y),
            f64::from(seg.p3.y),
            &mut min_y,
            &mut max_y,
        );
    }

    if !(min_x.is_finite()
        && min_y.is_finite()
        && max_x.is_finite()
        && max_y.is_finite()
        && max_x > min_x
        && max_y > min_y)
    {
        return ResolvedClipPath { repr: Repr::Empty };
    }
    let subpaths = path
        .subpaths
        .iter()
        .map(|s| ResolvedSubpath::Cubics(s.segments.clone()))
        .collect();
    ResolvedClipPath {
        repr: Repr::Path {
            fill_rule,
            subpaths,
            bounds: [min_x, min_y, max_x, max_y],
        },
    }
}

/// Exact `f64` point-in-rounded-rectangle test.
fn rounded_rect_contains(rr: &ResolvedRoundedRect, px: f64, py: f64) -> bool {
    let [l, t, r, b] = rr.rect;
    if px < l || px > r || py < t || py > b {
        return false;
    }
    let corners = [
        (
            rr.radii[0],
            l + rr.radii[0][0],
            t + rr.radii[0][1],
            true,
            true,
        ),
        (
            rr.radii[1],
            r - rr.radii[1][0],
            t + rr.radii[1][1],
            false,
            true,
        ),
        (
            rr.radii[2],
            r - rr.radii[2][0],
            b - rr.radii[2][1],
            false,
            false,
        ),
        (
            rr.radii[3],
            l + rr.radii[3][0],
            b - rr.radii[3][1],
            true,
            false,
        ),
    ];
    for ([rx, ry], cx, cy, is_left, is_top) in corners {
        if rx <= 0.0 || ry <= 0.0 {
            continue;
        }
        let in_x = if is_left { px < cx } else { px > cx };
        let in_y = if is_top { py < cy } else { py > cy };
        if in_x && in_y {
            let dx = (px - cx) / rx;
            let dy = (py - cy) / ry;
            if dx * dx + dy * dy > 1.0 {
                return false;
            }
        }
    }
    true
}

/// Exact `f64` intersection test between a normalised rounded rectangle and a
/// non-empty axis-aligned rectangle `[qx0, qy0, qx1, qy1]`.
fn rounded_rect_intersects(rr: &ResolvedRoundedRect, query: [f64; 4]) -> bool {
    let [l, t, r, b] = rr.rect;
    let ix0 = query[0].max(l);
    let iy0 = query[1].max(t);
    let ix1 = query[2].min(r);
    let iy1 = query[3].min(b);
    if ix1 <= ix0 || iy1 <= iy0 {
        return false;
    }
    // Check whether the non-empty AABB intersection `[ix0, iy0, ix1, iy1]`
    // falls wholly inside one of the four disjoint corner cut-aways. For each
    // corner, the point of the intersection box closest to the corner's
    // ellipse centre is its inward-most vertex.
    let checks = [
        // TL: inward-most vertex is (ix1, iy1)
        (
            rr.radii[0],
            l + rr.radii[0][0],
            t + rr.radii[0][1],
            ix1,
            iy1,
            true,
            true,
        ),
        // TR: inward-most vertex is (ix0, iy1)
        (
            rr.radii[1],
            r - rr.radii[1][0],
            t + rr.radii[1][1],
            ix0,
            iy1,
            false,
            true,
        ),
        // BR: inward-most vertex is (ix0, iy0)
        (
            rr.radii[2],
            r - rr.radii[2][0],
            b - rr.radii[2][1],
            ix0,
            iy0,
            false,
            false,
        ),
        // BL: inward-most vertex is (ix1, iy0)
        (
            rr.radii[3],
            l + rr.radii[3][0],
            b - rr.radii[3][1],
            ix1,
            iy0,
            true,
            false,
        ),
    ];
    for ([rx, ry], cx, cy, vx, vy, is_left, is_top) in checks {
        if rx <= 0.0 || ry <= 0.0 {
            continue;
        }
        let in_x = if is_left { vx < cx } else { vx > cx };
        let in_y = if is_top { vy < cy } else { vy > cy };
        if in_x && in_y {
            let dx = (vx - cx) / rx;
            let dy = (vy - cy) / ry;
            if dx * dx + dy * dy >= 1.0 {
                return false;
            }
        }
    }
    true
}

/// Exact half-open y-interval horizontal ray-cast winding test (`+x` ray from
/// `(px, py)`).
fn path_contains(fill_rule: FillRule, subpaths: &[ResolvedSubpath], px: f64, py: f64) -> bool {
    const HIT_TOLERANCE: f32 = 0.002;
    let mut winding: i32 = 0;

    let mut visit_edge = |a: [f64; 2], b: [f64; 2]| {
        if a[1] <= py {
            if b[1] > py && (b[0] - a[0]) * (py - a[1]) > (px - a[0]) * (b[1] - a[1]) {
                winding += 1;
            }
        } else if b[1] <= py && (a[0] - b[0]) * (py - b[1]) > (px - b[0]) * (a[1] - b[1]) {
            winding -= 1;
        }
    };

    for subpath in subpaths {
        match subpath {
            ResolvedSubpath::Polygon(pts) => {
                if pts.len() < 2 {
                    continue;
                }
                let mut prev = pts[pts.len() - 1];
                for &pt in pts {
                    visit_edge(prev, pt);
                    prev = pt;
                }
            }
            ResolvedSubpath::Cubics(segments) => {
                let Some(first_seg) = segments.first() else {
                    continue;
                };
                let start = [f64::from(first_seg.p0.x), f64::from(first_seg.p0.y)];
                let mut pen = start;
                for seg in segments {
                    let steps = seg.steps_for_tolerance(HIT_TOLERANCE);
                    if steps <= 1 {
                        let end = [f64::from(seg.p3.x), f64::from(seg.p3.y)];
                        visit_edge(pen, end);
                        pen = end;
                    } else {
                        let inv = 1.0 / f64::from(steps);
                        for step in 1..steps {
                            let pt = seg.eval_f64(f64::from(step) * inv);
                            visit_edge(pen, pt);
                            pen = pt;
                        }
                        let end = [f64::from(seg.p3.x), f64::from(seg.p3.y)];
                        visit_edge(pen, end);
                        pen = end;
                    }
                }
                if pen != start {
                    visit_edge(pen, start);
                }
            }
        }
    }

    match fill_rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => (winding & 1) != 0,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;
    use std::time::Duration;

    use iced_core::{Point, Rectangle, Size};

    use super::*;
    use crate::testing::FrameClock;
    use crate::transform::{Affine, Transform};
    use crate::{Curve, Motion, TimingFunction, key};

    fn hash_exact(clip: &ClipPath) -> u64 {
        let mut h = DefaultHasher::new();
        clip.hash_exact(&mut h);
        h.finish()
    }

    /// 60×60 supersampled `f64` reference coverage over `[x0, y0, x1, y1]`.
    fn reference_alpha(resolved: &ResolvedClipPath, rect: [i32; 4], scale: f32) -> Vec<u8> {
        const N: usize = 60;
        let [x0, y0, x1, y1] = rect;
        let w = (x1 - x0) as usize;
        let h = (y1 - y0) as usize;
        let mut out = vec![0_u8; w * h];
        let inv_n = 1.0 / (N as f64);
        let inv_s = 1.0 / f64::from(scale);
        for (row, py_i) in (y0..y1).enumerate() {
            let py = f64::from(py_i);
            for (col, px_i) in (x0..x1).enumerate() {
                let px = f64::from(px_i);
                let mut hits = 0_u32;
                for sy in 0..N {
                    let y = (py + (sy as f64 + 0.5) * inv_n) * inv_s;
                    for sx in 0..N {
                        let x = (px + (sx as f64 + 0.5) * inv_n) * inv_s;
                        if resolved.contains(Point::new(x as f32, y as f32)) {
                            hits += 1;
                        }
                    }
                }
                let cov = f64::from(hits) / ((N * N) as f64);
                out[row * w + col] = (cov * 255.0 + 0.5) as u8;
            }
        }
        out
    }

    fn assert_raster_matches_reference_and_is_tile_invariant(
        label: &str,
        resolved: &ResolvedClipPath,
        rect: [i32; 4],
        scale: f32,
        max_err: u8,
    ) {
        let [x0, y0, x1, y1] = rect;
        let w = (x1 - x0) as usize;
        let h = (y1 - y0) as usize;
        let mut got = vec![0_u8; w * h];
        resolved.rasterise_alpha(rect, scale, &mut got);

        let want = reference_alpha(resolved, rect, scale);
        let (worst, worst_idx) = got
            .iter()
            .zip(&want)
            .enumerate()
            .map(|(i, (&a, &b))| (a.abs_diff(b), i))
            .max_by_key(|&(d, _)| d)
            .unwrap_or((0, 0));
        let wx = i64::from(x0) + i64::try_from(worst_idx % w).unwrap();
        let wy = i64::from(y0) + i64::try_from(worst_idx / w).unwrap();
        assert!(
            worst <= max_err,
            "{label}: max error {worst}/255 exceeded {max_err}/255 at ({wx}, {wy}): got {}, want {}",
            got[worst_idx],
            want[worst_idx],
        );

        // Bit-exact tile invariance across non-uniform sub-tiles.
        let xs = [x0, x0 + (x1 - x0) / 3, x0 + 2 * (x1 - x0) / 3, x1];
        let ys = [y0, y0 + (y1 - y0) / 3, y0 + 2 * (y1 - y0) / 3, y1];
        for ty in ys.windows(2) {
            for tx in xs.windows(2) {
                let sub = [tx[0], ty[0], tx[1], ty[1]];
                let sw = (sub[2] - sub[0]) as usize;
                let sh = (sub[3] - sub[1]) as usize;
                let mut tile = vec![0_u8; sw * sh];
                resolved.rasterise_alpha(sub, scale, &mut tile);
                for r in 0..sh {
                    let full_y = (sub[1] - y0) as usize + r;
                    let full_x = (sub[0] - x0) as usize;
                    let full_slice = &got[full_y * w + full_x..full_y * w + full_x + sw];
                    let tile_slice = &tile[r * sw..(r + 1) * sw];
                    assert_eq!(
                        tile_slice, full_slice,
                        "tile {sub:?} row {r} differed from full raster {rect:?}"
                    );
                }
            }
        }
    }

    /// 5-point self-intersecting pentagram polygon in `0%..=100%`.
    fn pentagram_polygon(fill_rule: FillRule) -> ClipPath {
        let pts = [
            (0.50, 0.05),
            (0.80, 0.95),
            (0.05, 0.38),
            (0.95, 0.38),
            (0.20, 0.95),
        ]
        .map(|(x, y)| (LengthPercentage::fraction(x), LengthPercentage::fraction(y)));
        ClipPath::polygon(fill_rule, pts)
    }

    /// 10-vertex concave 5-pointed star polygon (simple, non-self-intersecting).
    fn simple_star_polygon(fill_rule: FillRule) -> ClipPath {
        let mut pts = Vec::with_capacity(10);
        for i in 0..10_i32 {
            let angle = -std::f64::consts::FRAC_PI_2 + f64::from(i) * std::f64::consts::PI / 5.0;
            let r = if i % 2 == 0 { 0.45 } else { 0.19 };
            let x = (0.5 + r * angle.cos()) as f32;
            let y = (0.5 + r * angle.sin()) as f32;
            pts.push((LengthPercentage::fraction(x), LengthPercentage::fraction(y)));
        }
        ClipPath::polygon(fill_rule, pts)
    }

    #[test]
    fn inset_overlap_elliptical_radii_and_hit_testing() {
        let size = Size::new(100.0, 80.0);
        // Overlapping insets produce Empty.
        let collapsed = ClipPath::inset(Inset::new(10.0, 60.0, 10.0, 60.0));
        let res = collapsed.resolve(size);
        assert!(res.is_empty());
        assert!(!res.contains(Point::new(50.0, 40.0)));
        assert!(!res.intersects_rect(Rectangle::new(Point::ORIGIN, size)));

        // Rounded inset with elliptical radii.
        let inset = Inset::new(10.0, 10.0, 10.0, 10.0).with_radii([
            [LengthPercentage::px(20.0), LengthPercentage::px(10.0)],
            [LengthPercentage::px(20.0), LengthPercentage::px(10.0)],
            [LengthPercentage::px(20.0), LengthPercentage::px(10.0)],
            [LengthPercentage::px(20.0), LengthPercentage::px(10.0)],
        ]);
        let clip = ClipPath::inset(inset);
        let res = clip.resolve(size);
        assert!(res.contains(Point::new(50.0, 40.0)));
        assert!(!res.contains(Point::new(11.0, 11.0))); // cut away by TL corner
        assert!(!res.contains(Point::new(5.0, 40.0))); // outside left inset
        assert!(!res.intersects_rect(Rectangle::new(Point::new(10.0, 10.0), Size::new(2.0, 2.0))));
        assert!(res.intersects_rect(Rectangle::new(
            Point::new(40.0, 30.0),
            Size::new(20.0, 20.0)
        )));

        // Transform::hits_clipped delegates through to_local + contains_in.
        let bounds = Rectangle::new(Point::new(100.0, 50.0), size);
        let transform =
            Transform::from(Affine::with_translation(iced_core::Vector::new(20.0, 10.0)));
        // Local (50, 40) -> world (150, 90) -> drawn (170, 100)
        assert!(transform.hits_clipped(bounds, Point::new(170.0, 100.0), &clip));
        // Local (11, 11) -> world (111, 61) -> drawn (131, 71): inside bounds, outside rounded corner
        assert!(transform.hits(bounds, Point::new(131.0, 71.0)));
        assert!(!transform.hits_clipped(bounds, Point::new(131.0, 71.0), &clip));
    }

    #[test]
    fn circle_and_ellipse_resolution() {
        let size = Size::new(100.0, 60.0);
        // ClosestSide at (20, 30) -> min(20, 80, 30, 30) = 20
        let c_close = ClipPath::circle(ShapeRadius::ClosestSide, Position::new(20.0, 30.0));
        let r_close = c_close.resolve(size);
        let (rect, radii) = r_close.as_rounded_rect().expect("rounded rect");
        assert_eq!(rect, [0.0, 10.0, 40.0, 50.0]);
        assert_eq!(radii, [[20.0, 20.0]; 4]);

        // FarthestSide at (20, 30) -> max(20, 80, 30, 30) = 80
        let c_far = ClipPath::circle(ShapeRadius::FarthestSide, Position::new(20.0, 30.0));
        let (_, radii_far) = c_far.resolve(size).as_rounded_rect().expect("rounded rect");
        assert_eq!(radii_far, [[80.0, 80.0]; 4]);

        // Circle % resolves against hypot(w, h) / sqrt(2)
        let diag = 100.0_f64.hypot(60.0) / std::f64::consts::SQRT_2;
        let c_pct = ClipPath::circle(ShapeRadius::fraction(0.5), Position::center());
        let (_, radii_pct) = c_pct.resolve(size).as_rounded_rect().expect("rounded rect");
        assert!((f64::from(radii_pct[0][0]) - 0.5 * diag).abs() < 1e-4);

        // Negative radius -> Empty
        let neg = ClipPath::circle(-5.0, Position::center());
        assert!(neg.resolve(size).is_empty());

        // Ellipse rx against width, ry against height
        let ell = ClipPath::ellipse(
            ShapeRadius::fraction(0.4),
            ShapeRadius::fraction(0.25),
            Position::center(),
        );
        let res_ell = ell.resolve(size);
        let (er, eradii) = res_ell.as_rounded_rect().expect("rounded rect");
        for (got, want) in er.iter().zip([10.0_f32, 15.0, 90.0, 45.0]) {
            assert!((got - want).abs() < 1e-5, "{er:?}");
        }
        for corner in eradii {
            assert!((corner[0] - 40.0).abs() < 1e-5 && (corner[1] - 15.0).abs() < 1e-5);
        }
    }

    #[test]
    fn polygon_fill_rules_and_cubic_path_hit_testing() {
        let size = Size::new(100.0, 100.0);
        // 5-point pentagram centre (50, 55) has winding 2: inside NonZero, outside EvenOdd.
        let nz = pentagram_polygon(FillRule::NonZero).resolve(size);
        let eo = pentagram_polygon(FillRule::EvenOdd).resolve(size);
        assert!(nz.contains(Point::new(50.0, 55.0)));
        assert!(!eo.contains(Point::new(50.0, 55.0)));
        // Tip of star (50, 15) has winding 1: inside both.
        assert!(nz.contains(Point::new(50.0, 15.0)));
        assert!(eo.contains(Point::new(50.0, 15.0)));

        // Open cubic subpath auto-closes for filling, and multi-subpath hole works.
        let open_tri = PathData::builder()
            .move_to(Point::new(10.0, 10.0))
            .line_to(Point::new(90.0, 10.0))
            .line_to(Point::new(50.0, 90.0))
            .build()
            .unwrap();
        let clip_open = ClipPath::path(FillRule::NonZero, open_tri);
        assert!(clip_open.contains(Point::new(50.0, 40.0), size));
        assert!(!clip_open.contains(Point::new(10.0, 80.0), size));

        // Concentric squares (same winding direction) -> hole under EvenOdd, solid under NonZero.
        let concentric = PathData::builder()
            .move_to(Point::new(10.0, 10.0))
            .line_to(Point::new(90.0, 10.0))
            .line_to(Point::new(90.0, 90.0))
            .line_to(Point::new(10.0, 90.0))
            .close()
            .move_to(Point::new(30.0, 30.0))
            .line_to(Point::new(70.0, 30.0))
            .line_to(Point::new(70.0, 70.0))
            .line_to(Point::new(30.0, 70.0))
            .close()
            .build()
            .unwrap();
        assert!(
            ClipPath::path(FillRule::NonZero, concentric.clone())
                .contains(Point::new(50.0, 50.0), size)
        );
        assert!(
            !ClipPath::path(FillRule::EvenOdd, concentric).contains(Point::new(50.0, 50.0), size)
        );
    }

    #[test]
    fn rasteriser_accuracy_and_tile_invariance() {
        let size = Size::new(40.0, 40.0);
        let rect = [0, 0, 40, 40];

        // Circle
        let circle = ClipPath::circle(16.0, Position::center()).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant("circle", &circle, rect, 1.0, 2);

        // Ellipse at 2x HiDPI
        let ellipse = ClipPath::ellipse(16.0, 10.0, Position::center()).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant(
            "ellipse",
            &ellipse,
            [0, 0, 80, 80],
            2.0,
            2,
        );

        // Rounded inset
        let inset = ClipPath::inset(Inset::uniform(4.0).with_radius(9.0)).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant("inset", &inset, rect, 1.0, 2);

        // 10-vertex concave 5-pointed star (NonZero & EvenOdd)
        let star_nz = simple_star_polygon(FillRule::NonZero).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant("star_nz", &star_nz, rect, 1.0, 2);
        let star_eo = simple_star_polygon(FillRule::EvenOdd).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant("star_eo", &star_eo, rect, 1.0, 2);

        // Concentric donut (EvenOdd hole & opposite-winding NonZero hole)
        let donut_eo = PathData::builder()
            .move_to(Point::new(4.5, 4.5))
            .line_to(Point::new(35.5, 4.5))
            .line_to(Point::new(35.5, 35.5))
            .line_to(Point::new(4.5, 35.5))
            .close()
            .move_to(Point::new(13.25, 13.25))
            .line_to(Point::new(26.75, 13.25))
            .line_to(Point::new(26.75, 26.75))
            .line_to(Point::new(13.25, 26.75))
            .close()
            .build()
            .unwrap();
        let res_donut_eo = ClipPath::path(FillRule::EvenOdd, donut_eo).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant(
            "donut_eo",
            &res_donut_eo,
            rect,
            1.0,
            2,
        );

        // Self-intersecting 5-vertex pentagram: exact analytic Y-slab
        // rasterisation matches 32×32 reference within 2/255 everywhere and is
        // bit-exact tile-invariant under both NonZero and EvenOdd.
        for (label, rule) in [
            ("pentagram_nz", FillRule::NonZero),
            ("pentagram_eo", FillRule::EvenOdd),
        ] {
            let pent = pentagram_polygon(rule).resolve(size);
            assert_raster_matches_reference_and_is_tile_invariant(label, &pent, rect, 1.0, 2);
            let mut full = vec![0_u8; 40 * 40];
            pent.rasterise_alpha(rect, 1.0, &mut full);
            assert_eq!(
                full[22 * 40 + 20],
                if rule == FillRule::NonZero { 255 } else { 0 },
                "pentagram centre for {rule:?}"
            );
        }

        // Cubic Bézier lens shape
        let lens = PathData::builder()
            .move_to(Point::new(4.0, 20.0))
            .cubic_to(
                Point::new(12.0, 2.0),
                Point::new(28.0, 2.0),
                Point::new(36.0, 20.0),
            )
            .cubic_to(
                Point::new(28.0, 38.0),
                Point::new(12.0, 38.0),
                Point::new(4.0, 20.0),
            )
            .close()
            .build()
            .unwrap();
        let res_lens = ClipPath::path(FillRule::NonZero, lens).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant("lens", &res_lens, rect, 1.0, 2);

        // coverage_at matches rasterise_alpha
        let mut full = vec![0_u8; 40 * 40];
        res_lens.rasterise_alpha(rect, 1.0, &mut full);
        for y in [5, 10, 20, 30] {
            for x in [5, 12, 20, 28] {
                let cov = res_lens.coverage_at([x as f32 + 0.5, y as f32 + 0.5], 1.0);
                let q = (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                assert_eq!(q, full[y * 40 + x], "mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn interpolation_and_motion_integration() {
        let cx = InterpolateContext::DEFAULT;

        // Matching insets interpolate smoothly
        let a = ClipPath::inset(Inset::uniform(0.0).with_radius(0.0));
        let b = ClipPath::inset(Inset::uniform(20.0).with_radius(10.0));
        let mid = a.interpolate(&b, 0.5, &cx);
        assert_eq!(mid, ClipPath::inset(Inset::uniform(10.0).with_radius(5.0)));

        // Matching circles interpolate radius and centre
        let ca = ClipPath::circle(10.0, Position::new(0.0, 0.0));
        let cb = ClipPath::circle(30.0, Position::new(40.0, 20.0));
        assert_eq!(
            ca.interpolate(&cb, 0.5, &cx),
            ClipPath::circle(20.0, Position::new(20.0, 10.0))
        );

        // Mismatched radius keyword switches discretely
        let ck = ClipPath::circle(ShapeRadius::ClosestSide, Position::center());
        assert_eq!(ca.interpolate(&ck, 0.49, &cx), ca);
        assert_eq!(ca.interpolate(&ck, 0.5, &cx), ck);

        // None <-> shape switches discretely
        assert_eq!(
            ClipPath::none().interpolate(&ca, 0.49, &cx),
            ClipPath::none()
        );
        assert_eq!(ClipPath::none().interpolate(&ca, 0.5, &cx), ca);

        // Exact hash consistency
        assert!(ca.exact_eq(&ca.clone()));
        assert_eq!(hash_exact(&ca), hash_exact(&ca.clone()));
        assert!(!ca.exact_eq(&cb));

        // Motion::to and Motion::play integration
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let _ = m.to(k, &curve, a.clone());
        let handle = m.to(k, &curve, b.clone());
        let _ = clock.run(6); // ~100ms
        let mid_val = handle.get();
        assert_ne!(mid_val, a);
        assert_ne!(mid_val, b);
        let _ = clock.run_until_settled();
        assert_eq!(handle.get(), b);

        let k2 = key!();
        let played = m.play(k2, &curve, ca.clone(), cb.clone());
        let _ = clock.run_until_settled();
        assert_eq!(played.get(), cb);
    }

    #[test]
    fn ellipse_polygon_path_interpolation_and_edge_cases() {
        let cx = InterpolateContext::DEFAULT;

        // Ellipse matching both radii vs mismatched one axis
        let ea = ClipPath::ellipse(10.0, 20.0, Position::zero());
        let eb = ClipPath::ellipse(30.0, 40.0, Position::center());
        assert_eq!(
            ea.interpolate(&eb, 0.5, &cx),
            ClipPath::ellipse(
                20.0,
                30.0,
                Position::new(
                    LengthPercentage::fraction(0.25),
                    LengthPercentage::fraction(0.25)
                )
            )
        );
        let ek = ClipPath::ellipse(10.0, ShapeRadius::ClosestSide, Position::zero());
        assert_eq!(ea.interpolate(&ek, 0.49, &cx), ea);
        assert_eq!(ea.interpolate(&ek, 0.5, &cx), ek);

        // Polygon matching vs mismatched fill_rule / length
        let pa = ClipPath::polygon(
            FillRule::NonZero,
            [
                (LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
                (LengthPercentage::px(20.0), LengthPercentage::px(0.0)),
                (LengthPercentage::px(10.0), LengthPercentage::px(20.0)),
            ],
        );
        let pb = ClipPath::polygon(
            FillRule::NonZero,
            [
                (LengthPercentage::px(10.0), LengthPercentage::px(10.0)),
                (LengthPercentage::px(30.0), LengthPercentage::px(10.0)),
                (LengthPercentage::px(20.0), LengthPercentage::px(30.0)),
            ],
        );
        let pmid = pa.interpolate(&pb, 0.5, &cx);
        assert!(pmid.contains(Point::new(15.0, 12.0), Size::new(50.0, 50.0)));
        let peo = ClipPath::polygon(
            FillRule::EvenOdd,
            [
                (LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
                (LengthPercentage::px(20.0), LengthPercentage::px(0.0)),
                (LengthPercentage::px(10.0), LengthPercentage::px(20.0)),
            ],
        );
        assert_eq!(pa.interpolate(&peo, 0.49, &cx), pa);
        assert_eq!(pa.interpolate(&peo, 0.5, &cx), peo);

        // Path matching vs mismatched closed flag
        let path_a = PathData::builder()
            .move_to(Point::new(0.0, 0.0))
            .line_to(Point::new(20.0, 0.0))
            .line_to(Point::new(20.0, 20.0))
            .close()
            .build()
            .unwrap();
        let path_b = PathData::builder()
            .move_to(Point::new(10.0, 10.0))
            .line_to(Point::new(30.0, 10.0))
            .line_to(Point::new(30.0, 30.0))
            .close()
            .build()
            .unwrap();
        let cpa = ClipPath::path(FillRule::NonZero, path_a);
        let cpb = ClipPath::path(FillRule::NonZero, path_b);
        let cpmid = cpa.interpolate(&cpb, 0.5, &cx);
        assert!(cpmid.contains(Point::new(20.0, 10.0), Size::new(50.0, 50.0)));

        // Bounds, None/Empty rasterisation, empty/inverted rects, invalid scales
        let size = Size::new(40.0, 40.0);
        let none = ClipPath::none().resolve(size);
        assert!(none.is_none());
        assert_eq!(none.bounding_box(), None);
        assert_eq!(none.coverage_at([5.5, 5.5], 1.0), 1.0);
        let mut buf = [0_u8; 16];
        none.rasterise_alpha([0, 0, 4, 4], 1.0, &mut buf);
        assert_eq!(buf, [255_u8; 16]);
        // Inverted rect is a no-op
        none.rasterise_alpha([4, 4, 0, 0], 1.0, &mut []);

        // Degenerate polygon (< 3 vertices) -> Empty
        let degen = ClipPath::polygon(
            FillRule::NonZero,
            [(LengthPercentage::px(0.0), LengthPercentage::px(0.0))],
        )
        .resolve(size);
        assert!(degen.is_empty());
        assert_eq!(degen.coverage_at([5.5, 5.5], 1.0), 0.0);
        degen.rasterise_alpha([0, 0, 4, 4], 1.0, &mut buf);
        assert_eq!(buf, [0_u8; 16]);

        // Inset::with_corners & ClipPath::inset_rounded
        let rounded = ClipPath::inset_rounded(4.0, 6.0);
        let by_corners = ClipPath::inset(Inset::uniform(4.0).with_corners(Corners::from(6.0)));
        assert!(rounded.exact_eq(&by_corners));
        assert_eq!(hash_exact(&rounded), hash_exact(&by_corners));

        // Non-positive scale fills 0 for shapes
        let res_r = rounded.resolve(size);
        buf.fill(99);
        res_r.rasterise_alpha([0, 0, 4, 4], 0.0, &mut buf);
        assert_eq!(buf, [0_u8; 16]);
        assert_eq!(res_r.coverage_at([5.5, 5.5], f32::NAN), 0.0);

        #[cfg(feature = "svg-path")]
        {
            let parsed = ClipPath::parse_path(FillRule::NonZero, "M 0 0 L 20 0 L 20 20 Z").unwrap();
            assert!(parsed.contains(Point::new(15.0, 5.0), size));
            assert!(!parsed.contains(Point::new(5.0, 15.0), size));
        }
    }

    #[test]
    fn adversarial_a1_large_offset_and_overflowing_rounded_rect_raster() {
        // (a) Circle(50, (10_000_000, 50)): rasterise_alpha, coverage_at, and contains all agree.
        let circle_far = ClipPath::circle(50.0, Position::new(10_000_000.0, 50.0))
            .resolve(Size::new(100.0, 100.0));
        let circle_origin =
            ClipPath::circle(50.0, Position::new(50.0, 50.0)).resolve(Size::new(100.0, 100.0));
        assert!(circle_far.contains(Point::new(10_000_000.0, 50.0)));
        assert!(!circle_far.contains(Point::new(9_999_949.0, 50.0)));

        let mut far_buf = vec![0_u8; 110 * 100];
        let mut ref_buf = vec![0_u8; 110 * 100];
        circle_far.rasterise_alpha([9_999_945, 0, 10_000_055, 100], 1.0, &mut far_buf);
        circle_origin.rasterise_alpha([-5, 0, 105, 100], 1.0, &mut ref_buf);
        assert_eq!(
            far_buf, ref_buf,
            "far circle raster must match origin circle raster bit-for-bit"
        );
        // Centre pixel is 255 and coverage_at agrees.
        assert_eq!(far_buf[50 * 110 + 55], 255);
        assert_eq!(circle_far.coverage_at([10_000_000.0, 50.0], 1.0), 1.0);
        // Left edge x = 9_999_950: coverage_at matches origin circle at x = 0.0 (~0.5).
        let edge_cov_far = circle_far.coverage_at([9_999_950.0, 50.0], 1.0);
        let edge_cov_ref = circle_origin.coverage_at([0.0, 50.0], 1.0);
        assert!(
            (edge_cov_far - edge_cov_ref).abs() < 1e-4,
            "edge coverage mismatch: far={edge_cov_far}, ref={edge_cov_ref}"
        );

        // (b) Inset::uniform(0) on 20_000_000 × 100: rasterise_alpha == coverage_at.
        let huge_inset =
            ClipPath::inset(Inset::uniform(0.0)).resolve(Size::new(20_000_000.0, 100.0));
        let mut strip = vec![0_u8; 20 * 10];
        huge_inset.rasterise_alpha([19_999_990, 45, 20_000_010, 55], 1.0, &mut strip);
        for col in 0..20 {
            let expected = if col < 10 { 255 } else { 0 };
            assert_eq!(strip[5 * 20 + col], expected, "col {col}");
        }
        assert_eq!(huge_inset.coverage_at([19_999_998.0, 50.5], 1.0), 1.0);
        assert_eq!(huge_inset.coverage_at([20_000_000.0, 50.5], 1.0), 0.5);
        assert_eq!(huge_inset.coverage_at([20_000_002.0, 50.5], 1.0), 0.0);

        // (c) Inset::new(0.25, 0, 0, 0.25) on 3e38 × 3e38 at scale = 2.0.
        let overflow_inset = ClipPath::inset(Inset::new(0.25, 0.0, 0.0, 0.25))
            .resolve(Size::new(3e38_f32, 3e38_f32));
        let mut tile = [0_u8; 4];
        overflow_inset.rasterise_alpha([0, 0, 2, 2], 2.0, &mut tile);
        assert_eq!(tile, [64, 128, 128, 255]);
        assert_eq!(overflow_inset.coverage_at([1.5, 1.5], 2.0), 1.0);
        assert_eq!(overflow_inset.coverage_at([0.5, 0.5], 2.0), 0.25);

        // Rounded corner near origin on 3e38 × 3e38 at scale = 2.0 preserves TL arc
        // and does not drag clamped TR/BR/BL arcs into [0, 0, 4, 4].
        let overflow_rounded = ClipPath::inset(Inset::new(0.25, 0.0, 0.0, 0.25).with_radius(10.0))
            .resolve(Size::new(3e38_f32, 3e38_f32));
        let finite_rounded = ClipPath::inset(Inset::new(0.25, 0.0, 0.0, 0.25).with_radius(10.0))
            .resolve(Size::new(1000.0, 1000.0));
        let mut ov_buf = [0_u8; 16];
        let mut fin_buf = [0_u8; 16];
        overflow_rounded.rasterise_alpha([0, 0, 4, 4], 2.0, &mut ov_buf);
        finite_rounded.rasterise_alpha([0, 0, 4, 4], 2.0, &mut fin_buf);
        assert_eq!(ov_buf, fin_buf);

        // Giant-radius circle (r > 1_000_000) straddling pixel uses exact f64 fallback.
        let giant = ClipPath::circle(2_000_000.0, Position::new(2_000_000.0, 2_000_000.0))
            .resolve(Size::new(100.0, 100.0));
        // Point near the 45-degree boundary: (2e6 * (1 - 1/sqrt(2))) ≈ 585_786.44
        let mut giant_buf = [0_u8; 9];
        giant.rasterise_alpha([585_785, 585_785, 585_788, 585_788], 1.0, &mut giant_buf);
        assert_eq!(giant_buf[0], 0); // outside corner cut-away
        assert_eq!(giant_buf[8], 255); // inside circle
        assert!(giant_buf[4] > 0 && giant_buf[4] < 255); // anti-aliased arc pixel
    }

    #[test]
    fn adversarial_a2_exact_cubic_and_polygon_bounds() {
        let size = Size::new(100.0, 100.0);

        // (1) 100×100 cubic arch with exact peak at y = 75.0 (sampled bounds underestimate ~74.966).
        let arch = PathData::builder()
            .move_to(Point::new(0.0, 0.0))
            .cubic_to(
                Point::new(0.0, 100.0),
                Point::new(100.0, 100.0),
                Point::new(100.0, 0.0),
            )
            .close()
            .build()
            .unwrap();
        let res_arch = ClipPath::path(FillRule::NonZero, arch).resolve(size);
        assert!(res_arch.contains(Point::new(50.0, 74.98)));
        assert!(
            res_arch.intersects_rect(Rectangle::new(Point::new(49.0, 74.97), Size::new(2.0, 1.0)))
        );
        let arch_bb = res_arch.bounding_box().expect("arch bounds");
        assert!(arch_bb.y + arch_bb.height >= 75.0);

        // (2) 1_000_000 asymmetric cubic with exact peak at (37037.037, 444444.44).
        let asym = PathData::builder()
            .move_to(Point::new(0.0, 0.0))
            .cubic_to(
                Point::new(0.0, 1_000_000.0),
                Point::new(0.0, 0.0),
                Point::new(1_000_000.0, 0.0),
            )
            .close()
            .build()
            .unwrap();
        let res_asym = ClipPath::path(FillRule::NonZero, asym).resolve(size);
        assert!(res_asym.contains(Point::new(37_037.5, 444_441.5)));
        assert!(res_asym.intersects_rect(Rectangle::new(
            Point::new(37_030.0, 444_440.0),
            Size::new(14.0, 3.0)
        )));
        let asym_bb = res_asym.bounding_box().expect("asym bounds");
        assert!(f64::from(asym_bb.y) + f64::from(asym_bb.height) >= 444_444.44);

        // (3) Large-offset polygon x = 100_000_005..100_000_050 (100_000_005 rounds up to 100_000_008 in f32).
        let poly = ClipPath::polygon(
            FillRule::NonZero,
            [
                (
                    LengthPercentage::from(Offset::new(5.0, 1.0)),
                    LengthPercentage::px(0.0),
                ),
                (
                    LengthPercentage::from(Offset::new(50.0, 1.0)),
                    LengthPercentage::px(0.0),
                ),
                (
                    LengthPercentage::from(Offset::new(50.0, 1.0)),
                    LengthPercentage::px(50.0),
                ),
                (
                    LengthPercentage::from(Offset::new(5.0, 1.0)),
                    LengthPercentage::px(50.0),
                ),
            ],
        );
        let res_poly = poly.resolve(Size::new(100_000_000.0, 100.0));
        assert!(res_poly.intersects_rect(Rectangle::new(
            Point::new(100_000_000.0, 10.0),
            Size::new(8.0, 10.0)
        )));
        let poly_bb = res_poly.bounding_box().expect("poly bounds");
        assert!(f64::from(poly_bb.x) <= 100_000_005.0);
        assert!(f64::from(poly_bb.x) + f64::from(poly_bb.width) >= 100_000_050.0);
    }

    #[test]
    fn adversarial_a3_collapsed_far_circle_and_ellipse() {
        let size = Size::new(100.0, 100.0);
        let circle = ClipPath::circle(10.0, Position::new(1e20_f32, 50.0)).resolve(size);
        assert!(circle.is_empty());
        assert!(!circle.contains(Point::new(1e20_f32, 40.0)));

        let ellipse = ClipPath::ellipse(10.0, 10.0, Position::new(1e20_f32, 50.0)).resolve(size);
        assert!(ellipse.is_empty());
        assert!(!ellipse.contains(Point::new(1e20_f32, 40.0)));
    }

    /// Builds a multi-subpath [`PathData`] from axis-aligned rectangles
    /// `([x0, y0, x1, y1], clockwise)`.
    fn path_from_rects(rects: &[([f32; 4], bool)]) -> PathData {
        let mut b = PathData::builder();
        for &([x0, y0, x1, y1], cw) in rects {
            b = if cw {
                b.move_to(Point::new(x0, y0))
                    .line_to(Point::new(x1, y0))
                    .line_to(Point::new(x1, y1))
                    .line_to(Point::new(x0, y1))
                    .close()
            } else {
                b.move_to(Point::new(x0, y0))
                    .line_to(Point::new(x0, y1))
                    .line_to(Point::new(x1, y1))
                    .line_to(Point::new(x1, y0))
                    .close()
            };
        }
        b.build().expect("valid multi-rect path")
    }

    /// Builds a multi-subpath [`PathData`] from polygonal point slices.
    fn path_from_polys(polys: &[&[[f32; 2]]]) -> PathData {
        let mut b = PathData::builder();
        for &poly in polys {
            let Some(&first) = poly.first() else {
                continue;
            };
            b = b.move_to(Point::new(first[0], first[1]));
            for &pt in &poly[1..] {
                b = b.line_to(Point::new(pt[0], pt[1]));
            }
            b = b.close();
        }
        b.build().expect("valid multi-polygon path")
    }

    #[test]
    fn abutting_vertical_and_horizontal_subpaths_have_no_seams() {
        let size = Size::new(24.0, 24.0);
        let rect = [0, 0, 20, 20];

        // 1. Vertical subpixel seam at x = 10.5 (opposite and same winding, both rules).
        for second_cw in [false, true] {
            let path = path_from_rects(&[
                ([2.0, 2.0, 10.5, 18.0], true),
                ([10.5, 2.0, 18.0, 18.0], second_cw),
            ]);
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let res = ClipPath::path(rule, path.clone()).resolve(size);
                assert_raster_matches_reference_and_is_tile_invariant(
                    "vertical_subpixel_seam",
                    &res,
                    rect,
                    1.0,
                    2,
                );
                let mut buf = vec![0_u8; 20 * 20];
                res.rasterise_alpha(rect, 1.0, &mut buf);
                for y in 2..18_usize {
                    assert_eq!(
                        buf[y * 20 + 10],
                        255,
                        "vertical subpixel seam at y={y} (second_cw={second_cw}, {rule:?})"
                    );
                    assert_eq!(res.coverage_at([10.5, y as f32 + 0.5], 1.0), 1.0);
                    assert!(res.contains(Point::new(10.5, y as f32 + 0.5)));
                }
            }
        }

        // 2. Vertical integer logical seam at x = 11 under HiDPI scale = 1.5 (device x = 16.5).
        for second_cw in [false, true] {
            let path = path_from_rects(&[
                ([2.0, 2.0, 11.0, 18.0], true),
                ([11.0, 2.0, 20.0, 18.0], second_cw),
            ]);
            let dev_rect = [0, 0, 36, 30];
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let res = ClipPath::path(rule, path.clone()).resolve(size);
                assert_raster_matches_reference_and_is_tile_invariant(
                    "vertical_hidpi_1_5x_seam",
                    &res,
                    dev_rect,
                    1.5,
                    2,
                );
                let mut buf = vec![0_u8; 36 * 30];
                res.rasterise_alpha(dev_rect, 1.5, &mut buf);
                for dy in 3..27_usize {
                    assert_eq!(
                        buf[dy * 36 + 16],
                        255,
                        "HiDPI 1.5x seam at dy={dy} (second_cw={second_cw}, {rule:?})"
                    );
                    assert_eq!(res.coverage_at([16.5, dy as f32 + 0.5], 1.5), 1.0);
                }
                assert!(res.contains(Point::new(11.0, 10.0)));
            }
        }

        // 3. Horizontal subpixel seam at y = 10.5 (opposite and same winding, both rules).
        for second_cw in [false, true] {
            let path = path_from_rects(&[
                ([2.0, 2.0, 18.0, 10.5], true),
                ([2.0, 10.5, 18.0, 18.0], second_cw),
            ]);
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let res = ClipPath::path(rule, path.clone()).resolve(size);
                assert_raster_matches_reference_and_is_tile_invariant(
                    "horizontal_subpixel_seam",
                    &res,
                    rect,
                    1.0,
                    2,
                );
                let mut buf = vec![0_u8; 20 * 20];
                res.rasterise_alpha(rect, 1.0, &mut buf);
                for x in 2..18_usize {
                    assert_eq!(
                        buf[10 * 20 + x],
                        255,
                        "horizontal subpixel seam at x={x} (second_cw={second_cw}, {rule:?})"
                    );
                    assert_eq!(res.coverage_at([x as f32 + 0.5, 10.5], 1.0), 1.0);
                    assert!(res.contains(Point::new(x as f32 + 0.5, 10.5)));
                }
            }
        }
    }

    #[test]
    fn abutting_diagonal_and_grid_subpaths_have_no_seams() {
        let size = Size::new(24.0, 24.0);
        let rect = [0, 0, 20, 20];

        // 1. Diagonal seam at integer 1x coords (opposite and same winding, both rules).
        let tri_upper: [[f32; 2]; 3] = [[2.0, 2.0], [18.0, 2.0], [18.0, 18.0]];
        let tri_lower_opp: [[f32; 2]; 3] = [[2.0, 2.0], [2.0, 18.0], [18.0, 18.0]];
        let tri_lower_same: [[f32; 2]; 3] = [[2.0, 2.0], [18.0, 18.0], [2.0, 18.0]];
        for (label, lower) in [
            ("diagonal_opposite", &tri_lower_opp),
            ("diagonal_same", &tri_lower_same),
        ] {
            let path = path_from_polys(&[&tri_upper, lower]);
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let res = ClipPath::path(rule, path.clone()).resolve(size);
                assert_raster_matches_reference_and_is_tile_invariant(label, &res, rect, 1.0, 2);
                let mut buf = vec![0_u8; 20 * 20];
                res.rasterise_alpha(rect, 1.0, &mut buf);
                for d in 2..18_usize {
                    assert_eq!(
                        buf[d * 20 + d],
                        255,
                        "{label} diagonal pixel ({d}, {d}) for {rule:?}"
                    );
                    assert_eq!(res.coverage_at([d as f32 + 0.5, d as f32 + 0.5], 1.0), 1.0);
                    assert!(res.contains(Point::new(d as f32 + 0.5, d as f32 + 0.5)));
                }
                assert!(res.contains(Point::new(10.0, 10.0)));
            }
        }

        // 2. 2×2 grid of 4 abutting squares with alternating CW/CCW winding meeting at (10.5, 10.5).
        let grid_path = path_from_rects(&[
            ([2.0, 2.0, 10.5, 10.5], true),
            ([10.5, 2.0, 18.0, 10.5], false),
            ([2.0, 10.5, 10.5, 18.0], false),
            ([10.5, 10.5, 18.0, 18.0], true),
        ]);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let res = ClipPath::path(rule, grid_path.clone()).resolve(size);
            assert_raster_matches_reference_and_is_tile_invariant(
                "grid_2x2_alternating",
                &res,
                rect,
                1.0,
                2,
            );
            let mut buf = vec![0_u8; 20 * 20];
            res.rasterise_alpha(rect, 1.0, &mut buf);
            for y in 2..18_usize {
                for x in 2..18_usize {
                    assert_eq!(
                        buf[y * 20 + x],
                        255,
                        "2x2 alternating grid pixel ({x}, {y}) for {rule:?}"
                    );
                }
            }
            assert_eq!(res.coverage_at([10.5, 10.5], 1.0), 1.0);
            assert!(res.contains(Point::new(10.5, 10.5)));
            assert!(res.contains(Point::new(10.5, 6.0)));
            assert!(res.contains(Point::new(6.0, 10.5)));
        }
    }

    #[test]
    fn overlapping_and_coincident_subpaths() {
        let size = Size::new(40.0, 40.0);
        let rect = [0, 0, 20, 20];

        // 1. Overlapping opposite-winding subpaths: [2..10.75] CW + [10.25..18] CCW.
        //    Overlap strip [10.25..10.75] has net winding 0 (outside under both rules),
        //    so pixel x = 10 has 50% coverage (128).
        let opp_overlap = path_from_rects(&[
            ([2.0, 2.0, 10.75, 18.0], true),
            ([10.25, 2.0, 18.0, 18.0], false),
        ]);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let res = ClipPath::path(rule, opp_overlap.clone()).resolve(size);
            assert_raster_matches_reference_and_is_tile_invariant(
                "opp_overlap",
                &res,
                rect,
                1.0,
                2,
            );
            let mut buf = vec![0_u8; 20 * 20];
            res.rasterise_alpha(rect, 1.0, &mut buf);
            assert_eq!(buf[10 * 20 + 10], 128);
            assert!((res.coverage_at([10.5, 10.5], 1.0) - 0.5).abs() < 1e-4);
            assert!(res.contains(Point::new(10.1, 10.0)));
            assert!(!res.contains(Point::new(10.5, 10.0)));
            assert!(res.contains(Point::new(10.9, 10.0)));
        }

        // 2. Coincident ×2 same-winding subpaths [4.5..16.5] × [4..16].
        let coinc2 = path_from_rects(&[
            ([4.5, 4.0, 16.5, 16.0], true),
            ([4.5, 4.0, 16.5, 16.0], true),
        ]);
        let res_eo = ClipPath::path(FillRule::EvenOdd, coinc2.clone()).resolve(size);
        let mut buf = vec![99_u8; 20 * 20];
        res_eo.rasterise_alpha(rect, 1.0, &mut buf);
        assert!(
            buf.iter().all(|&a| a == 0),
            "coincident x2 EvenOdd must produce zero phantom bar"
        );
        assert_eq!(res_eo.coverage_at([4.5, 10.5], 1.0), 0.0);
        assert_eq!(res_eo.coverage_at([10.5, 10.5], 1.0), 0.0);
        assert!(!res_eo.contains(Point::new(10.0, 10.0)));

        let res_nz = ClipPath::path(FillRule::NonZero, coinc2).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant("coinc2_nz", &res_nz, rect, 1.0, 2);
        res_nz.rasterise_alpha(rect, 1.0, &mut buf);
        assert_eq!(buf[10 * 20 + 4], 128);
        assert_eq!(buf[10 * 20 + 10], 255);
        assert!((res_nz.coverage_at([4.5, 10.5], 1.0) - 0.5).abs() < 1e-4);
        assert!(res_nz.contains(Point::new(10.0, 10.0)));
    }

    #[test]
    fn staggered_and_triple_overlapping_subpaths() {
        let size = Size::new(40.0, 40.0);
        let rect = [0, 0, 20, 20];
        let mut buf = vec![0_u8; 20 * 20];

        // 1. Staggered ×2 same-winding subpaths: [4.2..16] + [4.4..16].
        //    Pixel x = 4: EvenOdd covers [4.2..4.4] = 0.2 (51); NonZero covers [4.2..5.0] = 0.8 (204).
        let staggered = path_from_rects(&[
            ([4.2, 4.0, 16.0, 16.0], true),
            ([4.4, 4.0, 16.0, 16.0], true),
        ]);
        let res_eo = ClipPath::path(FillRule::EvenOdd, staggered.clone()).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant(
            "staggered_eo",
            &res_eo,
            rect,
            1.0,
            2,
        );
        res_eo.rasterise_alpha(rect, 1.0, &mut buf);
        assert_eq!(buf[10 * 20 + 4], 51);
        assert_eq!(buf[10 * 20 + 10], 0);
        assert!(res_eo.contains(Point::new(4.3, 10.0)));
        assert!(!res_eo.contains(Point::new(10.0, 10.0)));

        let res_nz = ClipPath::path(FillRule::NonZero, staggered).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant(
            "staggered_nz",
            &res_nz,
            rect,
            1.0,
            2,
        );
        res_nz.rasterise_alpha(rect, 1.0, &mut buf);
        assert_eq!(buf[10 * 20 + 4], 204);
        assert_eq!(buf[10 * 20 + 10], 255);
        assert!(res_nz.contains(Point::new(4.3, 10.0)));
        assert!(res_nz.contains(Point::new(10.0, 10.0)));

        // 2. Staggered ×3 and coincident ×3 same-winding subpaths under EvenOdd & NonZero.
        //    Staggered ×3 at [4.0, 4 + 1/3, 4 + 2/3]: EvenOdd covers 2/3 of pixel 4 (170).
        let triple_stagger = path_from_rects(&[
            ([4.0, 4.0, 16.0, 16.0], true),
            ([4.0 + 1.0 / 3.0, 4.0, 16.0, 16.0], true),
            ([4.0 + 2.0 / 3.0, 4.0, 16.0, 16.0], true),
        ]);
        let res_eo = ClipPath::path(FillRule::EvenOdd, triple_stagger.clone()).resolve(size);
        assert_raster_matches_reference_and_is_tile_invariant(
            "triple_stagger_eo",
            &res_eo,
            rect,
            1.0,
            2,
        );
        res_eo.rasterise_alpha(rect, 1.0, &mut buf);
        assert_eq!(buf[10 * 20 + 4], 170);
        assert_eq!(buf[10 * 20 + 10], 255);
        assert!((res_eo.coverage_at([4.5, 10.5], 1.0) - (2.0 / 3.0)).abs() < 1e-3);
        assert!(res_eo.contains(Point::new(10.0, 10.0)));

        let res_nz = ClipPath::path(FillRule::NonZero, triple_stagger).resolve(size);
        res_nz.rasterise_alpha(rect, 1.0, &mut buf);
        assert_eq!(buf[10 * 20 + 4], 255);
        assert_eq!(buf[10 * 20 + 10], 255);

        let coinc3 = path_from_rects(&[
            ([4.5, 4.0, 16.5, 16.0], true),
            ([4.5, 4.0, 16.5, 16.0], true),
            ([4.5, 4.0, 16.5, 16.0], true),
        ]);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let res = ClipPath::path(rule, coinc3.clone()).resolve(size);
            res.rasterise_alpha(rect, 1.0, &mut buf);
            assert_eq!(buf[10 * 20 + 4], 128);
            assert_eq!(buf[10 * 20 + 10], 255);
            assert!(res.contains(Point::new(10.0, 10.0)));
        }
    }

    #[test]
    fn overlapping_cubic_bezier_circles() {
        let size = Size::new(40.0, 40.0);
        let r = 12.0_f32;
        let k = 0.552_284_8 * r;
        let mut cb = PathData::builder();
        for cx in [14.0_f32, 26.0_f32] {
            let cy = 20.0_f32;
            cb = cb
                .move_to(Point::new(cx, cy - r))
                .cubic_to(
                    Point::new(cx + k, cy - r),
                    Point::new(cx + r, cy - k),
                    Point::new(cx + r, cy),
                )
                .cubic_to(
                    Point::new(cx + r, cy + k),
                    Point::new(cx + k, cy + r),
                    Point::new(cx, cy + r),
                )
                .cubic_to(
                    Point::new(cx - k, cy + r),
                    Point::new(cx - r, cy + k),
                    Point::new(cx - r, cy),
                )
                .cubic_to(
                    Point::new(cx - r, cy - k),
                    Point::new(cx - k, cy - r),
                    Point::new(cx, cy - r),
                )
                .close();
        }
        let two_circles = cb.build().expect("valid two cubic circles");
        let full_rect = [0, 0, 40, 40];
        for (label, rule) in [
            ("two_cubic_circles_nz", FillRule::NonZero),
            ("two_cubic_circles_eo", FillRule::EvenOdd),
        ] {
            let res = ClipPath::path(rule, two_circles.clone()).resolve(size);
            assert_raster_matches_reference_and_is_tile_invariant(label, &res, full_rect, 1.0, 2);
            let mut buf = vec![0_u8; 40 * 40];
            res.rasterise_alpha(full_rect, 1.0, &mut buf);
            let want_overlap = if rule == FillRule::NonZero { 255 } else { 0 };
            assert_eq!(buf[20 * 40 + 20], want_overlap, "{label} overlap centre");
            assert_eq!(
                res.contains(Point::new(20.0, 20.0)),
                rule == FillRule::NonZero
            );
            assert_eq!(buf[20 * 40 + 8], 255, "{label} left lobe");
            assert_eq!(buf[20 * 40 + 32], 255, "{label} right lobe");
        }
    }

    #[test]
    fn starburst_crossing_cap_is_bounded_tile_invariant_and_accurate() {
        // 28 thin hourglass bows crossing inside scanline y = 20 (> 256 crossings
        // in one slab, triggering the uniform 16-sub-slab starburst fallback).
        let mut b = PathData::builder();
        let n = 28_usize;
        for i in 0..n {
            let t = i as f32 / (n - 1) as f32;
            let x_top = 4.0 + t * 32.0;
            let x_bot = 36.0 - t * 32.0;
            // Slightly perturb the vertical midpoint so edges cross inside (20.0, 21.0).
            let y_top = 4.0;
            let y_bot = 37.0 + (i as f32) * 0.01;
            b = b
                .move_to(Point::new(x_top - 1.0, y_top))
                .line_to(Point::new(x_top + 1.0, y_top))
                .line_to(Point::new(x_bot + 1.0, y_bot))
                .line_to(Point::new(x_bot - 1.0, y_bot))
                .close();
        }
        let starburst = b.build().expect("valid starburst path");
        let size = Size::new(40.0, 40.0);
        let rect = [0, 0, 40, 40];

        for (label, rule) in [
            ("starburst_nz", FillRule::NonZero),
            ("starburst_eo", FillRule::EvenOdd),
        ] {
            let res = ClipPath::path(rule, starburst.clone()).resolve(size);
            let mut full = vec![0_u8; 40 * 40];
            res.rasterise_alpha(rect, 1.0, &mut full);

            // Bit-exact tile invariance even when the crossing cap triggers.
            let xs = [0, 13, 27, 40];
            let ys = [0, 19, 22, 40];
            for ty in ys.windows(2) {
                for tx in xs.windows(2) {
                    let sub = [tx[0], ty[0], tx[1], ty[1]];
                    let sw = (sub[2] - sub[0]) as usize;
                    let sh = (sub[3] - sub[1]) as usize;
                    let mut tile = vec![0_u8; sw * sh];
                    res.rasterise_alpha(sub, 1.0, &mut tile);
                    for r in 0..sh {
                        let fy = sub[1] as usize + r;
                        let fx = sub[0] as usize;
                        assert_eq!(
                            &tile[r * sw..(r + 1) * sw],
                            &full[fy * 40 + fx..fy * 40 + fx + sw],
                            "{label}: tile {sub:?} row {r} diverged"
                        );
                    }
                }
            }

            // Away from the pinch row (rows 6..14), exact crossing subdivision holds
            // and matches 32×32 reference within 2/255.
            assert_raster_matches_reference_and_is_tile_invariant(
                label,
                &res,
                [0, 6, 40, 14],
                1.0,
                2,
            );
            // Exterior corner is 0.
            assert_eq!(full[0], 0);
            // Pinch centre (20, 20) has non-zero coverage under NonZero.
            if rule == FillRule::NonZero {
                assert!(
                    full[20 * 40 + 20] > 200,
                    "starburst centre should be covered"
                );
            }
        }
    }
}
