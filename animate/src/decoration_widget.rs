//! A standalone widget that renders an animated [`DecorationLine`] through
//! `iced_graphics::geometry`.
//!
//! See [`decoration()`].

use std::cell::RefCell;

use iced_core::widget::{Tree, tree};
use iced_core::{
    Element, Layout, Length, Point, Rectangle, Size, Vector, Widget, layout, mouse, renderer,
};
use iced_graphics::geometry;

use crate::decoration::DecorationLine;
use crate::{Anim, AnimLength, Tier};

/// Default line axis of a [`Decoration`] widget when explicit
/// [`endpoints`](Decoration::endpoints) are not set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum DecorationOrientation {
    /// Horizontal line centred vertically from `(0, height / 2)` to
    /// `(width, height / 2)`.
    #[default]
    Horizontal,
    /// Vertical line centred horizontally from `(width / 2, 0)` to
    /// `(width / 2, height)`.
    Vertical,
}

/// Creates a widget that draws `line` (solid, double, dotted, dashed, or wavy),
/// resolving any animation on the frame being painted and caching its
/// tessellated geometry while at rest.
///
/// ```ignore
/// use iced::Color;
/// use iced_animate::decoration::DecorationLine;
/// use iced_animate::widget::decoration;
///
/// let underline = decoration(DecorationLine::wavy(2.0, Color::from_rgb(0.9, 0.2, 0.2)))
///     .width(160.0);
/// ```
#[must_use]
pub fn decoration(line: impl Into<Anim<DecorationLine>>) -> Decoration {
    Decoration::new(line.into())
}

/// A widget that renders an animated [`DecorationLine`] with `Tier::Paint`
/// cached geometry.
#[derive(Debug)]
pub struct Decoration {
    line: Anim<DecorationLine>,
    width: Option<AnimLength>,
    height: Option<AnimLength>,
    orientation: DecorationOrientation,
    endpoints: Option<(Point, Point)>,
}

impl Decoration {
    /// Creates a horizontal decoration widget for `line`.
    #[must_use]
    pub fn new(line: impl Into<Anim<DecorationLine>>) -> Self {
        Self {
            line: line.into(),
            width: None,
            height: None,
            orientation: DecorationOrientation::Horizontal,
            endpoints: None,
        }
    }

    /// Sets the widget width, which may be animated.
    #[must_use]
    pub fn width(mut self, width: impl Into<AnimLength>) -> Self {
        self.width = Some(width.into());
        self
    }

    /// Sets the widget height, which may be animated.
    #[must_use]
    pub fn height(mut self, height: impl Into<AnimLength>) -> Self {
        self.height = Some(height.into());
        self
    }

    /// Sets the line axis ([`Horizontal`](DecorationOrientation::Horizontal) by
    /// default). Ignored when explicit [`endpoints`](Self::endpoints) are set.
    #[must_use]
    pub const fn orientation(mut self, orientation: DecorationOrientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Draws the decoration between explicit widget-local endpoints `start` and
    /// `end`, overriding [`orientation`](Self::orientation).
    #[must_use]
    pub const fn endpoints(mut self, start: Point, end: Point) -> Self {
        self.endpoints = Some((start, end));
        self
    }

    /// `true` while the decoration line or either animated dimension is in
    /// motion.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        self.line.is_animating()
            || self.width.as_ref().is_some_and(AnimLength::is_animating)
            || self.height.as_ref().is_some_and(AnimLength::is_animating)
    }

    fn default_cross_extent(&self) -> f32 {
        (2.0 * self.line.target().perpendicular_extent())
            .ceil()
            .max(1.0)
    }

    fn resolve_lengths(&self) -> (Length, Length) {
        let default_w = match (self.endpoints, self.orientation) {
            (None, DecorationOrientation::Vertical) => Length::Fixed(self.default_cross_extent()),
            _ => Length::Fill,
        };
        let default_h = match (self.endpoints, self.orientation) {
            (None, DecorationOrientation::Horizontal) => Length::Fixed(self.default_cross_extent()),
            _ => Length::Fill,
        };
        (
            self.width.as_ref().map_or(default_w, AnimLength::resolve),
            self.height.as_ref().map_or(default_h, AnimLength::resolve),
        )
    }

    fn hint_lengths(&self) -> (Length, Length) {
        let default_w = match (self.endpoints, self.orientation) {
            (None, DecorationOrientation::Vertical) => Length::Fixed(self.default_cross_extent()),
            _ => Length::Fill,
        };
        let default_h = match (self.endpoints, self.orientation) {
            (None, DecorationOrientation::Horizontal) => Length::Fixed(self.default_cross_extent()),
            _ => Length::Fill,
        };
        (
            self.width.as_ref().map_or(default_w, AnimLength::size_hint),
            self.height
                .as_ref()
                .map_or(default_h, AnimLength::size_hint),
        )
    }

    fn mark_tiers(&self) {
        if let Some(width) = &self.width {
            width.mark_layout_tier();
        }
        if let Some(height) = &self.height {
            height.mark_layout_tier();
        }
        self.line.mark_tier(Tier::Paint);
    }

    fn resolve_endpoints(&self, size: Size) -> (Point, Point) {
        if let Some((start, end)) = self.endpoints {
            return (start, end);
        }
        match self.orientation {
            DecorationOrientation::Horizontal => (
                Point::new(0.0, size.height * 0.5),
                Point::new(size.width, size.height * 0.5),
            ),
            DecorationOrientation::Vertical => (
                Point::new(size.width * 0.5, 0.0),
                Point::new(size.width * 0.5, size.height),
            ),
        }
    }
}

#[derive(Debug, Clone)]
struct CacheKey {
    size: [u32; 2],
    start: [u32; 2],
    end: [u32; 2],
    line: DecorationLine,
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size
            && self.start == other.start
            && self.end == other.end
            && self.line.exact_eq(&other.line)
    }
}

impl Eq for CacheKey {}

struct State<Renderer: geometry::Renderer> {
    cache: geometry::Cache<Renderer>,
    key: RefCell<Option<CacheKey>>,
}

impl<Renderer: geometry::Renderer> State<Renderer> {
    fn new() -> Self {
        Self {
            cache: geometry::Cache::new(),
            key: RefCell::new(None),
        }
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer> for Decoration
where
    Renderer: geometry::Renderer + 'static,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State<Renderer>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::<Renderer>::new())
    }

    fn size(&self) -> Size<Length> {
        let (w, h) = self.resolve_lengths();
        Size::new(w, h)
    }

    fn size_hint(&self) -> Size<Length> {
        let (w, h) = self.hint_lengths();
        Size::new(w, h)
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.mark_tiers();
        let (w, h) = self.resolve_lengths();
        layout::atomic(limits, w, h)
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        if bounds.width < 1.0 || bounds.height < 1.0 || bounds.intersection(viewport).is_none() {
            return;
        }

        let line = self.line.get();
        if line.is_invisible() {
            return;
        }

        let size = bounds.size();
        let (start, end) = self.resolve_endpoints(size);
        let key = CacheKey {
            size: [size.width.to_bits(), size.height.to_bits()],
            start: [start.x.to_bits(), start.y.to_bits()],
            end: [end.x.to_bits(), end.y.to_bits()],
            line: line.clone(),
        };

        let state = tree.state.downcast_ref::<State<Renderer>>();
        let mut cached_key = state.key.borrow_mut();
        if cached_key.as_ref() != Some(&key) {
            *cached_key = Some(key);
            state.cache.clear();
        }
        drop(cached_key);

        let geometry = state.cache.draw(renderer, size, |frame| {
            line.draw(frame, start, end);
        });

        let paint = |renderer: &mut Renderer| {
            renderer.with_translation(Vector::new(bounds.x, bounds.y), |renderer| {
                renderer.draw_geometry(geometry);
            });
        };

        if line.clip_ends() {
            let clip = if (start.y - end.y).abs() < 1e-4 {
                Rectangle::new(
                    Point::new(bounds.x + start.x.min(end.x), bounds.y),
                    Size::new((end.x - start.x).abs(), bounds.height),
                )
            } else if (start.x - end.x).abs() < 1e-4 {
                Rectangle::new(
                    Point::new(bounds.x, bounds.y + start.y.min(end.y)),
                    Size::new(bounds.width, (end.y - start.y).abs()),
                )
            } else {
                bounds
            };
            renderer.with_layer(clip, paint);
        } else {
            paint(renderer);
        }
    }
}

impl<'a, Message, Theme, Renderer> From<Decoration> for Element<'a, Message, Theme, Renderer>
where
    Renderer: geometry::Renderer + 'static,
    Message: 'a,
    Theme: 'a,
{
    fn from(widget: Decoration) -> Self {
        Element::new(widget)
    }
}
