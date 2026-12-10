//! A standalone widget that renders an animated [`DecorationLine`] through
//! `iced_graphics::geometry`.
//!
//! See [`decoration()`].

use std::cell::RefCell;

use iced_core::widget::{Tree, tree};
use iced_core::{
    Clipboard, Element, Event, Layout, Length, Point, Rectangle, Shell, Size, Vector, Widget,
    layout, mouse, renderer,
};
use iced_graphics::geometry;

use crate::decoration::DecorationLine;
use crate::value::{DrivenTracker, combine_driven_versions};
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

/// A widget that renders an animated [`DecorationLine`] with cached geometry
/// (`Tier::Paint` when explicitly sized or given endpoints; `Tier::Layout`
/// when the cross axis defaults to the line's extent).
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

    const fn uses_default_cross_extent(&self) -> bool {
        if self.endpoints.is_some() {
            return false;
        }
        match self.orientation {
            DecorationOrientation::Horizontal => self.height.is_none(),
            DecorationOrientation::Vertical => self.width.is_none(),
        }
    }

    fn default_cross_extent(&self) -> f32 {
        (2.0 * self.line.target().perpendicular_extent())
            .ceil()
            .max(1.0)
    }

    fn resolve_lengths(&self) -> (Length, Length) {
        let width = self.width.as_ref().map_or_else(
            || match (self.endpoints, self.orientation) {
                (None, DecorationOrientation::Vertical) => {
                    Length::Fixed(self.default_cross_extent())
                }
                _ => Length::Fill,
            },
            AnimLength::resolve,
        );
        let height = self.height.as_ref().map_or_else(
            || match (self.endpoints, self.orientation) {
                (None, DecorationOrientation::Horizontal) => {
                    Length::Fixed(self.default_cross_extent())
                }
                _ => Length::Fill,
            },
            AnimLength::resolve,
        );
        (width, height)
    }

    fn hint_lengths(&self) -> (Length, Length) {
        let width = self.width.as_ref().map_or_else(
            || match (self.endpoints, self.orientation) {
                (None, DecorationOrientation::Vertical) => {
                    Length::Fixed(self.default_cross_extent())
                }
                _ => Length::Fill,
            },
            AnimLength::size_hint,
        );
        let height = self.height.as_ref().map_or_else(
            || match (self.endpoints, self.orientation) {
                (None, DecorationOrientation::Horizontal) => {
                    Length::Fixed(self.default_cross_extent())
                }
                _ => Length::Fill,
            },
            AnimLength::size_hint,
        );
        (width, height)
    }

    fn mark_tiers(&self) {
        if let Some(width) = &self.width {
            width.mark_layout_tier();
        }
        if let Some(height) = &self.height {
            height.mark_layout_tier();
        }
        let line_tier = if self.uses_default_cross_extent() {
            Tier::Layout
        } else {
            Tier::Paint
        };
        self.line.mark_tier(line_tier);
    }

    fn driven_versions(&self) -> (Option<u64>, Option<u64>) {
        let line_version = self.line.driven_version();
        let line_in_layout = self.uses_default_cross_extent();
        let layout = combine_driven_versions(&[
            self.width.as_ref().and_then(AnimLength::driven_version),
            self.height.as_ref().and_then(AnimLength::driven_version),
            line_in_layout.then_some(line_version).flatten(),
        ]);
        let paint = (!line_in_layout).then_some(line_version).flatten();
        (layout, paint)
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
    driven: DrivenTracker,
}

impl<Renderer: geometry::Renderer> State<Renderer> {
    fn new() -> Self {
        Self {
            cache: geometry::Cache::new(),
            key: RefCell::new(None),
            driven: DrivenTracker::default(),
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
        tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.mark_tiers();
        let (driven_layout, driven_paint) = self.driven_versions();
        tree.state
            .downcast_mut::<State<Renderer>>()
            .driven
            .seed_if_unseeded(driven_layout, driven_paint);
        let (w, h) = self.resolve_lengths();
        layout::atomic(limits, w, h)
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        _event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        _viewport: &Rectangle,
    ) {
        let (driven_layout, driven_paint) = self.driven_versions();
        tree.state.downcast_mut::<State<Renderer>>().driven.check(
            driven_layout,
            driven_paint,
            shell,
        );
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

#[cfg(test)]
mod tests {
    use iced_core::{Color, Point};

    use super::*;
    use crate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline};
    use crate::{Keyframes, Progress};

    fn timeline_line() -> (ScrollTimeline, Anim<DecorationLine>) {
        let tl = ScrollTimeline::new(ScrollAxis::Block);
        let anim = Anim::from_timeline(
            &tl,
            Keyframes::between(
                DecorationLine::solid(2.0, Color::BLACK),
                DecorationLine::solid(20.0, Color::BLACK),
            ),
        );
        (tl, anim)
    }

    #[test]
    fn t6_default_cross_extent_marks_layout_tier_and_tracks_layout_driven_version() {
        // Horizontal with defaulted height -> cross extent depends on `self.line`.
        let (tl_h, anim_h) = timeline_line();
        let deco_h = decoration(&anim_h).width(120.0);
        deco_h.mark_tiers();
        assert_eq!(
            tl_h.tier(),
            Some(Tier::Layout),
            "defaulted horizontal cross axis must mark line as Tier::Layout"
        );
        let (layout_h, paint_h) = deco_h.driven_versions();
        assert!(layout_h.is_some());
        assert_eq!(paint_h, None);

        // Vertical with defaulted width -> cross extent depends on `self.line`.
        let (tl_v, anim_v) = timeline_line();
        let deco_v = decoration(&anim_v)
            .orientation(DecorationOrientation::Vertical)
            .height(120.0);
        deco_v.mark_tiers();
        assert_eq!(
            tl_v.tier(),
            Some(Tier::Layout),
            "defaulted vertical cross axis must mark line as Tier::Layout"
        );
        let (layout_v, paint_v) = deco_v.driven_versions();
        assert!(layout_v.is_some());
        assert_eq!(paint_v, None);

        // Driven via `Progress` with defaulted height also tracks layout version.
        let progress = Progress::new(0.0);
        let driven_line = Anim::driven(&progress, |t| {
            DecorationLine::solid(2.0 + 18.0 * t, Color::BLACK)
        });
        let deco_driven = decoration(&driven_line);
        deco_driven.mark_tiers();
        assert_eq!(progress.tier(), Some(Tier::Layout));
        let (layout_d0, paint_d0) = deco_driven.driven_versions();
        assert!(layout_d0.is_some());
        assert_eq!(paint_d0, None);
        progress.set(0.5);
        assert_ne!(deco_driven.driven_versions().0, layout_d0);

        // Explicit cross axis (horizontal + height) stays Tier::Paint.
        let (tl_eh, anim_eh) = timeline_line();
        let deco_eh = decoration(&anim_eh).height(40.0);
        deco_eh.mark_tiers();
        assert_eq!(tl_eh.tier(), Some(Tier::Paint));
        assert_eq!(deco_eh.driven_versions(), (None, Some(tl_eh.version())));

        // Explicit cross axis (vertical + width) stays Tier::Paint.
        let (tl_ev, anim_ev) = timeline_line();
        let deco_ev = decoration(&anim_ev)
            .orientation(DecorationOrientation::Vertical)
            .width(40.0);
        deco_ev.mark_tiers();
        assert_eq!(tl_ev.tier(), Some(Tier::Paint));
        assert_eq!(deco_ev.driven_versions(), (None, Some(tl_ev.version())));

        // Explicit endpoints never use `default_cross_extent` -> stays Tier::Paint.
        let (tl_ep, anim_ep) = timeline_line();
        let deco_ep = decoration(&anim_ep).endpoints(Point::ORIGIN, Point::new(50.0, 50.0));
        deco_ep.mark_tiers();
        assert_eq!(tl_ep.tier(), Some(Tier::Paint));
        assert_eq!(deco_ep.driven_versions(), (None, Some(tl_ep.version())));

        // Timeline update advances the layout driven version when cross axis is defaulted.
        let v0 = deco_h.driven_versions().0;
        assert!(tl_h.update(ScrollMetrics::vertical(250.0, 1000.0, 500.0)));
        assert_ne!(deco_h.driven_versions().0, v0);
    }
}
