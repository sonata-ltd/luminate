//! A rectangle whose paint is resolved every frame.
//!
//! [`Sizer`] covers the layout tier and a compositor-tier widget (such as
//! `Cached` in `iced_texture_cache`) covers the compositor tier; this is the
//! tier in between. Stock iced widgets take their colours
//! from a style closure that runs while the view is being built, so a colour
//! written there is a snapshot and freezes until the next rebuild, the same
//! trap [`Sizer`] exists to avoid for sizes.
//!
//! [`Shape`] reads its [`Anim`] values inside `draw`:
//!
//! ```
//! use iced::border::Radius;
//! use iced::Color;
//! use iced_animate::widget::shape;
//! use iced_animate::{curves::SMOOTH, key, Motion};
//!
//! let m = Motion::new();
//! let hot = true;
//! let _ = shape()
//!     .width(48)
//!     .height(48)
//!     .fill(m.to(key!(), SMOOTH, if hot { Color::WHITE } else { Color::BLACK }))
//!     .radius(m.to(key!(), SMOOTH, Radius::from(if hot { 24.0 } else { 6.0 })));
//! ```
//!
//! It is deliberately just a rectangle. Anything richer is a component, and a
//! component can compose this with [`Sizer`] and a compositor-tier widget.
//!
//! [`Sizer`]: crate::widget::Sizer

use std::cell::Cell;

use iced_core::border::Radius;
use iced_core::widget::{Tree, tree};
use iced_core::{Background, Border, Color, Element, Length, Rectangle, Shadow, Size};
use iced_core::{Clipboard, Event, Layout, Shell, Widget, layout, mouse, renderer, window};

use crate::value::{DrivenTracker, combine_driven_versions};
use crate::{Anim, AnimLength, Tier, settle};

/// A bouncy spring may push a channel outside `0.0..=1.0`; the renderer's
/// blending is undefined there.
pub(crate) fn clamped_color(color: Color) -> Color {
    Color {
        r: color.r.clamp(0.0, 1.0),
        g: color.g.clamp(0.0, 1.0),
        b: color.b.clamp(0.0, 1.0),
        a: color.a.clamp(0.0, 1.0),
    }
}

/// A corner radius cannot be negative.
fn non_negative_radius(radius: Radius) -> Radius {
    Radius {
        top_left: radius.top_left.max(0.0),
        top_right: radius.top_right.max(0.0),
        bottom_right: radius.bottom_right.max(0.0),
        bottom_left: radius.bottom_left.max(0.0),
    }
}

/// Creates a rectangle whose paint can be animated.
///
/// A shape has no intrinsic size: give it a `width` and `height`, or it
/// measures 0 × 0 like `Space::new()`.
///
/// See the [`widget`](crate::widget) module for why a style closure cannot
/// do this.
#[must_use]
pub fn shape() -> Shape {
    Shape::new()
}

/// A rectangle whose fill, border and corner radius are resolved in `draw`.
#[derive(Debug)]
pub struct Shape {
    width: AnimLength,
    height: AnimLength,
    fill: Anim<Color>,
    radius: Anim<Radius>,
    border_color: Anim<Color>,
    border_width: Anim<f32>,
    pixel_snap: PixelSnap,
}

impl Default for Shape {
    fn default() -> Self {
        Self::new()
    }
}

impl Shape {
    /// Creates a transparent, borderless rectangle that takes no space until
    /// given a [`width`](Self::width) and [`height`](Self::height).
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: AnimLength::Shrink,
            height: AnimLength::Shrink,
            fill: Anim::constant(Color::TRANSPARENT),
            radius: Anim::constant(Radius::default()),
            border_color: Anim::constant(Color::TRANSPARENT),
            border_width: Anim::constant(0.0),
            pixel_snap: PixelSnap::default(),
        }
    }

    /// Sets the width, which may be animated.
    #[must_use]
    pub fn width(mut self, width: impl Into<AnimLength>) -> Self {
        self.width = width.into();
        self
    }

    /// Sets the height, which may be animated.
    #[must_use]
    pub fn height(mut self, height: impl Into<AnimLength>) -> Self {
        self.height = height.into();
        self
    }

    /// Sets the fill colour, which may be animated.
    ///
    /// Interpolation is component-wise in sRGB, including alpha, the same
    /// thing CSS does, so a transition between two saturated hues passes
    /// through a duller middle. Fade a whole subtree with a compositor-tier
    /// opacity instead of animating alpha here when that is what you mean.
    #[must_use]
    pub fn fill(mut self, color: impl Into<Anim<Color>>) -> Self {
        self.fill = color.into();
        self
    }

    /// Sets the corner radius, which may be animated.
    #[must_use]
    pub fn radius(mut self, radius: impl Into<Anim<Radius>>) -> Self {
        self.radius = radius.into();
        self
    }

    /// Sets the border colour, which may be animated.
    #[must_use]
    pub fn border_color(mut self, color: impl Into<Anim<Color>>) -> Self {
        self.border_color = color.into();
        self
    }

    /// Sets the border width, which may be animated.
    #[must_use]
    pub fn border_width(mut self, width: impl Into<Anim<f32>>) -> Self {
        self.border_width = width.into();
        self
    }

    /// Sets when the quad is rounded to the device pixel grid.
    ///
    /// The default, [`PixelSnap::Auto`], already declines to snap a shape
    /// that animates its own size. Reach for [`PixelSnap::Never`] when the
    /// shape is *moved* by something above it — a card re-centring as a page
    /// stack interpolates its height — which `Auto` cannot detect finely
    /// enough to keep off the grid on the frame the motion ends.
    #[must_use]
    pub fn pixel_snap(mut self, pixel_snap: PixelSnap) -> Self {
        self.pixel_snap = pixel_snap;
        self
    }

    /// `true` while any of the shape's values is in motion.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        self.width.is_animating()
            || self.height.is_animating()
            || self.fill.is_animating()
            || self.radius.is_animating()
            || self.border_color.is_animating()
            || self.border_width.is_animating()
    }

    /// Flags the paint values as needing a redraw, and the sizes a relayout.
    ///
    /// The distinction is the whole point of the tier system: a moving colour
    /// asks the host for another frame, a moving width also invalidates the
    /// layout.
    fn mark_tiers(&self) {
        self.width.mark_layout_tier();
        self.height.mark_layout_tier();

        self.fill.mark_tier(Tier::Paint);
        self.border_color.mark_tier(Tier::Paint);
        self.radius.mark_tier(Tier::Paint);
        self.border_width.mark_tier(Tier::Paint);
    }

    fn driven_versions(&self) -> (Option<u64>, Option<u64>) {
        let layout =
            combine_driven_versions(&[self.width.driven_version(), self.height.driven_version()]);
        let paint = combine_driven_versions(&[
            self.fill.driven_version(),
            self.radius.driven_version(),
            self.border_color.driven_version(),
            self.border_width.driven_version(),
        ]);
        (layout, paint)
    }
}

/// What the previous frame drew.
///
/// A shape whose own values are constants can still be moving: an ancestor
/// may be animating the space it is laid out in, as [`Sizer`](crate::widget::Sizer)
/// does. Comparing bounds between frames is how it finds out.
#[derive(Debug, Default)]
struct State {
    last_bounds: Cell<Option<Rectangle>>,
    /// Bounds already asked for without an intervening draw: caps settling
    /// asks at one if a parent skips `draw()` for an in-viewport shape, and
    /// promotes to `last_bounds` on the next `RedrawRequested` at those bounds
    /// so a later draw snaps crisp immediately.
    asked_bounds: Cell<Option<Rectangle>>,
    driven: DrivenTracker,
}

/// When a [`Shape`] rounds its quad to the device pixel grid.
///
/// Snapping is geometry, not sharpness: the renderer rounds *both* the
/// origin and the far edge of the quad, so switching it on or off displaces
/// the shape by up to a pixel. That makes *when* it changes as visible as
/// whether it is on — which is why this is a choice and not a constant.
///
/// Whichever variant is chosen, nothing snaps unless iced's `crisp` feature
/// is on; it decides whether snapping is on the table at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PixelSnap {
    /// Snap while the bounds stand still, leave them alone while they move:
    /// crisp at rest, smooth in motion. The default.
    ///
    /// A shape whose *size* is bound to a track never snaps, settled or not,
    /// because the alternative is a step onto the grid on the one frame the
    /// motion ends — the moment it is most visible. A shape moved by an
    /// *ancestor* still pays that step: this widget can see its own tracks,
    /// but only that its bounds changed, never by how much of a device pixel,
    /// so it cannot separate the travel from the grid the way
    /// [`Cached`](https://docs.rs/iced_texture_cache) can. Reach for
    /// [`Never`](PixelSnap::Never) there.
    #[default]
    Auto,
    /// Snap every frame. A resting edge is always crisp and nothing steps at
    /// the end of an animation, but a moving edge travels in whole-pixel
    /// lurches.
    Always,
    /// Never snap. Nothing ever steps, at the cost of a soft edge whenever
    /// the shape does not land on the grid by itself.
    Never,
}

impl Shape {
    /// Whether this frame's quad should be snapped to the pixel grid.
    ///
    /// Records `bounds` as it goes, so the answer covers motion this widget
    /// cannot see in its own values.
    fn snaps(&self, state: &State, bounds: Rectangle) -> bool {
        let moved = state.last_bounds.replace(Some(bounds)) != Some(bounds);
        state.asked_bounds.set(None);
        // Bound, not merely moving. A size that is going to animate again must
        // not snap on the frame its track settles: the quad would step up to
        // half a device pixel just as the eye is told the motion is over,
        // which is the most noticeable moment it could pick. A shape whose box
        // is a plain number has no such frame coming and snaps as before.
        let box_is_bound = self.width.is_live() || self.height.is_live();

        renderer::Quad::default().snap
            && match self.pixel_snap {
                PixelSnap::Auto => !moved && !box_is_bound,
                PixelSnap::Always => true,
                PixelSnap::Never => false,
            }
    }

    /// Why the frame that draws the shape at `bounds` needs a settling
    /// frame after it, if it does: the shape snaps at rest, and this draw is
    /// soft-edged as moved ([`snaps`](Self::snaps)), its box not where its
    /// last draw put it, or there was no last draw. The next frame draws it
    /// at rest and does not ask again. Asked before the draw, which records
    /// `bounds`.
    fn settles(&self, state: &State, bounds: Rectangle) -> Option<settle::Reason> {
        let rests_snapped = settle::quads_snap()
            && self.pixel_snap == PixelSnap::Auto
            && !(self.width.is_live() || self.height.is_live());
        match state.last_bounds.get() {
            _ if !rests_snapped => None,
            None => Some(settle::Reason::New),
            Some(last) if last != bounds => Some(settle::Reason::Moved),
            Some(_) => None,
        }
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer> for Shape
where
    Renderer: renderer::Renderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn diff(&self, tree: &mut Tree) {
        tree.children.clear();
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        // The frame drawing the shape soft-edged as moved asks for the one
        // after, which draws it at rest: through `settle`, so a layer around
        // it tells a settling ask apart from a change of its content.
        // Offscreen shapes return early in `draw` and need no settling frame
        // until they enter the viewport; remembering `asked_bounds` caps asks
        // at one if a parent skips `draw`, and promoting it to `last_bounds`
        // on the next `RedrawRequested` at the same bounds ensures a later
        // draw snaps crisp immediately.
        let state = tree.state.downcast_mut::<State>();
        let (driven_layout, driven_paint) = self.driven_versions();
        state.driven.check(driven_layout, driven_paint, shell);

        let bounds = layout.bounds();
        if matches!(event, Event::Window(window::Event::RedrawRequested(_)))
            && bounds.intersection(viewport).is_some()
        {
            if state.asked_bounds.get() == Some(bounds) {
                state.last_bounds.set(Some(bounds));
                state.asked_bounds.set(None);
            } else if let Some(reason) = self.settles(state, bounds) {
                state.asked_bounds.set(Some(bounds));
                settle::ask(shell, reason);
            }
        }
    }

    fn size(&self) -> Size<Length> {
        Size::new(self.width.resolve(), self.height.resolve())
    }

    fn size_hint(&self) -> Size<Length> {
        // An animated axis passing through zero must not be advertised as
        // `Fixed(0.0)`, that is the void hint, and the parent deletes the
        // widget outright. See [`AnimLength::size_hint`].
        Size::new(self.width.size_hint(), self.height.size_hint())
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
            .downcast_mut::<State>()
            .driven
            .seed_if_unseeded(driven_layout, driven_paint);

        layout::atomic(limits, self.width.resolve(), self.height.resolve())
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
        let state = tree.state.downcast_ref::<State>();
        // Asked before the visibility test, so the record stays current for a
        // shape that scrolls back into view.
        let snap = self.snaps(state, bounds);

        if bounds.intersection(viewport).is_none() {
            return;
        }

        // Every one of these is read *here*, not in the view. That is the
        // whole contract: the value is fetched at the moment it is used, so
        // the frame the engine just ticked is the frame that gets painted.
        //
        // Snapping to the pixel grid keeps a resting 1 px border as crisp as
        // the container next to it (when iced's `crisp` feature is on), but it
        // rounds *both* edges of the quad, so when the box moves it changes size
        // in whole-pixel lurches. Hence `snaps`: at rest, crisp; when the box is
        // moving, in whatever place the frame actually asks for.
        renderer.fill_quad(
            renderer::Quad {
                bounds,
                border: Border {
                    color: clamped_color(self.border_color.get()),
                    width: self.border_width.get().max(0.0),
                    radius: non_negative_radius(self.radius.get()),
                },
                shadow: Shadow::default(),
                snap,
            },
            Background::Color(clamped_color(self.fill.get())),
        );
    }
}

impl<'a, Message, Theme, Renderer> From<Shape> for Element<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + 'a,
    Message: 'a,
    Theme: 'a,
{
    fn from(shape: Shape) -> Self {
        Element::new(shape)
    }
}

// `iced_core` implements `Renderer for ()` only in debug builds.
#[cfg(all(test, debug_assertions))]
mod tests {
    use iced_core::border::Radius;
    use iced_core::{Color, Length, Point, Rectangle, Size, Widget};

    use super::{Shape, State, clamped_color, non_negative_radius, shape};
    use crate::testing::FrameClock;
    use crate::{Motion, curves::BOUNCY, key};

    #[test]
    fn a_shape_moved_by_an_ancestor_does_not_snap_to_the_pixel_grid() {
        // `crisp` decides whether snapping is on the table at all; when it is
        // off nothing here can snap and there is nothing to check.
        if !iced_core::renderer::Quad::default().snap {
            return;
        }

        let widget: Shape = shape();
        let state = State::default();
        let at = |x: f32, side: f32| Rectangle::new(Point::new(x, 4.0), Size::new(side, side));

        assert!(
            !widget.snaps(&state, at(2.0, 40.0)),
            "nothing to compare against on the first frame"
        );
        assert!(
            widget.snaps(&state, at(2.0, 40.0)),
            "standing still: snapped, so a resting edge stays crisp"
        );
        // The shape's own values are all constants here — this is exactly the
        // `size (layout)` case, where a `Sizer` ancestor grows the bounds.
        assert!(
            !widget.snaps(&state, at(2.0, 41.3)),
            "grown by an ancestor: not snapped, or the growth steps by whole pixels"
        );
        assert!(
            !widget.snaps(&state, at(3.7, 41.3)),
            "moved by an ancestor: likewise"
        );
        assert!(
            widget.snaps(&state, at(3.7, 41.3)),
            "settled again: snapped"
        );
    }

    #[test]
    fn a_shape_animating_its_own_paint_does_not_snap_either() {
        if !iced_core::renderer::Quad::default().snap {
            return;
        }

        let motion = Motion::new();
        let mut clock = FrameClock::new(&motion);
        let k = key!();
        let _ = motion.to(k, BOUNCY, Color::BLACK);

        let widget: Shape = shape().fill(motion.to(k, BOUNCY, Color::WHITE));
        let state = State::default();
        let bounds = Rectangle::new(Point::new(2.0, 4.0), Size::new(40.0, 40.0));

        assert!(
            !widget.snaps(&state, bounds),
            "nothing to compare against yet"
        );

        let _ = clock.run(3);
        assert!(
            widget.snaps(&state, bounds),
            "the fill moves, the box does not"
        );

        let _ = clock.run_until_settled();
        assert!(
            widget.snaps(&state, bounds),
            "and settling changes nothing: no step for the eye to catch"
        );
    }

    #[test]
    fn a_shape_animating_its_own_box_never_snaps_not_even_once_it_settles() {
        // The flip is the artifact, not the snapping. A box that glides
        // sub-pixel and then lands on the grid changes position by up to half
        // a device pixel in the one frame the eye has just been told the
        // motion is over, which is exactly where it is most noticeable. A
        // shape that animates its own size can see that coming, so it declines
        // to snap for as long as the track is live *and* on the frame it
        // settles.
        let motion = Motion::new();
        let mut clock = FrameClock::new(&motion);
        let k = key!();
        let _ = motion.to(k, BOUNCY, 40.0);

        let widget: Shape = shape().width(motion.to(k, BOUNCY, 90.0)).height(40.0);
        let state = State::default();
        let at = |side: f32| Rectangle::new(Point::new(2.0, 4.0), Size::new(side, 40.0));

        let _ = clock.run(3);
        assert!(!widget.snaps(&state, at(52.3)), "the box is still growing");

        let _ = clock.run_until_settled();
        assert!(
            !widget.snaps(&state, at(90.0)),
            "settled, and still unsnapped: the settling frame must not step"
        );
        assert!(
            !widget.snaps(&state, at(90.0)),
            "and it stays that way while the track is bound"
        );
    }

    #[test]
    fn always_snaps_even_while_the_bounds_move() {
        if !iced_core::renderer::Quad::default().snap {
            return;
        }

        let widget: Shape = shape().pixel_snap(super::PixelSnap::Always);
        let state = State::default();
        let at = |x: f32, side: f32| Rectangle::new(Point::new(x, 4.0), Size::new(side, side));

        assert!(
            widget.snaps(&state, at(2.0, 40.0)),
            "the first frame snaps too: `Always` never consults the bounds"
        );
        assert!(
            widget.snaps(&state, at(3.7, 41.3)),
            "moved and grown, and it still snaps"
        );
        assert!(
            widget.snaps(&state, at(3.7, 41.3)),
            "settled, and nothing changed - which is the whole point"
        );
    }

    #[test]
    fn never_snaps_even_at_rest() {
        let widget: Shape = shape().pixel_snap(super::PixelSnap::Never);
        let state = State::default();
        let at = |x: f32, side: f32| Rectangle::new(Point::new(x, 4.0), Size::new(side, side));

        assert!(!widget.snaps(&state, at(2.0, 40.0)));
        assert!(
            !widget.snaps(&state, at(2.0, 40.0)),
            "standing still is exactly where `Auto` would snap, and this does not"
        );
        assert!(!widget.snaps(&state, at(3.7, 41.3)));
    }

    #[test]
    fn a_shape_without_a_size_measures_nothing() {
        let widget: Shape = shape();
        assert_eq!(
            Widget::<(), (), ()>::size(&widget),
            Size::new(Length::Shrink, Length::Shrink)
        );
    }

    #[test]
    fn paint_is_clamped_to_what_the_renderer_accepts() {
        // Struct literals: `Color::from_rgba` debug-asserts its ranges.
        let wild = Color {
            r: 1.35,
            g: -0.1,
            b: 0.5,
            a: 2.0,
        };
        assert_eq!(
            clamped_color(wild),
            Color {
                r: 1.0,
                g: 0.0,
                b: 0.5,
                a: 1.0,
            }
        );

        let negative = Radius {
            top_left: -2.0,
            top_right: 1.0,
            bottom_right: -0.5,
            bottom_left: 0.0,
        };
        assert_eq!(
            non_negative_radius(negative),
            Radius {
                top_left: 0.0,
                top_right: 1.0,
                bottom_right: 0.0,
                bottom_left: 0.0,
            }
        );
    }

    #[test]
    fn a_bouncy_fill_overshoots_raw_but_never_after_clamping() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let _ = m.to(key, BOUNCY, Color::BLACK);
        let fill = m.to(key, BOUNCY, Color::WHITE);

        let mut overshot = false;
        for _ in 0..200 {
            let _ = clock.run(1);
            let raw = fill.get();
            overshot |= raw.r > 1.0;
            let safe = clamped_color(raw);
            assert!((0.0..=1.0).contains(&safe.r) && (0.0..=1.0).contains(&safe.a));
        }
        assert!(
            overshot,
            "BOUNCY should overshoot at least once, or the clamp is untested"
        );
    }

    #[test]
    fn a_shape_knows_when_any_of_its_values_moves() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, BOUNCY, 0.0_f32);
        let width = m.to(key, BOUNCY, 10.0_f32);

        assert!(shape().border_width(width).is_animating());
        assert!(!shape().fill(Color::WHITE).is_animating());
    }

    fn drive_update(
        widget: &mut Shape,
        tree: &mut iced_core::widget::Tree,
        bounds: Rectangle,
        viewport: &Rectangle,
    ) -> iced_core::window::RedrawRequest {
        use iced_core::{Event, Layout, Shell, clipboard, layout, mouse, time::Instant, window};

        let redraw = Event::Window(window::Event::RedrawRequested(Instant::now()));
        let node = layout::Node::new(bounds.size()).move_to(Point::new(bounds.x, bounds.y));
        let layout = Layout::new(&node);
        let mut messages: Vec<()> = Vec::new();
        let mut shell = Shell::new(&mut messages);
        let mut null = clipboard::Null;
        Widget::<(), (), ()>::update(
            widget,
            tree,
            &redraw,
            layout,
            mouse::Cursor::Unavailable,
            &(),
            &mut null,
            &mut shell,
            viewport,
        );
        shell.redraw_request()
    }

    fn drive_draw(
        widget: &Shape,
        tree: &iced_core::widget::Tree,
        bounds: Rectangle,
        viewport: &Rectangle,
    ) {
        use iced_core::{Layout, layout, mouse, renderer};

        let node = layout::Node::new(bounds.size()).move_to(Point::new(bounds.x, bounds.y));
        let layout = Layout::new(&node);
        let mut r = ();
        Widget::<(), (), ()>::draw(
            widget,
            tree,
            &mut r,
            &(),
            &renderer::Style::default(),
            layout,
            mouse::Cursor::Unavailable,
            viewport,
        );
    }

    #[test]
    fn offscreen_shape_never_asks_until_it_enters_the_viewport() {
        use iced_core::widget::Tree;
        use iced_core::window::RedrawRequest;

        if !iced_core::renderer::Quad::default().snap {
            return;
        }

        let viewport = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let mut offscreen = shape().width(40.0).height(40.0);
        let mut tree = Tree::new(&offscreen as &dyn Widget<(), (), ()>);
        let outside = Rectangle::new(Point::new(0.0, 500.0), Size::new(40.0, 40.0));

        for _ in 0..5 {
            assert_eq!(
                drive_update(&mut offscreen, &mut tree, outside, &viewport),
                RedrawRequest::Wait,
                "an offscreen shape must never request a settling frame"
            );
        }

        let inside = Rectangle::new(Point::new(10.0, 10.0), Size::new(40.0, 40.0));
        assert_eq!(
            drive_update(&mut offscreen, &mut tree, inside, &viewport),
            RedrawRequest::NextFrame,
            "entering the viewport asks for one settling frame"
        );
        drive_draw(&offscreen, &tree, inside, &viewport);
        assert_eq!(
            drive_update(&mut offscreen, &mut tree, inside, &viewport),
            RedrawRequest::Wait,
            "after drawing at the same bounds, the window goes idle"
        );
    }

    #[test]
    fn undrawn_in_viewport_shape_asks_at_most_once_until_it_moves_or_draws() {
        use iced_core::Vector;
        use iced_core::widget::Tree;
        use iced_core::window::RedrawRequest;

        if !iced_core::renderer::Quad::default().snap {
            return;
        }

        let viewport = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let mut hidden = shape().width(40.0).height(40.0);
        let mut tree = Tree::new(&hidden as &dyn Widget<(), (), ()>);
        let pos_a = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
        let pos_b = Rectangle::new(Point::new(20.0, 60.0), Size::new(40.0, 40.0));

        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_a, &viewport),
            RedrawRequest::NextFrame,
            "first frame in viewport asks once"
        );
        for _ in 0..5 {
            assert_eq!(
                drive_update(&mut hidden, &mut tree, pos_a, &viewport),
                RedrawRequest::Wait,
                "without draw(), repeated frames at the same bounds do not loop"
            );
        }

        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_b, &viewport),
            RedrawRequest::NextFrame,
            "moving to new bounds re-asks once"
        );
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_b, &viewport),
            RedrawRequest::Wait,
            "and stops again if still undrawn"
        );

        drive_draw(&hidden, &tree, pos_b, &viewport);
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_b, &viewport),
            RedrawRequest::Wait,
            "at rest after draw"
        );
        let pos_c = pos_b + Vector::new(5.0, 0.0);
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_c, &viewport),
            RedrawRequest::NextFrame,
            "moving after a real draw asks again"
        );
        drive_draw(&hidden, &tree, pos_c, &viewport);
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_c, &viewport),
            RedrawRequest::Wait,
            "settled at new position"
        );
    }

    #[test]
    fn previously_undrawn_in_viewport_shape_snaps_when_later_drawn_at_same_bounds() {
        use iced_core::widget::Tree;
        use iced_core::window::RedrawRequest;

        if !iced_core::renderer::Quad::default().snap {
            return;
        }

        let viewport = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let mut hidden = shape().width(40.0).height(40.0);
        let mut tree = Tree::new(&hidden as &dyn Widget<(), (), ()>);
        let pos_a = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));

        // Frame 1: in-viewport, parent skips draw.
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_a, &viewport),
            RedrawRequest::NextFrame
        );
        // Frame 2: still undrawn, caps asks at 1 and promotes settled bounds.
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_a, &viewport),
            RedrawRequest::Wait
        );
        // Frame 3: parent finally draws at the same bounds.
        assert_eq!(
            drive_update(&mut hidden, &mut tree, pos_a, &viewport),
            RedrawRequest::Wait
        );
        let state = tree.state.downcast_ref::<State>();
        assert!(
            hidden.snaps(state, pos_a),
            "first draw at settled bounds must snap instead of staying permanently unsnapped"
        );
    }

    #[test]
    fn driven_version_invalidates_layout_and_paint_only_on_change() {
        use iced_core::widget::Tree;
        use iced_core::window::RedrawRequest;
        use iced_core::{Event, Layout, Shell, clipboard, layout, mouse, time::Instant, window};

        use crate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline};
        use crate::{Anim, Keyframes};

        let run_update = |widget: &mut Shape,
                          tree: &mut Tree,
                          bounds: Rectangle,
                          viewport: &Rectangle|
         -> (RedrawRequest, bool) {
            let redraw = Event::Window(window::Event::RedrawRequested(Instant::now()));
            let node = layout::Node::new(bounds.size()).move_to(Point::new(bounds.x, bounds.y));
            let layout = Layout::new(&node);
            let mut messages: Vec<()> = Vec::new();
            let mut shell = Shell::new(&mut messages);
            let mut null = clipboard::Null;
            Widget::<(), (), ()>::update(
                widget,
                tree,
                &redraw,
                layout,
                mouse::Cursor::Unavailable,
                &(),
                &mut null,
                &mut shell,
                viewport,
            );
            (shell.redraw_request(), shell.is_layout_invalid())
        };

        let viewport = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let bounds = Rectangle::new(Point::new(10.0, 10.0), Size::new(40.0, 40.0));

        // 1. Layout-driven width invalidates layout + requests redraw only when scrolled.
        let layout_tl = ScrollTimeline::new(ScrollAxis::Block);
        let mut layout_shape = shape()
            .width(Anim::from_timeline(
                &layout_tl,
                Keyframes::between(40.0_f32, 120.0),
            ))
            .height(40.0);
        let mut tree = Tree::new(&layout_shape as &dyn Widget<(), (), ()>);
        let _ = Widget::<(), (), ()>::layout(
            &mut layout_shape,
            &mut tree,
            &(),
            &layout::Limits::new(Size::ZERO, viewport.size()),
        );

        // Stationary: 100% idle, no spurious redraw or relayout.
        assert_eq!(
            run_update(&mut layout_shape, &mut tree, bounds, &viewport),
            (RedrawRequest::Wait, false)
        );
        // Scroll change: invalidates layout AND requests redraw.
        layout_tl.update(ScrollMetrics::vertical(100.0, 1000.0, 400.0));
        assert_eq!(
            run_update(&mut layout_shape, &mut tree, bounds, &viewport),
            (RedrawRequest::NextFrame, true)
        );
        // Stationary again: completely idle.
        assert_eq!(
            run_update(&mut layout_shape, &mut tree, bounds, &viewport),
            (RedrawRequest::Wait, false)
        );

        // 2. Paint-only driven fill requests redraw WITHOUT invalidating layout.
        let paint_tl = ScrollTimeline::new(ScrollAxis::Block);
        let mut paint_shape = shape()
            .width(40.0)
            .height(40.0)
            .pixel_snap(super::PixelSnap::Never)
            .fill(Anim::from_timeline(
                &paint_tl,
                Keyframes::between(Color::BLACK, Color::WHITE),
            ));
        let mut paint_tree = Tree::new(&paint_shape as &dyn Widget<(), (), ()>);
        let _ = Widget::<(), (), ()>::layout(
            &mut paint_shape,
            &mut paint_tree,
            &(),
            &layout::Limits::new(Size::ZERO, viewport.size()),
        );
        assert_eq!(
            run_update(&mut paint_shape, &mut paint_tree, bounds, &viewport),
            (RedrawRequest::Wait, false)
        );
        paint_tl.update(ScrollMetrics::vertical(100.0, 1000.0, 400.0));
        assert_eq!(
            run_update(&mut paint_shape, &mut paint_tree, bounds, &viewport),
            (RedrawRequest::NextFrame, false)
        );
        assert_eq!(
            run_update(&mut paint_shape, &mut paint_tree, bounds, &viewport),
            (RedrawRequest::Wait, false)
        );
    }
}

#[cfg(test)]
/// Tests that drive the widget through `iced_test`.
mod simulator_tests {
    use std::time::Duration;

    use iced::time::Instant;

    use crate::{Curve, Motion, SpringParams, Tier, key};

    /// A fast spring for tests; not the shipped `curves::SMOOTH`.
    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

    /// The tier is what keeps a cheap animation cheap, and it is set by whichever
    /// widget binds the value, so it is worth checking against the real widgets
    /// rather than by calling `mark_tier` by hand.
    #[test]
    fn a_shape_marks_its_paint_and_its_layout_apart() {
        use crate::widget::shape;
        use iced::Color;

        let m = Motion::new();
        // Declared at `start`: the simulator's build below is not charged
        // to the first frame.
        let start = Instant::now();
        m.declare_at(Some(start));

        let fill_key = key!();
        let size_key = key!();
        let _ = m.to(fill_key, FAST, Color::BLACK);
        let _ = m.to(size_key, FAST, 40.0_f32);

        let fill = m.to(fill_key, FAST, Color::WHITE);
        let side = m.to(size_key, FAST, 80.0_f32);

        let element: iced::Element<'_, ()> = shape()
            .width(side.clone())
            .height(40.0)
            .fill(fill.clone())
            .into();

        // Building the simulator lays the interface out (`UserInterface::build`
        // computes the root layout), which is when a widget declares what it
        // reads and where.
        let _ui: iced_test::Simulator<'_, ()> = iced_test::Simulator::with_size(
            iced::Settings::default(),
            iced::Size::new(200.0, 200.0),
            element,
        );

        assert_eq!(
            fill.tier(),
            Some(Tier::Paint),
            "a colour is read in `draw`, so it costs a redraw and nothing more"
        );
        assert_eq!(
            side.tier(),
            Some(Tier::Layout),
            "a width is read in `layout`, so it costs a relayout too"
        );

        let _ = m.tick(start);
        let status = m.tick(start + Duration::from_millis(16));

        assert!(status.animating);
        assert!(
            status.layout_invalid,
            "the width is what makes this frame need a relayout"
        );
    }
}
