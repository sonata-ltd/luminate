//! The scrollable's unit tests: bars, glide, wheel series, `on_scroll`
//! withholding and edge fades, driven headlessly.

use iced::advanced::clipboard;
use iced::advanced::layout::{self, Node};
use iced::advanced::renderer::Headless;
use iced::mouse::ScrollDelta;
use iced::{Point, Size};

use super::bars::{fill, offset_for, rail};
use super::*;

/// The layout a `scrollable` builds: the viewport, with the content it
/// scrolls as its one child.
fn nodes(bounds: Rectangle, content: Rectangle) -> Node {
    Node::with_children(bounds.size(), vec![Node::new(content.size())]).move_to(bounds.position())
}

fn wheel(x: f32, y: f32) -> Event {
    Event::Mouse(iced::mouse::Event::WheelScrolled {
        delta: ScrollDelta::Lines { x, y },
    })
}

fn at(point: Point) -> mouse::Cursor {
    mouse::Cursor::Available(point)
}

// --- the widget, end to end -----------------------------------------

/// What the page under test publishes when iced actually scrolls it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scrolled;

type Page<'a> = FadingScrollable<'a, Scrolled, crate::Theme, crate::Renderer>;

/// The viewport every widget test lays out into.
const FRAME: Size = Size::new(200.0, 100.0);

fn headless() -> crate::Renderer {
    iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("tiny-skia"),
    ))
    .expect("tiny_skia needs no GPU")
}

/// A page taller than the frame, so a vertical bar exists at all.
fn page(motion: &Motion) -> Page<'static> {
    fading_scrollable(iced::widget::container(iced::widget::text("a long page")).height(900.0))
        .motion(motion.clone())
        .width(Length::Fill)
        .height(Length::Fill)
        .on_scroll(|_| Scrolled)
}

/// What one delivered event produced.
struct Delivered {
    messages: Vec<Scrolled>,
    /// Whether the widget asked for a frame. Nothing moves without one.
    asked_for_a_frame: bool,
    /// Exactly what it asked the runtime for.
    request: iced::window::RedrawRequest,
}

/// Hands `widget` one event and reports what came back.
fn deliver(
    widget: &mut Page<'_>,
    tree: &mut Tree,
    renderer: &crate::Renderer,
    node: &Node,
    event: &Event,
    cursor: mouse::Cursor,
) -> Delivered {
    let mut messages = Vec::new();
    let mut shell = Shell::new(&mut messages);

    widget.update(
        tree,
        event,
        Layout::new(node),
        cursor,
        renderer,
        &mut clipboard::Null,
        &mut shell,
        &Rectangle::with_size(FRAME),
    );

    Delivered {
        asked_for_a_frame: shell.redraw_request() != iced::window::RedrawRequest::Wait,
        request: shell.redraw_request(),
        messages,
    }
}

/// Advances the clock and hands `widget` the frame that follows.
fn frame(
    widget: &mut Page<'_>,
    tree: &mut Tree,
    renderer: &crate::Renderer,
    node: &Node,
    motion: &Motion,
    now: Instant,
    cursor: mouse::Cursor,
) {
    let _ = motion.tick(now);
    let _ = deliver(
        widget,
        tree,
        renderer,
        node,
        &Event::Window(window::Event::RedrawRequested(now)),
        cursor,
    );
}

/// Everything the widget owns lives in one place; a test that drives it
/// wants the widget, its tree and the layout together.
struct Rig {
    widget: Page<'static>,
    tree: Tree,
    renderer: crate::Renderer,
    node: Node,
    motion: Motion,
    start: Instant,
    /// Whether a frame has been asked for and not yet produced. The
    /// runtime keeps exactly this book; [`Rig::pump`] spends it.
    pending: bool,
}

impl Rig {
    fn new() -> Self {
        Self::with(page)
    }

    fn with(build: fn(&Motion) -> Page<'static>) -> Self {
        let motion = Motion::new();
        let renderer = headless();
        let mut widget = build(&motion);
        let mut tree = Tree::new(&widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
        let node = widget.layout(
            &mut tree,
            &renderer,
            &layout::Limits::new(Size::ZERO, FRAME),
        );

        Self {
            widget,
            tree,
            renderer,
            node,
            motion,
            start: Instant::now(),
            pending: false,
        }
    }

    /// The gutter the vertical bar grabs in.
    fn vertical_gutter(&self) -> Rectangle {
        let layout = Layout::new(&self.node);

        gutters(
            self.widget.bar,
            self.widget.axes,
            layout.bounds(),
            layout.children().next().expect("content").bounds(),
        )
        .vertical
        .expect("the page overflows")
    }

    fn deliver(&mut self, event: &Event, cursor: mouse::Cursor) -> Delivered {
        let delivered = deliver(
            &mut self.widget,
            &mut self.tree,
            &self.renderer,
            &self.node,
            event,
            cursor,
        );

        self.pending |= delivered.asked_for_a_frame;

        delivered
    }

    /// Runs `steps` frames of 16 ms from `at`, holding the cursor still.
    fn run(&mut self, from: Duration, steps: u32, cursor: mouse::Cursor) -> Duration {
        for step in 0..steps {
            let now = self.start + from + Duration::from_millis(16 * u64::from(step));
            let _ = self.motion.tick(now);
            let _ = self.deliver(&Event::Window(window::Event::RedrawRequested(now)), cursor);
        }

        from + Duration::from_millis(16 * u64::from(steps))
    }

    /// What the widget last read back about the vertical axis.
    fn reach(&self) -> Reach {
        self.tree.state.downcast_ref::<State>().reach.vertical
    }

    /// Where the widget would draw the vertical pill right now.
    fn pill(&self) -> Rectangle {
        let gutter = self.vertical_gutter();
        let reach = self.reach();
        let span = pill_span(
            self.widget.bar,
            Axis::Vertical,
            Axis::Vertical.length(gutter),
            reach.viewport,
            reach.content,
            reach.offset,
        )
        .expect("the page overflows");

        pill(
            self.widget.bar,
            Axis::Vertical,
            gutter,
            span,
            self.widget.hover,
        )
    }

    /// Which axis, if any, the widget thinks is being dragged.
    fn dragging(&self) -> Option<Axis> {
        self.tree.state.downcast_ref::<State>().dragging
    }

    /// Runs frames the way the runtime does: only while something is
    /// still asking for one, either the bar itself or the engine with a
    /// track still in flight (which is what `Host` watches for).
    ///
    /// [`run`](Self::run) forces its frames and so cannot see a bar that
    /// has stopped asking for them; this can.
    fn pump(&mut self, from: Duration, cursor: mouse::Cursor) -> Duration {
        let mut at = from;

        for _ in 0..300 {
            // No frame was asked for, so the runtime produces none —
            // not even one. A bar that forgot to ask stops here.
            if !self.pending {
                break;
            }

            self.pending = false;

            let now = self.start + at;
            let status = self.motion.tick(now);
            let _ = self.deliver(&Event::Window(window::Event::RedrawRequested(now)), cursor);

            // `Host` asks for the next frame while anything is in
            // flight; this stands in for it.
            self.pending |= status.animating;
            at += Duration::from_millis(16);
        }

        at
    }

    /// Runs the window the way `iced_winit` does, from the request the
    /// last pass left behind, until the window has nothing to wake for.
    ///
    /// A pass's request lives for that pass only: `NextFrame` draws the
    /// next frame and forgets any booked wake-up, `At` books one, `Wait`
    /// keeps whatever is booked. `Host` asks for the next frame, ahead
    /// of its content, while a track is in flight — and in the merge the
    /// sooner request wins. With no frame coming and nothing booked the
    /// window sleeps, and so does this.
    fn live(
        &mut self,
        from: Duration,
        mut request: iced::window::RedrawRequest,
        cursor: mouse::Cursor,
    ) -> Duration {
        use iced::window::RedrawRequest;

        let mut at = from;
        let mut booked: Option<Instant> = None;

        for _ in 0..1000 {
            let next_frame = match request {
                RedrawRequest::NextFrame => {
                    booked = None;
                    true
                }
                RedrawRequest::At(wake) => {
                    booked = Some(wake);
                    false
                }
                RedrawRequest::Wait => false,
            };

            let now = if next_frame {
                self.start + at + Duration::from_millis(16)
            } else if let Some(wake) = booked.take() {
                wake.max(self.start + at)
            } else {
                break;
            };
            at = now - self.start;

            let status = self.motion.tick(now);
            let delivered =
                self.deliver(&Event::Window(window::Event::RedrawRequested(now)), cursor);

            let host = if status.animating {
                RedrawRequest::NextFrame
            } else {
                RedrawRequest::Wait
            };
            request = host.min(delivered.request);
        }

        at
    }

    /// This frame's `(reveal, expand, press)` on the vertical bar.
    fn vertical(&self) -> (f32, f32, f32) {
        self.tree
            .state
            .downcast_ref::<State>()
            .values(Axis::Vertical)
    }
}

#[test]
fn the_cursor_in_the_gutter_fades_the_bar_in_and_thickens_it() {
    let mut rig = Rig::new();
    let inside = at(rig.vertical_gutter().center());

    let _ = rig.run(Duration::ZERO, 30, inside);

    let (reveal, expand, _) = rig.vertical();
    assert!(reveal > 0.9, "faded in: {reveal}");
    assert!(expand > 0.9, "thickened: {expand}");
}

#[test]
fn the_bar_leaves_again_once_the_cursor_does() {
    let mut rig = Rig::new();
    let gutter = rig.vertical_gutter();
    let away = at(Point::new(20.0, 20.0));

    let settled = rig.run(Duration::ZERO, 30, at(gutter.center()));
    assert!(rig.vertical().0 > 0.9);

    // Long enough for the hold to run out and the fade to finish.
    let _ = rig.run(settled, 80, away);

    assert_eq!(rig.vertical().0, 0.0, "gone again");
}

/// The thickening is what the grab zone must *not* follow: a pill that
/// moved out from under the cursor as it grew would be unusable.
#[test]
fn the_grab_zone_holds_still_while_the_pill_grows() {
    let mut rig = Rig::new();
    let thin = rig.vertical_gutter();

    let _ = rig.run(Duration::ZERO, 30, at(thin.center()));

    assert!(rig.vertical().1 > 0.9, "the pill did grow");
    assert_eq!(rig.vertical_gutter(), thin);
}

/// A page that overflows both ways, with both bars turned on.
fn wide_page(motion: &Motion) -> Page<'static> {
    fading_scrollable(
        iced::widget::container(iced::widget::text("a long wide page"))
            .width(900.0)
            .height(900.0),
    )
    .motion(motion.clone())
    .horizontal()
    .width(Length::Fill)
    .height(Length::Fill)
    .on_scroll(|_| Scrolled)
}

/// Each bar answers for its own gutter: the corner belongs to neither,
/// and hovering one must leave the other where it was.
#[test]
fn the_two_bars_fade_in_one_at_a_time() {
    let mut rig = Rig::with(wide_page);
    let layout = Layout::new(&rig.node);
    let zones = gutters(
        rig.widget.bar,
        rig.widget.axes,
        layout.bounds(),
        layout.children().next().expect("content").bounds(),
    );
    let in_horizontal = at(zones.horizontal.expect("overflowing").center());

    let _ = rig.run(Duration::ZERO, 30, in_horizontal);

    let horizontal = rig
        .tree
        .state
        .downcast_ref::<State>()
        .values(Axis::Horizontal);
    assert!(
        horizontal.0 > 0.9,
        "the hovered bar is up: {}",
        horizontal.0
    );
    assert_eq!(rig.vertical().0, 0.0, "the other one stayed away");
}

/// The kit theme draws the bars from its own token group, so an
/// application retunes them with struct update syntax rather than by
/// writing a style closure.
#[test]
fn the_kit_theme_draws_the_bars_from_its_tokens() {
    use crate::Theme;
    use crate::theme::FadingScrollableTheme;

    let marker = Color::from_rgb(0.0, 1.0, 1.0);
    let theme = Theme {
        fading_scrollable: FadingScrollableTheme {
            rail_hover: Some(marker),
            ..Theme::LIGHT.fading_scrollable
        },
        ..Theme::LIGHT
    };

    let style = <Theme as Catalog>::style(&theme, &<Theme as Catalog>::default());

    assert_eq!(style.rail_hover, Some(marker));
    assert_eq!(style.scroller, Theme::LIGHT.fading_scrollable.scroller);
}

/// The two looks have to differ, or the dark one is drawing the light
/// one's bars.
#[test]
fn the_two_kit_looks_give_the_bars_different_colours() {
    use crate::Theme;

    let class = <Theme as Catalog>::default();
    let light = <Theme as Catalog>::style(&Theme::LIGHT, &class);
    let dark = <Theme as Catalog>::style(&Theme::DARK, &class);

    assert_ne!(light.scroller, dark.scroller);
    assert_ne!(light.rail_hover, dark.rail_hover);
    assert!(light.rail.is_none(), "an overlay bar has no resting rail");
}

#[test]
fn the_iced_theme_catalog_follows_the_palette() {
    let class = <crate::Theme as Catalog>::default();
    let light = <crate::Theme as Catalog>::style(&crate::Theme::LIGHT, &class);
    let dark = <crate::Theme as Catalog>::style(&crate::Theme::DARK, &class);

    assert_ne!(light.scroller, dark.scroller);
    assert_ne!(light.scroller, light.scroller_dragged);
}

/// A curve slow enough that a fifth of a second into it the track is
/// unmistakably still on its way.
fn crawl() -> Curve {
    Curve::ease(iced_animate::TimingFunction::Linear, Duration::from_secs(2))
}

/// `Motion::to` starts a track it has never seen *at* its target, so a
/// bar whose tracks were never seeded would cut in rather than fade.
/// Endpoints alone cannot tell the two apart; this looks mid-flight.
#[test]
fn the_bar_fades_in_rather_than_cutting_in() {
    let mut rig = Rig::new();
    let hovered = at(rig.vertical_gutter().center());

    let _ = rig.run(Duration::ZERO, 3, hovered);

    let (reveal, expand, _) = rig.vertical();
    assert!(reveal > 0.0 && reveal < 0.9, "part way in: {reveal}");
    assert!(expand > 0.0 && expand < 0.9, "part way out: {expand}");
}

#[test]
fn a_slower_expand_curve_takes_longer_to_thicken() {
    let mut quick = Rig::new();
    let mut slow = Rig::with(|motion| page(motion).expand_curve(crawl()));

    let hovered = at(quick.vertical_gutter().center());
    let _ = quick.run(Duration::ZERO, 20, hovered);
    let _ = slow.run(Duration::ZERO, 20, hovered);

    assert!(quick.vertical().1 > 0.9, "default: {}", quick.vertical().1);
    assert!(slow.vertical().1 < 0.5, "slowed: {}", slow.vertical().1);
}

#[test]
fn a_slower_fade_curve_takes_longer_to_arrive() {
    let mut quick = Rig::new();
    let mut slow = Rig::with(|motion| page(motion).fade_curve(crawl()));

    let hovered = at(quick.vertical_gutter().center());
    let _ = quick.run(Duration::ZERO, 20, hovered);
    let _ = slow.run(Duration::ZERO, 20, hovered);

    assert!(quick.vertical().0 > 0.9, "default: {}", quick.vertical().0);
    assert!(slow.vertical().0 < 0.5, "slowed: {}", slow.vertical().0);
}

#[test]
fn a_slower_press_curve_takes_longer_to_darken() {
    let mut quick = Rig::new();
    let mut slow = Rig::with(|motion| page(motion).press_curve(crawl()));

    let hovered = at(quick.vertical_gutter().center());

    for rig in [&mut quick, &mut slow] {
        let settled = rig.run(Duration::ZERO, 30, hovered);
        let _ = rig.deliver(&press(), hovered);
        let _ = rig.run(settled, 20, hovered);
    }

    assert!(quick.vertical().2 > 0.9, "default: {}", quick.vertical().2);
    assert!(slow.vertical().2 < 0.5, "slowed: {}", slow.vertical().2);
}

fn release() -> Event {
    Event::Mouse(iced::mouse::Event::ButtonReleased(
        iced::mouse::Button::Left,
    ))
}

fn moved(to: Point) -> Event {
    Event::Mouse(iced::mouse::Event::CursorMoved { position: to })
}

/// The reported bug, end to end: driven by real events alone and given
/// only the frames those events ask for, the bar has to thicken under
/// the cursor and settle again once the pill is let go — without
/// waiting for an unrelated scroll to produce a frame.
#[test]
fn the_bar_thickens_and_settles_on_real_events_alone() {
    let mut rig = Rig::new();
    let away = Point::new(20.0, 20.0);
    let mut when = rig.pump(Duration::ZERO, at(away));

    let inside = rig.vertical_gutter().center();
    let _ = rig.deliver(&moved(inside), at(inside));
    when = rig.pump(when, at(inside));

    assert!(rig.vertical().1 > 0.9, "thickened: {}", rig.vertical().1);

    let _ = rig.deliver(&press(), at(inside));
    when = rig.pump(when, at(inside));

    assert!(rig.vertical().2 > 0.9, "darkened: {}", rig.vertical().2);

    let _ = rig.deliver(&release(), at(inside));
    let _ = rig.deliver(&moved(away), at(away));
    let _ = rig.pump(when, at(away));

    assert_eq!(rig.vertical().2, 0.0, "let go of");
    assert_eq!(rig.vertical().1, 0.0, "and thinned again");
}

/// A frame only happens if something asks for one, and nothing else on
/// the page need be moving when the cursor reaches the gutter. Without
/// this the bar lights up only when an unrelated redraw happens along —
/// which is to say, not reliably.
#[test]
fn the_cursor_reaching_the_gutter_asks_for_a_frame() {
    let mut rig = Rig::new();
    let _ = rig.run(Duration::ZERO, 2, at(Point::new(20.0, 20.0)));

    let inside = rig.vertical_gutter().center();

    assert!(rig.deliver(&moved(inside), at(inside)).asked_for_a_frame);
}

#[test]
fn the_cursor_leaving_the_gutter_asks_for_a_frame() {
    let mut rig = Rig::new();
    let inside = rig.vertical_gutter().center();
    let _ = rig.run(Duration::ZERO, 30, at(inside));

    let away = Point::new(20.0, 20.0);

    assert!(rig.deliver(&moved(away), at(away)).asked_for_a_frame);
}

/// Letting go has to settle the pill back, and settling needs a frame.
#[test]
fn letting_go_of_the_pill_asks_for_a_frame() {
    let mut rig = Rig::new();
    let inside = rig.vertical_gutter().center();
    let _ = rig.run(Duration::ZERO, 30, at(inside));
    let _ = rig.deliver(&press(), at(inside));
    let settled = rig.run(Duration::from_millis(480), 20, at(inside));
    let _ = settled;

    assert!(rig.deliver(&release(), at(inside)).asked_for_a_frame);
}

/// The builders have to reach the geometry, not just the struct: a
/// padding nobody reads is a padding nobody sees.
#[test]
fn the_track_padding_builder_moves_the_drawn_pill() {
    let mut bare = Rig::new();
    let mut padded = Rig::with(|motion| page(motion).track_padding(20.0).min_pill(40.0));

    for rig in [&mut bare, &mut padded] {
        let _ = rig.run(Duration::ZERO, 30, at(rig.vertical_gutter().center()));
    }

    let gutter = padded.vertical_gutter();
    assert_eq!(padded.pill().y, gutter.y + 20.0);
    assert_eq!(padded.pill().height, 40.0, "the floor is read too");
    assert_eq!(bare.pill().y, gutter.y + PADDING);
}

/// Every side given to `.track_padding` lands where it says: `top` ahead
/// of the pill, `left` and `right` inside the rail on either side of it.
#[test]
fn the_track_padding_builder_places_the_pill_side_by_side() {
    let mut rig = Rig::with(|motion| {
        page(motion)
            .track_padding(Padding {
                top: 20.0,
                right: 7.0,
                bottom: 0.0,
                left: 5.0,
            })
            .min_pill(0.0)
    });
    let _ = rig.run(Duration::ZERO, 30, at(rig.vertical_gutter().center()));

    let bounds = Layout::new(&rig.node).bounds();
    let rail = rig.vertical_gutter();

    assert_eq!(rail.x + rail.width, bounds.x + bounds.width);
    assert_eq!(rail.width, 5.0 + HOVER.max(REST) + 7.0);
    assert_eq!(rig.pill().y, rail.y + 20.0);
    assert_eq!(
        rig.pill().center_x(),
        bounds.x + bounds.width - 7.0 - HOVER.max(REST) / 2.0
    );
}

/// A single number is the same inset on every side.
#[test]
fn a_single_track_padding_goes_on_every_side() {
    let rig = Rig::with(|motion| page(motion).track_padding(5.0));

    assert_eq!(rig.widget.bar.track_padding, Padding::new(5.0));
}

/// `.margin` holds the drawn bar off the edges, and leaves the track
/// padding inside the rail as it was.
#[test]
fn the_margin_builder_holds_the_drawn_bar_off_the_edges() {
    let mut rig = Rig::with(|motion| {
        page(motion)
            .margin(Padding {
                top: 6.0,
                right: 4.0,
                bottom: 0.0,
                left: 0.0,
            })
            .min_pill(0.0)
    });
    let _ = rig.run(Duration::ZERO, 30, at(rig.vertical_gutter().center()));

    let bounds = Layout::new(&rig.node).bounds();
    let rail = rig.vertical_gutter();

    assert_eq!(rail.x + rail.width, bounds.x + bounds.width - 4.0);
    assert_eq!(rail.y, bounds.y + 6.0);
    assert_eq!(rail.width, PADDING + HOVER.max(REST) + PADDING);
    assert_eq!(rig.pill().y, rail.y + PADDING);
}

/// `.pill` sizes the rail too: it is as thick as the thicker pill.
#[test]
fn the_pill_builder_sizes_the_rail() {
    let rig = Rig::with(|motion| page(motion).pill(2.0, 8.0).track_padding(0.0));

    assert_eq!(rig.vertical_gutter().width, 8.0);
}

/// The whole point of owning the bar: the drawn pill and the drag are
/// the same geometry, so the pill goes exactly where the cursor takes
/// it and the content follows.
#[test]
fn dragging_the_pill_scrolls_the_content() {
    // Its own padding: a long default leaves a track too short for the
    // 30 px drag below, which would clamp and prove nothing.
    let mut rig = Rig::with(|motion| page(motion).track_padding(3.0));
    let gutter = rig.vertical_gutter();
    let _ = rig.run(Duration::ZERO, 30, at(gutter.center()));

    let grabbed = rig.pill().center();
    let _ = rig.deliver(&press(), at(grabbed));
    assert_eq!(rig.dragging(), Some(Axis::Vertical));

    let down = Point::new(grabbed.x, grabbed.y + 30.0);
    let _ = rig.deliver(&moved(down), at(down));

    assert!(rig.reach().offset > 0.0, "scrolled: {}", rig.reach().offset);
    let moved_pill = rig.pill();
    assert!(
        (moved_pill.center().y - down.y).abs() < 0.5,
        "the pill followed the cursor: {} vs {}",
        moved_pill.center().y,
        down.y
    );
}

fn press() -> Event {
    Event::Mouse(iced::mouse::Event::ButtonPressed(iced::mouse::Button::Left))
}

#[test]
fn dragging_the_pill_takes_it_to_the_dragged_colour() {
    let mut rig = Rig::new();
    let inside = at(rig.vertical_gutter().center());

    // The pill has to be visible before it can be grabbed.
    let settled = rig.run(Duration::ZERO, 30, inside);
    let _ = rig.deliver(&press(), inside);
    assert_eq!(
        rig.dragging(),
        Some(Axis::Vertical),
        "a visible pill answers"
    );

    let _ = rig.run(settled, 20, inside);

    assert!(rig.vertical().2 > 0.9, "darkened: {}", rig.vertical().2);
}

/// A press on a pill nobody can see belongs to the content, or the
/// scroll jumps for a reason the eye cannot connect it to.
#[test]
fn a_press_on_a_faded_out_pill_never_reaches_the_scrollable() {
    let mut rig = Rig::new();
    let inside = at(rig.vertical_gutter().center());

    // One frame, so nothing has had time to fade in yet.
    let _ = rig.run(Duration::ZERO, 1, at(Point::new(20.0, 20.0)));

    assert!(
        rig.deliver(&press(), inside).messages.is_empty(),
        "the press never reached the scrollable, so nothing scrolled"
    );
    assert_eq!(rig.dragging(), None, "and nothing was grabbed");
}

#[test]
fn a_wheel_turn_fades_the_bar_in() {
    let motion = Motion::new();
    let renderer = headless();
    let mut widget = page(&motion);
    let mut tree = Tree::new(&widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
    let node = widget.layout(
        &mut tree,
        &renderer,
        &layout::Limits::new(Size::ZERO, FRAME),
    );
    let start = Instant::now();
    let away = at(Point::new(20.0, 20.0));

    frame(
        &mut widget,
        &mut tree,
        &renderer,
        &node,
        &motion,
        start,
        away,
    );
    assert_eq!(
        tree.state.downcast_ref::<State>().values(Axis::Vertical).0,
        0.0,
        "nothing has called for the bar yet"
    );

    deliver(
        &mut widget,
        &mut tree,
        &renderer,
        &node,
        &wheel(0.0, -3.0),
        away,
    );

    for step in 1..30 {
        frame(
            &mut widget,
            &mut tree,
            &renderer,
            &node,
            &motion,
            start + Duration::from_millis(16 * step),
            away,
        );
    }

    assert!(
        tree.state.downcast_ref::<State>().values(Axis::Vertical).0 > 0.9,
        "faded in: {}",
        tree.state.downcast_ref::<State>().values(Axis::Vertical).0
    );
}

// --- smooth scrolling ------------------------------------------------

fn pixels(x: f32, y: f32) -> Event {
    Event::Mouse(iced::mouse::Event::WheelScrolled {
        delta: ScrollDelta::Pixels { x, y },
    })
}

/// One notch of the wheel in pixels: what iced spends a `Lines` delta of
/// one as.
const NOTCH: f32 = 60.0;

/// A page with no engine behind it. Every track is a constant, so
/// nothing may animate — including the scroll.
fn plain(_: &Motion) -> Page<'static> {
    fading_scrollable(iced::widget::container(iced::widget::text("a long page")).height(900.0))
        .width(Length::Fill)
        .height(Length::Fill)
        .on_scroll(|_| Scrolled)
}

/// A turn of the wheel is somewhere to go, not somewhere to be: the
/// content sets off in the frame the wheel turns and arrives over the
/// frames after it.
#[test]
fn a_wheel_turn_is_travelled_rather_than_jumped() {
    let mut rig = Rig::new();
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -1.0), away);

    assert_eq!(
        rig.reach().offset,
        0.0,
        "still where it was in the frame the wheel turned"
    );

    let under_way = rig.run(Duration::from_millis(16), 3, away);
    let part = rig.reach().offset;

    assert!(part > 0.0 && part < NOTCH, "under way: {part}");

    let _ = rig.run(under_way, 60, away);

    assert!(
        (rig.reach().offset - NOTCH).abs() <= 1.0,
        "arrived: {}",
        rig.reach().offset
    );
}

/// A second turn while the first is still travelling adds to it. Reading
/// the delta off the content instead would lose whatever the first turn
/// had left to travel.
///
/// Acceleration off: two notches this close are a series, and this is
/// about what a notch adds, not about what a series makes of it.
#[test]
fn a_second_turn_inside_the_travel_counts_too() {
    let mut rig = Rig::with(|motion| page(motion).scroll_acceleration(1.0));
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -1.0), away);
    let under_way = rig.run(Duration::from_millis(16), 3, away);
    let _ = rig.deliver(&wheel(0.0, -1.0), away);
    let _ = rig.run(under_way, 60, away);

    assert!(
        (rig.reach().offset - 2.0 * NOTCH).abs() <= 1.0,
        "both turns counted: {}",
        rig.reach().offset
    );
}

/// A turn the other way sets off from where the content is, not from
/// where it was going: a reversal has to answer the hand at once rather
/// than spend what is left of a travel going the wrong way.
#[test]
fn a_turn_the_other_way_starts_from_where_the_content_is() {
    let mut rig = Rig::new();
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -3.0), away);
    let under_way = rig.run(Duration::from_millis(16), 3, away);
    let reached = rig.reach().offset;

    assert!(reached < 3.0 * NOTCH, "still travelling: {reached}");

    let _ = rig.deliver(&wheel(0.0, 1.0), away);
    let _ = rig.run(under_way, 60, away);

    assert!(
        rig.reach().offset < reached,
        "turned back from {reached}, where it was, not from where it was going: {}",
        rig.reach().offset
    );
}

/// A touchpad's pixels arrive smoothed already, and a second smoothing
/// is only lag under the fingers.
#[test]
fn a_pixel_delta_lands_at_once() {
    let mut rig = Rig::new();
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&pixels(0.0, -40.0), away);

    assert_eq!(rig.reach().offset, 40.0, "there in the frame it arrived");
}

/// However much is asked for, the travel ends at the end of the content.
#[test]
fn a_flurry_of_turns_stops_at_the_end_of_the_content() {
    let mut rig = Rig::new();
    let away = at(Point::new(20.0, 20.0));

    for _ in 0..20 {
        let _ = rig.deliver(&wheel(0.0, -3.0), away);
    }

    let _ = rig.run(Duration::ZERO, 120, away);

    assert_eq!(
        rig.reach().offset,
        800.0,
        "the content is 900 tall in a frame of 100"
    );
}

/// The travel ends. A widget that kept writing an offset would keep the
/// window awake for as long as the page was open.
#[test]
fn a_travel_that_has_arrived_lets_the_window_sleep() {
    let mut rig = Rig::new();
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -1.0), away);
    let _ = rig.pump(Duration::ZERO, away);

    assert!(!rig.pending, "nothing is asking for another frame");
    assert!(
        (rig.reach().offset - NOTCH).abs() <= 1.0,
        "and the content arrived: {}",
        rig.reach().offset
    );
}

/// A page far too long to reach the end of, so a flurry of turns is
/// measured rather than clamped.
fn tall(motion: &Motion) -> Page<'static> {
    fading_scrollable(iced::widget::container(iced::widget::text("a long page")).height(20_000.0))
        .motion(motion.clone())
        .width(Length::Fill)
        .height(Length::Fill)
        .on_scroll(|_| Scrolled)
}

/// Turns delivered one after another with no frame between them: a wheel
/// spun hard enough that the events outrun the display.
fn flurry(rig: &mut Rig, turns: u32, cursor: mouse::Cursor) {
    // One frame first: a series is measured against the clock the last
    // frame left behind, and before any frame there is none.
    let _ = rig.run(Duration::ZERO, 1, cursor);

    for _ in 0..turns {
        let _ = rig.deliver(&wheel(0.0, -1.0), cursor);
    }
}

/// The wheel spun hard carries further per notch than the same notches
/// spread out, which is the whole of what acceleration is.
#[test]
fn a_fast_series_carries_further_than_the_same_turns_spread_out() {
    let away = at(Point::new(20.0, 20.0));

    let mut spread = Rig::with(tall);
    let mut when = Duration::ZERO;

    for _ in 0..4 {
        let _ = spread.deliver(&wheel(0.0, -1.0), away);
        // 320 ms: well past the window, and still inside the travel.
        when = spread.run(when, 20, away);
    }

    let _ = spread.run(when, 60, away);

    assert!(
        (spread.reach().offset - 4.0 * NOTCH).abs() <= 1.0,
        "four unhurried notches are four notches: {}",
        spread.reach().offset
    );

    let mut fast = Rig::with(tall);
    flurry(&mut fast, 4, away);
    let _ = fast.run(Duration::from_millis(16), 60, away);

    assert!(
        fast.reach().offset > spread.reach().offset,
        "the same four, spun: {} against {}",
        fast.reach().offset,
        spread.reach().offset
    );
}

/// However long the series, a notch is worth at most the ceiling the
/// builder set.
#[test]
fn the_ceiling_holds_the_fastest_notch_down() {
    let away = at(Point::new(20.0, 20.0));
    let mut rig = Rig::with(|motion| tall(motion).scroll_acceleration(2.0));

    flurry(&mut rig, 14, away);
    let _ = rig.run(Duration::from_millis(16), 90, away);

    let travelled = rig.reach().offset;

    assert!(
        travelled > 14.0 * NOTCH,
        "it did accelerate: {travelled} against {}",
        14.0 * NOTCH
    );
    assert!(
        travelled <= 14.0 * 2.0 * NOTCH,
        "but no notch was worth more than twice its own: {travelled} against {}",
        14.0 * 2.0 * NOTCH
    );
}

/// The series is over once the hand stops: the next notch is a notch
/// again.
#[test]
fn a_turn_after_a_pause_is_worth_one_notch_again() {
    let away = at(Point::new(20.0, 20.0));
    let mut rig = Rig::with(tall);

    flurry(&mut rig, 6, away);

    // Long enough for the travel to end, which is longer than the window.
    let settled = rig.run(Duration::from_millis(16), 60, away);
    let spun = rig.reach().offset;

    let _ = rig.deliver(&wheel(0.0, -1.0), away);
    let _ = rig.run(settled, 60, away);

    assert!(
        (rig.reach().offset - (spun + NOTCH)).abs() <= 1.0,
        "one notch on from {spun}: {}",
        rig.reach().offset
    );
}

/// A turn the other way starts the series over. Without that, working the
/// wheel back and forth would wind the multiplier up to its ceiling and
/// leave it there.
#[test]
fn a_turn_the_other_way_starts_the_series_again() {
    let away = at(Point::new(20.0, 20.0));
    let mut rig = Rig::with(tall);

    flurry(&mut rig, 6, away);

    // Part way along, so there is somewhere above to turn back to.
    let under_way = rig.run(Duration::from_millis(16), 12, away);
    let before = rig.reach().offset;

    assert!(before > NOTCH, "far enough down to turn back: {before}");

    let _ = rig.deliver(&wheel(0.0, 1.0), away);
    let _ = rig.run(under_way, 60, away);

    assert!(
        (rig.reach().offset - (before - NOTCH)).abs() <= 1.0,
        "one notch back up from {before}, not a spun one: {}",
        rig.reach().offset
    );
}

/// A ceiling of one is acceleration off, and every notch is a notch.
#[test]
fn a_ceiling_of_one_counts_every_notch_the_same() {
    let away = at(Point::new(20.0, 20.0));
    let mut rig = Rig::with(|motion| tall(motion).scroll_acceleration(1.0));

    flurry(&mut rig, 4, away);
    let _ = rig.run(Duration::from_millis(16), 60, away);

    assert!(
        (rig.reach().offset - 4.0 * NOTCH).abs() <= 1.0,
        "four notches, spun or not: {}",
        rig.reach().offset
    );
}

/// A page holding a scrollable of its own, with the inner one under the
/// cursor every test below puts there.
fn nested(motion: &Motion) -> Page<'static> {
    fading_scrollable(
        iced::widget::container(
            iced::widget::scrollable(
                iced::widget::container(iced::widget::text("a long page")).height(900.0),
            )
            .height(300.0),
        )
        .height(900.0),
    )
    .motion(motion.clone())
    .width(Length::Fill)
    .height(Length::Fill)
    .on_scroll(|_| Scrolled)
}

/// The wheel is read back off the scrollable rather than taken from it,
/// and that is what leaves a scrollable inside this one working: it
/// answers the wheel first, and this one never sees the offset move.
#[test]
fn a_scrollable_inside_takes_the_wheel_first() {
    let mut rig = Rig::with(nested);
    let inside = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -3.0), inside);
    let _ = rig.run(Duration::ZERO, 60, inside);

    assert_eq!(
        rig.reach().offset,
        0.0,
        "the inner scrollable took the turn"
    );
}

/// Turned off, the widget is iced's own scrollable again.
#[test]
fn a_scrollable_with_no_smooth_scroll_lands_at_once() {
    let mut rig = Rig::with(|motion| page(motion).no_smooth_scroll());
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -3.0), away);

    assert_eq!(rig.reach().offset, 3.0 * NOTCH, "there at once");
}

/// A spring curve needs no bound motion: the widget ticks a travel engine
/// of its own, the wheel glides, and the window goes back to sleep once
/// it has arrived.
#[test]
fn a_spring_travel_needs_no_engine() {
    let mut rig = Rig::with(plain);
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -3.0), away);
    assert_eq!(rig.reach().offset, 0.0, "not there at once");

    let _ = rig.pump(Duration::from_millis(16), away);

    assert_eq!(rig.reach().offset, 3.0 * NOTCH, "arrived exactly");
    assert!(!rig.pending, "and stopped asking for frames");
}

/// A fixed-duration curve glides without a bound motion too, on the
/// widget's own engine, and arrives exactly (before the change it landed
/// at once).
#[test]
fn a_fixed_duration_travel_glides_without_a_motion() {
    let mut rig = Rig::with(|motion| {
        plain(motion).scroll_curve(Curve::ease(
            iced_animate::TimingFunction::EASE_OUT,
            Duration::from_millis(200),
        ))
    });
    let away = at(Point::new(20.0, 20.0));

    let _ = rig.deliver(&wheel(0.0, -3.0), away);
    assert_eq!(rig.reach().offset, 0.0, "not there at once");

    let _ = rig.pump(Duration::from_millis(16), away);

    assert_eq!(rig.reach().offset, 3.0 * NOTCH, "arrived exactly");
    assert!(!rig.pending, "and stopped asking for frames");
}

const BAR: Bar = Bar {
    gutter: 10.0,
    thickest: 4.0,
    track_padding: Padding::ZERO,
    margin: Padding::ZERO,
    min_pill: 0.0,
    offset: Vector::ZERO,
};

/// A bar with uneven ends and a floor under the pill. The ends differ
/// on purpose: equal ones would hide a track that took its start from
/// its end.
const PADDED: Bar = Bar {
    gutter: 10.0,
    thickest: 4.0,
    track_padding: Padding {
        top: 4.0,
        right: 6.0,
        bottom: 9.0,
        left: 11.0,
    },
    margin: Padding::ZERO,
    min_pill: 20.0,
    offset: Vector::ZERO,
};

/// A bar held off every edge, by different amounts so a test can tell
/// which side went where.
const EDGED: Bar = Bar {
    gutter: 10.0,
    thickest: 4.0,
    track_padding: Padding::ZERO,
    margin: Padding {
        top: 2.0,
        right: 3.0,
        bottom: 5.0,
        left: 7.0,
    },
    min_pill: 0.0,
    offset: Vector::ZERO,
};

const BOTH: Axes<bool> = Axes {
    vertical: true,
    horizontal: true,
};

const DOWN_ONLY: Axes<bool> = Axes {
    vertical: true,
    horizontal: false,
};

const HOLD: Duration = Duration::from_millis(700);

const SCROLLED: Cue = Cue {
    scrolled: true,
    hovered: false,
    dragging: false,
};

fn both_ways(bounds: Rectangle) -> Rectangle {
    Rectangle::new(bounds.position(), Size::new(600.0, 400.0))
}

fn viewport() -> Rectangle {
    Rectangle::new(Point::new(5.0, 7.0), Size::new(200.0, 100.0))
}

/// A bar that cannot scroll anything must not claim the grab zone: a
/// press near the trailing edge belongs to the content.
#[test]
fn a_scroll_reveals_the_bar() {
    let mut phase = Phase::default();

    let change = phase.settle(SCROLLED, Instant::now(), HOLD);

    assert_eq!(change, Change::Retarget(1.0));
    assert!(phase.shown);
}

/// The bar does not leave the moment the wheel stops; it waits out the
/// hold, and the widget is told when to come back and look.
#[test]
fn a_quiet_frame_books_a_wake_up_at_the_end_of_the_hold() {
    let start = Instant::now();
    let mut phase = Phase::default();
    let _ = phase.settle(SCROLLED, start, HOLD);

    let change = phase.settle(Cue::default(), start, HOLD);

    assert_eq!(change, Change::WakeAt(start + HOLD));
    assert!(phase.shown, "still on screen while the hold runs");
}

/// The runtime keeps a wake-up only until a pass asks for the next
/// frame, so every quiet frame inside the hold has to ask for it again.
#[test]
fn every_quiet_frame_inside_the_hold_asks_again_for_the_same_wake_up() {
    let start = Instant::now();
    let mut phase = Phase::default();
    let _ = phase.settle(SCROLLED, start, HOLD);
    let _ = phase.settle(Cue::default(), start, HOLD);

    let change = phase.settle(Cue::default(), start + HOLD / 2, HOLD);

    assert_eq!(change, Change::WakeAt(start + HOLD));
}

/// The first quiet frame falls while the fade-in is still in flight, so
/// `Host`'s `NextFrame` wipes the wake-up that frame booked. A bar that
/// booked its hide only then would sleep on screen until something else
/// woke the window.
#[test]
fn a_bar_left_alone_leaves_on_its_own() {
    let mut rig = Rig::new();
    let over_content = at(Point::new(10.0, 10.0));

    let scrolled = rig.deliver(&wheel(0.0, -3.0), over_content);
    let slept_at = rig.live(Duration::ZERO, scrolled.request, over_content);

    assert!(
        rig.vertical().0 < 0.01,
        "the window slept at {slept_at:?} with the bar still up: {}",
        rig.vertical().0
    );
    assert!(slept_at >= rig.widget.hold, "it waited out the hold first");
}

#[test]
fn the_bar_leaves_once_the_hold_has_run_out() {
    let start = Instant::now();
    let mut phase = Phase::default();
    let _ = phase.settle(SCROLLED, start, HOLD);
    let _ = phase.settle(Cue::default(), start, HOLD);

    let change = phase.settle(Cue::default(), start + HOLD, HOLD);

    assert_eq!(
        change,
        Change::Hide {
            late: Duration::ZERO
        }
    );
    assert!(!phase.shown);
}

/// A second scroll inside the hold must call the hide off rather than
/// let it fire on the instant it was booked for.
#[test]
fn scrolling_again_inside_the_hold_calls_the_hide_off() {
    let start = Instant::now();
    let mut phase = Phase::default();
    let _ = phase.settle(SCROLLED, start, HOLD);
    let _ = phase.settle(Cue::default(), start, HOLD);

    let resumed = start + HOLD / 2;
    let _ = phase.settle(SCROLLED, resumed, HOLD);
    let change = phase.settle(Cue::default(), resumed, HOLD);

    assert_eq!(change, Change::WakeAt(resumed + HOLD));
    assert_eq!(
        phase.settle(Cue::default(), start + HOLD, HOLD),
        Change::WakeAt(resumed + HOLD),
        "the hold the first scroll booked must not still fire: only the new one is asked for"
    );
    assert!(
        phase.shown,
        "still on screen when the first hold would have ended"
    );
}

/// Nothing is moving and nothing is on screen: the widget must not keep
/// booking frames it has no use for.
#[test]
fn a_hidden_bar_left_alone_asks_for_nothing() {
    let mut phase = Phase::default();

    let change = phase.settle(Cue::default(), Instant::now(), HOLD);

    assert_eq!(change, Change::None);
}

#[test]
fn resting_the_cursor_in_the_gutter_reveals_the_bar() {
    let mut phase = Phase::default();

    let change = phase.settle(
        Cue {
            hovered: true,
            ..Cue::default()
        },
        Instant::now(),
        HOLD,
    );

    assert_eq!(change, Change::Retarget(1.0));
}

/// A drag can outlast both the scrolling and the cursor leaving the
/// gutter, and the bar has to stay up for all of it.
#[test]
fn a_drag_alone_keeps_the_bar_up() {
    let start = Instant::now();
    let mut phase = Phase::default();
    let dragging = Cue {
        dragging: true,
        ..Cue::default()
    };

    let change = phase.settle(dragging, start, HOLD);

    assert_eq!(change, Change::Retarget(1.0));
    assert_eq!(phase.settle(dragging, start + HOLD * 2, HOLD), Change::None);
    assert!(phase.shown);
}

const RAIL: Color = Color::from_rgb(0.0, 0.0, 1.0);
const RAIL_HOVER: Color = Color::from_rgb(1.0, 1.0, 0.0);

fn style() -> Style {
    Style {
        rail: None,
        rail_hover: None,
        scroller: Color::from_rgb(0.0, 0.0, 0.0),
        scroller_hover: Color::from_rgb(1.0, 0.0, 0.0),
        scroller_dragged: Color::from_rgb(0.0, 1.0, 0.0),
        radius: Radius::new(0),
    }
}

#[test]
fn the_pill_grows_from_the_resting_thickness_to_the_hovered_one() {
    assert_eq!(thickness(4.0, 10.0, 0.0), 4.0);
    assert_eq!(thickness(4.0, 10.0, 1.0), 10.0);
    assert_eq!(thickness(4.0, 10.0, 0.5), 7.0);
}

/// `scrollable::draw` skips the quad only for exactly `TRANSPARENT`, so
/// a faded-out pill has to land on that value and not merely near it.
#[test]
fn a_pill_with_no_reveal_left_is_exactly_transparent() {
    assert_eq!(fill(&style(), 0.0, 0.0, 0.0), Color::TRANSPARENT);
    assert_eq!(fill(&style(), 0.0, 1.0, 1.0), Color::TRANSPARENT);
}

#[test]
fn a_bar_given_no_rail_colours_paints_no_rail() {
    assert_eq!(rail(&style(), 1.0, 1.0), None);
}

#[test]
fn a_rail_with_no_reveal_left_is_unpainted() {
    let style = Style {
        rail: Some(RAIL),
        ..style()
    };

    assert_eq!(rail(&style, 0.0, 1.0), None);
}

#[test]
fn a_rail_with_no_hover_colour_holds_the_resting_one() {
    let style = Style {
        rail: Some(RAIL),
        ..style()
    };

    assert_eq!(rail(&style, 1.0, 0.0), Some(RAIL));
    assert_eq!(rail(&style, 1.0, 1.0), Some(RAIL));
}

#[test]
fn a_hovered_rail_takes_the_hover_colour() {
    let style = Style {
        rail: Some(RAIL),
        rail_hover: Some(RAIL_HOVER),
        ..style()
    };

    assert_eq!(rail(&style, 1.0, 0.0), Some(RAIL));
    assert_eq!(rail(&style, 1.0, 1.0), Some(RAIL_HOVER));
}

/// A hover colour with no resting one is the "background only under the
/// cursor" case: it must be absent until the cursor arrives, and it
/// rides the same fade in as the pill.
#[test]
fn a_rail_that_only_exists_on_hover_arrives_with_the_cursor() {
    let style = Style {
        rail_hover: Some(RAIL_HOVER),
        ..style()
    };

    assert_eq!(rail(&style, 1.0, 0.0), None);
    assert_eq!(rail(&style, 1.0, 1.0), Some(RAIL_HOVER));
    assert_eq!(rail(&style, 0.0, 1.0), None, "and only while the bar is up");
}

/// The rail and the pill are drawn from the same three numbers; this is
/// the join that hands both to iced.
#[test]
fn a_hovered_bar_carries_its_rail_and_its_pill_together() {
    let style = Style {
        rail_hover: Some(RAIL_HOVER),
        ..style()
    };

    let bar = bar_style(&style, 1.0, 1.0, 0.0);

    assert_eq!(bar.background, Some(Background::Color(RAIL_HOVER)));
    assert_eq!(
        bar.scroller.background,
        Background::Color(style.scroller_hover)
    );
}

#[test]
fn a_bar_nobody_called_for_paints_neither() {
    let style = Style {
        rail: Some(RAIL),
        ..style()
    };

    let bar = bar_style(&style, 0.0, 0.0, 0.0);

    assert_eq!(bar.background, None);
    assert_eq!(
        bar.scroller.background,
        Background::Color(Color::TRANSPARENT)
    );
}

#[test]
fn a_dragged_pill_takes_the_dragged_colour() {
    assert_eq!(fill(&style(), 1.0, 1.0, 1.0), style().scroller_dragged);
}

#[test]
fn a_revealed_pill_left_alone_takes_the_resting_colour() {
    assert_eq!(fill(&style(), 1.0, 0.0, 0.0), style().scroller);
}

/// An axis the builder never turned on cannot scroll, so it must not
/// claim a grab zone however the content measures.
#[test]
fn a_vertical_only_scrollable_grows_no_horizontal_gutter() {
    let bounds = viewport();

    let gutters = gutters(BAR, DOWN_ONLY, bounds, both_ways(bounds));

    assert_eq!(gutters.horizontal, None);
    assert!(gutters.vertical.is_some());
}

#[test]
fn a_wheel_turn_over_the_content_cues_the_axis_it_scrolls() {
    let bounds = viewport();
    let content = both_ways(bounds);
    let node = nodes(bounds, content);

    let cues = cues(
        BAR,
        BOTH,
        None,
        &wheel(0.0, -3.0),
        Layout::new(&node),
        at(bounds.center()),
    );

    assert!(cues.vertical.scrolled);
    assert!(!cues.horizontal.scrolled);
}

/// A wheel turn is delivered to every widget under the pointer's path,
/// so the bar must check that the pointer is actually over it.
#[test]
fn a_wheel_turn_away_from_the_widget_cues_nothing() {
    let bounds = viewport();
    let node = nodes(bounds, both_ways(bounds));

    let cues = cues(
        BAR,
        BOTH,
        None,
        &wheel(0.0, -3.0),
        Layout::new(&node),
        at(Point::new(bounds.x - 40.0, bounds.y - 40.0)),
    );

    assert!(!cues.vertical.scrolled);
    assert!(!cues.horizontal.scrolled);
}

#[test]
fn the_cursor_in_one_gutter_cues_that_axis_alone() {
    let bounds = viewport();
    let node = nodes(bounds, both_ways(bounds));
    let layout = Layout::new(&node);
    let in_vertical = gutters(BAR, BOTH, bounds, both_ways(bounds))
        .vertical
        .expect("overflowing")
        .center();

    let cues = cues(BAR, BOTH, None, &wheel(0.0, 0.0), layout, at(in_vertical));

    assert!(cues.vertical.hovered);
    assert!(!cues.horizontal.hovered);
}

#[test]
fn a_grabbed_axis_is_cued_as_dragging() {
    let bounds = viewport();
    let node = nodes(bounds, both_ways(bounds));

    let cues = cues(
        BAR,
        BOTH,
        Some(Axis::Horizontal),
        &wheel(0.0, 0.0),
        Layout::new(&node),
        mouse::Cursor::Unavailable,
    );

    assert!(cues.horizontal.dragging);
    assert!(!cues.vertical.dragging);
}

fn shown() -> Axes<f32> {
    Axes {
        vertical: 1.0,
        horizontal: 1.0,
    }
}

#[test]
fn a_press_in_the_vertical_gutter_grabs_that_axis() {
    let bounds = viewport();
    let zones = zones(BAR, gutters(BAR, BOTH, bounds, both_ways(bounds)), bounds);
    let inside = zones.vertical.expect("overflowing").center();

    assert_eq!(grabbed(zones, shown(), at(inside)), Some(Axis::Vertical));
}

#[test]
fn a_press_on_the_content_grabs_nothing() {
    let bounds = viewport();
    let zones = zones(BAR, gutters(BAR, BOTH, bounds, both_ways(bounds)), bounds);

    assert_eq!(grabbed(zones, shown(), at(bounds.center())), None);
}

/// The pill is invisible until something calls for it, and what cannot
/// be seen must not answer the button.
#[test]
fn a_press_on_an_invisible_pill_is_left_to_the_content() {
    let bounds = viewport();
    let zones = zones(BAR, gutters(BAR, BOTH, bounds, both_ways(bounds)), bounds);
    let inside = zones.vertical.expect("overflowing").center();

    assert_eq!(grabbed(zones, Axes::default(), at(inside)), None);
}

// --- where the pill sits ---------------------------------------------

/// A 200-long gutter over a viewport of 100 showing content of 400.
const GUTTER_LEN: f32 = 200.0;
const VIEWPORT: f32 = 100.0;
const CONTENT: f32 = 400.0;

#[test]
fn the_pill_starts_after_the_padding() {
    let (start, _) =
        pill_span(PADDED, Axis::Vertical, GUTTER_LEN, VIEWPORT, CONTENT, 0.0).expect("overflows");

    assert_eq!(start, PADDED.track_padding.top);
}

#[test]
fn the_pill_stops_before_the_padding_at_the_far_end() {
    let scrollable = CONTENT - VIEWPORT;
    let (start, length) = pill_span(
        PADDED,
        Axis::Vertical,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        scrollable,
    )
    .expect("overflows");

    assert_eq!(start + length, GUTTER_LEN - PADDED.track_padding.bottom);
}

#[test]
fn the_pill_never_shrinks_below_its_minimum() {
    let (_, length) =
        pill_span(PADDED, Axis::Vertical, GUTTER_LEN, VIEWPORT, 100_000.0, 0.0).expect("overflows");

    assert_eq!(length, PADDED.min_pill);
}

/// A floor taller than the track it has to sit in gives way to the
/// track: a pill longer than its rail would draw outside the gutter.
#[test]
fn a_minimum_that_cannot_fit_gives_way_to_the_track() {
    // A 24-long gutter leaves an 11-long track once the top and bottom
    // have had theirs, shorter than the 20 the bar asks for as a floor.
    let (_, length) =
        pill_span(PADDED, Axis::Vertical, 24.0, VIEWPORT, 100_000.0, 0.0).expect("overflows");

    assert_eq!(
        length,
        24.0 - PADDED.track_padding.top - PADDED.track_padding.bottom
    );
}

#[test]
fn a_content_that_fits_has_no_pill() {
    assert_eq!(
        pill_span(PADDED, Axis::Vertical, GUTTER_LEN, VIEWPORT, VIEWPORT, 0.0),
        None
    );
}

/// The drag has to be the exact inverse of the drawing, or the pill
/// slides out from under the cursor as it is dragged.
#[test]
fn dragging_a_pill_to_where_it_already_is_moves_nothing() {
    let offset = 137.0;
    let (start, length) = pill_span(
        PADDED,
        Axis::Vertical,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        offset,
    )
    .expect("overflows");

    let grabbed_at = 0.25;
    let under_cursor = start + length * grabbed_at;
    let back = offset_for(
        PADDED,
        Axis::Vertical,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        length,
        grabbed_at,
        under_cursor,
    );

    assert!((back - offset).abs() < 0.001, "{back} vs {offset}");
}

#[test]
fn a_drag_past_the_end_stops_at_the_end() {
    let (_, length) =
        pill_span(PADDED, Axis::Vertical, GUTTER_LEN, VIEWPORT, CONTENT, 0.0).expect("overflows");

    let far = offset_for(
        PADDED,
        Axis::Vertical,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        length,
        0.5,
        GUTTER_LEN * 4.0,
    );

    assert_eq!(far, CONTENT - VIEWPORT);
}

#[test]
fn the_vertical_pill_runs_down_its_gutter_and_is_centred_across_it() {
    let gutter = Rectangle::new(Point::new(190.0, 7.0), Size::new(10.0, GUTTER_LEN));

    let bar = Bar {
        thickest: 10.0,
        ..BAR
    };
    let pill = pill(bar, Axis::Vertical, gutter, (4.0, 60.0), 6.0);

    assert_eq!(pill.y, gutter.y + 4.0);
    assert_eq!(pill.height, 60.0);
    assert_eq!(pill.width, 6.0);
    assert_eq!(pill.center_x(), gutter.center_x());
}

#[test]
fn the_horizontal_pill_runs_along_its_gutter_and_is_centred_across_it() {
    let gutter = Rectangle::new(Point::new(5.0, 97.0), Size::new(GUTTER_LEN, 10.0));

    let bar = Bar {
        thickest: 10.0,
        ..BAR
    };
    let pill = pill(bar, Axis::Horizontal, gutter, (4.0, 60.0), 6.0);

    assert_eq!(pill.x, gutter.x + 4.0);
    assert_eq!(pill.width, 60.0);
    assert_eq!(pill.height, 6.0);
    assert_eq!(pill.center_y(), gutter.center_y());
}

/// The padding lives inside the rail: across the bar it widens the box
/// the rail is painted in, and the box itself stays against its edge.
#[test]
fn the_padding_widens_the_rail_across_the_bar() {
    let bounds = viewport();
    let rails = gutters(PADDED, BOTH, bounds, both_ways(bounds));

    let vertical = rails.vertical.expect("overflowing");
    let horizontal = rails.horizontal.expect("overflowing");

    assert_eq!(vertical.x + vertical.width, bounds.x + bounds.width);
    assert_eq!(
        vertical.width,
        11.0 + PADDED.thickest + 6.0,
        "left + gutter + right"
    );
    assert_eq!(horizontal.y + horizontal.height, bounds.y + bounds.height);
    assert_eq!(
        horizontal.height,
        4.0 + PADDED.thickest + 9.0,
        "top + gutter + bottom"
    );
}

/// Across its rail the pill sits in what the padding leaves: after
/// `left` for the vertical bar, after `top` for the horizontal one —
/// uneven sides, so a pill centred on the whole rail is caught.
#[test]
fn the_pill_sits_between_the_padding_across_its_rail() {
    let vertical_rail = Rectangle::new(Point::new(190.0, 7.0), Size::new(21.0, GUTTER_LEN));
    let horizontal_rail = Rectangle::new(Point::new(5.0, 97.0), Size::new(GUTTER_LEN, 17.0));

    let vertical = pill(PADDED, Axis::Vertical, vertical_rail, (4.0, 60.0), 2.0);
    let horizontal = pill(PADDED, Axis::Horizontal, horizontal_rail, (4.0, 60.0), 2.0);

    assert_eq!(vertical.center_x(), 190.0 + 11.0 + PADDED.thickest / 2.0);
    assert_eq!(horizontal.center_y(), 97.0 + 4.0 + PADDED.thickest / 2.0);
}

/// With no track padding there is nothing around the pill: the rail is
/// the pill, across and at the start of the track alike.
#[test]
fn a_rail_with_no_padding_hugs_the_pill() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(200.0, 400.0));
    let rail = gutters(BAR, BOTH, bounds, content)
        .vertical
        .expect("overflowing");

    let pill = pill(BAR, Axis::Vertical, rail, (0.0, 30.0), BAR.thickest);

    assert_eq!(rail.width, BAR.thickest);
    assert_eq!((pill.x, pill.width), (rail.x, rail.width));
    assert_eq!(pill.y, rail.y);
}

/// An even track padding is even: the thickest pill sits as far from
/// the rail's sides as from the start of its track.
#[test]
fn an_even_track_padding_is_even_on_every_side() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(200.0, 400.0));
    let bar = Bar {
        track_padding: Padding::new(3.0),
        ..BAR
    };
    let rail = gutters(bar, BOTH, bounds, content)
        .vertical
        .expect("overflowing");
    let span =
        pill_span(bar, Axis::Vertical, rail.height, VIEWPORT, CONTENT, 0.0).expect("overflows");

    let pill = pill(bar, Axis::Vertical, rail, span, bar.thickest);

    assert_eq!(pill.x - rail.x, 3.0, "left");
    assert_eq!((rail.x + rail.width) - (pill.x + pill.width), 3.0, "right");
    assert_eq!(pill.y - rail.y, 3.0, "top");
}

/// A rail drawn thin must not be a thin target: the grab zone keeps
/// the gutter's width in from the edge whatever the rail measures.
#[test]
fn a_thin_rail_is_still_grabbed_across_the_whole_gutter() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(200.0, 400.0));
    let rails = gutters(BAR, BOTH, bounds, content);

    let zone = zones(BAR, rails, bounds).vertical.expect("overflowing");

    assert!(rails.vertical.expect("overflowing").width < BAR.gutter);
    assert_eq!(zone.x, bounds.x + bounds.width - BAR.gutter);
    assert_eq!(zone.width, BAR.gutter);
}

/// Widened past their rails, the two zones would meet in the corner:
/// each stops where the other begins, so one press is one axis.
#[test]
fn the_widened_zones_never_share_the_corner() {
    let bounds = viewport();
    let zones = zones(BAR, gutters(BAR, BOTH, bounds, both_ways(bounds)), bounds);

    let v = zones.vertical.expect("overflowing");
    let h = zones.horizontal.expect("overflowing");
    let overlap =
        v.x < h.x + h.width && h.x < v.x + v.width && v.y < h.y + h.height && h.y < v.y + v.height;

    assert!(!overlap, "{v:?} and {h:?}");
}

/// The margin sits outside the rails: they live in the viewport shrunk
/// by it, each against its own inset edge, and still give the corner up.
#[test]
fn the_margin_holds_the_rails_off_the_edges() {
    let bounds = viewport();
    let rails = gutters(EDGED, BOTH, bounds, both_ways(bounds));

    assert_eq!(
        rails.vertical,
        Some(Rectangle {
            x: bounds.x + bounds.width - 3.0 - EDGED.thickest,
            y: bounds.y + 2.0,
            width: EDGED.thickest,
            height: bounds.height - 2.0 - 5.0 - EDGED.thickest,
        })
    );
    assert_eq!(
        rails.horizontal,
        Some(Rectangle {
            x: bounds.x + 7.0,
            y: bounds.y + bounds.height - 5.0 - EDGED.thickest,
            width: bounds.width - 7.0 - 3.0 - EDGED.thickest,
            height: EDGED.thickest,
        })
    );
}

/// Margin and track padding are two different boxes: one moves the rail,
/// the other stays inside it.
#[test]
fn the_margin_leaves_the_rail_its_track_padding() {
    let bounds = viewport();
    let bar = Bar {
        margin: EDGED.margin,
        ..PADDED
    };

    let rail = gutters(bar, BOTH, bounds, both_ways(bounds))
        .vertical
        .expect("overflowing");

    assert_eq!(rail.x + rail.width, bounds.x + bounds.width - 3.0);
    assert_eq!(rail.width, 11.0 + PADDED.thickest + 6.0);
}

/// Holding a rail off its edge must not leave a dead strip there.
#[test]
fn a_rail_held_off_its_edge_still_answers_at_the_edge() {
    let bounds = viewport();
    let rails = gutters(EDGED, BOTH, bounds, both_ways(bounds));
    let zones = zones(EDGED, rails, bounds);

    let vertical = zones.vertical.expect("overflowing");
    let horizontal = zones.horizontal.expect("overflowing");
    let rail = rails.vertical.expect("overflowing");

    assert_eq!(vertical.x + vertical.width, bounds.x + bounds.width);
    assert_eq!(vertical.y, rail.y);
    assert_eq!(horizontal.y + horizontal.height, bounds.y + bounds.height);
}

/// A lone bar has its whole inset edge: the margin ends it, not a corner.
#[test]
fn a_lone_rail_runs_its_edge_between_the_margins() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(200.0, 400.0));

    let rail = gutters(EDGED, BOTH, bounds, content)
        .vertical
        .expect("overflowing");

    assert_eq!(rail.height, bounds.height - 2.0 - 5.0);
}

#[test]
fn a_content_that_fits_grows_no_gutter() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), bounds.size());

    let gutters = gutters(BAR, BOTH, bounds, content);

    assert_eq!(gutters.vertical, None);
    assert_eq!(gutters.horizontal, None);
}

/// Neither bar may claim the corner: each stops short of the other's
/// whole rail, padding included.
#[test]
fn each_gutter_gives_the_corner_up_to_the_other() {
    let bounds = viewport();

    let gutters = gutters(PADDED, BOTH, bounds, both_ways(bounds));

    assert_eq!(
        gutters.vertical.expect("overflowing").height,
        bounds.height - (4.0 + PADDED.thickest + 9.0)
    );
    assert_eq!(
        gutters.horizontal.expect("overflowing").width,
        bounds.width - (11.0 + PADDED.thickest + 6.0)
    );
}

/// The horizontal bar's track runs left to right, so it takes its ends
/// from `left` and `right` and not from the vertical bar's pair.
#[test]
fn the_horizontal_track_takes_its_ends_from_left_and_right() {
    let (start, _) =
        pill_span(PADDED, Axis::Horizontal, GUTTER_LEN, VIEWPORT, CONTENT, 0.0).expect("overflows");
    let (far_start, far_length) = pill_span(
        PADDED,
        Axis::Horizontal,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        CONTENT - VIEWPORT,
    )
    .expect("overflows");

    assert_eq!(start, PADDED.track_padding.left);
    assert_eq!(
        far_start + far_length,
        GUTTER_LEN - PADDED.track_padding.right
    );
}

#[test]
fn a_horizontal_drag_with_uneven_ends_lands_where_it_started() {
    let offset = 211.0;
    let (start, length) = pill_span(
        PADDED,
        Axis::Horizontal,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        offset,
    )
    .expect("overflows");

    let back = offset_for(
        PADDED,
        Axis::Horizontal,
        GUTTER_LEN,
        VIEWPORT,
        CONTENT,
        length,
        0.75,
        start + length * 0.75,
    );

    assert!((back - offset).abs() < 0.001, "{back} vs {offset}");
}

/// One bar alone has the whole edge: there is no corner to give up.
#[test]
fn a_lone_gutter_runs_the_whole_edge() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(200.0, 400.0));

    let gutters = gutters(BAR, BOTH, bounds, content);

    assert_eq!(gutters.vertical.expect("overflowing").height, bounds.height);
}

#[test]
fn a_wider_content_puts_the_horizontal_gutter_along_the_bottom_edge() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(600.0, 100.0));

    let gutters = gutters(BAR, BOTH, bounds, content);

    assert_eq!(
        gutters.horizontal,
        Some(Rectangle {
            x: bounds.x,
            y: bounds.y + bounds.height - BAR.thickest,
            width: bounds.width,
            height: BAR.thickest,
        })
    );
}

#[test]
fn a_taller_content_puts_the_vertical_gutter_on_the_trailing_edge() {
    let bounds = viewport();
    let content = Rectangle::new(bounds.position(), Size::new(200.0, 400.0));

    let gutters = gutters(BAR, BOTH, bounds, content);

    assert_eq!(
        gutters.vertical,
        Some(Rectangle {
            x: bounds.x + bounds.width - BAR.thickest,
            y: bounds.y,
            width: BAR.thickest,
            height: bounds.height,
        })
    );
}

/// The first frame after the hold is late by however long the frame rate
/// makes it; the hide is still dated to the hold's end.
#[test]
fn a_late_frame_dates_the_hide_to_the_end_of_the_hold() {
    let start = Instant::now();
    let mut phase = Phase::default();
    let _ = phase.settle(SCROLLED, start, HOLD);
    let _ = phase.settle(Cue::default(), start, HOLD);

    let late = Duration::from_millis(90);
    let change = phase.settle(Cue::default(), start + HOLD + late, HOLD);

    assert_eq!(change, Change::Hide { late });
}

/// The fade is a function of the clock: at 10 Hz the first frame after the
/// hold comes 90 ms late, yet 140 ms after the hold (of a 180 ms fade) the bar has faded
/// exactly as far as it has at 60 Hz.
#[test]
fn the_hide_fade_does_not_depend_on_the_frame_rate() {
    fn reveal(frames: impl Fn(Duration) -> Vec<Duration>) -> f32 {
        let mut rig = Rig::new();
        let over_content = at(Point::new(10.0, 10.0));
        let _ = rig.deliver(&wheel(0.0, -3.0), over_content);
        // The same opening for both: the bar shows and the hold is booked.
        let _ = rig.run(Duration::ZERO, 30, over_content);
        assert!(
            rig.vertical().0 > 0.99,
            "the bar is up: {}",
            rig.vertical().0
        );
        let hide_at = rig
            .tree
            .state
            .downcast_ref::<State>()
            .phase
            .vertical
            .hide_at
            .expect("the hold is booked")
            - rig.start;
        for frame in frames(hide_at) {
            let now = rig.start + frame;
            // Animation time is real time unless declared: the retarget is
            // made at this frame's instant.
            iced_animate::testing::declare_at(&rig.motion, Some(now));
            let _ = rig.motion.tick(now);
            let _ = rig.deliver(
                &Event::Window(window::Event::RedrawRequested(now)),
                over_content,
            );
        }
        rig.vertical().0
    }

    let end = Duration::from_millis(140);
    let fast = reveal(|hide_at| {
        let first = Duration::from_millis(30 * 16);
        let mut frames: Vec<Duration> = (0..200)
            .map(|step| first + Duration::from_millis(16 * step))
            .take_while(|frame| *frame < hide_at + end)
            .collect();
        frames.push(hide_at + end);
        frames
    });
    let slow = reveal(|hide_at| vec![hide_at + Duration::from_millis(90), hide_at + end]);

    assert!(fast < 1.0 && fast > 0.0, "mid-fade at 60 Hz: {fast}");
    // Same clock, same curve, CPU arithmetic: equal up to f32 rounding.
    assert!(
        (fast - slow).abs() < 1e-4,
        "at hide + 140 ms: {fast} at 60 Hz, {slow} at 10 Hz"
    );
}

#[test]
fn scroll_timeline_syncs_layout_wheel_and_stays_idle_at_rest() {
    use iced::window::RedrawRequest;
    use iced_animate::timeline::{ScrollAxis, ScrollTimeline, TimelinePhase};

    let renderer = headless();
    let limits = layout::Limits::new(Size::ZERO, FRAME);

    // Non-overflowing scrollable marks its timeline inactive immediately on layout.
    let short_tl = ScrollTimeline::new(ScrollAxis::Block);
    let mut short: Page<'static> =
        fading_scrollable(iced::widget::container(iced::widget::text("short")).height(40.0))
            .width(Length::Fill)
            .height(Length::Fill)
            .scroll_timeline(short_tl.clone());
    let mut short_tree = Tree::new(&short as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
    let _ = short.layout(&mut short_tree, &renderer, &limits);
    assert_eq!(short_tl.sample(), None);

    // Overflowing scrollable (900 px in 100 px viewport) reports metrics on initial layout,
    // stays idle when stationary, updates on wheel scroll, and returns to idle.
    let v_tl = ScrollTimeline::new(ScrollAxis::Block);
    let h_tl = ScrollTimeline::new(ScrollAxis::Inline);
    let mut widget: Page<'static> = fading_scrollable(
        iced::widget::container(iced::widget::text("wide and tall"))
            .width(500.0)
            .height(900.0),
    )
    .horizontal()
    .no_smooth_scroll()
    .width(Length::Fill)
    .height(Length::Fill)
    .scroll_timeline(v_tl.clone())
    .scroll_timeline(h_tl.clone());

    let mut tree = Tree::new(&widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
    let node = widget.layout(&mut tree, &renderer, &limits);

    let sample_v = v_tl
        .sample()
        .expect("vertical timeline active after layout");
    assert_eq!(sample_v.phase, TimelinePhase::Active);
    assert_eq!(sample_v.progress, 0.0);
    let sample_h = h_tl
        .sample()
        .expect("horizontal timeline active after layout");
    assert_eq!(sample_h.phase, TimelinePhase::Active);
    assert_eq!(sample_h.progress, 0.0);

    let now = Instant::now();
    let away = mouse::Cursor::Unavailable;
    let idle = deliver(
        &mut widget,
        &mut tree,
        &renderer,
        &node,
        &Event::Window(window::Event::RedrawRequested(now)),
        away,
    );
    assert_eq!(idle.request, RedrawRequest::Wait);

    // Wheel scroll down by 2 lines (120 px out of 800 px max scroll -> progress 0.15).
    let over = at(Point::new(50.0, 50.0));
    let version_before = v_tl.version();
    let scrolled = deliver(
        &mut widget,
        &mut tree,
        &renderer,
        &node,
        &wheel(0.0, -2.0),
        over,
    );
    assert_eq!(scrolled.request, RedrawRequest::NextFrame);
    assert!(v_tl.version() > version_before);
    let after_wheel = v_tl.sample().expect("active after wheel");
    assert!((after_wheel.progress - 120.0 / 800.0).abs() < 1e-4);

    // Advance past the bar hold so the scrollable is completely stationary, then verify Wait.
    let mut t = now + Duration::from_millis(16);
    for step in [
        Duration::ZERO,
        Duration::from_secs(2),
        Duration::from_secs(1),
    ] {
        t += step;
        let _ = deliver(
            &mut widget,
            &mut tree,
            &renderer,
            &node,
            &Event::Window(window::Event::RedrawRequested(t)),
            away,
        );
    }
    let settled = deliver(
        &mut widget,
        &mut tree,
        &renderer,
        &node,
        &Event::Window(window::Event::RedrawRequested(
            t + Duration::from_millis(16),
        )),
        away,
    );
    assert_eq!(settled.request, RedrawRequest::Wait);
}

#[test]
fn scroll_timeline_reports_subpixel_offsets_during_smooth_travel() {
    use iced_animate::timeline::{ScrollAxis, ScrollTimeline};

    let renderer = headless();
    let limits = layout::Limits::new(Size::ZERO, FRAME);
    let away = mouse::Cursor::Unavailable;
    let over = at(Point::new(50.0, 50.0));

    let sub_tl = ScrollTimeline::new(ScrollAxis::Block);
    let motion = Motion::new();
    let mut sub_widget: Page<'static> =
        fading_scrollable(iced::widget::container(iced::widget::text("subpixel")).height(900.0))
            .motion(motion.clone())
            .subpixel_scroll(true)
            .width(Length::Fill)
            .height(Length::Fill)
            .scroll_timeline(sub_tl.clone());
    let mut sub_tree =
        Tree::new(&sub_widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
    let sub_node = sub_widget.layout(&mut sub_tree, &renderer, &limits);
    let t0 = Instant::now();
    iced_animate::testing::declare_at(&motion, Some(t0));
    frame(
        &mut sub_widget,
        &mut sub_tree,
        &renderer,
        &sub_node,
        &motion,
        t0,
        away,
    );

    let _ = deliver(
        &mut sub_widget,
        &mut sub_tree,
        &renderer,
        &sub_node,
        &wheel(0.0, -1.0),
        over,
    );
    let mut saw_fractional = false;
    for step in 1..=30 {
        let now = t0 + Duration::from_millis(8 * step);
        iced_animate::testing::declare_at(&motion, Some(now));
        frame(
            &mut sub_widget,
            &mut sub_tree,
            &renderer,
            &sub_node,
            &motion,
            now,
            away,
        );
        let offset = sub_tl.progress().expect("active") * 800.0;
        if (offset - offset.round()).abs() > 1e-3 {
            saw_fractional = true;
            break;
        }
    }
    iced_animate::testing::declare_at(&motion, None);
    assert!(
        saw_fractional,
        "subpixel_scroll(true) must publish fractional offsets to ScrollTimeline during travel"
    );
}

const FRACTIONAL_VP: Size = Size::new(200.0, 200.0);

struct FractionalRig {
    widget: Page<'static>,
    tree: Tree,
    renderer: crate::Renderer,
    node: Node,
    motion: Motion,
    tl: ScrollTimeline,
    id: iced::widget::Id,
    now: Instant,
}

impl FractionalRig {
    fn vertical(height: f32, subpixel: bool, smooth: bool) -> Self {
        use iced_animate::timeline::ScrollAxis;

        let renderer = headless();
        let limits = layout::Limits::new(Size::ZERO, FRACTIONAL_VP);
        let id = iced::widget::Id::new("fractional-v");
        let tl = ScrollTimeline::new(ScrollAxis::Block);
        let motion = Motion::new();
        let mut widget: Page<'static> = fading_scrollable(
            iced::widget::container(iced::widget::Space::new().width(200.0).height(height))
                .height(height),
        )
        .id(id.clone())
        .motion(motion.clone())
        .scroll_acceleration(1.0)
        .subpixel_scroll(subpixel)
        .width(Length::Fill)
        .height(Length::Fill)
        .scroll_timeline(tl.clone());
        if !smooth {
            widget = widget.no_smooth_scroll();
        }
        let mut tree = Tree::new(&widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
        let node = widget.layout(&mut tree, &renderer, &limits);
        Self {
            widget,
            tree,
            renderer,
            node,
            motion,
            tl,
            id,
            now: Instant::now(),
        }
    }

    fn horizontal(
        width: f32,
        axis: iced_animate::timeline::ScrollAxis,
        subpixel: bool,
        smooth: bool,
    ) -> Self {
        let renderer = headless();
        let limits = layout::Limits::new(Size::ZERO, FRACTIONAL_VP);
        let id = iced::widget::Id::new("fractional-h");
        let tl = ScrollTimeline::new(axis);
        let motion = Motion::new();
        let mut widget: Page<'static> = fading_scrollable(
            iced::widget::container(iced::widget::Space::new().width(width).height(200.0))
                .width(width),
        )
        .id(id.clone())
        .horizontal()
        .no_vertical()
        .motion(motion.clone())
        .subpixel_scroll(subpixel)
        .width(Length::Fill)
        .height(Length::Fill)
        .scroll_timeline(tl.clone());
        if !smooth {
            widget = widget.no_smooth_scroll();
        }
        let mut tree = Tree::new(&widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
        let node = widget.layout(&mut tree, &renderer, &limits);
        Self {
            widget,
            tree,
            renderer,
            node,
            motion,
            tl,
            id,
            now: Instant::now(),
        }
    }

    fn deliver(&mut self, event: &Event, cursor: mouse::Cursor) -> Delivered {
        let mut messages = Vec::new();
        let mut shell = Shell::new(&mut messages);
        self.widget.update(
            &mut self.tree,
            event,
            Layout::new(&self.node),
            cursor,
            &self.renderer,
            &mut clipboard::Null,
            &mut shell,
            &Rectangle::with_size(FRACTIONAL_VP),
        );
        Delivered {
            asked_for_a_frame: shell.redraw_request() != iced::window::RedrawRequest::Wait,
            request: shell.redraw_request(),
            messages,
        }
    }

    fn run_frames(&mut self, count: usize, cursor: mouse::Cursor) {
        for _ in 0..count {
            self.now += Duration::from_millis(16);
            iced_animate::testing::declare_at(&self.motion, Some(self.now));
            let _ = self.motion.tick(self.now);
            let _ = self.deliver(
                &Event::Window(window::Event::RedrawRequested(self.now)),
                cursor,
            );
        }
        iced_animate::testing::declare_at(&self.motion, None);
    }

    fn operate(&mut self, op: &mut dyn Operation) {
        self.widget
            .operate(&mut self.tree, Layout::new(&self.node), &self.renderer, op);
    }

    fn assert_at_100(&mut self, label: &str) {
        use iced_animate::Keyframes;
        use iced_animate::timeline::{TimelineOptions, TimelinePhase};

        let sample = self
            .tl
            .sample()
            .unwrap_or_else(|| panic!("{label}: expected active sample"));
        assert_eq!(
            sample.phase,
            TimelinePhase::Active,
            "{label}: phase must be Active, not After"
        );
        assert_eq!(
            sample.progress, 1.0,
            "{label}: progress must reach exact 1.0"
        );
        let fill_none = Anim::from_timeline_with(
            &self.tl,
            Keyframes::between(0.0_f32, 100.0),
            -1.0_f32,
            TimelineOptions::default(),
        );
        assert_eq!(
            fill_none.get(),
            100.0,
            "{label}: CSS default Fill::None must evaluate 100% keyframe"
        );

        let version_before = self.tl.version();
        let limits = layout::Limits::new(Size::ZERO, FRACTIONAL_VP);
        let _ = self.widget.layout(&mut self.tree, &self.renderer, &limits);
        assert_eq!(
            self.tl.version(),
            version_before,
            "{label}: subsequent layout() must not bump timeline version"
        );
    }
}

#[test]
fn scroll_timeline_reaches_100_percent_on_fractional_ranges_via_wheel_and_drag() {
    let over = at(Point::new(50.0, 50.0));
    let away = mouse::Cursor::Unavailable;

    for subpixel in [false, true] {
        for height in [500.3_f32, 201.4, 200.4, 500.5, 500.7] {
            let limit = height - FRACTIONAL_VP.height;

            // Smooth wheel (`Lines`), single large scroll.
            let mut r = FractionalRig::vertical(height, subpixel, true);
            r.run_frames(1, away);
            let _ = r.deliver(&wheel(0.0, -10.0), over);
            r.run_frames(90, away);
            r.assert_at_100(&format!("smooth wheel h={height} subpixel={subpixel}"));

            // Incremental smooth wheel (`5 notches then 1 more` on H=500.3: 300.0 -> 300.3).
            if (height - 500.3).abs() < 1e-4 {
                let mut r = FractionalRig::vertical(height, subpixel, true);
                r.run_frames(1, away);
                let _ = r.deliver(&wheel(0.0, -5.0), over);
                r.run_frames(90, away);
                let _ = r.deliver(&wheel(0.0, -1.0), over);
                r.run_frames(90, away);
                r.assert_at_100(&format!("incremental 5+1 h={height} subpixel={subpixel}"));
            }

            // `no_smooth_scroll()` with `Lines`.
            let mut r = FractionalRig::vertical(height, subpixel, false);
            let _ = r.deliver(&wheel(0.0, -10.0), over);
            r.assert_at_100(&format!("no_smooth_scroll h={height} subpixel={subpixel}"));

            // `ScrollDelta::Pixels`.
            let mut r = FractionalRig::vertical(height, subpixel, true);
            let _ = r.deliver(&pixels(0.0, -(limit + 50.0)), over);
            r.assert_at_100(&format!("pixels h={height} subpixel={subpixel}"));

            // Scrollbar drag to the bottom of the gutter.
            let mut r = FractionalRig::vertical(height, subpixel, true);
            let gutter = gutters(
                r.widget.bar,
                r.widget.axes,
                Layout::new(&r.node).bounds(),
                Layout::new(&r.node).children().next().unwrap().bounds(),
            )
            .vertical
            .expect("vertical gutter");
            let inside = at(gutter.center());
            r.run_frames(30, inside);
            let _ = r.deliver(&press(), inside);
            let bottom = Point::new(gutter.center_x(), gutter.y + gutter.height + 20.0);
            let _ = r.deliver(&moved(bottom), at(bottom));
            r.assert_at_100(&format!("drag h={height} subpixel={subpixel}"));
        }
    }
}

#[test]
fn scroll_timeline_reaches_100_percent_on_fractional_ranges_via_operations() {
    use iced::advanced::widget::operation::scrollable as scroll_op;

    let away = mouse::Cursor::Unavailable;

    for subpixel in [false, true] {
        for height in [500.3_f32, 201.4, 200.4, 500.5, 500.7] {
            let limit = height - FRACTIONAL_VP.height;

            // `glide_to` (requested smooth glide).
            let mut r = FractionalRig::vertical(height, subpixel, true);
            r.run_frames(1, away);
            r.tree
                .state
                .downcast_mut::<State>()
                .requested
                .to(AbsoluteOffset {
                    x: None,
                    y: Some(limit),
                });
            r.run_frames(90, away);
            r.assert_at_100(&format!("glide_to h={height} subpixel={subpixel}"));

            // `scrollable::snap_to(id, RelativeOffset::END)`.
            let mut r = FractionalRig::vertical(height, subpixel, true);
            let mut op = scroll_op::snap_to::<()>(r.id.clone(), RelativeOffset::END.into());
            r.operate(&mut op);
            r.assert_at_100(&format!("snap_to immediate h={height} subpixel={subpixel}"));
            r.run_frames(4, away);
            r.assert_at_100(&format!("snap_to settled h={height} subpixel={subpixel}"));

            // `scrollable::scroll_to`.
            let mut r = FractionalRig::vertical(height, subpixel, true);
            let mut op = scroll_op::scroll_to::<()>(
                r.id.clone(),
                AbsoluteOffset {
                    x: None,
                    y: Some(limit),
                },
            );
            r.operate(&mut op);
            r.assert_at_100(&format!("scroll_to h={height} subpixel={subpixel}"));

            // `scrollable::scroll_by` (including incremental sub-pixel steps).
            let mut r = FractionalRig::vertical(height, subpixel, true);
            let first_step = limit.floor();
            let mut op1 = scroll_op::scroll_by::<()>(
                r.id.clone(),
                AbsoluteOffset {
                    x: 0.0,
                    y: first_step,
                },
            );
            r.operate(&mut op1);
            let mut op2 = scroll_op::scroll_by::<()>(
                r.id.clone(),
                AbsoluteOffset {
                    x: 0.0,
                    y: limit - first_step + 1.0,
                },
            );
            r.operate(&mut op2);
            r.assert_at_100(&format!("scroll_by h={height} subpixel={subpixel}"));
        }
    }
}

#[test]
fn scroll_timeline_reaches_100_percent_on_fractional_horizontal_range() {
    use iced::advanced::widget::operation::scrollable as scroll_op;
    use iced_animate::timeline::ScrollAxis;

    let over = at(Point::new(50.0, 50.0));
    let away = mouse::Cursor::Unavailable;

    for subpixel in [false, true] {
        for width in [500.3_f32, 500.7] {
            // Smooth horizontal wheel (`x` delta).
            let mut r = FractionalRig::horizontal(width, ScrollAxis::Inline, subpixel, true);
            let _ = r.deliver(&wheel(-10.0, 0.0), over);
            r.run_frames(90, away);
            r.assert_at_100(&format!("horizontal wheel w={width} subpixel={subpixel}"));

            // Shift+Wheel and `snap_to(RelativeOffset::END)` on `ScrollAxis::X`.
            let mut r = FractionalRig::horizontal(width, ScrollAxis::X, subpixel, false);
            let _ = r.deliver(
                &Event::Keyboard(iced::keyboard::Event::ModifiersChanged(
                    iced::keyboard::Modifiers::SHIFT,
                )),
                over,
            );
            let shift_wheel = if cfg!(target_os = "macos") {
                wheel(-10.0, 0.0)
            } else {
                wheel(0.0, -10.0)
            };
            let _ = r.deliver(&shift_wheel, over);
            r.assert_at_100(&format!("shift+wheel w={width} subpixel={subpixel}"));

            let mut to_start = scroll_op::snap_to::<()>(r.id.clone(), RelativeOffset::START.into());
            r.operate(&mut to_start);
            assert_eq!(r.tl.progress(), Some(0.0));

            let mut to_end = scroll_op::snap_to::<()>(r.id.clone(), RelativeOffset::END.into());
            r.operate(&mut to_end);
            r.assert_at_100(&format!("horizontal snap_to w={width} subpixel={subpixel}"));
        }
    }
}

#[test]
fn nested_scrollable_consumes_wheel_without_moving_outer_timeline() {
    use iced::advanced::widget::operation::scrollable as scroll_op;
    use iced_animate::timeline::{ScrollAxis, ScrollTimeline};

    const VP: Size = Size::new(200.0, 200.0);
    let renderer = headless();
    let limits = layout::Limits::new(Size::ZERO, VP);
    let over = at(Point::new(50.0, 50.0));
    let inner_id = iced::widget::Id::new("nested-inner");

    let outer_tl = ScrollTimeline::new(ScrollAxis::Block);
    let motion = Motion::new();
    let mut widget: Page<'static> = fading_scrollable(
        iced::widget::container(
            iced::widget::scrollable(
                iced::widget::container(iced::widget::Space::new().width(200.0).height(400.3))
                    .height(400.3),
            )
            .id(inner_id.clone())
            .height(200.0),
        )
        .height(500.3),
    )
    .id(iced::widget::Id::new("nested-outer"))
    .motion(motion.clone())
    .width(Length::Fill)
    .height(Length::Fill)
    .scroll_timeline(outer_tl.clone());

    let mut tree = Tree::new(&widget as &dyn Widget<Scrolled, crate::Theme, crate::Renderer>);
    let node = widget.layout(&mut tree, &renderer, &limits);

    let initial_version = outer_tl.version();
    assert_eq!(outer_tl.progress(), Some(0.0));

    let mut messages = Vec::new();
    let mut shell = Shell::new(&mut messages);
    widget.update(
        &mut tree,
        &wheel(0.0, -3.0),
        Layout::new(&node),
        over,
        &renderer,
        &mut clipboard::Null,
        &mut shell,
        &Rectangle::with_size(VP),
    );
    assert!(
        shell.is_event_captured(),
        "nested scrollable should capture the wheel turn"
    );

    let mut t = Instant::now();
    for _ in 0..60 {
        t += Duration::from_millis(16);
        let _ = motion.tick(t);
        let mut msgs = Vec::new();
        let mut s = Shell::new(&mut msgs);
        widget.update(
            &mut tree,
            &Event::Window(window::Event::RedrawRequested(t)),
            Layout::new(&node),
            over,
            &renderer,
            &mut clipboard::Null,
            &mut s,
            &Rectangle::with_size(VP),
        );
    }

    assert_eq!(
        outer_tl.progress(),
        Some(0.0),
        "outer scroll timeline must stay at 0% while inner scrollable consumes the wheel"
    );
    assert_eq!(
        outer_tl.version(),
        initial_version,
        "outer scroll timeline version must not change when child captures the wheel"
    );

    // An operation targeting only the nested scrollable must not affect the outer timeline.
    let mut inner_snap = scroll_op::snap_to::<()>(inner_id, RelativeOffset::END.into());
    widget.operate(&mut tree, Layout::new(&node), &renderer, &mut inner_snap);
    assert_eq!(
        outer_tl.progress(),
        Some(0.0),
        "snap_to targeting nested scrollable must not move outer timeline"
    );
    assert_eq!(outer_tl.version(), initial_version);
}

#[test]
fn nan_wheel_and_glide_targets_do_not_poison_scroll_timeline() {
    let over = at(Point::new(50.0, 50.0));
    let away = mouse::Cursor::Unavailable;

    let mut r = FractionalRig::vertical(500.3, false, true);
    r.run_frames(1, away);
    let initial_version = r.tl.version();

    let _ = r.deliver(&wheel(f32::NAN, f32::NAN), over);
    let _ = r.deliver(&pixels(f32::NAN, f32::NAN), over);
    r.tree
        .state
        .downcast_mut::<State>()
        .requested
        .to(AbsoluteOffset {
            x: Some(f32::NAN),
            y: Some(f32::NAN),
        });
    r.run_frames(4, away);

    assert_eq!(r.tl.progress(), Some(0.0));
    assert_eq!(r.tl.version(), initial_version);
    assert!(
        r.tree
            .state
            .downcast_ref::<State>()
            .offset(Axis::Vertical)
            .is_finite()
    );
}
