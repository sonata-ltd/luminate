//! The bars' geometry and their small state machines: where the rails,
//! gutters and pills are for a layout, what the cursor is over, and the
//! phase each bar is in. Pure functions of their inputs; the widget in
//! `mod.rs` owns the state and the drawing.

use iced::advanced::widget::Operation;
use iced::advanced::{Layout, Shell, mouse};
use iced::time::{Duration, Instant};
use iced::widget::scrollable::{self, AbsoluteOffset};
use iced::{Background, Color, Event, Padding, Rectangle, Vector, border};

use super::Style;
use crate::theme::palette::mix;

/// How thick the pill is at this much `expand`, between the two ends the
/// builder set.
pub(super) fn thickness(rest: f32, hover: f32, expand: f32) -> f32 {
    rest + (hover - rest) * expand.clamp(0.0, 1.0)
}

/// The pill's fill: blended toward hover and drag, then faded by `reveal`.
///
/// A pill with no reveal left comes back as exactly [`Color::TRANSPARENT`],
/// which is the one value `scrollable`'s `draw` tests for before it paints
/// a quad — anything else has it painting an invisible one every frame.
pub(super) fn fill(style: &Style, reveal: f32, expand: f32, press: f32) -> Color {
    let reveal = reveal.clamp(0.0, 1.0);

    // Below half a percent nothing is visible anyway, and landing on the
    // exact value is what buys the skipped quad.
    if reveal < 0.005 {
        return Color::TRANSPARENT;
    }

    let engaged = mix(style.scroller, style.scroller_hover, expand);

    mix(engaged, style.scroller_dragged, press).scale_alpha(reveal)
}

/// One of the two scrollbars a [`FadingScrollable`](super::FadingScrollable) can show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// The bar down the trailing edge, scrolling the content vertically.
    Vertical,
    /// The bar along the bottom edge, scrolling the content horizontally.
    Horizontal,
}

/// A value held once per [`Axis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Axes<T> {
    pub(super) vertical: T,
    pub(super) horizontal: T,
}

impl<T> Axes<T> {
    /// The value belonging to `axis`.
    pub(super) fn of(&self, axis: Axis) -> &T {
        match axis {
            Axis::Vertical => &self.vertical,
            Axis::Horizontal => &self.horizontal,
        }
    }

    /// The value belonging to `axis`, mutably.
    pub(super) fn of_mut(&mut self, axis: Axis) -> &mut T {
        match axis {
            Axis::Vertical => &mut self.vertical,
            Axis::Horizontal => &mut self.horizontal,
        }
    }
}

impl Axis {
    /// Both axes, vertical first.
    pub(super) const BOTH: [Self; 2] = [Self::Vertical, Self::Horizontal];

    /// The insets at the start and the end of this axis' track.
    pub(super) fn ends(self, padding: Padding) -> (f32, f32) {
        match self {
            Self::Vertical => (padding.top, padding.bottom),
            Self::Horizontal => (padding.left, padding.right),
        }
    }

    /// The insets on either side of this axis' pill, across its rail.
    pub(super) fn across(self, padding: Padding) -> (f32, f32) {
        match self {
            Self::Vertical => (padding.left, padding.right),
            Self::Horizontal => (padding.top, padding.bottom),
        }
    }

    /// The extent of `rect` along this axis — the length of a bar's track.
    pub(super) fn length(self, rect: Rectangle) -> f32 {
        match self {
            Self::Vertical => rect.height,
            Self::Horizontal => rect.width,
        }
    }

    /// This axis' component of an offset, where `None` means the offset
    /// leaves the axis alone.
    pub(super) fn component(self, offset: AbsoluteOffset<Option<f32>>) -> Option<f32> {
        match self {
            Self::Vertical => offset.y,
            Self::Horizontal => offset.x,
        }
    }

    /// This axis' component of a plain [`AbsoluteOffset`].
    pub(super) fn component_plain(self, offset: AbsoluteOffset) -> f32 {
        match self {
            Self::Vertical => offset.y,
            Self::Horizontal => offset.x,
        }
    }

    /// This axis' component of a [`Vector`].
    pub(super) fn vector(self, vector: Vector) -> f32 {
        match self {
            Self::Vertical => vector.y,
            Self::Horizontal => vector.x,
        }
    }

    /// Asks `offset` to take this axis to `to`.
    pub(super) fn aim_at(self, offset: &mut AbsoluteOffset<Option<f32>>, to: f32) {
        match self {
            Self::Vertical => offset.y = Some(to),
            Self::Horizontal => offset.x = Some(to),
        }
    }
}

/// Whether the offset a scrollable took from `event` is worth travelling to
/// rather than cutting to.
///
/// A wheel's `Lines` are the one delta with nothing behind them: a notch is a
/// discrete step, and something has to carry the eye across it. A touchpad's
/// `Pixels` arrive smoothed by the hand that sent them, and a drag — of a
/// pill or of the content under a finger — *is* the hand, where any lag reads
/// as the widget slipping out from under it. Those land where they say.
pub(super) fn travels(event: &Event) -> bool {
    matches!(
        event,
        Event::Mouse(mouse::Event::WheelScrolled {
            delta: mouse::ScrollDelta::Lines { .. }
        })
    )
}

/// The rail's fill, blended toward hover and faded by `reveal`.
///
/// `None` where nothing would show: `scrollable`'s `draw` skips the rail
/// entirely for a background of `None` and paints an invisible quad every
/// frame for a transparent `Some`.
pub(super) fn rail(style: &Style, reveal: f32, expand: f32) -> Option<Color> {
    let colour = match (style.rail, style.rail_hover) {
        (None, None) => return None,
        (Some(rest), None) => rest.scale_alpha(reveal),
        (Some(rest), Some(hovered)) => mix(rest, hovered, expand).scale_alpha(reveal),
        // Nothing at rest and something on hover: the rail belongs to the
        // cursor, so it rides in on the hover blend as well as the fade.
        (None, Some(hovered)) => hovered.scale_alpha(reveal * expand.clamp(0.0, 1.0)),
    };

    (colour.a >= 0.005).then_some(colour)
}

/// One bar's whole appearance at this frame's three values.
///
/// The join between the numbers the frame published and the `Rail` iced
/// draws, kept out of the style closure so it can be looked at directly.
pub(super) fn bar_style(style: &Style, reveal: f32, expand: f32, press: f32) -> scrollable::Rail {
    scrollable::Rail {
        background: rail(style, reveal, expand).map(Background::Color),
        border: border::rounded(style.radius),
        scroller: scrollable::Scroller {
            background: Background::Color(fill(style, reveal, expand, press)),
            border: border::rounded(style.radius),
        },
    }
}

/// Carries everything but the messages from a shell a child updated into
/// over to the one this widget was handed.
pub(super) fn relay<Message>(from: &Shell<'_, Message>, to: &mut Shell<'_, Message>) {
    if from.is_event_captured() {
        to.capture_event();
    }
    to.request_redraw_at(from.redraw_request());
    if from.is_layout_invalid() {
        to.invalidate_layout();
    }
    if from.are_widgets_invalid() {
        to.invalidate_widgets();
    }
    to.input_method_mut().merge(from.input_method());
}

/// Whether two offsets are the same to within what the scrollable rounds
/// its translation to.
pub(super) fn same_offset(a: AbsoluteOffset, b: AbsoluteOffset) -> bool {
    (a.x - b.x).abs() <= 0.5 && (a.y - b.y).abs() <= 0.5
}

/// Where in the pill a press landed, 0 at its leading edge and 1 at its
/// trailing one.
///
/// A press on the rail rather than the pill comes back as half, which takes
/// the pill's middle to the cursor instead of jumping it by an edge — the
/// same thing iced does with a press on its own rail.
pub(super) fn grip(
    bar: Bar,
    axis: Axis,
    gutter: &Rectangle,
    reach: Reach,
    cursor: mouse::Cursor,
) -> f32 {
    let Some(at) = cursor.position() else {
        return 0.5;
    };

    let Some((start, length)) = pill_span(
        bar,
        axis,
        axis.length(*gutter),
        reach.viewport,
        reach.content,
        reach.offset,
    ) else {
        return 0.5;
    };

    let along = match axis {
        Axis::Vertical => at.y - gutter.y,
        Axis::Horizontal => at.x - gutter.x,
    };

    if length <= 0.0 || along < start || along > start + length {
        0.5
    } else {
        (along - start) / length
    }
}

/// Where a drag with the cursor here takes the content.
pub(super) fn dragged_to(
    bar: Bar,
    axis: Axis,
    gutter: Rectangle,
    reach: Reach,
    grabbed_at: f32,
    cursor: iced::Point,
) -> AbsoluteOffset<Option<f32>> {
    let track = axis.length(gutter);

    let length = pill_span(
        bar,
        axis,
        track,
        reach.viewport,
        reach.content,
        reach.offset,
    )
    .map_or(0.0, |(_, length)| length);

    let along = match axis {
        Axis::Vertical => cursor.y - gutter.y,
        Axis::Horizontal => cursor.x - gutter.x,
    };

    let offset = offset_for(
        bar,
        axis,
        track,
        reach.viewport,
        reach.content,
        length,
        grabbed_at,
        along,
    );

    match axis {
        Axis::Vertical => AbsoluteOffset {
            x: None,
            y: Some(offset),
        },
        Axis::Horizontal => AbsoluteOffset {
            x: Some(offset),
            y: None,
        },
    }
}

/// How much reveal a pill needs before a press may grab it.
///
/// A bar nobody can see must not be grabbable, or a press near the trailing
/// edge of the content jumps the scroll for no visible reason. The cursor
/// entering the gutter reveals the bar, so the only presses this turns away
/// are the ones inside the first frames of that fade.
pub(super) const GRABBABLE: f32 = 0.35;

/// The axis a press lands on, or `None` if the press belongs to the content.
pub(super) fn grabbed(
    gutters: Axes<Option<Rectangle>>,
    reveal: Axes<f32>,
    cursor: mouse::Cursor,
) -> Option<Axis> {
    let at = cursor.position()?;

    Axis::BOTH.into_iter().find(|axis| {
        *reveal.of(*axis) >= GRABBABLE
            && gutters.of(*axis).is_some_and(|gutter| gutter.contains(at))
    })
}

/// What each axis takes from one event.
///
/// Split out of the widget so the whole trigger set — a wheel turn, the
/// cursor entering a gutter, a pill under the button — can be tested
/// against plain geometry, with no runtime in the way.
pub(super) fn cues(
    bar: Bar,
    axes: Axes<bool>,
    dragging: Option<Axis>,
    event: &Event,
    layout: Layout<'_>,
    cursor: mouse::Cursor,
) -> Axes<Cue> {
    let bounds = layout.bounds();
    let content = layout
        .children()
        .next()
        .map_or(bounds, |content| content.bounds());

    let gutters = gutters(bar, axes, bounds, content);
    let zones = zones(bar, gutters, bounds);
    let mut cues = Axes::<Cue>::default();

    for axis in Axis::BOTH {
        let cue = cues.of_mut(axis);

        cue.hovered = zones
            .of(axis)
            .zip(cursor.position())
            .is_some_and(|(gutter, at)| gutter.contains(at));
        cue.dragging = dragging == Some(axis);
    }

    // A wheel turn reaches every widget the pointer's path crosses, so it
    // only counts where the pointer is actually over this one.
    if let Event::Mouse(mouse::Event::WheelScrolled { delta }) = event
        && (cursor.is_over(bounds)
            || Axis::BOTH
                .into_iter()
                .any(|axis| zones.of(axis).is_some_and(|zone| cursor.is_over(zone))))
    {
        let (x, y) = match delta {
            mouse::ScrollDelta::Lines { x, y } | mouse::ScrollDelta::Pixels { x, y } => (*x, *y),
        };

        cues.vertical.scrolled = y != 0.0 && gutters.vertical.is_some();
        cues.horizontal.scrolled = x != 0.0 && gutters.horizontal.is_some();
    }

    cues
}

/// The fixed geometry both bars are laid out with.
///
/// Nothing in it animates: the rail is sized for the thickest pill and the
/// grab zone for the gutter, so neither moves while `rest` and `hover` move
/// the pill inside them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Bar {
    /// The narrowest the grab zone gets across a bar.
    pub(super) gutter: f32,
    /// The thickest the pill gets. The rail is sized for it, so a pill
    /// growing under the cursor never moves the rail.
    pub(super) thickest: f32,
    /// The inset inside each rail, around the lane its pill runs in: see
    /// [`Axis::ends`] and [`Axis::across`] for which side does what to
    /// which bar.
    pub(super) track_padding: Padding,
    /// The inset outside the rails, between them and the viewport's
    /// edges: the bars live in the viewport shrunk by it.
    pub(super) margin: Padding,
    /// Cross-axis translations: x moves the vertical bar, y the horizontal bar.
    pub(super) offset: Vector,
    /// The shortest the pill may get. Without it a long page shrinks the
    /// pill to a few pixels nobody can grab.
    pub(super) min_pill: f32,
}

/// The rail of each bar the content overflows: the box its background is
/// painted in and the cursor is answered in, padding included.
///
/// This widget's own geometry, not iced's: the inner scrollable's bar is
/// zero-width and grabs nothing, so nothing here has to agree with it. A
/// bar exists only where the content is longer than the viewport, lies
/// against the edge it runs along of the viewport shrunk by the margin,
/// and gives way to the other bar in the corner.
pub(super) fn gutters(
    bar: Bar,
    axes: Axes<bool>,
    bounds: Rectangle,
    content: Rectangle,
) -> Axes<Option<Rectangle>> {
    let scrolls_y = axes.vertical && content.height > bounds.height;
    let scrolls_x = axes.horizontal && content.width > bounds.width;

    let thick = |axis: Axis| {
        let (near, far) = axis.across(bar.track_padding);
        near + bar.thickest + far
    };
    let right = thick(Axis::Vertical);
    let bottom = thick(Axis::Horizontal);

    // The margin is outside the rails: they are laid out in what it leaves.
    let bounds = Rectangle {
        x: bounds.x + bar.margin.left,
        y: bounds.y + bar.margin.top,
        width: (bounds.width - bar.margin.left - bar.margin.right).max(0.0),
        height: (bounds.height - bar.margin.top - bar.margin.bottom).max(0.0),
    };

    let mut vertical = scrolls_y.then_some(Rectangle {
        x: bounds.x + bounds.width - right + bar.offset.x,
        y: bounds.y,
        width: right,
        height: bounds.height,
    });
    let mut horizontal = scrolls_x.then_some(Rectangle {
        x: bounds.x,
        y: bounds.y + bounds.height - bottom + bar.offset.y,
        width: bounds.width,
        height: bottom,
    });

    // Preserve the original arithmetic at zero offset, including fractional layouts.
    if bar.offset == Vector::ZERO {
        if let Some(rail) = &mut vertical {
            rail.height = (bounds.height - if scrolls_x { bottom } else { 0.0 }).max(0.0);
        }
        if let Some(rail) = &mut horizontal {
            rail.width = (bounds.width - if scrolls_y { right } else { 0.0 }).max(0.0);
        }
        return Axes {
            vertical,
            horizontal,
        };
    }

    // Reserve only the corner where the translated rails would actually meet.
    if let (Some(v), Some(h)) = (&mut vertical, &mut horizontal) {
        v.height = v.height.min((h.y - v.y).max(0.0));
        h.width = h.width.min((v.x - h.x).max(0.0));
    }

    Axes {
        vertical,
        horizontal,
    }
}

/// The zone each bar answers the cursor in: its rail, carried across to
/// the edge it runs along and never narrower than the gutter.
///
/// A rail held off its edge by the margin should still be caught by a
/// cursor thrown against that edge — it is the easiest target on the
/// screen, and leaving a dead strip there would waste it.
pub(super) fn zones(
    bar: Bar,
    rails: Axes<Option<Rectangle>>,
    bounds: Rectangle,
) -> Axes<Option<Rectangle>> {
    // Out to the edge, and in from it by at least the gutter.
    let vertical = rails.vertical.map(|rail| {
        let x = rail.x.min(rail.x + rail.width - bar.gutter);
        Rectangle {
            x,
            width: (bounds.x + bounds.width + bar.offset.x - x).max(rail.width),
            ..rail
        }
    });
    let horizontal = rails.horizontal.map(|rail| {
        let y = rail.y.min(rail.y + rail.height - bar.gutter);
        Rectangle {
            y,
            height: (bounds.y + bounds.height + bar.offset.y - y).max(rail.height),
            ..rail
        }
    });

    // Widened, the two could meet in the corner: each stops where the
    // other begins, so one press is only ever one axis.
    match (vertical, horizontal) {
        (Some(v), Some(h)) => Axes {
            vertical: Some(Rectangle {
                height: v.height.min((h.y - v.y).max(0.0)),
                ..v
            }),
            horizontal: Some(Rectangle {
                width: h.width.min((v.x - h.x).max(0.0)),
                ..h
            }),
        },
        _ => Axes {
            vertical,
            horizontal,
        },
    }
}

/// What the inner scrollable last reported about one axis.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Reach {
    /// How much of the content the viewport shows.
    pub(super) viewport: f32,
    /// How much there is.
    pub(super) content: f32,
    /// How far in it has been taken.
    pub(super) offset: f32,
}

/// Reads the inner scrollable's offset, and optionally moves it.
///
/// The bar's geometry is this widget's own, so the drag has to write the
/// offset through the same door the scrollable opens to any other
/// operation rather than guess at its state. `traverse` deliberately does
/// nothing: the answer is at the scrollable itself, and walking the whole
/// page below it every frame would be paid for nothing.
pub(super) struct Scroll {
    /// Filled in by the scrollable as the operation reaches it.
    pub(super) reach: Option<(Rectangle, Rectangle, Vector)>,
    /// Where to take it, if anywhere.
    pub(super) to: Option<AbsoluteOffset<Option<f32>>>,
}

impl<T> Operation<T> for Scroll {
    fn traverse(&mut self, _operate: &mut dyn FnMut(&mut dyn Operation<T>)) {}

    fn scrollable(
        &mut self,
        _id: Option<&iced::advanced::widget::Id>,
        bounds: Rectangle,
        content_bounds: Rectangle,
        translation: Vector,
        state: &mut dyn iced::advanced::widget::operation::Scrollable,
    ) {
        self.reach = Some((bounds, content_bounds, translation));

        if let Some(to) = self.to {
            state.scroll_to(to);
        }
    }
}

impl Scroll {
    /// What the operation learned, per axis.
    pub(super) fn reaches(&self) -> Axes<Reach> {
        let Some((bounds, content, translation)) = self.reach else {
            return Axes::default();
        };

        Axes {
            vertical: Reach {
                viewport: bounds.height,
                content: content.height,
                offset: translation.y,
            },
            horizontal: Reach {
                viewport: bounds.width,
                content: content.width,
                offset: translation.x,
            },
        }
    }
}

/// The pill's rectangle: `span` along `gutter`, `thickness` across it.
///
/// Centred across the gutter, so a pill that grows under the cursor grows
/// from the middle and never slides out from under it.
pub(super) fn pill(
    bar: Bar,
    axis: Axis,
    gutter: Rectangle,
    span: (f32, f32),
    thickness: f32,
) -> Rectangle {
    let (start, length) = span;
    let (near, _) = axis.across(bar.track_padding);

    match axis {
        Axis::Vertical => Rectangle {
            x: gutter.x + near + (bar.thickest - thickness) / 2.0,
            y: gutter.y + start,
            width: thickness,
            height: length,
        },
        Axis::Horizontal => Rectangle {
            x: gutter.x + start,
            y: gutter.y + near + (bar.thickest - thickness) / 2.0,
            width: length,
            height: thickness,
        },
    }
}

/// How far through its scrollable range the content has been taken, 0 to 1.
pub(super) fn progress(viewport: f32, content: f32, offset: f32) -> f32 {
    let scrollable = content - viewport;

    if scrollable <= 0.0 {
        0.0
    } else {
        (offset / scrollable).clamp(0.0, 1.0)
    }
}

/// Where the pill sits along its track, as `(start, length)` measured from
/// the start of the gutter.
///
/// `None` when the content fits, or when the padding has eaten the track.
/// The mapping is deliberately the plain one — the pill's travel is
/// `track - length`, spread over the content's scrollable range — because
/// [`offset_for`] has to invert it exactly or a dragged pill drifts out
/// from under the cursor.
pub(super) fn pill_span(
    bar: Bar,
    axis: Axis,
    gutter: f32,
    viewport: f32,
    content: f32,
    offset: f32,
) -> Option<(f32, f32)> {
    let (lead, trail) = axis.ends(bar.track_padding);
    let track = gutter - lead - trail;

    if content <= viewport || track <= 0.0 {
        return None;
    }

    let length = (track * (viewport / content)).max(bar.min_pill).min(track);

    Some((
        lead + (track - length) * progress(viewport, content, offset),
        length,
    ))
}

/// The offset that puts the `grabbed_at` point of a pill of `length` under
/// a cursor `along` the gutter from its start. The inverse of [`pill_span`].
#[allow(clippy::too_many_arguments)]
pub(super) fn offset_for(
    bar: Bar,
    axis: Axis,
    gutter: f32,
    viewport: f32,
    content: f32,
    length: f32,
    grabbed_at: f32,
    along: f32,
) -> f32 {
    let (lead, trail) = axis.ends(bar.track_padding);
    let travel = gutter - lead - trail - length;
    let scrollable = (content - viewport).max(0.0);

    if travel <= 0.0 {
        return 0.0;
    }

    let start = along - length * grabbed_at;

    ((start - lead) / travel).clamp(0.0, 1.0) * scrollable
}

/// What one axis is being asked for on this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Cue {
    /// The offset moved, or the wheel turned over the content.
    pub(super) scrolled: bool,
    /// The cursor is inside this axis' gutter.
    pub(super) hovered: bool,
    /// This axis' pill is being dragged.
    pub(super) dragging: bool,
}

impl Cue {
    /// Whether anything at all wants the bar on screen.
    pub(super) fn wants_bar(self) -> bool {
        self.scrolled || self.hovered || self.dragging
    }

    /// The part of a cue that is a pose rather than an edge.
    ///
    /// A wheel turn happens and is over; the cursor, by contrast, is
    /// somewhere and stays there. Only the pose can be compared against the
    /// last frame's to tell whether anything has actually changed.
    pub(super) fn pose(self) -> (bool, bool) {
        (self.hovered, self.dragging)
    }
}

/// What [`Phase::settle`] asks the widget to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Change {
    /// Retarget the reveal track to this value.
    Retarget(f32),
    /// Fade the bar out, from the instant the hold ran out: `late` before
    /// this frame. The fade starts that far in, so its pace is a function of
    /// the clock alone and not of when the first frame after the hold came.
    Hide { late: Duration },
    /// Ask for one frame at this instant, when the hold runs out. A plain
    /// `Curve::delayed` would do the same thing by spinning every frame of
    /// the hold, which is a lot of frames to spend holding still.
    WakeAt(Instant),
    /// Nothing to do this frame.
    None,
}

/// Whether one axis' bar is on screen, and when it is due to leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Phase {
    pub(super) shown: bool,
    pub(super) hide_at: Option<Instant>,
}

impl Phase {
    /// Folds this frame's [`Cue`] in and says what the reveal track needs.
    pub(super) fn settle(&mut self, cue: Cue, now: Instant, hold: Duration) -> Change {
        if cue.wants_bar() {
            // The hide the last quiet frame booked is off: the bar is
            // wanted again, and the hold restarts from whenever it next
            // stops being wanted.
            self.hide_at = None;

            return if std::mem::replace(&mut self.shown, true) {
                Change::None
            } else {
                Change::Retarget(1.0)
            };
        }

        if let Some(hide_at) = self.hide_at.filter(|hide_at| now >= *hide_at) {
            self.shown = false;
            self.hide_at = None;
            return Change::Hide {
                late: now.duration_since(hide_at),
            };
        }

        if let Some(hide_at) = self.hide_at {
            // A booked wake-up lasts only until some pass asks for the next
            // frame — the fade still in flight does, and wipes it. Asking
            // again on every quiet frame keeps it on the last pass before
            // the window sleeps, at the cost of no frame at all.
            return Change::WakeAt(hide_at);
        }

        if self.shown {
            let hide_at = now + hold;
            self.hide_at = Some(hide_at);
            return Change::WakeAt(hide_at);
        }

        Change::None
    }
}
