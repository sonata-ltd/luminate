//! A scrollable whose bars stay out of the way until they are wanted.
//!
//! Optional [`FadingScrollable::edge_fade`] fades vertical overflow into
//! transparency. [`FadingScrollable::edge_fade_sides`] configures all four edges. [`FadingScrollable::subpixel_scroll`] preserves fractional
//! travel and [`FadingScrollable::follow`] keeps a descendant visible as its
//! layout changes, without application messages or tasks.

mod bars;
mod content;
#[cfg(test)]
mod enhancements;
mod fade;
mod follow;

use iced_texture_cache::{TextureCache, TextureRenderer};
use std::cell::Cell;
use std::rc::Rc;

use iced::advanced::widget::{Operation, Tree, operation, tree};
use iced::advanced::{Clipboard, Layout, Shell, Widget, layout, mouse, overlay, renderer, text};
use iced::border::Radius;
use iced::time::{Duration, Instant};
use iced::widget::container;
use iced::widget::scrollable::{
    self, AbsoluteOffset, Direction, RelativeOffset, Scrollable, Scrollbar,
};
use iced::{
    Background, Border, Color, Element, Event, Length, Padding, Rectangle, Size, Vector, window,
};
use iced_animate::timeline::{ScrollMetrics, ScrollTimeline};
use iced_animate::{Anim, Curve, Motion, MotionKey, SpringParams, curves};

use crate::widget::sanitize::padding as non_negative;
pub use bars::Axis;
use bars::{
    Axes, Bar, Change, Cue, Phase, Reach, Scroll, bar_style, cues, dragged_to, grabbed, grip,
    gutters, pill, pill_span, relay, same_offset, thickness, travels, zones,
};

/// Colours a [`FadingScrollable`]'s bars are drawn with.
///
/// The three pill colours are the ends of the two blends the widget runs:
/// `scroller` to `scroller_hover` as the cursor takes the gutter, and
/// whatever that gives to `scroller_dragged` as the pill is grabbed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    /// Fill of the rail behind the pill. `None` leaves the rail unpainted.
    pub rail: Option<Color>,
    /// Fill of the rail while the cursor is in its gutter. `None` leaves
    /// the rail at [`rail`](Self::rail) however the cursor moves; setting
    /// this alone, with `rail` at `None`, gives a background that arrives
    /// with the cursor and nothing at all the rest of the time.
    pub rail_hover: Option<Color>,
    /// Fill of the pill while the cursor is elsewhere.
    pub scroller: Color,
    /// Fill of the pill while the cursor is in its gutter.
    pub scroller_hover: Color,
    /// Fill of the pill while it is being dragged.
    pub scroller_dragged: Color,
    /// Corner radius of rail and pill.
    pub radius: Radius,
}

/// Computes the [`Style`].
pub type StyleFn<'a, Theme> = Box<dyn Fn(&Theme) -> Style + 'a>;

/// A theme that can style this widget. Implemented by Luminate's
/// [`Theme`](crate::Theme), from its tokens (`theme/catalog.rs`).
pub trait Catalog {
    /// The item class of the [`Catalog`].
    type Class<'a>;

    /// The default class produced by the [`Catalog`].
    fn default<'a>() -> Self::Class<'a>;

    /// The [`Style`] of a class.
    fn style(&self, class: &Self::Class<'_>) -> Style;
}

#[cfg(test)]
mod tests;

/// A scrollable whose bars stay out of the way until they are wanted.
///
/// With nothing scrolling and the cursor elsewhere, the bars are not there:
/// the pill fades to nothing and `scrollable` skips its quad. A wheel turn,
/// or the cursor entering a bar's gutter, fades it back in; the cursor
/// resting in the gutter also grows the pill from its resting thickness to
/// its hovered one, and dragging the pill takes it to the dragged colour.
/// After the last of that, the bar waits out a hold and leaves again.
///
/// All the scrolling itself is iced's: this wraps `scrollable` rather than
/// replacing it, so offsets, touch, auto-scroll and `scrollable`'s
/// operations behave exactly as they do everywhere else. Like iced's
/// `scrollable`, it does not scroll from the keyboard.
///
/// Bind it to a [`Motion`] for any of that to move; without one the bars
/// jump between their poses.
///
/// # Example
///
/// ```
/// use iced_luminate::animate::Motion;
/// use iced_luminate::iced::widget::text;
/// use iced_luminate::Element;
/// use iced_luminate::widget::fading_scrollable::fading_scrollable;
///
/// let motion = Motion::new();
/// let page: Element<'_, ()> =
///     fading_scrollable(text("a long page"))
///         .motion(motion.clone())
///         .into();
/// ```
pub struct FadingScrollable<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer>
where
    Theme: Catalog + scrollable::Catalog,
    Renderer: iced::advanced::text::Renderer,
{
    /// `Some` except while a builder has it out: `Scrollable`'s own builders
    /// take it by value, and re-applying `direction` per frame is what moves
    /// the pill's thickness.
    inner: Option<Scrollable<'a, Message, Theme, Renderer>>,
    class: <Theme as Catalog>::Class<'a>,
    motion: Option<Motion>,
    bar: Bar,
    rest: f32,
    hover: f32,
    hold: Duration,
    axes: Axes<bool>,
    curves: Curves,
    /// Whether a wheel turn is travelled rather than jumped.
    smooth: bool,
    subpixel: bool,
    content_offset: Rc<Cell<Vector>>,
    /// Whether the content subtree captured the current event before the inner
    /// scrollable could act on it (for example, a nested scrollable consuming
    /// a wheel turn).
    child_captured: Rc<Cell<bool>>,
    edge_fade: Option<fade::EdgeFade<Renderer>>,
    follow: Option<iced::widget::Id>,
    follow_margin: f32,
    /// The id given to [`id`](Self::id), which [`glide_to`] aims at.
    id: Option<iced::advanced::widget::Id>,
    /// The most a turn of the wheel can grow to inside a fast series.
    fastest: f32,
    /// The application's `on_scroll`, kept here as well as in the inner
    /// scrollable, so a notification the inner one swallowed as redundant
    /// can still be delivered once the content actually gets there.
    on_scroll: Option<Rc<dyn Fn(scrollable::Viewport) -> Message + 'a>>,
    /// The viewport the inner scrollable reported during the current
    /// `update`, if it reported one. Its message is the last one it
    /// published: `notify_viewport` is the final step of every path.
    heard: Rc<Cell<Option<scrollable::Viewport>>>,
    /// Scroll timelines driven by this scrollable's offset and geometry.
    scroll_timelines: Vec<ScrollTimeline>,
}

/// Default narrowest grab zone across a bar.
const GUTTER: f32 = 12.0;
/// Default thickness of a pill nobody is pointing at.
const REST: f32 = 4.0;
/// Default thickness of a pill whose gutter holds the cursor.
const HOVER: f32 = 4.0;
/// Default inset at both ends of a bar's track.
const PADDING: f32 = 3.0;
/// Default floor under the pill's length.
const MIN_PILL: f32 = 24.0;
/// Default wait between the last call for a bar and the bar leaving.
const HOLD: Duration = Duration::from_millis(700);
/// Default ceiling on what one turn of the wheel can grow to.
const FASTEST: f32 = 4.0;
/// What each turn inside a series multiplies the one before it by.
///
/// Tuned against [`FASTEST`]: the fourth notch of a series is worth about
/// one and a half, the eighth about three, and the ceiling arrives around
/// the tenth — far enough in that an ordinary pair of notches is untouched,
/// near enough that a page can be thrown past in one gesture.
const GROWTH: f32 = 1.15;
/// The longest gap between two turns that still reads as one gesture.
const SERIES: Duration = Duration::from_millis(200);

/// The curve each of a bar's three tracks moves on, and the one the content
/// travels on under them.
#[derive(Debug, Clone, PartialEq)]
struct Curves {
    /// The bar arriving and leaving.
    fade: Curve,
    /// The pill thickening under the cursor, and taking the hover colour
    /// with it.
    expand: Curve,
    /// The pill darkening as it is dragged.
    press: Curve,
    /// The content travelling to where a turn of the wheel asked for.
    scroll: Curve,
}

impl Default for Curves {
    fn default() -> Self {
        Self {
            fade: curves::FADE,
            expand: curves::QUICK,
            press: curves::QUICK,
            scroll: Curve::spring(SpringParams::new(0.0, Duration::from_millis(200))),
        }
    }
}

impl<Message, Theme, Renderer> std::fmt::Debug for FadingScrollable<'_, Message, Theme, Renderer>
where
    Theme: Catalog + scrollable::Catalog,
    Renderer: iced::advanced::text::Renderer,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FadingScrollable")
            .field("motion", &self.motion)
            .field("bar", &self.bar)
            .field("rest", &self.rest)
            .field("hover", &self.hover)
            .field("hold", &self.hold)
            .field("axes", &self.axes)
            .field("curves", &self.curves)
            .finish_non_exhaustive()
    }
}

impl<'a, Message: 'a, Theme, Renderer> FadingScrollable<'a, Message, Theme, Renderer>
where
    Theme: Catalog + scrollable::Catalog + 'a,
    <Theme as scrollable::Catalog>::Class<'a>: From<scrollable::StyleFn<'a, Theme>>,
    Renderer: text::Renderer + TextureRenderer + 'a,
{
    /// Wraps `content` in a vertical scrollable with fading bars.
    #[must_use]
    pub fn new(content: impl Into<Element<'a, Message, Theme, Renderer>>) -> Self {
        let axes = Axes {
            vertical: true,
            horizontal: false,
        };
        let bar = Bar {
            gutter: GUTTER,
            thickest: HOVER.max(REST),
            track_padding: Padding::new(PADDING),
            margin: Padding::ZERO,
            min_pill: MIN_PILL,
            offset: Vector::ZERO,
        };

        let content_offset = Rc::new(Cell::new(Vector::ZERO));
        let child_captured = Rc::new(Cell::new(false));
        let mut scrollable = Self {
            inner: Some(blank(Scrollable::new(content::view(
                content.into(),
                Rc::clone(&content_offset),
                Rc::clone(&child_captured),
            )))),
            class: <Theme as Catalog>::default(),
            motion: None,
            bar,
            rest: REST,
            hover: HOVER,
            hold: HOLD,
            axes,
            curves: Curves::default(),
            smooth: true,
            subpixel: false,
            content_offset,
            child_captured,
            edge_fade: None,
            follow: None,
            follow_margin: 8.0,
            id: None,
            fastest: FASTEST,
            on_scroll: None,
            heard: Rc::new(Cell::new(None)),
            scroll_timelines: Vec::new(),
        };
        scrollable.reapply_direction();

        scrollable
    }

    /// Preserves fractional scroll positions during smooth travel on both axes.
    ///
    /// Iced reports integral translations to operations and `on_scroll`; the
    /// remaining fraction is applied to content paint, input and overlays.
    /// The viewport and scrollbars stay fixed. Disabled by default.
    #[must_use]
    pub fn subpixel_scroll(mut self, enabled: bool) -> Self {
        self.subpixel = enabled;
        self
    }

    /// Fades vertical overflow into transparency at the top and bottom.
    ///
    /// Existing calls preserve their vertical-only behaviour. For independent
    /// top, right, bottom and left lengths, use [`Self::edge_fade_sides`].
    /// Zero disables both vertical fades. Requires [`TextureRenderer`].
    #[must_use]
    pub fn edge_fade(self, length: impl Into<iced::Pixels>) -> Self
    where
        Renderer: TextureRenderer,
    {
        let length = length.into().0;
        self.edge_fade_sides(Padding::ZERO.top(length).bottom(length))
    }

    /// Independently fades overflowing content at each edge.
    ///
    /// Lengths are logical pixels, in [`Padding`] order: top, right, bottom,
    /// left. A scalar enables all four edges equally. Zero disables a side;
    /// negative and non-finite lengths are treated as zero. Each fade grows
    /// with the hidden content and is capped at half its viewport axis.
    /// At corners, horizontal and vertical alpha multiply. Scrollbars and
    /// overlays are not faded. Horizontal overflow requires [`Self::horizontal`].
    ///
    /// ```
    /// use iced_luminate::Element;
    /// use iced_luminate::iced::Padding;
    /// use iced_luminate::widget::{fading_scrollable, text};
    ///
    /// let page: Element<'_, ()> = fading_scrollable(text("a long page"))
    ///     .edge_fade_sides(Padding::ZERO.top(12).bottom(24).left(8).right(0))
    ///     .into();
    /// ```
    #[must_use]
    pub fn edge_fade_sides(mut self, lengths: impl Into<Padding>) -> Self
    where
        Renderer: TextureRenderer,
    {
        self.edge_fade = Some(fade::EdgeFade::new(lengths.into()));
        self
    }

    /// Smoothly keeps the descendant identified by `target` visible.
    ///
    /// Measured after layout, including animated sizes. A taller target keeps
    /// its heading near the top. Manual scrolling suspends following until
    /// the target ID changes. `None` stops following. This moves only this
    /// scrollable's vertical axis, never its ancestors or nested scrollables.
    #[must_use]
    pub fn follow(mut self, target: impl Into<Option<iced::widget::Id>>) -> Self {
        self.follow = target.into();
        self
    }

    /// Inset around a followed target, in logical pixels. Defaults to 8 px.
    /// It is capped at a quarter of the viewport height on short viewports.
    #[must_use]
    pub fn follow_margin(mut self, margin: impl Into<iced::Pixels>) -> Self {
        let margin = margin.into().0;
        self.follow_margin = if margin.is_finite() {
            margin.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Rebuilds the inner scrollable's `Direction` from the axes as they
    /// now stand.
    ///
    /// Every builder that changes the axes has to call this: which axes
    /// scroll decides what limits the content is laid out against, so
    /// setting the flag alone would leave a bar that never has anything to
    /// scroll.
    fn reapply_direction(&mut self) {
        let direction = self.direction();

        self.map_inner(|inner| inner.direction(direction));
    }

    /// Also scrolls the content sideways, with a bar along the bottom edge.
    #[must_use]
    pub fn horizontal(mut self) -> Self {
        self.axes.horizontal = true;
        self.reapply_direction();
        self
    }

    /// Stops the content scrolling vertically, leaving only the bar the
    /// other axis asked for.
    #[must_use]
    pub fn no_vertical(mut self) -> Self {
        self.axes.vertical = false;
        self.reapply_direction();
        self
    }

    /// The width of the scrollable.
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.map_inner(|inner| inner.width(width));
        self
    }

    /// The height of the scrollable.
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.map_inner(|inner| inner.height(height));
        self
    }

    /// The [`widget::Id`](iced::advanced::widget::Id) of the scrollable, so
    /// `scrollable`'s operations and [`glide_to`] can reach it.
    #[must_use]
    pub fn id(mut self, id: impl Into<iced::advanced::widget::Id>) -> Self {
        let id = id.into();
        self.id = Some(id.clone());
        self.map_inner(|inner| inner.id(id));
        self
    }

    /// A message produced whenever the content is scrolled.
    ///
    /// Only offsets the content is actually drawn at are reported: the
    /// destination of a wheel turn that is still travelling is not, until
    /// the travel gets there.
    #[must_use]
    pub fn on_scroll(mut self, f: impl Fn(scrollable::Viewport) -> Message + 'a) -> Self
    where
        Message: 'a,
    {
        let f: Rc<dyn Fn(scrollable::Viewport) -> Message + 'a> = Rc::new(f);
        let heard = Rc::clone(&self.heard);
        let notify = Rc::clone(&f);

        self.map_inner(|inner| {
            inner.on_scroll(move |viewport| {
                heard.set(Some(viewport));
                notify(viewport)
            })
        });
        self.on_scroll = Some(f);
        self
    }

    /// Applies one of `Scrollable`'s own by-value builders in place.
    fn map_inner(
        &mut self,
        f: impl FnOnce(
            Scrollable<'a, Message, Theme, Renderer>,
        ) -> Scrollable<'a, Message, Theme, Renderer>,
    ) {
        let inner = self.inner.take().expect("the scrollable is only out here");
        self.inner = Some(f(inner));
    }

    /// Binds every bar animation to `motion`. Without one, the bars jump.
    ///
    /// The wheel's travel does not need it on a spring curve, the default:
    /// see [`scroll_curve`](Self::scroll_curve).
    #[must_use]
    pub fn motion(mut self, motion: Motion) -> Self {
        self.motion = Some(motion);
        self
    }

    /// Drives `timeline` from this scrollable's offset, content size, and
    /// viewport size.
    ///
    /// May be called multiple times (for example, once for a vertical timeline
    /// and once for a horizontal timeline). Metrics are synchronised during
    /// layout and on scroll updates, requesting a redraw only when a timeline's
    /// state changes.
    #[must_use]
    pub fn scroll_timeline(mut self, timeline: ScrollTimeline) -> Self {
        self.scroll_timelines.push(timeline);
        self
    }

    /// The narrowest the grab zone gets across a bar, measured in from its
    /// edge. The rail is drawn only as thick as the pill plus the
    /// [`track_padding`](Self::track_padding); a thinner rail is still
    /// answered this far in. Defaults to 12 px.
    #[must_use]
    pub fn gutter(mut self, gutter: impl Into<iced::Pixels>) -> Self {
        self.bar.gutter = gutter.into().0.max(0.0);
        self
    }

    /// The two thicknesses the pill moves between: the first for a pill
    /// nobody is pointing at, the second for one whose gutter holds the
    /// cursor. Pass the same value twice for a pill that only fades. The
    /// rail is sized for the thicker of the two, so it never moves.
    #[must_use]
    pub fn pill(mut self, rest: impl Into<iced::Pixels>, hover: impl Into<iced::Pixels>) -> Self {
        self.rest = rest.into().0.max(0.0);
        self.hover = hover.into().0.max(0.0);
        self.bar.thickest = self.rest.max(self.hover);
        self
    }

    /// The curve a bar arrives and leaves on. Defaults to
    /// [`curves::FADE`].
    #[must_use]
    pub fn fade_curve(mut self, curve: Curve) -> Self {
        self.curves.fade = curve;
        self
    }

    /// The curve the pill thickens on as the cursor takes its gutter, and
    /// with it the blend to the hovered colours. Defaults to
    /// [`curves::QUICK`]; a longer one reads as calmer.
    #[must_use]
    pub fn expand_curve(mut self, curve: Curve) -> Self {
        self.curves.expand = curve;
        self
    }

    /// The curve the pill darkens on as it is dragged. Defaults to
    /// [`curves::QUICK`].
    #[must_use]
    pub fn press_curve(mut self, curve: Curve) -> Self {
        self.curves.press = curve;
        self
    }

    /// The curve the content travels on after a turn of the wheel.
    ///
    /// Defaults to a critically damped 200 ms spring: a turn arriving while the
    /// last one is still travelling continues that motion rather than
    /// restarting it, so a flurry of notches reads as one gesture. Any curve
    /// travels with or without a [`motion`](Self::motion): without one the
    /// widget runs the travel on an engine of its own. A fixed-duration curve
    /// restarts on every notch, as a CSS transition does.
    #[must_use]
    pub fn scroll_curve(mut self, curve: Curve) -> Self {
        self.curves.scroll = curve;
        self
    }

    /// The most one turn of the wheel can grow to while the wheel is being
    /// spun. Defaults to `4.0`; `1.0` is no acceleration at all.
    ///
    /// Turns arriving within 200 ms of one another are one gesture, and each
    /// is worth a little more than the last until it reaches this. A turn
    /// after a longer pause, or one the other way, starts the count again.
    /// Only the wheel accelerates: a touchpad's pixels arrive with the hand's
    /// own acceleration already in them.
    #[must_use]
    pub fn scroll_acceleration(mut self, fastest: f32) -> Self {
        self.fastest = fastest.max(1.0);
        self
    }

    /// Lands every scroll in the frame it arrives, the way iced does on its
    /// own.
    ///
    /// The travel is otherwise on, on any
    /// [`scroll_curve`](Self::scroll_curve), with or without a
    /// [`motion`](Self::motion).
    #[must_use]
    pub fn no_smooth_scroll(mut self) -> Self {
        self.smooth = false;
        self
    }

    /// The inset inside each rail, around the pill.
    ///
    /// Like a container's padding: the vertical bar's pill runs from `top`
    /// to `bottom` with `left` and `right` on either side of it, the
    /// horizontal bar's from `left` to `right` with `top` and `bottom`
    /// above and below. The rail is the thicker [`pill`](Self::pill) plus
    /// this, so an even padding is even on every side and none leaves the
    /// rail hugging the pill. A single number puts the same inset on every
    /// side.
    #[must_use]
    pub fn track_padding(mut self, padding: impl Into<Padding>) -> Self {
        self.bar.track_padding = non_negative(padding.into());
        self
    }

    /// The inset outside the rails, between them and the viewport's edges.
    ///
    /// The bars are laid out in the viewport shrunk by it: `right` holds
    /// the vertical bar off the right edge and `bottom` the horizontal one
    /// off the bottom, while `top` and `bottom` end the vertical rail short
    /// and `left` and `right` the horizontal one. The rail and the
    /// [`track_padding`](Self::track_padding) inside it keep their size;
    /// the cursor is still answered right up to the edge. The content is
    /// never moved. Defaults to none.
    #[must_use]
    pub fn margin(mut self, margin: impl Into<Padding>) -> Self {
        self.bar.margin = non_negative(margin.into());
        self
    }

    /// Moves scrollbar geometry without changing content layout or viewport size.
    ///
    /// `offset.x` shifts the vertical scrollbar horizontally; `offset.y` shifts
    /// the horizontal scrollbar vertically. Positive values move right/down,
    /// negative values move left/up. Non-finite components become zero.
    /// Rail, pill, hover target and drag coordinates move together. Padding,
    /// margins, content fades and overlay placement remain unchanged.
    ///
    /// Outset bars may draw and receive input outside this widget's bounds, but
    /// never outside the ancestor viewport. Ancestors must leave paint/input
    /// space for the bar; this does not enlarge a window or bypass parent clips.
    ///
    /// ```
    /// use iced_luminate::Element;
    /// use iced_luminate::iced::Vector;
    /// use iced_luminate::widget::{fading_scrollable, text};
    ///
    /// let page: Element<'_, ()> = fading_scrollable(text("a long page"))
    ///     .scrollbar_offset(Vector::new(16.0, 0.0))
    ///     .into();
    /// ```
    #[must_use]
    pub fn scrollbar_offset(mut self, offset: Vector) -> Self {
        let finite = |value: f32| if value.is_finite() { value } else { 0.0 };
        self.bar.offset = Vector::new(finite(offset.x), finite(offset.y));
        self
    }

    /// The shortest the pill may get. Without a floor a long page shrinks
    /// it to a sliver nobody can grab. Defaults to 24 px.
    #[must_use]
    pub fn min_pill(mut self, min_pill: impl Into<iced::Pixels>) -> Self {
        self.bar.min_pill = min_pill.into().0.max(0.0);
        self
    }

    /// How long a bar stays after the last thing that called for it.
    #[must_use]
    pub fn hold(mut self, hold: Duration) -> Self {
        self.hold = hold;
        self
    }

    /// Sets the style of the bars.
    #[must_use]
    pub fn style(self, style: impl Fn(&Theme) -> Style + 'a) -> Self
    where
        <Theme as Catalog>::Class<'a>: From<StyleFn<'a, Theme>>,
    {
        self.class(Box::new(style) as StyleFn<'a, Theme>)
    }

    /// Sets the style class of the bars.
    #[must_use]
    pub fn class(mut self, class: impl Into<<Theme as Catalog>::Class<'a>>) -> Self {
        self.class = class.into();
        self
    }
}

/// Silences the inner scrollable's own painting.
///
/// Its bar is already zero-width and so never drawn, but the container
/// background and the auto-scroll overlay come from the application's
/// theme, and this widget draws its own surface. A closure with nothing
/// captured, built once.
fn blank<'a, Message, Theme, Renderer>(
    inner: Scrollable<'a, Message, Theme, Renderer>,
) -> Scrollable<'a, Message, Theme, Renderer>
where
    Theme: Catalog + scrollable::Catalog + 'a,
    <Theme as scrollable::Catalog>::Class<'a>: From<scrollable::StyleFn<'a, Theme>>,
    Renderer: text::Renderer + TextureRenderer,
{
    inner.style(|_theme, _status| {
        let rail = scrollable::Rail {
            background: None,
            border: Border::default(),
            scroller: scrollable::Scroller {
                background: Background::Color(Color::TRANSPARENT),
                border: Border::default(),
            },
        };

        scrollable::Style {
            container: container::Style::default(),
            vertical_rail: rail,
            horizontal_rail: rail,
            gap: None,
            auto_scroll: scrollable::AutoScroll {
                background: Background::Color(Color::TRANSPARENT),
                border: Border::default(),
                shadow: iced::Shadow::default(),
                icon: Color::TRANSPARENT,
            },
        }
    })
}

/// A scroll an operation asked a [`FadingScrollable`] for, handed to
/// operations through `Operation::custom` with the scrollable's
/// [`id`](FadingScrollable::id). The widget takes it on its next event and
/// glides there the way it does after a turn of the wheel; [`glide_to`] is
/// the task that asks.
#[derive(Debug, Default)]
pub struct Glide {
    to: Option<AbsoluteOffset<Option<f32>>>,
}

impl Glide {
    /// Asks the scrollable to glide to `offset`.
    pub fn to(&mut self, offset: AbsoluteOffset<Option<f32>>) {
        self.to = Some(offset);
    }
}

/// Everything one [`FadingScrollable`] remembers between frames.
#[derive(Debug)]
struct State {
    keys: Axes<MotionKey>,
    reveal: Axes<Anim<f32>>,
    expand: Axes<Anim<f32>>,
    press: Axes<Anim<f32>>,
    phase: Axes<Phase>,
    dragging: Option<Axis>,
    /// Where in the pill it was grabbed, 0 at its leading edge and 1 at its
    /// trailing one. Half means the press landed on the rail instead, which
    /// takes the pill to the cursor rather than jumping it by its edge.
    grabbed_at: f32,
    /// What the inner scrollable last reported, per axis.
    reach: Axes<Reach>,
    /// The pose both bars were in when a frame was last asked for. A pose
    /// that has moved since is one nothing has acted on yet.
    pose: Axes<(bool, bool)>,
    /// Wheel turns seen since the last frame. A scroll is an edge, not a
    /// pose, so it is collected here and spent when the frame arrives with
    /// the clock the hold needs.
    scrolled: Axes<bool>,
    /// The offset the content is drawn at, on its way to [`target`]: a
    /// track on the bound [`motion`](FadingScrollable::motion), or on
    /// `engine` without one. At rest it holds where the content is.
    ///
    /// [`target`]: Self::target
    scroll: Axes<Anim<f32>>,
    /// The scroll travel's own engine, ticked by this widget, for a
    /// scrollable bound to no motion: the wheel glides on any
    /// [`scroll_curve`](FadingScrollable::scroll_curve) with or without
    /// one, through one path.
    engine: Motion,
    /// Where that travel ends.
    target: Axes<f32>,
    /// The last frame's clock, which is the only one a wheel turn has: the
    /// event carries no time of its own, and a widget that asked the system
    /// for one would keep a clock the tests cannot drive.
    clock: Option<Instant>,
    /// When the last turn of the wheel came, by that clock. `None` until one
    /// has, and until a frame has been drawn to time it by — a flurry that
    /// beats the very first frame is simply not accelerated.
    turned_at: Axes<Option<Instant>>,
    /// What the turns of the current series have grown a notch to. `1.0` is
    /// a notch worth exactly itself.
    gain: Axes<f32>,
    /// The offset this widget last left the inner scrollable at, so an
    /// offset that has moved on its own — the wheel it has just spent, a
    /// finger, an application's `scroll_to` — can be told from one this
    /// widget wrote itself.
    left_at: Axes<f32>,
    /// A viewport the inner scrollable reported and this widget held back,
    /// because the content was never drawn there. The inner scrollable
    /// counts it as heard, so if the content comes to rest exactly there it
    /// stays quiet, and this is what gets delivered instead.
    withheld: Option<scrollable::Viewport>,
    /// A scroll an operation asked for, taken on the next event.
    requested: Glide,
    /// Current keyboard modifiers, matching `iced_widget::Scrollable` for
    /// Shift+wheel axis swapping.
    modifiers: iced::keyboard::Modifiers,
    follow_id: Option<iced::widget::Id>,
    following: bool,
    /// The edge fade's per-frame scratch targets (see `draw`).
    fade_cache: TextureCache,
    fade_intermediate_cache: TextureCache,
}

impl State {
    /// A state resting with both bars away.
    ///
    /// Every track is *declared* at rest here rather than left to the first
    /// retarget. `Motion::to` starts a track it has never seen at whatever
    /// it is first asked for, so a bar whose first call was the one that
    /// reveals it would cut in at full strength instead of fading.
    fn new(motion: Option<&Motion>, curves: &Curves) -> Self {
        let keys = Axes {
            vertical: MotionKey::unique(),
            horizontal: MotionKey::unique(),
        };

        let engine = Motion::new();
        let seed = |motion: Option<&Motion>, name: &str, curve: &Curve| {
            let at_rest = |axis: Axis| {
                let mut slot = Anim::constant(0.0);
                drive(motion, keys.of(axis).with(name), curve, 0.0, &mut slot);
                slot
            };

            Axes {
                vertical: at_rest(Axis::Vertical),
                horizontal: at_rest(Axis::Horizontal),
            }
        };

        Self {
            reveal: seed(motion, "reveal", &curves.fade),
            expand: seed(motion, "expand", &curves.expand),
            press: seed(motion, "press", &curves.press),
            scroll: seed(Some(motion.unwrap_or(&engine)), "scroll", &curves.scroll),
            engine,
            keys,
            phase: Axes::default(),
            dragging: None,
            grabbed_at: 0.5,
            pose: Axes::default(),
            reach: Axes::default(),
            scrolled: Axes::default(),
            target: Axes::default(),
            left_at: Axes::default(),
            withheld: None,
            clock: None,
            turned_at: Axes::default(),
            gain: Axes {
                vertical: 1.0,
                horizontal: 1.0,
            },
            requested: Glide::default(),
            modifiers: iced::keyboard::Modifiers::default(),
            follow_id: None,
            following: true,
            fade_cache: TextureCache::new(),
            fade_intermediate_cache: TextureCache::new(),
        }
    }

    /// Marks the edge fade's targets stale for this frame's draw.
    fn invalidate_fade(&self) {
        self.fade_cache.invalidate();
        self.fade_intermediate_cache.invalidate();
    }

    /// This frame's `(reveal, expand, press)` on `axis`.
    fn values(&self, axis: Axis) -> (f32, f32, f32) {
        (
            self.reveal.of(axis).get(),
            self.expand.of(axis).get(),
            self.press.of(axis).get(),
        )
    }

    /// Where the content is drawn on `axis` this frame.
    fn offset(&self, axis: Axis) -> f32 {
        self.scroll.of(axis).get()
    }

    /// The exact clamped offset published to scroll timelines along `axis`.
    fn timeline_offset(&self, axis: Axis, content_extent: f32, viewport_extent: f32) -> f32 {
        self.offset(axis)
            .clamp(0.0, (content_extent - viewport_extent).max(0.0))
    }

    /// Exact clamped scroll offsets for both axes, shared by `layout`,
    /// `update` and `operate` so all three publish identical bit patterns.
    fn timeline_vector(&self, content: Size, viewport: Size) -> Vector {
        Vector::new(
            self.timeline_offset(Axis::Horizontal, content.width, viewport.width),
            self.timeline_offset(Axis::Vertical, content.height, viewport.height),
        )
    }

    /// Where the content on `axis` is headed.
    fn heading(&self, axis: Axis) -> f32 {
        self.scroll.of(axis).target()
    }

    /// This frame's reveal on both axes, as [`grabbed`] wants it.
    fn revealed(&self) -> Axes<f32> {
        Axes {
            vertical: self.reveal.vertical.get(),
            horizontal: self.reveal.horizontal.get(),
        }
    }
}

/// Points `slot` at `target`, animating there through `motion` if there is
/// one and jumping if there is not.
fn drive(
    motion: Option<&Motion>,
    key: MotionKey,
    curve: &iced_animate::Curve,
    target: f32,
    slot: &mut Anim<f32>,
) {
    *slot = match motion {
        Some(motion) => motion.to(key, curve, target),
        None => Anim::constant(target),
    };
}

/// Puts `slot` at `at` with no motion left in it.
///
/// Through the engine's own track rather than over it with a constant: the
/// track outlives the handle, so a constant would leave the next [`drive`]
/// setting off from wherever the track was abandoned instead of from here.
fn jump(
    motion: Option<&Motion>,
    key: MotionKey,
    curve: &iced_animate::Curve,
    at: f32,
    slot: &mut Anim<f32>,
) {
    *slot = match motion {
        Some(motion) => motion.play(key, curve, at, at),
        None => Anim::constant(at),
    };
}

impl<'a, Message, Theme, Renderer> FadingScrollable<'a, Message, Theme, Renderer>
where
    Theme: Catalog + scrollable::Catalog,
    Renderer: text::Renderer + TextureRenderer,
{
    fn record_bar_cues(
        &self,
        state: &mut State,
        event: &Event,
        layout: Layout<'_>,
        bar_cursor: mouse::Cursor,
        shell: &mut Shell<'_, Message>,
    ) -> Axes<Cue> {
        let cues = cues(
            self.bar,
            self.axes,
            state.dragging,
            event,
            layout,
            bar_cursor,
        );

        for axis in Axis::BOTH {
            *state.scrolled.of_mut(axis) |= cues.of(axis).scrolled;
        }

        // Nothing moves without a frame, and nothing else on the page need
        // be producing them: the cursor arriving at a gutter, or a pill
        // being let go, changes what the bar should be doing and so has to
        // ask for the frame that will do it. Without this the bar waits for
        // an unrelated redraw — a scroll, someone else's animation — and so
        // lights up and settles only sometimes.
        let moved = Axis::BOTH
            .into_iter()
            .any(|axis| cues.of(axis).pose() != *state.pose.of(axis));

        if moved {
            for axis in Axis::BOTH {
                *state.pose.of_mut(axis) = cues.of(axis).pose();
            }

            shell.request_redraw();
        }

        cues
    }

    fn update_content_offset(&self, state: &State, reach: Axes<Reach>) {
        let residual = |axis| {
            let reach = *reach.of(axis);
            state
                .offset(axis)
                .clamp(0.0, (reach.content - reach.viewport).max(0.0))
                - reach.offset
        };
        self.content_offset.set(if self.subpixel {
            Vector::new(residual(Axis::Horizontal), residual(Axis::Vertical))
        } else {
            Vector::ZERO
        });
    }

    fn uncaptured_wheel_delta(
        &self,
        state: &State,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
        blocked: bool,
    ) -> Option<Vector> {
        if blocked || self.child_captured.get() {
            None
        } else {
            self.content_wheel_delta(state, event, bounds, cursor)
        }
    }

    fn sync_timelines(&self, offset: Vector, content: Size, viewport: Size) -> bool {
        if self.scroll_timelines.is_empty() {
            return false;
        }
        let metrics = ScrollMetrics::new(offset, content, viewport);
        let mut changed = false;
        for timeline in &self.scroll_timelines {
            changed |= timeline.update(metrics);
        }
        changed
    }

    fn sync_timelines_for_reach(
        &self,
        state: &State,
        reach: Axes<Reach>,
        shell: &mut Shell<'_, Message>,
    ) {
        if self.scroll_timelines.is_empty() {
            return;
        }
        let content = Size::new(reach.horizontal.content, reach.vertical.content);
        let viewport = Size::new(reach.horizontal.viewport, reach.vertical.viewport);
        let offset = state.timeline_vector(content, viewport);
        if self.sync_timelines(offset, content, viewport) {
            shell.request_redraw();
        }
    }

    fn visible_fade_lengths(
        &self,
        state: &State,
        bounds: Rectangle,
        requested: Padding,
    ) -> Padding {
        let hidden_edges = |axis: Axis, near: f32, far: f32, extent: f32| {
            if !*self.axes.of(axis) {
                return (0.0, 0.0);
            }

            let reach = *state.reach.of(axis);
            let offset = if self.subpixel {
                state.offset(axis)
            } else {
                reach.offset
            };
            let maximum = (reach.content - reach.viewport).max(0.0);
            (
                offset.clamp(0.0, near.min(extent / 2.0)),
                (maximum - offset).clamp(0.0, far.min(extent / 2.0)),
            )
        };
        let (top, bottom) = hidden_edges(
            Axis::Vertical,
            requested.top,
            requested.bottom,
            bounds.height,
        );
        let (left, right) = hidden_edges(
            Axis::Horizontal,
            requested.left,
            requested.right,
            bounds.width,
        );
        Padding {
            top,
            right,
            bottom,
            left,
        }
    }

    /// The `Direction` the inner scrollable is configured with.
    ///
    /// Always [`Scrollbar::hidden`]: a zero-width bar makes iced's
    /// `total_bounds` empty, so it neither draws a bar nor answers the
    /// button, while the wheel, touch and every `scrollable` operation go
    /// on working. The visible bar is this widget's own, drawn
    /// in `draw` from geometry it can inset and floor as it likes.
    fn direction(&self) -> Direction {
        match (self.axes.vertical, self.axes.horizontal) {
            (_, false) => Direction::Vertical(Scrollbar::hidden()),
            (false, true) => Direction::Horizontal(Scrollbar::hidden()),
            (true, true) => Direction::Both {
                vertical: Scrollbar::hidden(),
                horizontal: Scrollbar::hidden(),
            },
        }
    }

    /// The wrapped scrollable. It is only ever out while a builder holds it.
    fn inner(&self) -> &Scrollable<'a, Message, Theme, Renderer> {
        self.inner.as_ref().expect("the scrollable is in")
    }

    /// The wrapped scrollable, mutably.
    fn inner_mut(&mut self) -> &mut Scrollable<'a, Message, Theme, Renderer> {
        self.inner.as_mut().expect("the scrollable is in")
    }

    /// The wrapped scrollable as the widget it is, for `Tree`.
    fn as_widget(&self) -> &dyn Widget<Message, Theme, Renderer> {
        self.inner()
    }

    /// Runs a [`Scroll`] against the inner scrollable, reading its offset
    /// back and optionally taking it somewhere first.
    fn reach(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        to: Option<AbsoluteOffset<Option<f32>>>,
    ) -> Axes<Reach> {
        // The scrollable hands the operation the translation it had on the
        // way in, so a pass that writes reports the offset from before its
        // own write. A drag needs the truth this frame, not last frame's,
        // and the read costs nothing: `Scroll` never traverses.
        let Some(child) = tree.children.first_mut() else {
            return Axes::default();
        };
        if to.is_some() {
            let mut write = Scroll { reach: None, to };

            self.inner_mut()
                .operate(child, layout, renderer, &mut write);
        }

        let mut read = Scroll {
            reach: None,
            to: None,
        };

        self.inner_mut().operate(child, layout, renderer, &mut read);

        read.reaches()
    }

    /// The lanes of both bars for this layout.
    fn lanes(&self, layout: Layout<'_>) -> Axes<Option<Rectangle>> {
        let bounds = layout.bounds();
        let content = layout
            .children()
            .next()
            .map_or(bounds, |content| content.bounds());

        gutters(self.bar, self.axes, bounds, content)
    }

    fn scrollbar_bounds(&self, layout: Layout<'_>) -> Rectangle {
        let lanes = self.lanes(layout);
        Axis::BOTH
            .into_iter()
            .filter_map(|axis| *lanes.of(axis))
            .fold(layout.bounds(), |bounds, lane| bounds.union(&lane))
    }

    fn bar_cursor(
        &self,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        dragging: bool,
    ) -> mouse::Cursor {
        if dragging {
            return cursor;
        }
        let Some(point) = cursor.position().filter(|point| viewport.contains(*point)) else {
            return mouse::Cursor::Unavailable;
        };
        let lanes = self.lanes(layout);
        let zones = zones(self.bar, lanes, layout.bounds());
        let hidden_target = Axis::BOTH.into_iter().any(|axis| {
            zones.of(axis).is_some_and(|zone| zone.contains(point))
                && lanes
                    .of(axis)
                    .and_then(|lane| lane.intersection(viewport))
                    .is_none()
        });
        if hidden_target {
            mouse::Cursor::Unavailable
        } else {
            cursor
        }
    }

    /// Wheel input on an outset rail cannot reach Iced's content-sized viewport.
    /// Returns the exact scroll delta along the hovered rail's axis so `aim`
    /// supplies normal smooth wheel travel, acceleration and fractional precision.
    fn outset_wheel_delta(
        &self,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) -> Option<Vector> {
        if cursor.is_over(layout.bounds()) {
            return None;
        }
        let Event::Mouse(mouse::Event::WheelScrolled { delta }) = event else {
            return None;
        };
        let point = cursor.position()?;
        let zones = zones(self.bar, self.lanes(layout), layout.bounds());
        let axis = Axis::BOTH
            .into_iter()
            .find(|axis| zones.of(*axis).is_some_and(|zone| zone.contains(point)))?;
        let delta = match *delta {
            mouse::ScrollDelta::Lines { x, y } => -Vector::new(x, y) * 60.0,
            mouse::ScrollDelta::Pixels { x, y } => -Vector::new(x, y),
        };
        let x = if delta.x.is_nan() { 0.0 } else { delta.x };
        let y = if delta.y.is_nan() { 0.0 } else { delta.y };
        Some(match axis {
            Axis::Vertical => Vector::new(0.0, y),
            Axis::Horizontal => Vector::new(if x == 0.0 { y } else { x }, 0.0),
        })
    }

    /// Computes the exact scroll delta for a wheel event over the content
    /// viewport, matching `iced_widget::Scrollable::update` (including Shift
    /// axis-swapping and macOS inversion) and masked to enabled axes.
    fn content_wheel_delta(
        &self,
        state: &State,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<Vector> {
        if !cursor.is_over(bounds) {
            return None;
        }
        let Event::Mouse(mouse::Event::WheelScrolled { delta }) = event else {
            return None;
        };
        let raw = match *delta {
            mouse::ScrollDelta::Lines { x, y } => {
                let is_shift_pressed = state.modifiers.shift();

                // macOS automatically inverts the axes when Shift is pressed.
                let (x, y) = if cfg!(target_os = "macos") && is_shift_pressed {
                    (y, x)
                } else {
                    (x, y)
                };

                let movement = if is_shift_pressed {
                    Vector::new(y, x)
                } else {
                    Vector::new(x, y)
                };

                -movement * 60.0
            }
            mouse::ScrollDelta::Pixels { x, y } => -Vector::new(x, y),
        };
        let x = if self.axes.horizontal && !raw.x.is_nan() {
            raw.x
        } else {
            0.0
        };
        let y = if self.axes.vertical && !raw.y.is_nan() {
            raw.y
        } else {
            0.0
        };
        Some(Vector::new(x, y))
    }

    /// The engine the scroll travel runs on: the bound motion (its host
    /// ticks it), or the state's own.
    fn scroll_engine(&self, state: &State) -> Motion {
        self.motion.clone().unwrap_or_else(|| state.engine.clone())
    }

    /// Advances the scroll travel's own engine to `now` when no motion is
    /// bound, asking for the next frame while it moves.
    fn glide(&self, state: &State, now: Instant, shell: &mut Shell<'_, Message>) {
        if self.motion.is_none() && state.engine.tick(now).animating {
            shell.request_redraw();
        }
    }

    fn update_follow_target(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        renderer: &Renderer,
    ) {
        if matches!(event, Event::Window(window::Event::RedrawRequested(_)))
            && tree.state.downcast_ref::<State>().following
            && self.axes.vertical
            && self.follow.is_some()
            && let Some(child) = tree.children.first_mut()
        {
            let target_id = self.follow.clone();
            let mut target = follow::Target::new(target_id.as_ref());
            self.inner_mut()
                .operate(child, layout, renderer, &mut target);
            let state = tree.state.downcast_mut::<State>();
            if let Some(y) = target.offset(state.heading(Axis::Vertical), self.follow_margin) {
                state.requested.to = Some(AbsoluteOffset {
                    x: None,
                    y: Some(y),
                });
            }
        }
    }

    /// Resolve this widget's scrollbar gestures before handing input to content.
    fn drag_input(
        &self,
        state: &mut State,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        shell: &mut Shell<'_, Message>,
    ) -> (bool, Option<AbsoluteOffset<Option<f32>>>) {
        let lanes = self.lanes(layout);
        let zones = zones(self.bar, lanes, layout.bounds());
        let mut swallowed = false;
        let mut take_to = None;

        match event {
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                state.dragging = grabbed(zones, state.revealed(), cursor);

                if let Some(axis) = state.dragging
                    && let Some(gutter) = *lanes.of(axis)
                {
                    let reach = *state.reach.of(axis);
                    state.grabbed_at = grip(self.bar, axis, &gutter, reach, cursor);

                    // A press on the rail takes the pill there at once, not
                    // on the first movement after it: a click with a still
                    // mouse has to scroll too. On the pill itself this is
                    // where it already is.
                    take_to = cursor
                        .position()
                        .map(|at| dragged_to(self.bar, axis, gutter, reach, state.grabbed_at, at));
                }

                // The bar is ours: iced's own is zero-width and never grabs,
                // so a press anywhere in a gutter is this widget's to keep —
                // and one on a pill too faint to see belongs to nobody.
                swallowed = cursor.position().is_some_and(|at| {
                    Axis::BOTH
                        .into_iter()
                        .any(|axis| zones.of(axis).is_some_and(|zone| zone.contains(at)))
                });

                if swallowed {
                    shell.capture_event();
                }
            }
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                state.dragging = None;
            }
            // The cursor, not the event's position: an ancestor scrollable
            // translates the cursor into this layout's coordinates, where
            // the gutters are, and passes the event on untouched. Landing it
            // keeps an active drag moving when an ancestor levitates the
            // cursor past its bounds.
            Event::Mouse(mouse::Event::CursorMoved { .. }) => {
                if let Some(axis) = state.dragging
                    && let Some(gutter) = lanes.of(axis)
                    && let Some(position) = cursor.land().position()
                {
                    take_to = Some(dragged_to(
                        self.bar,
                        axis,
                        *gutter,
                        *state.reach.of(axis),
                        state.grabbed_at,
                        position,
                    ));
                    swallowed = true;
                    shell.capture_event();
                }
            }
            _ => {}
        }

        (swallowed, take_to)
    }

    /// Spends one frame: settles both phases against the clock it carries
    /// and points every track at what this frame asks for. The values
    /// themselves are read again in `draw`, off the same tracks.
    fn spend(
        &mut self,
        state: &mut State,
        cues: Axes<Cue>,
        now: Instant,
        shell: &mut Shell<'_, Message>,
    ) {
        let motion = self.motion.clone();

        self.glide(state, now, shell);

        // The only clock the widget has. A wheel turn between two frames is
        // timed by the one before it, which is a frame out at worst and so
        // nowhere near the window a series is measured against.
        state.clock = Some(now);

        for axis in Axis::BOTH {
            let mut cue = *cues.of(axis);
            cue.scrolled |= *state.scrolled.of(axis);

            match state.phase.of_mut(axis).settle(cue, now, self.hold) {
                Change::Retarget(target) => {
                    drive(
                        motion.as_ref(),
                        state.keys.of(axis).with("reveal"),
                        &self.curves.fade,
                        target,
                        state.reveal.of_mut(axis),
                    );
                    // The host only asks for frames while a track is already
                    // moving, and this one was retargeted after its tick.
                    shell.request_redraw();
                }
                Change::Hide { late } => {
                    // The fade began when the hold ran out, `late` ago:
                    // start that far in, so its pace is the clock's and not
                    // the frame rate's.
                    let fade =
                        self.curves
                            .fade
                            .clone()
                            .with_delay(iced_animate::Delay::from_secs_f64(
                                self.curves.fade.delay().as_secs_f64() - late.as_secs_f64(),
                            ));
                    drive(
                        motion.as_ref(),
                        state.keys.of(axis).with("reveal"),
                        &fade,
                        0.0,
                        state.reveal.of_mut(axis),
                    );
                    shell.request_redraw();
                }
                Change::WakeAt(at) => shell.request_redraw_at(at),
                Change::None => {}
            }

            // Thickness and colour follow the cursor with no hold: a pill
            // the cursor has left should thin out while it fades, not after.
            let engaged = f32::from(u8::from(cue.hovered || cue.dragging));
            let held = f32::from(u8::from(cue.dragging));

            if state.expand.of(axis).target() != engaged {
                drive(
                    motion.as_ref(),
                    state.keys.of(axis).with("expand"),
                    &self.curves.expand,
                    engaged,
                    state.expand.of_mut(axis),
                );
                shell.request_redraw();
            }

            if state.press.of(axis).target() != held {
                drive(
                    motion.as_ref(),
                    state.keys.of(axis).with("press"),
                    &self.curves.press,
                    held,
                    state.press.of_mut(axis),
                );
                shell.request_redraw();
            }
        }

        state.scrolled = Axes::default();
    }

    /// Hands `event` to the inner scrollable, and passes on everything it
    /// did except its report of where it now is, which comes back along
    /// with its message instead.
    ///
    /// The scrollable publishes into a shell of its own so that report can
    /// be held back until `aim` has said where the content will really be
    /// drawn; see [`Self::report`]. It is the last message the scrollable
    /// published, when it made one: `notify_viewport` is the final step of
    /// every path through its `update`.
    #[allow(clippy::too_many_arguments)]
    fn update_inner(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) -> Option<(scrollable::Viewport, Message)> {
        let mut published = Vec::new();
        let mut inner_shell = Shell::new(&mut published);
        if shell.is_event_captured() {
            inner_shell.capture_event();
        }

        let child = tree.children.first_mut()?;
        self.heard.set(None);
        self.child_captured.set(false);
        self.inner_mut().update(
            child,
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            &mut inner_shell,
            viewport,
        );
        relay(&inner_shell, shell);

        let heard = if let Some(viewport) = self.heard.take() {
            published.pop().map(|message| (viewport, message))
        } else {
            None
        };
        for message in published {
            shell.publish(message);
        }

        heard
    }

    /// Publishes what the inner scrollable reported this `update`, if the
    /// content is really drawn there, and otherwise holds it back.
    ///
    /// A report is true when the content was drawn at it — the frame before,
    /// which is what a report on a redraw describes — or will be drawn at it
    /// now. A wheel turn the scrollable jumped and `aim` then pulled back to
    /// glide from is neither. The scrollable counts a report as heard either
    /// way, so one held back is delivered here if the content later comes to
    /// rest exactly on it and the scrollable, finding nothing new, stays
    /// quiet.
    fn report(
        &self,
        state: &mut State,
        heard: Option<(scrollable::Viewport, Message)>,
        reach: Axes<Reach>,
        shell: &mut Shell<'_, Message>,
    ) {
        let before = AbsoluteOffset {
            x: *state.left_at.of(Axis::Horizontal),
            y: *state.left_at.of(Axis::Vertical),
        };
        let now = AbsoluteOffset {
            x: reach.of(Axis::Horizontal).offset,
            y: reach.of(Axis::Vertical).offset,
        };

        if let Some((viewport, message)) = heard {
            let at = viewport.absolute_offset();

            if same_offset(at, before) || same_offset(at, now) {
                state.withheld = None;
                shell.publish(message);
            } else {
                state.withheld = Some(viewport);
            }
        } else if let Some(viewport) = state.withheld
            && same_offset(viewport.absolute_offset(), now)
            && let Some(on_scroll) = &self.on_scroll
        {
            state.withheld = None;
            shell.publish(on_scroll(viewport));
        }
    }

    /// Points both axes at what `event` asked for, and reports the offset
    /// the content should be drawn at now — `None` when that is where the
    /// scrollable already is.
    ///
    /// Exact wheel deltas are supplied directly once the content subtree has
    /// declined the event, preserving fractional travel even when the inner
    /// scrollable's rounded translation does not change.
    #[allow(clippy::too_many_arguments)]
    fn aim(
        &self,
        state: &mut State,
        seen: Axes<Reach>,
        dragged: Option<AbsoluteOffset<Option<f32>>>,
        requested: Option<AbsoluteOffset<Option<f32>>>,
        wheel_delta: Option<Vector>,
        heard_offset: Option<AbsoluteOffset>,
        event: &Event,
        shell: &mut Shell<'_, Message>,
    ) -> Option<AbsoluteOffset<Option<f32>>> {
        let mut to = AbsoluteOffset { x: None, y: None };

        let engine = self.scroll_engine(state);
        for axis in Axis::BOTH {
            let reach = *seen.of(axis);
            let limit = (reach.content - reach.viewport).max(0.0);
            let moved = reach.offset - *state.left_at.of(axis);
            let travelling = self.smooth && travels(event);
            let key = state.keys.of(axis).with("scroll");
            let at = state.offset(axis);

            // A drag is the pill under the cursor and nothing else. A turn of
            // the wheel is a distance to add to wherever the last one was
            // headed. Anything else is already where it belongs.
            let aim = if let Some(to) = dragged.and_then(|dragged| axis.component(dragged)) {
                Some((to, false))
            } else if let Some(to) = requested.and_then(|r| axis.component(r)) {
                Some((to, self.smooth))
            } else if let Some(vector) = wheel_delta {
                let delta = axis.vector(vector);
                if delta == 0.0 || limit <= 0.0 {
                    None
                } else if travelling {
                    // Adding to the target is what makes a flurry of notches
                    // add up rather than each one losing what the last had
                    // left to travel. That only holds while the two agree on
                    // a direction: a turn back the other way has to answer
                    // from where the content is, not spend the rest of a
                    // travel going the wrong way first.
                    let reversed = (*state.target.of(axis) - at) * delta < 0.0;
                    let from = if reversed { at } else { *state.target.of(axis) };

                    if (delta > 0.0 && from < limit) || (delta < 0.0 && from > 0.0) {
                        // A turn that came in on the heels of the last one is
                        // the same gesture, and worth a little more than it
                        // was. One after a pause, or one the other way, starts
                        // again.
                        let series = !reversed
                            && state.clock.zip(*state.turned_at.of(axis)).is_some_and(
                                |(now, last)| now.saturating_duration_since(last) <= SERIES,
                            );

                        let gain = if series {
                            (*state.gain.of(axis) * GROWTH).min(self.fastest)
                        } else {
                            1.0
                        };

                        *state.gain.of_mut(axis) = gain;
                        *state.turned_at.of_mut(axis) = state.clock;

                        Some((from + delta * gain, true))
                    } else {
                        None
                    }
                } else {
                    Some((at + delta, false))
                }
            } else if moved != 0.0 {
                let exact = heard_offset.map_or_else(
                    || {
                        if at > limit && reach.offset == limit.round() {
                            limit
                        } else {
                            reach.offset
                        }
                    },
                    |offset| axis.component_plain(offset),
                );
                Some((exact, false))
            } else {
                None
            };

            if let Some((target, travel)) = aim
                && !target.is_nan()
            {
                let target = target.clamp(0.0, limit);

                if travel {
                    if state.heading(axis) != target {
                        // A spring retargeted in flight keeps its velocity:
                        // a flurry of notches is one motion.
                        drive(
                            Some(&engine),
                            key,
                            &self.curves.scroll,
                            target,
                            state.scroll.of_mut(axis),
                        );

                        // The engine ticks only on the frames asked for, and
                        // a host only produces frames while a track is
                        // already moving: this one was retargeted after its
                        // tick — or started from nothing.
                        shell.request_redraw();
                    }
                } else if at != target || state.heading(axis) != target {
                    jump(
                        Some(&engine),
                        key,
                        &self.curves.scroll,
                        target,
                        state.scroll.of_mut(axis),
                    );
                }

                *state.target.of_mut(axis) = target;
            }

            // Whole pixels: the scrollable rounds its translation anyway, and
            // writing what it will round to is what lets the next pass tell
            // its own offset from one somebody else moved.
            let at = state.offset(axis).clamp(0.0, limit).round();

            if at != reach.offset {
                axis.aim_at(&mut to, at);
            }
        }

        (to.x.is_some() || to.y.is_some()).then_some(to)
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for FadingScrollable<'_, Message, Theme, Renderer>
where
    Theme: Catalog + scrollable::Catalog,
    Renderer: text::Renderer + TextureRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new(self.motion.as_ref(), &self.curves))
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(self.as_widget())]
    }

    fn diff(&self, tree: &mut Tree) {
        if let Some(child) = tree.children.first_mut() {
            child.diff(self.as_widget());
        } else {
            tree.children = vec![Tree::new(self.as_widget())];
        }
    }

    fn size(&self) -> Size<Length> {
        self.inner().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.inner().size_hint()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let Some(child) = tree.children.first_mut() else {
            return layout::Node::new(Size::ZERO);
        };
        let node = self.inner_mut().layout(child, renderer, limits);
        if !self.scroll_timelines.is_empty() {
            let viewport = node.size();
            let content = node.children().first().map_or(viewport, layout::Node::size);
            let state = tree.state.downcast_ref::<State>();
            let offset = state.timeline_vector(content, viewport);
            let _ = self.sync_timelines(offset, content, viewport);
        }
        node
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let Some(child) = tree.children.first() else {
            return;
        };
        let state = tree.state.downcast_ref::<State>();
        let mut paint = |renderer: &mut Renderer| {
            self.inner()
                .draw(child, renderer, theme, style, layout, cursor, viewport);
        };
        if let Some(fade) = &self.edge_fade {
            // The fade's targets are per-frame scratch, not a cache: the
            // content under them can change on any frame without telling
            // this widget, so every draw records it again.
            state.invalidate_fade();
            let bounds = layout.bounds();
            let edges = self.visible_fade_lengths(state, bounds, fade.lengths);
            (fade.paint)(
                renderer,
                &state.fade_cache,
                &state.fade_intermediate_cache,
                bounds,
                viewport,
                edges,
                1.0,
                &mut paint,
            );
        } else {
            paint(renderer);
        }

        let Some(visible) = self.scrollbar_bounds(layout).intersection(viewport) else {
            return;
        };

        let state = tree.state.downcast_ref::<State>();
        let colours = <Theme as Catalog>::style(theme, &self.class);
        let lanes = self.lanes(layout);

        renderer.with_layer(visible, |renderer| {
            for axis in Axis::BOTH {
                let Some(gutter) = *lanes.of(axis) else {
                    continue;
                };

                let (reveal, expand, press) = state.values(axis);
                let look = bar_style(&colours, reveal, expand, press);

                if let Some(background) = look.background {
                    renderer.fill_quad(
                        renderer::Quad {
                            bounds: gutter,
                            border: look.border,
                            ..renderer::Quad::default()
                        },
                        background,
                    );
                }

                let reach = *state.reach.of(axis);
                let Some(span) = pill_span(
                    self.bar,
                    axis,
                    axis.length(gutter),
                    reach.viewport,
                    reach.content,
                    reach.offset,
                ) else {
                    continue;
                };

                let bounds = pill(
                    self.bar,
                    axis,
                    gutter,
                    span,
                    thickness(self.rest, self.hover, expand),
                );

                renderer.fill_quad(
                    renderer::Quad {
                        bounds,
                        border: look.scroller.border,
                        ..renderer::Quad::default()
                    },
                    look.scroller.background,
                );
            }
        });
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        let already_captured = shell.is_event_captured();
        {
            let state = tree.state.downcast_mut::<State>();
            if !already_captured
                && let Event::Keyboard(iced::keyboard::Event::ModifiersChanged(modifiers)) = event
            {
                state.modifiers = *modifiers;
            }
            if state.follow_id != self.follow {
                state.follow_id.clone_from(&self.follow);
                state.following = true;
            }
        }
        self.update_follow_target(tree, event, layout, renderer);
        let state = tree.state.downcast_mut::<State>();
        let bar_cursor = self.bar_cursor(layout, cursor, viewport, state.dragging.is_some());
        let (mut swallowed, take_to) = self.drag_input(state, event, layout, bar_cursor, shell);
        let cues = self.record_bar_cues(state, event, layout, bar_cursor, shell);

        if let Event::Window(window::Event::RedrawRequested(now)) = event {
            self.spend(tree.state.downcast_mut::<State>(), cues, *now, shell);
        }

        let wheel_cursor = self.bar_cursor(layout, cursor, viewport, false);
        let outset_delta = if !swallowed && !already_captured {
            self.outset_wheel_delta(event, layout, wheel_cursor)
        } else {
            None
        };
        if outset_delta.is_some() {
            swallowed = true;
            shell.capture_event();
        }

        let heard = if swallowed {
            None
        } else {
            self.update_inner(
                tree, event, layout, cursor, renderer, clipboard, shell, viewport,
            )
        };

        let wheel_delta = outset_delta.or_else(|| {
            self.uncaptured_wheel_delta(
                tree.state.downcast_ref::<State>(),
                event,
                layout.bounds(),
                cursor,
                swallowed || already_captured,
            )
        });

        // Last, so it sees whatever this event did to the offset — the
        // wheel the scrollable just spent, or the drag taken above.
        let seen = self.reach(tree, layout, renderer, None);
        let state = tree.state.downcast_mut::<State>();
        let manual = !matches!(event, Event::Window(window::Event::RedrawRequested(_)))
            && (take_to.is_some()
                || wheel_delta.map_or_else(
                    || (seen.vertical.offset - state.left_at.vertical).abs() > 0.5,
                    |delta| delta.y != 0.0,
                ));
        if manual {
            state.following = false;
        }
        let requested = state.requested.to.take();
        let heard_offset = heard.as_ref().map(|(vp, _)| vp.absolute_offset());
        let to = self.aim(
            tree.state.downcast_mut::<State>(),
            seen,
            take_to,
            requested,
            wheel_delta,
            heard_offset,
            event,
            shell,
        );

        let reach = match to {
            Some(to) => self.reach(tree, layout, renderer, Some(to)),
            None => seen,
        };

        let state = tree.state.downcast_mut::<State>();
        state.reach = reach;

        self.sync_timelines_for_reach(state, reach, shell);
        self.report(state, heard, reach, shell);
        self.update_content_offset(state, reach);

        for axis in Axis::BOTH {
            *state.left_at.of_mut(axis) = reach.of(axis).offset;
        }

        // A write the scrollable has taken is one it has not published yet:
        // it notices a viewport that has moved on the frame after, so the
        // frame after is what has to come. Without this the offset the travel
        // ends on is the one `on_scroll` never hears about.
        if to.is_some() {
            shell.request_redraw();
        }
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let current = {
            let state = tree.state.downcast_mut::<State>();

            operation.custom(self.id.as_ref(), layout.bounds(), &mut state.requested);

            AbsoluteOffset {
                x: state.offset(Axis::Horizontal),
                y: state.offset(Axis::Vertical),
            }
        };

        let Some(child) = tree.children.first_mut() else {
            return;
        };

        let mut spy = SpyOperation {
            inner: operation,
            axes: self.axes,
            current,
            geometry: None,
            written: AbsoluteOffset { x: None, y: None },
        };
        self.inner_mut().operate(child, layout, renderer, &mut spy);

        if let Some((bounds, content_bounds, translation)) = spy.geometry
            && (spy.written.x.is_some() || spy.written.y.is_some())
        {
            let state = tree.state.downcast_mut::<State>();
            let engine = self.scroll_engine(state);
            for axis in Axis::BOTH {
                let (viewport_extent, content_extent, fallback_offset) = match axis {
                    Axis::Vertical => (bounds.height, content_bounds.height, translation.y),
                    Axis::Horizontal => (bounds.width, content_bounds.width, translation.x),
                };
                if let Some(target) = axis.component(spy.written) {
                    let limit = (content_extent - viewport_extent).max(0.0);
                    let target = target.clamp(0.0, limit);
                    let key = state.keys.of(axis).with("scroll");
                    jump(
                        Some(&engine),
                        key,
                        &self.curves.scroll,
                        target,
                        state.scroll.of_mut(axis),
                    );
                    *state.target.of_mut(axis) = target;
                    let rounded = target.round();
                    *state.left_at.of_mut(axis) = rounded;
                    *state.reach.of_mut(axis) = Reach {
                        viewport: viewport_extent,
                        content: content_extent,
                        offset: rounded,
                    };
                } else {
                    *state.reach.of_mut(axis) = Reach {
                        viewport: viewport_extent,
                        content: content_extent,
                        offset: fallback_offset,
                    };
                }
            }

            let content = content_bounds.size();
            let viewport = bounds.size();
            let offset = state.timeline_vector(content, viewport);
            if self.subpixel {
                self.content_offset.set(Vector::new(
                    offset.x - state.reach.horizontal.offset,
                    offset.y - state.reach.vertical.offset,
                ));
            }
            let _ = self.sync_timelines(offset, content, viewport);
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let zones = zones(self.bar, self.lanes(layout), layout.bounds());
        let bar_cursor = self.bar_cursor(layout, cursor, viewport, false);
        if Axis::BOTH
            .into_iter()
            .any(|axis| zones.of(axis).is_some_and(|zone| bar_cursor.is_over(zone)))
        {
            return mouse::Interaction::default();
        }

        let Some(child) = tree.children.first() else {
            return mouse::Interaction::default();
        };
        self.inner()
            .mouse_interaction(child, layout, cursor, viewport, renderer)
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let child = tree.children.first_mut()?;
        self.inner_mut()
            .overlay(child, layout, renderer, viewport, translation)
    }
}

impl<'a, Message, Theme, Renderer> From<FadingScrollable<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: Catalog + scrollable::Catalog + 'a,
    Renderer: text::Renderer + TextureRenderer + 'a,
{
    fn from(value: FadingScrollable<'a, Message, Theme, Renderer>) -> Self {
        Element::new(value)
    }
}

/// Wraps `content` in a [`FadingScrollable`].
#[must_use]
pub fn fading_scrollable<'a, Message: 'a, Theme, Renderer>(
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> FadingScrollable<'a, Message, Theme, Renderer>
where
    Theme: Catalog + scrollable::Catalog + 'a,
    <Theme as scrollable::Catalog>::Class<'a>: From<scrollable::StyleFn<'a, Theme>>,
    Renderer: text::Renderer + TextureRenderer + 'a,
{
    FadingScrollable::new(content)
}

/// Intercepts [`Operation::scrollable`] writes targeting this
/// [`FadingScrollable`]'s own inner scrollable so exact fractional offsets from
/// `snap_to`, `scroll_to` and `scroll_by` are synchronised without rounding
/// through `translation`.
struct SpyOperation<'a> {
    inner: &'a mut dyn Operation,
    axes: Axes<bool>,
    current: AbsoluteOffset,
    geometry: Option<(Rectangle, Rectangle, Vector)>,
    written: AbsoluteOffset<Option<f32>>,
}

struct SpyScrollable<'a> {
    inner: &'a mut dyn operation::Scrollable,
    axes: Axes<bool>,
    bounds: Rectangle,
    content_bounds: Rectangle,
    current: &'a mut AbsoluteOffset,
    written: &'a mut AbsoluteOffset<Option<f32>>,
}

fn clamp_finite(value: f32, max: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, max)
    }
}

impl operation::Scrollable for SpyScrollable<'_> {
    fn snap_to(&mut self, offset: RelativeOffset<Option<f32>>) {
        self.inner.snap_to(offset);
        if self.axes.horizontal
            && let Some(x) = offset.x
        {
            let limit = (self.content_bounds.width - self.bounds.width).max(0.0);
            let value = (limit * clamp_finite(x, 1.0)).max(0.0);
            self.current.x = value;
            self.written.x = Some(value);
        }
        if self.axes.vertical
            && let Some(y) = offset.y
        {
            let limit = (self.content_bounds.height - self.bounds.height).max(0.0);
            let value = (limit * clamp_finite(y, 1.0)).max(0.0);
            self.current.y = value;
            self.written.y = Some(value);
        }
    }

    fn scroll_to(&mut self, offset: AbsoluteOffset<Option<f32>>) {
        self.inner.scroll_to(offset);
        if self.axes.horizontal
            && let Some(x) = offset.x
        {
            let limit = (self.content_bounds.width - self.bounds.width).max(0.0);
            let value = clamp_finite(x, limit);
            self.current.x = value;
            self.written.x = Some(value);
        }
        if self.axes.vertical
            && let Some(y) = offset.y
        {
            let limit = (self.content_bounds.height - self.bounds.height).max(0.0);
            let value = clamp_finite(y, limit);
            self.current.y = value;
            self.written.y = Some(value);
        }
    }

    fn scroll_by(&mut self, offset: AbsoluteOffset, bounds: Rectangle, content_bounds: Rectangle) {
        self.inner.scroll_by(offset, bounds, content_bounds);
        let mut exact = AbsoluteOffset { x: None, y: None };
        if self.axes.horizontal && bounds.width < content_bounds.width && offset.x != 0.0 {
            let limit = content_bounds.width - bounds.width;
            let value = clamp_finite(self.current.x + offset.x, limit);
            self.current.x = value;
            self.written.x = Some(value);
            exact.x = Some(value);
        }
        if self.axes.vertical && bounds.height < content_bounds.height && offset.y != 0.0 {
            let limit = content_bounds.height - bounds.height;
            let value = clamp_finite(self.current.y + offset.y, limit);
            self.current.y = value;
            self.written.y = Some(value);
            exact.y = Some(value);
        }
        if exact.x.is_some() || exact.y.is_some() {
            self.inner.scroll_to(exact);
        }
    }
}

impl Operation for SpyOperation<'_> {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        // Forward directly to `self.inner` so nested scrollables receive the
        // original operation and are never spied on as this widget's own inner.
        self.inner.traverse(operate);
    }

    fn container(&mut self, id: Option<&iced::advanced::widget::Id>, bounds: Rectangle) {
        self.inner.container(id, bounds);
    }

    fn scrollable(
        &mut self,
        id: Option<&iced::advanced::widget::Id>,
        bounds: Rectangle,
        content_bounds: Rectangle,
        translation: Vector,
        state: &mut dyn operation::Scrollable,
    ) {
        self.geometry = Some((bounds, content_bounds, translation));
        let max_x = (content_bounds.width - bounds.width).max(0.0);
        let max_y = (content_bounds.height - bounds.height).max(0.0);
        self.current.x = self.current.x.clamp(0.0, max_x);
        self.current.y = self.current.y.clamp(0.0, max_y);
        let mut spy = SpyScrollable {
            inner: state,
            axes: self.axes,
            bounds,
            content_bounds,
            current: &mut self.current,
            written: &mut self.written,
        };
        self.inner
            .scrollable(id, bounds, content_bounds, translation, &mut spy);
    }

    fn focusable(
        &mut self,
        id: Option<&iced::advanced::widget::Id>,
        bounds: Rectangle,
        state: &mut dyn operation::Focusable,
    ) {
        self.inner.focusable(id, bounds, state);
    }

    fn text_input(
        &mut self,
        id: Option<&iced::advanced::widget::Id>,
        bounds: Rectangle,
        state: &mut dyn operation::TextInput,
    ) {
        self.inner.text_input(id, bounds, state);
    }

    fn text(&mut self, id: Option<&iced::advanced::widget::Id>, bounds: Rectangle, text: &str) {
        self.inner.text(id, bounds, text);
    }

    fn custom(
        &mut self,
        id: Option<&iced::advanced::widget::Id>,
        bounds: Rectangle,
        state: &mut dyn std::any::Any,
    ) {
        self.inner.custom(id, bounds, state);
    }

    fn finish(&self) -> operation::Outcome<()> {
        self.inner.finish()
    }
}

/// Glides the [`FadingScrollable`] whose [`id`](FadingScrollable::id) is
/// `id` to `offset` (`None` leaves that axis where it is), on the scroll
/// curve, the way a turn of the wheel does.
pub fn glide_to<T>(
    id: impl Into<iced::advanced::widget::Id>,
    offset: AbsoluteOffset<Option<f32>>,
) -> iced::Task<T>
where
    T: Send + 'static,
{
    struct GlideTo {
        target: iced::advanced::widget::Id,
        offset: AbsoluteOffset<Option<f32>>,
    }

    impl<T> Operation<T> for GlideTo {
        fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation<T>)) {
            operate(self);
        }

        fn custom(
            &mut self,
            id: Option<&iced::advanced::widget::Id>,
            _bounds: Rectangle,
            state: &mut dyn std::any::Any,
        ) {
            if id == Some(&self.target)
                && let Some(glide) = state.downcast_mut::<Glide>()
            {
                glide.to(self.offset);
            }
        }
    }

    iced::advanced::widget::operate(GlideTo {
        target: id.into(),
        offset,
    })
}
