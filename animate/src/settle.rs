//! Settling frames: one more frame after a frame drew something soft-edged
//! as moving, so that a window at rest shows it at rest (D32, D34, D35).
//!
//! A widget may draw by what it drew before: a [`Shape`](crate::widget::Shape)
//! snaps its quad to the device grid only when its box is where its last
//! draw put it, so a draw after its box changed is soft-edged (and a layer
//! of `iced_texture_cache` that recorded such a draw keeps it). The frame
//! after shows it crisp — but an idle window has no frame after. Such a
//! widget [`ask`]s for one from `update`, on the `RedrawRequested` that
//! will draw it soft-edged.
//!
//! # The root
//!
//! Asks go to the window's *root*: a [`Root`] around the complete view,
//! the only widget that asks the window for settling frames. A root is
//! required; the supported integrations are:
//! - `iced_luminate::application` / `iced_luminate::daemon`, which put one
//!   around every window's view (keyed by iced's `window::Id` for a daemon);
//! - [`root`], around the complete view, for an application started
//!   otherwise;
//! - an [`iced_animate` host](crate::widget::Host) wrapping the complete
//!   view.
//!
//! The contract is one outermost root over the complete view. A root inside
//! a root (a host under an entry point) passes everything through to the
//! outer one, with no scheduling of its own. A root over only part of a
//! view (a host nested in part of it, two roots side by side) can serve
//! only that part: it cannot settle the whole window.
//!
//! A root *enables* settling frames; it does not make iced report what it
//! does not report. Redraws iced's runtime makes without telling the
//! interface, and widgets iced itself places outside the view, stay
//! unobserved (below): settling is complete only for what the root can
//! observe.
//!
//! **Diagnostics.** Inside no root, an ask goes nowhere ([`ask`] returns
//! `false`) and that window draws no settling frame: the first such ask on
//! a thread is warned about (the `log` crate), naming the fixes, and
//! [`unserved_asks`] counts them. The test is exact: a root that encloses
//! a widget is on the call stack of the widget's `update` (or of its
//! overlay's), so an ask outside every root's call is one no root can
//! take, then or later in the frame. Two roots given one window's id that
//! both act for it (side by side) are warned about once and counted
//! ([`duplicate_roots`]); each keeps serving only its own part, and
//! neither is taken for the window's. Roots given no id (an
//! `iced_luminate::application`'s, a host's) have no identity iced shares
//! with them, so their duplicates are not detected.
//!
//! **Migration (D35).** Layers of `iced_texture_cache` and bare shapes no
//! longer schedule settling frames on their own (they relayed before): a
//! window needs one of the integrations above.
//!
//! The root sees every shell of the window whole: iced updates the root
//! last for each event, with a fresh shell, and every overlay through the
//! root's `overlay()`, which the root relays. As the only writer of
//! settling requests, it knows every other request it reads in them is
//! genuine. It asks for at most one frame per update (coalescing: every ask
//! of the frame is served by the same next frame).
//!
//! # Termination
//!
//! A frame is *settle-only* when, since the frame before it was drawn, the
//! root observed no work (below). No ask is honoured in a settle-only frame.
//! Settling itself produces no work — the root's own request is never read
//! back as one, and what a frame does inside itself (more update passes, a
//! layout its own `RedrawRequested` invalidated, a message it produced) is
//! not work for the next frame — so a settle-only frame is always preceded
//! by an ordinary frame of its window: at most one settling frame per
//! ordinary frame, whatever the asks do and however the layout cycles (any
//! period). The first frame of a window is ordinary.
//!
//! # What counts as work
//!
//! Conservatively, everything the root can observe of iced 0.14's run loop
//! (`iced_winit` and `UserInterface::update`):
//! - any event the window's interface receives other than
//!   `RedrawRequested` (window events, input, whether reacted to or not);
//! - the view built anew between frames (`diff`: messages from widgets or
//!   tasks rebuild every window's view; a resize and a relayout task build
//!   it anew too);
//! - a message the application processed between frames ([`message`],
//!   which the entry points call from `update`);
//! - a frame asked for by the view: the last update pass of a frame
//!   (iced keeps only its request) asked for the next frame (`NextFrame`),
//!   or asked for one at a time (`At`) the frame reached.
//!
//! Redraws iced's runtime makes without telling the interface (an exposed
//! or lost surface, `RedrawAll`, a system theme change) and requests made
//! by widgets outside the root are not observed; `docs/known-issues.md`
//! lists them with the iced source lines.
//!
//! # Window identity
//!
//! The root keeps its window's record in its widget state. iced keeps one
//! interface per window, keyed by its `window::Id` (never reused), so the
//! record is born with the window, survives every rebuild of its view, and
//! is dropped with it (or with a view that no longer has the root); a root
//! made anew starts a fresh record, with nothing asked for before. Nothing
//! is keyed by a renderer address or a frame instant. Widgets inside reach
//! the record through the call stack of the root's `update`, never by
//! address. Two approaches, by what iced gives the view:
//! - a daemon's view is given the window's id: its root ([`root`] with the
//!   id) checks it on every rebuild and starts afresh if the interface ever
//!   belonged to another;
//! - an application's view is given none (iced 0.14's `application`): its
//!   root (with `None`) is identified by its widget state alone.
//!
//! # Participating
//!
//! A widget whose pixels at rest depend on what it drew before — it draws
//! differently after a change than a fresh window would, until it draws
//! again — calls [`ask`] with the [`Reason`] from `update`, on the
//! `RedrawRequested` whose draw is by history (soft-edged as moved, or for
//! the first time), in every update pass of the frame. A widget holding
//! content that asks and that passes on only some of its asks wraps the
//! content's `update` in [`capture`] and asks for what it passes on. That
//! is all: no state, no hooks, overlays included.
//!
//! Asks must be predictable in `update`: a settling frame is asked for by
//! the frame that draws by history, before it draws. A widget whose
//! history cannot be known in `update` cannot be settled this way.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

use iced_core::time::Instant;
use iced_core::widget::{Operation, Tree, tree};
use iced_core::window::RedrawRequest;
use iced_core::{
    Clipboard, Element, Event, Layout, Length, Rectangle, Shell, Size, Vector, Widget, event,
    layout, mouse, overlay, renderer, window,
};

/// Messages the application processed ([`message`]).
static MESSAGES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Inside a capture: what was asked for ([`Asks`]). `None` outside.
    static ASKED: Cell<Option<Asks>> = const { Cell::new(None) };
    /// Whether the renderer drawing on this thread draws a quad differently
    /// snapped and not (see [`set_quads_snap`]).
    static QUADS_SNAP: Cell<bool> = const { Cell::new(true) };
    /// Inside a root's call into its content: a root there passes through.
    static ROOTED: Cell<bool> = const { Cell::new(false) };
    /// Asks no root or capture took ([`unserved_asks`]), and whether that
    /// was warned about.
    static UNSERVED: Cell<(u64, bool)> = const { Cell::new((0, false)) };
    /// Roots of one window side by side ([`duplicate_roots`]), and whether
    /// that was warned about.
    static DUPLICATES: Cell<(u64, bool)> = const { Cell::new((0, false)) };
    /// The root acting for each window it was given the id of: its
    /// record's token. An entry leaves with its root's state.
    static KEYED: RefCell<Vec<(window::Id, u64)>> = const { RefCell::new(Vec::new()) };
    /// The last record token made.
    static TOKENS: Cell<u64> = const { Cell::new(0) };
}

/// How many settling asks on this thread found no root (nor a capture)
/// to take them: their windows draw no settling frame (see the module
/// docs). The first is warned about once, naming the fixes.
#[must_use]
pub fn unserved_asks() -> u64 {
    UNSERVED.with(Cell::get).0
}

/// How many times on this thread a root keyed by a window's id found
/// another root acting for the same window (two roots side by side; see
/// the module docs). The first is warned about once.
#[must_use]
pub fn duplicate_roots() -> u64 {
    DUPLICATES.with(Cell::get).0
}

/// An ask outside every root and capture: counted, warned about once.
fn unserved() {
    let (count, warned) = UNSERVED.with(Cell::get);
    if !warned {
        log::warn!(
            "iced_animate::settle: a widget asked for a settling frame outside every \
             settling root, so its window draws no settling frames (it may stay \
             soft-edged once idle). No `iced_animate::settle::root`, top-level \
             `iced_animate` `Host` or `iced_luminate::application`/`daemon` encloses \
             it. Start the application with `iced_luminate::application` or \
             `iced_luminate::daemon`, or wrap the whole view in `settle::root` or a \
             `Host` at its top."
        );
    }
    UNSERVED.with(|cell| cell.set((count + 1, true)));
}

/// Why a settling frame is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// What this frame draws soft-edged moved since it was last drawn.
    Moved,
    /// It is drawn for the first time. A layer of `iced_texture_cache`
    /// draws new content as drawn before (its warm-up), so inside one this
    /// needs no frame.
    New,
    /// A layer asks for itself (it records again, or is composited at
    /// rest, in the next frame): a layer around passes it on whatever it
    /// draws itself.
    Layer,
}

/// The settling frames asked for inside a [`capture`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Asks {
    /// For something that moved ([`Reason::Moved`]).
    pub moved: bool,
    /// For something drawn for the first time ([`Reason::New`]).
    pub new: bool,
    /// By a layer, for itself ([`Reason::Layer`]).
    pub layer: bool,
}

impl Asks {
    /// Whether anything was asked for.
    #[must_use]
    pub fn any(self) -> bool {
        self.moved || self.new || self.layer
    }
}

/// Runs `f` (a content's `update`) with its asks collected apart, for the
/// caller to pass on what of them it needs ([`ask`]).
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Asks) {
    let outer = ASKED.with(|asked| asked.replace(Some(Asks::default())));
    let restore = Restore(outer);
    let result = f();
    let inner = ASKED
        .with(|asked| asked.replace(restore.0))
        .unwrap_or_default();
    std::mem::forget(restore);
    (result, inner)
}

/// Puts back the asks around a [`capture`] its closure unwound past.
struct Restore(Option<Asks>);

impl Drop for Restore {
    fn drop(&mut self) {
        ASKED.with(|asked| asked.set(self.0));
    }
}

/// Asks for a settling frame: this frame draws something soft-edged as
/// moving, or for the first time, that the next frame would draw at rest.
/// Call it from `update`, on `RedrawRequested`; returns `false` (nothing
/// asked) inside no root or [`capture`].
#[must_use = "whether a root or a capture took the ask"]
pub fn ask(reason: Reason) -> bool {
    ASKED.with(|asked| {
        // Asked from an `update` no root's (nor a capture's) call encloses:
        // no root can take it, now or later in the frame (a root that
        // encloses the widget is on the call stack before it).
        let Some(mut asks) = asked.get() else {
            unserved();
            return false;
        };
        match reason {
            Reason::Moved => asks.moved = true,
            Reason::New => asks.new = true,
            Reason::Layer => asks.layer = true,
        }
        asked.set(Some(asks));
        true
    })
}

/// The application processed a message: work for every window whose frame
/// is not being drawn (call it from the application's `update`; the
/// entry points of `iced_luminate` do). A message processed while a
/// window's frame is drawn — one its own update produced — is that frame's
/// own doing, not work for that window's next frame.
pub fn message() {
    MESSAGES.fetch_add(1, Ordering::Release);
}

fn messages() -> u64 {
    MESSAGES.load(Ordering::Acquire)
}

/// Inside a root's call into its content.
fn rooted() -> bool {
    ROOTED.with(Cell::get)
}

/// A root's call into its content, until dropped.
#[must_use]
pub(crate) struct Rooted(bool);

impl Rooted {
    fn enter() -> Self {
        Self(ROOTED.with(|rooted| rooted.replace(true)))
    }
}

impl Drop for Rooted {
    fn drop(&mut self) {
        ROOTED.with(|rooted| rooted.set(self.0));
    }
}

/// The time of a timed request.
fn timed(request: RedrawRequest) -> Option<Instant> {
    match request {
        RedrawRequest::At(at) => Some(at),
        RedrawRequest::NextFrame | RedrawRequest::Wait => None,
    }
}

fn earliest(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// What a window's root knows of its frames.
#[derive(Debug, Clone, Copy, Default)]
struct Frames {
    /// The instant of the frame being drawn, or of the last one.
    frame: Option<Instant>,
    /// Between the frame's first update and its draw.
    drawing: bool,
    /// Work since the last frame was drawn: an event, a view built anew.
    work: bool,
    /// The last update pass of the last frame asked for the next frame.
    next: bool,
    /// The time the last update pass of the last frame asked for a frame at.
    at: Option<Instant>,
    /// The earliest time a frame was asked for at that no frame reached.
    due: Option<Instant>,
    /// The application's messages ([`message`]) when the last frame was
    /// drawn.
    messages: u64,
    /// The frame being drawn is settle-only.
    settle_only: bool,
}

impl Frames {
    /// A new frame at `now`: is it settle-only?
    fn begin(&mut self, now: Instant, messages: u64) {
        let due = earliest(self.due, self.at);
        self.settle_only = self.frame.is_some()
            // A frame never drawn (iced gave up on it) tells nothing.
            && !self.drawing
            && !self.work
            && !self.next
            && messages == self.messages
            && due.is_none_or(|due| due > now);
        self.due = due.filter(|due| *due > now);
        self.frame = Some(now);
        self.drawing = true;
        self.work = false;
        self.next = false;
        self.at = None;
    }
}

/// Which kind of event accumulated in [`Pass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlayEvent {
    /// A `RedrawRequested` event at this frame instant.
    Redraw(Instant),
    /// Any other event.
    Other,
}

impl OverlayEvent {
    fn of(event: &Event) -> Self {
        match *event {
            Event::Window(window::Event::RedrawRequested(now)) => Self::Redraw(now),
            _ => Self::Other,
        }
    }
}

/// What the overlays' updates of one event told the root, before its own.
#[derive(Debug, Clone, Copy, Default)]
struct Pass {
    event: Option<OverlayEvent>,
    asked: bool,
    next: bool,
    at: Option<Instant>,
}

/// A window's record, kept by its root in its widget state.
#[derive(Debug)]
pub(crate) struct Window {
    /// The window's id, when the root was given it.
    id: Cell<Option<window::Id>>,
    /// This record's identity (a counter, never reused on this thread).
    token: u64,
    frames: Cell<Frames>,
    /// The overlays' part of the event being updated.
    overlays: Cell<Pass>,
}

impl Window {
    pub(crate) fn new(id: Option<window::Id>) -> Self {
        let token = TOKENS.with(|tokens| {
            tokens.set(tokens.get() + 1);
            tokens.get()
        });
        Self {
            id: Cell::new(id),
            token,
            frames: Cell::new(Frames::default()),
            overlays: Cell::new(Pass::default()),
        }
    }

    /// Acting as the root of the window `id`: another root acting for it
    /// is one side by side with this one (D41), never taken for this one.
    fn claim(&self, id: window::Id) {
        let other = KEYED.with(|keyed| {
            let mut keyed = keyed.borrow_mut();
            if let Some(&(_, token)) = keyed.iter().find(|(window, _)| *window == id) {
                token != self.token
            } else {
                keyed.push((id, self.token));
                false
            }
        });
        if other {
            let (count, warned) = DUPLICATES.with(Cell::get);
            if !warned {
                log::warn!(
                    "iced_animate::settle: two settling roots act for window {id:?} side \
                     by side; each serves only its own part of the view, so neither can \
                     settle the whole window. Wrap the complete view in one \
                     `settle::root` or one top-level `Host` (the `iced_luminate` entry \
                     points do)."
                );
            }
            DUPLICATES.with(|cell| cell.set((count + 1, true)));
        }
    }

    /// No longer the root of any window it was given the id of.
    fn retire(&self) {
        let _ = KEYED.try_with(|keyed| {
            keyed.borrow_mut().retain(|(_, token)| *token != self.token);
        });
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // The root's state goes with its window's interface (or a view
        // that no longer has it): its window may get a root anew.
        self.retire();
    }
}

impl Window {
    fn with<R>(&self, f: impl FnOnce(&mut Frames) -> R) -> R {
        let mut frames = self.frames.get();
        let result = f(&mut frames);
        self.frames.set(frames);
        result
    }

    /// The view built anew (from `diff`, before diffing the content): work
    /// between frames. Returns the guard to hold while diffing the content,
    /// `None` for a root inside a root.
    pub(crate) fn rebuilt(&self, id: Option<window::Id>) -> Option<Rooted> {
        if rooted() {
            self.retire();
            return None;
        }
        if self.id.get() != id {
            // Another window's interface (or switching between keyed and
            // unkeyed): retire any previous window id and start afresh.
            self.retire();
            self.id.set(id);
            self.frames.set(Frames::default());
        }
        self.overlays.set(Pass::default());
        self.with(|frames| {
            // Inside a frame, a view built anew is one the frame's own
            // messages asked for.
            if !frames.drawing {
                frames.work = true;
            }
        });
        Some(Rooted::enter())
    }

    /// The root's `update`: the content's (`content`), then the asks of
    /// the event served.
    pub(crate) fn update<Message>(
        &self,
        event: &Event,
        shell: &mut Shell<'_, Message>,
        content: impl FnOnce(&mut Shell<'_, Message>),
    ) {
        if rooted() {
            content(shell);
            return;
        }
        if let Some(id) = self.id.get() {
            self.claim(id);
        }
        let ((), asks) = {
            let _rooted = Rooted::enter();
            capture(|| content(shell))
        };
        self.finish(event, asks.any(), shell);
    }

    /// The last update of `event` in the window (the root's, or an overlay's
    /// that captured it): every request of the event is in, and the
    /// overlays' part; asks for a settling frame when one was asked for and
    /// the frame is not settle-only.
    fn finish<Message>(&self, event: &Event, asked: bool, shell: &mut Shell<'_, Message>) {
        let kind = OverlayEvent::of(event);
        let overlays = self.overlays.take();
        let overlays = if overlays.event == Some(kind) {
            overlays
        } else {
            Pass::default()
        };
        let asked = asked || overlays.asked;
        let request = shell.redraw_request();
        let next = overlays.next || request == RedrawRequest::NextFrame;
        let at = earliest(overlays.at, timed(request));
        let honour = self.with(|frames| {
            let Event::Window(window::Event::RedrawRequested(now)) = *event else {
                // Any other event: work, whatever it did.
                frames.work = true;
                frames.due = earliest(frames.due, at);
                return false;
            };
            if !frames.drawing || frames.frame != Some(now) {
                frames.begin(now, messages());
            }
            // This pass's request: iced keeps the last pass's only.
            frames.next = next;
            frames.at = at;
            asked && !frames.settle_only
        });
        if honour {
            shell.request_redraw();
        }
    }

    /// An overlay's update of `event` (`content`): its part for the root;
    /// the last update of the event when it captured it.
    fn overlay_update<Message>(
        &self,
        event: &Event,
        shell: &mut Shell<'_, Message>,
        content: impl FnOnce(&mut Shell<'_, Message>),
    ) {
        let ((), asks) = {
            let _rooted = Rooted::enter();
            capture(|| content(shell))
        };
        let kind = OverlayEvent::of(event);
        let request = shell.redraw_request();
        let existing = self.overlays.get();
        let mut pass = if existing.event == Some(kind) {
            existing
        } else {
            Pass {
                event: Some(kind),
                ..Pass::default()
            }
        };
        pass.asked |= asks.any();
        pass.next |= request == RedrawRequest::NextFrame;
        pass.at = earliest(pass.at, timed(request));
        self.overlays.set(pass);
        // A captured event reaches neither the overlays under it nor the
        // root (`UserInterface::update`, `overlay::Nested::update`).
        if shell.event_status() == event::Status::Captured {
            self.finish(event, false, shell);
        }
    }

    /// The root's `draw`: the frame is over (`content` draws the content).
    pub(crate) fn draw(&self, content: impl FnOnce()) {
        if rooted() {
            content();
            return;
        }
        self.overlays.set(Pass::default());
        self.with(|frames| {
            if frames.drawing {
                frames.drawing = false;
                frames.messages = messages();
            }
        });
        let _rooted = Rooted::enter();
        content();
    }

    /// The root's `overlay()`: the content's overlay (`content`), relayed.
    pub(crate) fn overlay<'b, Message, Theme, Renderer>(
        &'b self,
        content: impl FnOnce() -> Option<overlay::Element<'b, Message, Theme, Renderer>>,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>>
    where
        Message: 'b,
        Theme: 'b,
        Renderer: renderer::Renderer + 'b,
    {
        if rooted() {
            return content();
        }
        let overlay = {
            let _rooted = Rooted::enter();
            content()
        };
        overlay.map(|content| relayed(self, content))
    }
}

fn relayed<'a, Message, Theme, Renderer>(
    window: &'a Window,
    content: overlay::Element<'a, Message, Theme, Renderer>,
) -> overlay::Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + 'a,
{
    overlay::Element::new(Box::new(Relayed { window, content }))
}

/// An overlay relayed by its window's root.
struct Relayed<'a, Message, Theme, Renderer> {
    window: &'a Window,
    content: overlay::Element<'a, Message, Theme, Renderer>,
}

impl<'a, Message, Theme, Renderer> overlay::Overlay<Message, Theme, Renderer>
    for Relayed<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + 'a,
{
    fn layout(&mut self, renderer: &Renderer, bounds: Size) -> layout::Node {
        self.content.as_overlay_mut().layout(renderer, bounds)
    }

    fn draw(
        &self,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) {
        self.content
            .as_overlay()
            .draw(renderer, theme, style, layout, cursor);
    }

    fn operate(&mut self, layout: Layout<'_>, renderer: &Renderer, operation: &mut dyn Operation) {
        self.content
            .as_overlay_mut()
            .operate(layout, renderer, operation);
    }

    fn update(
        &mut self,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
    ) {
        let content = &mut self.content;
        self.window.overlay_update(event, shell, |shell| {
            content
                .as_overlay_mut()
                .update(event, layout, cursor, renderer, clipboard, shell);
        });
    }

    fn mouse_interaction(
        &self,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.content
            .as_overlay()
            .mouse_interaction(layout, cursor, renderer)
    }

    fn overlay<'b>(
        &'b mut self,
        layout: Layout<'b>,
        renderer: &Renderer,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let window = self.window;
        let nested = {
            let _rooted = Rooted::enter();
            self.content.as_overlay_mut().overlay(layout, renderer)
        };
        nested.map(|nested| relayed(window, nested))
    }

    fn index(&self) -> f32 {
        self.content.as_overlay().index()
    }
}

/// A window's root (see the module docs): its view, whose settling asks it
/// serves. Made by [`root`].
pub struct Root<'a, Message, Theme, Renderer> {
    window: Option<window::Id>,
    content: Element<'a, Message, Theme, Renderer>,
}

impl<Message, Theme, Renderer> std::fmt::Debug for Root<'_, Message, Theme, Renderer> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Root")
            .field("window", &self.window)
            .finish_non_exhaustive()
    }
}

/// The root of the view of `window` (its id, if known), serving the
/// settling asks of `content` (see the module docs).
///
/// `iced_luminate`'s entry points put one around every window's view; use
/// this for an application started otherwise, around the complete view,
/// once per window. A root inside another passes everything through.
///
/// ```no_run
/// # use iced::widget::text;
/// # #[derive(Debug, Clone)] enum Message {}
/// # struct App;
/// # impl App { fn update(&mut self, _: Message) {} }
/// fn view(_app: &App) -> iced::Element<'_, Message> {
///     // The complete view, under its window's settling root.
///     iced_animate::settle::root(None, text("content")).into()
/// }
/// # fn main() -> iced::Result {
/// iced::application(|| App, App::update, view).run()
/// # }
/// ```
#[must_use]
pub fn root<'a, Message, Theme, Renderer>(
    window: impl Into<Option<window::Id>>,
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> Root<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer,
{
    Root {
        window: window.into(),
        content: content.into(),
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Root<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Window>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Window::new(self.window))
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        let _rooted = tree.state.downcast_ref::<Window>().rebuilt(self.window);
        tree.diff_children(std::slice::from_ref(&self.content));
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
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
        let Tree {
            state, children, ..
        } = tree;
        let content = &mut self.content;
        state
            .downcast_ref::<Window>()
            .update(event, shell, |shell| {
                content.as_widget_mut().update(
                    &mut children[0],
                    event,
                    layout,
                    cursor,
                    renderer,
                    clipboard,
                    shell,
                    viewport,
                );
            });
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
        tree.state.downcast_ref::<Window>().draw(|| {
            self.content.as_widget().draw(
                &tree.children[0],
                renderer,
                theme,
                style,
                layout,
                cursor,
                viewport,
            );
        });
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(&mut tree.children[0], layout, renderer, operation);
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.content.as_widget().mouse_interaction(
            &tree.children[0],
            layout,
            cursor,
            viewport,
            renderer,
        )
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let Tree {
            state, children, ..
        } = tree;
        let state: &'b tree::State = state;
        let content = &mut self.content;
        state.downcast_ref::<Window>().overlay(|| {
            content.as_widget_mut().overlay(
                &mut children[0],
                layout,
                renderer,
                viewport,
                translation,
            )
        })
    }
}

impl<'a, Message, Theme, Renderer> From<Root<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + 'a,
{
    fn from(root: Root<'a, Message, Theme, Renderer>) -> Self {
        Element::new(root)
    }
}

/// Whether the renderer drawing on this thread draws a quad snapped to the
/// device grid differently from one that is not: if not, no settling frame
/// changes a pixel and none is asked for.
#[must_use]
pub fn quads_snap() -> bool {
    QUADS_SNAP.with(Cell::get) && iced_core::renderer::Quad::default().snap
}

/// Records whether the renderer drawing on this thread draws a quad
/// snapped to the device grid differently from one that is not (`true`
/// until said otherwise). A renderer that ignores `snap` calls it with
/// `false`.
pub fn set_quads_snap(snaps: bool) {
    QUADS_SNAP.with(|cell| cell.set(snaps));
}

/// Replaces this thread's quad-snapping flag with `snaps` and returns the
/// previous value, so scoped guards can restore it cleanly.
#[must_use]
pub fn replace_quads_snap(snaps: bool) -> bool {
    QUADS_SNAP.with(|cell| cell.replace(snaps))
}

/// Runs `f` with [`quads_snap`] set to `snaps`, restoring the previous value
/// when `f` returns or unwinds.
pub fn with_quads_snap<R>(snaps: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            QUADS_SNAP.with(|cell| cell.set(self.0));
        }
    }
    let previous = QUADS_SNAP.with(|cell| cell.replace(snaps));
    let _restore = Restore(previous);
    f()
}

#[cfg(test)]
#[path = "settle_tests.rs"]
mod tests;
