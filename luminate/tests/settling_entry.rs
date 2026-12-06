//! D35: settling through `iced_luminate`'s entry points, with no host and
//! no root of the application's own.
//!
//! The program is the one `iced_luminate::daemon` (or `application`)
//! returns, driven through iced's `Program` trait by a headless copy of
//! `iced_winit` 0.14.1's run loop (`src/lib.rs`): one interface per window,
//! kept across frames and built anew (every window's) only after messages;
//! a frame's `RedrawRequested` updated again (three passes at most) while
//! it produces messages or changes the layout, its messages processed in
//! the frame and every other window asked to redraw; the last pass's
//! request honoured (`NextFrame` clears a timed one); events and task
//! messages through `AboutToWait`; timed requests fired when nothing else
//! is pending; `RedrawAll` and a failed present redrawing with nothing
//! told to the interface. Every window drawn in a round is drawn at the
//! same instant (identical frame timestamps across windows).
//!
//! Checked, for each case: the frames a change takes (the asks), that the
//! window then equals a fresh window drawing the same view, and that every
//! window stops.

#![cfg(feature = "tiny-skia")]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use iced_animate::settle;
use iced_animate::widget::shape;
use iced_luminate::iced::advanced::layout::{self, Layout};
use iced_luminate::iced::advanced::renderer::{self, Headless};
use iced_luminate::iced::advanced::widget::{Tree, Widget, tree};
use iced_luminate::iced::advanced::{Clipboard, Shell, clipboard, overlay};
use iced_luminate::iced::time::Instant;
use iced_luminate::iced::widget::{column, container, row, space};
use iced_luminate::iced::{self, Color, Event, Length, Program, Rectangle, Size, mouse, window};
use iced_runtime::user_interface::{self, UserInterface};
use iced_texture_cache::{TextureCache, layer};

type Renderer = iced_luminate::Renderer;
type El<'a> = iced_texture_cache::Element<'a, Msg, iced::Theme>;

const SIZE: Size = Size::new(160.0, 120.0);
/// Rounds a settle may take before a window is taken to never stop.
const CAP: usize = 60;
/// Renderer slots: a window opened into a slot another left draws with a
/// renderer at the same address.
const SLOTS: usize = 6;

// ---------------------------------------------------------------- the app

/// What a window's view holds besides the layer and the shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plain,
    /// A widget after every layer stepping the layout (its own frames).
    Stepper,
    /// An overlay, outside every layer, stepping the layout.
    Overlay,
    /// A layout cycling with this period on every frame.
    Cycling(usize),
    /// A widget asking for settling on every frame.
    Asker,
    /// A widget that, armed, publishes a message from its frame.
    Emitter,
}

#[derive(Debug)]
struct Scene {
    kind: Kind,
    top: f32,
    cache: TextureCache,
    step: Rc<Cell<u32>>,
    to: u32,
    /// The spacer grows this long after its first frame.
    delay: Option<Duration>,
    /// For an emitter: the window its message moves.
    target: Option<window::Id>,
}

#[derive(Debug, Clone, Copy)]
enum Msg {
    Top(window::Id, f32),
    Run(window::Id, u32),
    Timed(window::Id, f32, Duration),
    Arm(window::Id, window::Id),
    Emitted(window::Id),
}

/// How a window starts: its kind, step and top.
#[derive(Debug, Clone, Copy)]
struct Start {
    kind: Kind,
    step: u32,
    top: f32,
    delay: Option<Duration>,
}

const PLAIN: Start = Start {
    kind: Kind::Plain,
    step: 0,
    top: 4.0,
    delay: None,
};

#[derive(Debug)]
struct App {
    scenes: BTreeMap<window::Id, Scene>,
}

impl App {
    fn new(starts: &[(window::Id, Start)]) -> Self {
        Self {
            scenes: starts
                .iter()
                .map(|&(id, start)| {
                    (
                        id,
                        Scene {
                            kind: start.kind,
                            top: start.top,
                            cache: TextureCache::new(),
                            step: Rc::new(Cell::new(start.step)),
                            to: start.step,
                            delay: start.delay,
                            target: None,
                        },
                    )
                })
                .collect(),
        }
    }

    fn update(&mut self, message: Msg) {
        match message {
            Msg::Top(id, top) => self.scenes.get_mut(&id).expect("a scene").top = top,
            Msg::Run(id, to) => self.scenes.get_mut(&id).expect("a scene").to = to,
            Msg::Timed(id, top, delay) => {
                let scene = self.scenes.get_mut(&id).expect("a scene");
                scene.top = top;
                scene.delay = Some(delay);
            }
            Msg::Arm(id, target) => {
                self.scenes.get_mut(&id).expect("a scene").target = Some(target);
            }
            Msg::Emitted(target) => self.scenes.get_mut(&target).expect("a scene").top += 6.2,
        }
    }

    fn view(&self, id: window::Id) -> El<'_> {
        let scene = &self.scenes[&id];
        let layer = layer(container(edge()).width(50.0).height(50.0)).cache(scene.cache.clone());
        let mut body: Vec<El<'_>> = vec![
            space().height(scene.top).into(),
            El::new(Spacer {
                step: Rc::clone(&scene.step),
                delay: scene.delay,
            }),
            row![layer, space().width(7.3), edge()].into(),
        ];
        match scene.kind {
            Kind::Plain => {}
            Kind::Stepper => body.push(El::new(Stepper {
                step: Rc::clone(&scene.step),
                to: scene.to,
            })),
            Kind::Overlay => body.insert(
                0,
                El::new(Opener {
                    step: Rc::clone(&scene.step),
                    to: scene.to,
                }),
            ),
            Kind::Cycling(period) => body.insert(0, El::new(Cycler { period })),
            Kind::Asker => body.push(El::new(Asker)),
            Kind::Emitter => body.push(El::new(Emitter {
                target: scene.target,
            })),
        }
        container(column(body)).center(Length::Fill).into()
    }

    /// The view of an application: its one window.
    fn view_single(&self) -> El<'_> {
        let id = *self.scenes.keys().next().expect("one scene");
        self.view(id)
    }
}

fn edge() -> iced_animate::widget::Shape {
    shape()
        .width(30.0)
        .height(20.0)
        .fill(Color::from_rgb(0.9, 0.1, 0.1))
        .border_width(1.0)
        .border_color(Color::BLACK)
}

/// Its height `4 + 0.37 × step`, plus 2.3 once its delay passed (asking
/// for a frame at that time until then, as a caret blink does).
struct Spacer {
    step: Rc<Cell<u32>>,
    delay: Option<Duration>,
}

/// The time it grows at, and whether it grew.
#[derive(Default)]
struct Timed {
    at: Cell<Option<Instant>>,
    grown: Cell<bool>,
}

impl Widget<Msg, iced::Theme, Renderer> for Spacer {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Timed>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Timed::default())
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(10.0), Length::Shrink)
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        let grown = if tree.state.downcast_ref::<Timed>().grown.get() {
            2.3
        } else {
            0.0
        };
        layout::Node::new(Size::new(10.0, 4.0 + 0.37 * self.step.get() as f32 + grown))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Msg>,
        _viewport: &Rectangle,
    ) {
        let (Event::Window(window::Event::RedrawRequested(now)), Some(delay)) = (event, self.delay)
        else {
            return;
        };
        let timed = tree.state.downcast_ref::<Timed>();
        if timed.grown.get() {
            return;
        }
        let at = *timed.at.get().get_or_insert(*now + delay);
        timed.at.set(Some(at));
        if *now >= at {
            timed.grown.set(true);
            shell.invalidate_layout();
        } else {
            shell.request_redraw_at(at);
        }
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }
}

/// Takes the shared step up to `to`, one a frame, asking for each next
/// frame itself: a widget updated after every layer.
struct Stepper {
    step: Rc<Cell<u32>>,
    to: u32,
}

/// One step a frame: iced updates a frame more than once.
fn step_once(step: &Cell<u32>, to: u32, last: &Cell<Option<Instant>>, now: Instant) -> bool {
    let stepped = step.get() < to && last.replace(Some(now)) != Some(now);
    if stepped {
        step.set(step.get() + 1);
    }
    stepped
}

impl Widget<Msg, iced::Theme, Renderer> for Stepper {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Cell<Option<Instant>>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Cell::new(None::<Instant>))
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(1.0), Length::Fixed(1.0))
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(Size::new(1.0, 1.0))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Msg>,
        _viewport: &Rectangle,
    ) {
        let Event::Window(window::Event::RedrawRequested(now)) = event else {
            return;
        };
        let last = tree.state.downcast_ref::<Cell<Option<Instant>>>();
        if step_once(&self.step, self.to, last, *now) {
            shell.invalidate_layout();
        }
        if self.step.get() < self.to {
            shell.request_redraw();
        }
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }
}

/// Opens an overlay (no layer around it) stepping like a [`Stepper`],
/// from its own updates, which iced makes apart from the root's.
struct Opener {
    step: Rc<Cell<u32>>,
    to: u32,
}

struct Ticker<'a> {
    step: Rc<Cell<u32>>,
    to: u32,
    last: &'a Cell<Option<Instant>>,
}

impl overlay::Overlay<Msg, iced::Theme, Renderer> for Ticker<'_> {
    fn layout(&mut self, _renderer: &Renderer, _bounds: Size) -> layout::Node {
        layout::Node::new(Size::ZERO)
    }

    fn draw(
        &self,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
    ) {
    }

    fn update(
        &mut self,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Msg>,
    ) {
        let Event::Window(window::Event::RedrawRequested(now)) = event else {
            return;
        };
        if step_once(&self.step, self.to, self.last, *now) {
            shell.invalidate_layout();
        }
        if self.step.get() < self.to {
            shell.request_redraw();
        }
    }
}

impl Widget<Msg, iced::Theme, Renderer> for Opener {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Cell<Option<Instant>>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Cell::new(None::<Instant>))
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(1.0), Length::Fixed(1.0))
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(Size::new(1.0, 1.0))
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        _layout: Layout<'b>,
        _renderer: &Renderer,
        _viewport: &Rectangle,
        _translation: iced::Vector,
    ) -> Option<overlay::Element<'b, Msg, iced::Theme, Renderer>> {
        Some(overlay::Element::new(Box::new(Ticker {
            step: Rc::clone(&self.step),
            to: self.to,
            last: tree.state.downcast_ref::<Cell<Option<Instant>>>(),
        })))
    }
}

/// A height cycling with `period` on every frame, asking for no frame
/// itself: the layout of everything below cycles too.
struct Cycler {
    period: usize,
}

impl Widget<Msg, iced::Theme, Renderer> for Cycler {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Cell<usize>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Cell::new(0_usize))
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(10.0), Length::Shrink)
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        let phase = tree.state.downcast_ref::<Cell<usize>>().get();
        layout::Node::new(Size::new(10.0, [4.0, 4.4, 5.0][phase % self.period]))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Msg>,
        _viewport: &Rectangle,
    ) {
        if matches!(event, Event::Window(window::Event::RedrawRequested(_))) {
            let phase = tree.state.downcast_ref::<Cell<usize>>();
            phase.set(phase.get() + 1);
            shell.invalidate_layout();
        }
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }
}

/// Asks for a settling frame on every frame.
struct Asker;

impl Widget<Msg, iced::Theme, Renderer> for Asker {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(1.0), Length::Fixed(1.0))
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(Size::new(1.0, 1.0))
    }

    fn update(
        &mut self,
        _tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        _shell: &mut Shell<'_, Msg>,
        _viewport: &Rectangle,
    ) {
        if matches!(event, Event::Window(window::Event::RedrawRequested(_))) {
            let _ = settle::ask(settle::Reason::Moved);
        }
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }
}

/// Armed with a target, publishes [`Msg::Emitted`] once, from its frame.
struct Emitter {
    target: Option<window::Id>,
}

impl Widget<Msg, iced::Theme, Renderer> for Emitter {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Cell<bool>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Cell::new(false))
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(1.0), Length::Fixed(1.0))
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(Size::new(1.0, 1.0))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Msg>,
        _viewport: &Rectangle,
    ) {
        if let (Event::Window(window::Event::RedrawRequested(_)), Some(target)) =
            (event, self.target)
            && !tree.state.downcast_ref::<Cell<bool>>().replace(true)
        {
            shell.publish(Msg::Emitted(target));
        }
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }
}

// ------------------------------------------------------------ the run loop

/// What the script does, in order.
#[derive(Debug, Clone)]
enum Step<M> {
    /// A window opened into a renderer slot.
    Open(window::Id, usize),
    Close(window::Id),
    /// The window's renderer moved to another slot (its address changes).
    Move(window::Id, usize),
    /// A message as a task delivers it.
    Message(M),
    /// A window event as winit delivers it.
    Event(window::Id, Event),
    /// `window::redraw_all`: every window redrawn, nothing told to the
    /// interfaces.
    RedrawAll,
    /// The window's next present fails (`Outdated`): redrawn again.
    FailPresent(window::Id),
    /// One round of frames.
    Round,
    /// Rounds until every window is idle (or the cap).
    Settle,
    /// What follows is logged apart.
    Mark,
}

#[derive(Debug)]
struct Frame {
    mark: usize,
    window: window::Id,
    at: Instant,
    asked: bool,
    renderer: usize,
    shot: Vec<u8>,
}

#[derive(Debug, Default)]
struct Log {
    frames: Vec<Frame>,
    /// Marks whose settle reached the cap.
    capped: Vec<usize>,
    /// Asks that found no root, and roots found side by side (D38, D41):
    /// none under an entry point.
    unserved: u64,
    duplicates: u64,
}

impl Log {
    fn frames(&self, window: window::Id, mark: usize) -> impl Iterator<Item = &Frame> {
        self.frames
            .iter()
            .filter(move |frame| frame.window == window && frame.mark == mark)
    }

    fn asks(&self, window: window::Id, mark: usize) -> Vec<bool> {
        self.frames(window, mark).map(|frame| frame.asked).collect()
    }

    fn last(&self, window: window::Id) -> &[u8] {
        &self
            .frames
            .iter()
            .rev()
            .find(|frame| frame.window == window)
            .expect("a frame")
            .shot
    }
}

struct Win<R> {
    renderer: R,
    size: Size,
    /// Bumped by a resize; the surface follows at the next frame.
    version: u64,
    surface: u64,
    redraw: bool,
    redraw_at: Option<Instant>,
    fail_present: bool,
}

impl<R> Win<R> {
    /// `Window::request_redraw` (`iced_winit` `src/window.rs:199-209`).
    fn request(&mut self, request: window::RedrawRequest) {
        match request {
            window::RedrawRequest::NextFrame => {
                self.redraw = true;
                self.redraw_at = None;
            }
            window::RedrawRequest::At(at) => self.redraw_at = Some(at),
            window::RedrawRequest::Wait => {}
        }
    }
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len())
}

/// The backend the windows draw with.
#[derive(Debug, Clone, Copy)]
enum Backend {
    TinySkia,
    #[cfg(feature = "wgpu")]
    Wgpu,
}

/// A window's renderer (the program's own type, which its entry point
/// does not name).
fn make<R: Headless>(backend: Backend) -> R {
    let new = |name| {
        iced_test::futures::futures::executor::block_on(R::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some(name),
        ))
    };
    match backend {
        Backend::TinySkia => new("tiny-skia").expect("a tiny-skia renderer"),
        #[cfg(feature = "wgpu")]
        Backend::Wgpu => {
            iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || new("wgpu"))
                .expect("a GPU adapter is available")
        }
    }
}

/// Serialises `run` calls because `iced_luminate`'s entry points bump the
/// process-wide `settle::message()` counter on every message.
static SERIAL: Mutex<()> = Mutex::new(());

/// Runs `script` on `program`, as `iced_winit` would.
#[allow(clippy::too_many_lines, clippy::items_after_statements)]
fn run<P>(program: &P, backend: Backend, script: &[Step<P::Message>]) -> Log
where
    P: Program<Theme = iced::Theme>,
    P::Message: Copy,
{
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let diagnosed = (settle::unserved_asks(), settle::duplicate_roots());
    let (mut state, _) = program.boot();
    let mut slots: Vec<Option<Win<P::Renderer>>> = (0..SLOTS).map(|_| None).collect();
    let mut at_slot: BTreeMap<window::Id, usize> = BTreeMap::new();
    let mut uis: BTreeMap<window::Id, UserInterface<'_, P::Message, iced::Theme, P::Renderer>> =
        BTreeMap::new();
    let mut events: Vec<(window::Id, Event)> = Vec::new();
    let mut messages: Vec<P::Message> = Vec::new();
    let mut now = Instant::now();
    let mut log = Log::default();
    let mut mark = 0;
    let cursor = mouse::Cursor::Unavailable;

    // Every interface into its cache, the messages processed, every view
    // built anew (`iced_winit` `src/lib.rs:1215-1255`, 864-875).
    macro_rules! rebuild_all {
        () => {{
            let old = uis;
            let mut caches: BTreeMap<_, _> = old
                .into_iter()
                .map(|(id, ui)| (id, ui.into_cache()))
                .collect();
            for message in messages.drain(..) {
                let _ = program.update(&mut state, message);
            }
            uis = BTreeMap::new();
            for (&id, &slot) in &at_slot {
                let win = slots[slot].as_mut().expect("open");
                let cache = caches.remove(&id).unwrap_or_default();
                let ui = UserInterface::build(
                    program.view(&state, id),
                    win.size,
                    cache,
                    &mut win.renderer,
                );
                let _ = uis.insert(id, ui);
            }
        }};
    }

    // `AboutToWait` (`src/lib.rs:1123-1260`).
    macro_rules! about_to_wait {
        () => {{
            let mut stale = false;
            for (&id, &slot) in &at_slot {
                let window_events: Vec<Event> = events
                    .iter()
                    .filter(|(window, _)| *window == id)
                    .map(|(_, event)| event.clone())
                    .collect();
                if window_events.is_empty() && messages.is_empty() {
                    continue;
                }
                let win = slots[slot].as_mut().expect("open");
                let (ui_state, _) = uis.get_mut(&id).expect("built").update(
                    &window_events,
                    cursor,
                    &mut win.renderer,
                    &mut clipboard::Null,
                    &mut messages,
                );
                match ui_state {
                    user_interface::State::Updated { redraw_request, .. } => {
                        win.request(redraw_request)
                    }
                    user_interface::State::Outdated => stale = true,
                }
            }
            events.clear();
            if !messages.is_empty() || stale {
                rebuild_all!();
                for slot in at_slot.values() {
                    slots[*slot].as_mut().expect("open").redraw = true;
                }
            }
        }};
    }

    // `WindowEvent::RedrawRequested` (`src/lib.rs:765-1036`).
    macro_rules! frame {
        ($id:expr) => {{
            let id = $id;
            let slot = at_slot[&id];
            {
                let win = slots[slot].as_mut().expect("open");
                if win.surface != win.version {
                    let ui = uis.remove(&id).expect("built");
                    let _ = uis.insert(id, ui.relayout(win.size, &mut win.renderer));
                    win.surface = win.version;
                }
            }
            let redraw = [Event::Window(window::Event::RedrawRequested(now))];
            let mut passes = 0;
            let ui_state = loop {
                let win = slots[slot].as_mut().expect("open");
                let count = messages.len();
                let (ui_state, _) = uis.get_mut(&id).expect("built").update(
                    &redraw,
                    cursor,
                    &mut win.renderer,
                    &mut clipboard::Null,
                    &mut messages,
                );
                if count == messages.len() && !ui_state.has_layout_changed() {
                    break ui_state;
                }
                if passes >= 2 {
                    break ui_state;
                }
                passes += 1;
                if !messages.is_empty() {
                    rebuild_all!();
                    for (&other, &slot) in &at_slot {
                        if other != id {
                            slots[slot].as_mut().expect("open").redraw = true;
                        }
                    }
                }
            };
            let theme = program.theme(&state, id).unwrap_or(iced::Theme::Light);
            let win = slots[slot].as_mut().expect("open");
            uis.get_mut(&id).expect("built").draw(
                &mut win.renderer,
                &theme,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                cursor,
            );
            let mut asked = false;
            if let user_interface::State::Updated { redraw_request, .. } = ui_state {
                asked = redraw_request == window::RedrawRequest::NextFrame;
                win.request(redraw_request);
            }
            let physical = Size::new(win.size.width as u32, win.size.height as u32);
            let shot = Headless::screenshot(&mut win.renderer, physical, 1.0, Color::WHITE);
            if std::mem::take(&mut win.fail_present) {
                win.redraw = true;
            }
            log.frames.push(Frame {
                mark,
                window: id,
                at: now,
                asked,
                renderer: std::ptr::from_ref(&win.renderer).addr(),
                shot,
            });
        }};
    }

    // One round: the windows asked to redraw, at one instant; when none
    // is, the earliest timed request fires (`src/lib.rs:723-734`).
    macro_rules! round {
        () => {{
            now += Duration::from_millis(16);
            if !at_slot
                .values()
                .any(|slot| slots[*slot].as_ref().expect("open").redraw)
                && let Some(at) = at_slot
                    .values()
                    .filter_map(|slot| slots[*slot].as_ref().expect("open").redraw_at)
                    .min()
            {
                now = now.max(at);
                for slot in at_slot.values() {
                    let win = slots[*slot].as_mut().expect("open");
                    if win.redraw_at.is_some_and(|at| at <= now) {
                        win.redraw = true;
                        win.redraw_at = None;
                    }
                }
            }
            let due: Vec<window::Id> = at_slot
                .iter()
                .filter(|(_, slot)| slots[**slot].as_ref().expect("open").redraw)
                .map(|(id, _)| *id)
                .collect();
            for &id in &due {
                slots[at_slot[&id]].as_mut().expect("open").redraw = false;
                frame!(id);
            }
            !due.is_empty()
        }};
    }

    for step in script {
        match *step {
            Step::Open(id, slot) => {
                assert!(slots[slot].is_none(), "slot {slot} is free");
                let mut win = Win {
                    renderer: make(backend),
                    size: SIZE,
                    version: 0,
                    surface: 0,
                    redraw: true,
                    redraw_at: None,
                    fail_present: false,
                };
                let ui = UserInterface::build(
                    program.view(&state, id),
                    SIZE,
                    user_interface::Cache::default(),
                    &mut win.renderer,
                );
                slots[slot] = Some(win);
                let _ = at_slot.insert(id, slot);
                let _ = uis.insert(id, ui);
                events.push((
                    id,
                    Event::Window(window::Event::Opened {
                        position: None,
                        size: SIZE,
                    }),
                ));
                about_to_wait!();
            }
            Step::Close(id) => {
                drop(uis.remove(&id));
                let slot = at_slot.remove(&id).expect("open");
                slots[slot] = None;
            }
            Step::Move(id, to) => {
                assert!(slots[to].is_none(), "slot {to} is free");
                let from = at_slot.insert(id, to).expect("open");
                slots[to] = slots[from].take();
            }
            Step::Message(message) => {
                messages.push(message);
                about_to_wait!();
            }
            Step::Event(id, ref event) => {
                events.push((id, event.clone()));
                about_to_wait!();
            }
            Step::RedrawAll => {
                for slot in at_slot.values() {
                    slots[*slot].as_mut().expect("open").redraw = true;
                }
            }
            Step::FailPresent(id) => {
                slots[at_slot[&id]].as_mut().expect("open").fail_present = true;
            }
            Step::Round => {
                let _ = round!();
            }
            Step::Settle => {
                let mut rounds = 0;
                while round!() {
                    rounds += 1;
                    if rounds > CAP {
                        log.capped.push(mark);
                        break;
                    }
                }
            }
            Step::Mark => mark += 1,
        }
    }
    log.unserved = settle::unserved_asks() - diagnosed.0;
    log.duplicates = settle::duplicate_roots() - diagnosed.1;
    log
}

/// The settled shot of a fresh daemon window starting as `start`.
fn fresh(backend: Backend, start: Start) -> Vec<u8> {
    let id = window::Id::unique();
    let program = iced_luminate::daemon(move || App::new(&[(id, start)]), App::update, App::view);
    let log = run(&program, backend, &[Step::Open(id, 0), Step::Settle]);
    assert!(log.capped.is_empty(), "a fresh window stops");
    log.last(id).to_vec()
}

/// What a window's frames after a mark must be.
#[derive(Debug, Clone, Copy)]
enum Want<'a> {
    /// These asks exactly.
    Exactly(&'a [bool]),
    /// At most this many frames, the last asking for none: whether a frame
    /// asks for settling depends on the backend (on tiny-skia a quad
    /// draws alike snapped or not, and only layers ask).
    Ends(usize),
}

/// One window's frames after `mark` match `want`, its last shot equals
/// `reference`, and every settle stopped.
fn check(
    name: &str,
    log: &Log,
    window: window::Id,
    mark: usize,
    want: Want<'_>,
    reference: Option<&[u8]>,
    failures: &mut Vec<String>,
) {
    let asks = log.asks(window, mark);
    let off = reference.map(|reference| differing(log.last(window), reference));
    println!("{name}: asks {asks:?}, {off:?} px off a fresh window");
    let fits = match want {
        Want::Exactly(want) => asks == want,
        Want::Ends(most) => asks.len() <= most && asks.last() == Some(&false),
    };
    if !fits {
        failures.push(format!("{name}: asks {asks:?}, want {want:?}"));
    }
    if off.is_some_and(|off| off != 0) {
        failures.push(format!("{name}: {off:?} px off a fresh window"));
    }
    if !log.capped.is_empty() {
        failures.push(format!(
            "{name}: never stopped after marks {:?}",
            log.capped
        ));
    }
    if (log.unserved, log.duplicates) != (0, 0) {
        failures.push(format!(
            "{name}: {} asks found no root, {} roots side by side",
            log.unserved, log.duplicates
        ));
    }
}

// ------------------------------------------------------------ the cases

/// A widget after every layer (and an overlay outside every layer) asks
/// for frames while it moves the layout: the frame it stops in is
/// settled, as an application or a daemon.
fn assert_later_requests_settle(backend: Backend) {
    let mut failures = Vec::new();
    for kind in [Kind::Stepper, Kind::Overlay] {
        for to in [3_u32, 4] {
            let id = window::Id::unique();
            let start = Start { kind, ..PLAIN };
            let script = [
                Step::Open(id, 0),
                Step::Settle,
                Step::Mark,
                Step::Message(Msg::Run(id, to)),
                Step::Settle,
            ];
            let reference = fresh(
                backend,
                Start {
                    kind,
                    step: to,
                    ..PLAIN
                },
            );
            // A frame a step, and the settling frame.
            let want = Want::Ends(to as usize + 1);
            let daemon =
                iced_luminate::daemon(move || App::new(&[(id, start)]), App::update, App::view);
            let log = run(&daemon, backend, &script);
            check(
                &format!("daemon, {kind:?} to {to}"),
                &log,
                id,
                1,
                want,
                Some(&reference),
                &mut failures,
            );
            let application = iced_luminate::application(
                move || App::new(&[(id, start)]),
                App::update,
                App::view_single,
            );
            let log = run(&application, backend, &script);
            check(
                &format!("application, {kind:?} to {to}"),
                &log,
                id,
                1,
                want,
                Some(&reference),
                &mut failures,
            );
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Redraws from outside the view coinciding with settling: a task message
/// between the settling ask and its frame, `RedrawAll`, a failed present,
/// a timed request firing after a settling frame.
#[allow(clippy::too_many_lines)]
fn assert_external_redraws_settle(backend: Backend) {
    let mut failures = Vec::new();
    let id = window::Id::unique();
    let daemon = iced_luminate::daemon(move || App::new(&[(id, PLAIN)]), App::update, App::view);
    let log = run(
        &daemon,
        backend,
        &[
            Step::Open(id, 0),
            Step::Settle,
            // 1: a message moves the view; another comes before the
            // settling frame and moves it again.
            Step::Mark,
            Step::Message(Msg::Top(id, 10.2)),
            Step::Round,
            Step::Message(Msg::Top(id, 13.9)),
            Step::Settle,
            // 2: `RedrawAll` on the settling frame.
            Step::Mark,
            Step::Message(Msg::Top(id, 7.7)),
            Step::Round,
            Step::RedrawAll,
            Step::Settle,
            // 3: `RedrawAll` at rest.
            Step::Mark,
            Step::RedrawAll,
            Step::Settle,
            // 4: the settling frame's present fails.
            Step::Mark,
            Step::Message(Msg::Top(id, 13.9)),
            Step::Round,
            Step::FailPresent(id),
            Step::Settle,
        ],
    );
    let moved = fresh(backend, Start { top: 13.9, ..PLAIN });
    let exactly = |asks| Want::Exactly(asks);
    check(
        "a message before the settling frame",
        &log,
        id,
        1,
        exactly(&[true, true, false]),
        None,
        &mut failures,
    );
    check(
        "RedrawAll on the settling frame",
        &log,
        id,
        2,
        exactly(&[true, false]),
        None,
        &mut failures,
    );
    check(
        "RedrawAll at rest",
        &log,
        id,
        3,
        exactly(&[false]),
        None,
        &mut failures,
    );
    check(
        "a failed present",
        &log,
        id,
        4,
        exactly(&[true, false, false]),
        Some(&moved),
        &mut failures,
    );
    let first: Vec<_> = log.frames(id, 1).map(|frame| frame.shot.clone()).collect();
    let off = differing(first.last().expect("frames"), &moved);
    if off != 0 {
        failures.push(format!("a message before the settling frame: {off} px off"));
    }
    // 5: a timed request firing after the settling frame.
    let daemon = iced_luminate::daemon(move || App::new(&[(id, PLAIN)]), App::update, App::view);
    let log = run(
        &daemon,
        backend,
        &[
            Step::Open(id, 0),
            Step::Settle,
            Step::Mark,
            Step::Message(Msg::Timed(id, 10.2, Duration::from_millis(40))),
            Step::Settle,
        ],
    );
    let grown = fresh(
        backend,
        Start {
            top: 10.2,
            delay: Some(Duration::ZERO),
            ..PLAIN
        },
    );
    check(
        "a timed request after the settling frame",
        &log,
        id,
        1,
        exactly(&[true, false, true, false]),
        Some(&grown),
        &mut failures,
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Two windows: independent settling, cycling layouts in both, a message
/// from one's frame; every window stops.
fn assert_windows_settle_apart(backend: Backend) {
    let mut failures = Vec::new();
    for (pa, pb) in [(2, 3), (3, 2), (2, 2)] {
        let (a, b) = (window::Id::unique(), window::Id::unique());
        let starts = [
            (
                a,
                Start {
                    kind: Kind::Cycling(pa),
                    ..PLAIN
                },
            ),
            (
                b,
                Start {
                    kind: Kind::Cycling(pb),
                    ..PLAIN
                },
            ),
        ];
        let daemon = iced_luminate::daemon(move || App::new(&starts), App::update, App::view);
        let log = run(
            &daemon,
            backend,
            &[
                Step::Open(a, 0),
                Step::Open(b, 1),
                Step::Settle,
                Step::Mark,
                Step::Message(Msg::Top(a, 10.2)),
                Step::Settle,
            ],
        );
        for (name, id) in [("a", a), ("b", b)] {
            for mark in [0, 1] {
                let asks = log.asks(id, mark);
                println!("cycles {pa}/{pb}, window {name}, mark {mark}: {asks:?}");
                if asks.len() > 2 || asks.last() != Some(&false) {
                    failures.push(format!("cycles {pa}/{pb}, {name}, mark {mark}: {asks:?}"));
                }
            }
        }
        if !log.capped.is_empty() {
            failures.push(format!("cycles {pa}/{pb}: never stopped"));
        }
    }
    // A message from a's frame moves b: b's frame after it is ordinary,
    // a's own message is no work for a.
    let (a, b) = (window::Id::unique(), window::Id::unique());
    let emitter = Start {
        kind: Kind::Emitter,
        ..PLAIN
    };
    let starts = [(a, emitter), (b, PLAIN)];
    let daemon = iced_luminate::daemon(move || App::new(&starts), App::update, App::view);
    let log = run(
        &daemon,
        backend,
        &[
            Step::Open(a, 0),
            Step::Open(b, 1),
            Step::Settle,
            Step::Mark,
            Step::Message(Msg::Arm(a, b)),
            Step::Settle,
        ],
    );
    let moved = fresh(
        backend,
        Start {
            top: 4.0 + 6.2,
            ..PLAIN
        },
    );
    let (emitting, name) = (Want::Exactly(&[false]), "the emitting window");
    check(name, &log, a, 1, emitting, None, &mut failures);
    check(
        "the window its message moved",
        &log,
        b,
        1,
        Want::Exactly(&[true, false]),
        Some(&moved),
        &mut failures,
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Identity: windows drawn at identical instants, a window closed and a
/// new one opened into its renderer's slot (the same address), a renderer
/// moved; an always-asking widget.
fn assert_window_identity(backend: Backend) {
    let mut failures = Vec::new();
    let [a, b, c] = [(); 3].map(|()| window::Id::unique());
    // a and c ask on every frame: their first frame asks on any backend.
    let asker = Start {
        kind: Kind::Asker,
        ..PLAIN
    };
    let starts = [(a, asker), (b, PLAIN), (c, asker)];
    let daemon = iced_luminate::daemon(move || App::new(&starts), App::update, App::view);
    let log = run(
        &daemon,
        backend,
        &[
            Step::Open(a, 0),
            Step::Open(b, 1),
            Step::Settle,
            // 1: a moves, b has a frame (every window redraws after a
            // message) with nothing to settle.
            Step::Mark,
            Step::Message(Msg::Top(a, 10.2)),
            Step::Settle,
            // 2: a closes; c opens with a's renderer slot.
            Step::Mark,
            Step::Close(a),
            Step::Open(c, 0),
            Step::Settle,
            // 3: b moves, and its renderer moves between its frames.
            Step::Mark,
            Step::Message(Msg::Top(b, 10.2)),
            Step::Round,
            Step::Move(b, 2),
            Step::Settle,
        ],
    );
    let settles = Want::Exactly(&[true, false]);
    for (name, id, mark, want) in [
        ("first frames of a", a, 0, settles),
        ("first frames of b", b, 0, Want::Ends(2)),
        ("a moved", a, 1, settles),
        ("b beside it", b, 1, Want::Exactly(&[false])),
        ("c in a's slot", c, 2, settles),
        ("b while c opens", b, 2, Want::Exactly(&[])),
    ] {
        check(name, &log, id, mark, want, None, &mut failures);
    }
    let first = |id, mark| log.frames(id, mark).map(|frame| frame.at).next();
    if first(a, 0) != first(b, 0) || first(a, 1) != first(b, 1) {
        failures.push("the windows' frames were not at one instant".to_owned());
    }
    let address = |id, mark| log.frames(id, mark).map(|frame| frame.renderer).next();
    if address(a, 1) != address(c, 2) {
        failures.push("c's renderer is not at a's address".to_owned());
    }
    let moved = fresh(backend, Start { top: 10.2, ..PLAIN });
    check(
        "b moved, its renderer too",
        &log,
        b,
        3,
        settles,
        Some(&moved),
        &mut failures,
    );
    let addresses: Vec<_> = log.frames(b, 3).map(|frame| frame.renderer).collect();
    if addresses.first() == addresses.last() {
        failures.push("b's renderer did not move".to_owned());
    }
    // An always-asking widget: one settling frame per cause.
    let id = window::Id::unique();
    let daemon = iced_luminate::daemon(move || App::new(&[(id, asker)]), App::update, App::view);
    let moved = Event::Mouse(mouse::Event::CursorMoved {
        position: iced::Point::ORIGIN,
    });
    let log = run(
        &daemon,
        backend,
        &[
            Step::Open(id, 0),
            Step::Settle,
            Step::Mark,
            Step::Event(id, moved),
            Step::RedrawAll,
            Step::Settle,
            Step::Mark,
            Step::RedrawAll,
            Step::Settle,
        ],
    );
    for (name, mark, want) in [
        ("always asking, first frames", 0, settles),
        ("always asking, after an event", 1, settles),
        ("always asking, no cause", 2, Want::Exactly(&[false])),
    ] {
        check(name, &log, id, mark, want, None, &mut failures);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// D39: an application's root, identified by its widget state alone: kept
/// across rebuilds (messages), retired with its window and made anew for
/// the next one; and two instances of one application are independent.
fn assert_application_identity(backend: Backend) {
    let mut failures = Vec::new();
    let [a, c] = [(); 2].map(|()| window::Id::unique());
    let asker = Start {
        kind: Kind::Asker,
        ..PLAIN
    };
    let script = [
        Step::Open(a, 0),
        Step::Settle,
        // 1: rebuilt by a message: the same record (one settling frame).
        Step::Mark,
        Step::Message(Msg::Top(a, 10.2)),
        Step::Settle,
        // 2: the window closed in the middle of settling, another opened
        // with its renderer slot: a root of its own.
        Step::Mark,
        Step::Message(Msg::Top(a, 13.9)),
        Step::Round,
        Step::Close(a),
        Step::Open(c, 0),
        Step::Settle,
    ];
    let mut logs = Vec::new();
    for instance in 0..2 {
        let starts = [(a, asker), (c, asker)];
        let application =
            iced_luminate::application(move || App::new(&starts), App::update, App::view_single);
        let log = run(&application, backend, &script);
        let settles = Want::Exactly(&[true, false]);
        for (name, id, mark, want) in [
            ("first frames", a, 0, settles),
            ("rebuilt", a, 1, settles),
            ("closed while settling", a, 2, Want::Exactly(&[true])),
            ("opened after it", c, 2, settles),
        ] {
            let name = format!("instance {instance}, {name}");
            check(&name, &log, id, mark, want, None, &mut failures);
        }
        logs.push(log);
    }
    let asks = |log: &Log| (log.asks(a, 1), log.asks(a, 2), log.asks(c, 2));
    if asks(&logs[0]) != asks(&logs[1]) {
        failures.push("the instances differ".to_owned());
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn application_identity() {
    assert_application_identity(Backend::TinySkia);
}

#[test]
fn later_requests_settle() {
    assert_later_requests_settle(Backend::TinySkia);
}

#[test]
fn external_redraws_settle() {
    assert_external_redraws_settle(Backend::TinySkia);
}

#[test]
fn windows_settle_apart() {
    assert_windows_settle_apart(Backend::TinySkia);
}

#[test]
fn window_identity() {
    assert_window_identity(Backend::TinySkia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn application_identity() {
        assert_application_identity(Backend::Wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn later_requests_settle() {
        assert_later_requests_settle(Backend::Wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn external_redraws_settle() {
        assert_external_redraws_settle(Backend::Wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn windows_settle_apart() {
        assert_windows_settle_apart(Backend::Wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn window_identity() {
        assert_window_identity(Backend::Wgpu);
    }
}
