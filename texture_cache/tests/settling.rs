//! Settling frames. A frame that draws something soft-edged as moving
//! (`iced_animate`'s `Shape` after its box moved, a layer whose content
//! drew soft-edged quads on wgpu, a layer composited in motion) asks for
//! the frame after, which draws it at rest (`iced_animate::settle`). The
//! ask is the widget's own redraw request; a layer captures its content's
//! asks, so a settling ask never re-records it, and passes on one ask for
//! itself. No root is needed: a bare view settles as one under a host.
//!
//! Each case drives a window as iced's runtime does (the interface kept
//! across frames, built anew only when the view changes, a frame drawn only
//! while the last one asked) at scale 1.25, where a moved edge lands off
//! the device grid. Checked: the frames a change takes (one settling frame,
//! then the chain ends), that the window then equals a fresh window drawing
//! the same view, and on wgpu that the settling frame changes the pixels
//! (it completes the settling).

#![cfg(feature = "tiny-skia")]

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer;
use iced::advanced::widget::{Tree, Widget, tree};
use iced::advanced::{Clipboard, Shell, clipboard};
use iced::time::Instant;
use iced::widget::{column, container, row, space};
use iced::{Color, Event, Length, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_animate::{Motion, curves::QUICK, key};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{FrameTarget, Layer, Renderer, TextureCache, TextureRenderer as _};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SCALE: f32 = 1.25;
const SIZE: Size = Size::new(160.0, 120.0);
/// Frames a window may draw for one change before it is taken to never
/// stop asking.
const CAP: usize = 40;

/// A window as iced's runtime drives one.
struct Window {
    renderer: Renderer,
    ui: Option<UserInterface<'static, (), iced::Theme, Renderer>>,
    size: Size,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer, size: Size, root: El<'static>) -> Self {
        let mut window = Self {
            renderer,
            ui: None,
            size,
            now: Instant::now(),
        };
        window.build(root);
        window
    }

    /// The view built anew (after a message).
    fn build(&mut self, root: El<'static>) {
        let cache = self
            .ui
            .take()
            .map_or_else(user_interface::Cache::default, UserInterface::into_cache);
        self.ui = Some(UserInterface::build(
            root,
            self.size,
            cache,
            &mut self.renderer,
        ));
    }

    /// The window resized: laid out again, the view kept.
    fn resize(&mut self, size: Size) {
        self.size = size;
        let ui = self.ui.take().expect("built");
        self.ui = Some(ui.relayout(size, &mut self.renderer));
    }

    /// One frame: its shot, and whether it asked for another.
    fn frame(&mut self, events: &[Event]) -> (Vec<u8>, bool) {
        self.now += Duration::from_millis(16);
        let physical = Size::new(
            (self.size.width * SCALE).round() as u32,
            (self.size.height * SCALE).round() as u32,
        );
        let target = FrameTarget::new(physical, SCALE).expect("valid");
        self.renderer.begin_frame(target).expect("not recording");
        let ui = self.ui.as_mut().expect("built");
        if !events.is_empty() {
            let _ = ui.update(
                events,
                mouse::Cursor::Unavailable,
                &mut self.renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
        }
        // As `iced_winit` does: `RedrawRequested` again while it changes
        // the layout, three passes at most; the last pass's request counts.
        let redraw = [Event::Window(window::Event::RedrawRequested(self.now))];
        let mut passes = 0;
        let state = loop {
            let (state, _) = ui.update(
                &redraw,
                mouse::Cursor::Unavailable,
                &mut self.renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            passes += 1;
            if !state.has_layout_changed() || passes == 3 {
                break state;
            }
        };
        let asked = matches!(
            state,
            user_interface::State::Updated {
                redraw_request: window::RedrawRequest::NextFrame,
                ..
            }
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let shot = self
            .renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("drawn for its target");
        (shot, asked)
    }

    /// Frames while the last one asked (at most `CAP`), the first with
    /// `events`: the shots and the asks.
    fn run(&mut self, events: &[Event]) -> (Vec<Vec<u8>>, Vec<bool>) {
        let (shot, asked) = self.frame(events);
        let (mut shots, mut asks) = (vec![shot], vec![asked]);
        while asks.last() == Some(&true) && asks.len() < CAP {
            let (shot, asked) = self.frame(&[]);
            shots.push(shot);
            asks.push(asked);
        }
        (shots, asks)
    }
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count()
}

/// The view, by its knobs.
#[derive(Debug, Clone, Copy)]
struct View {
    /// Space above everything: moves the layer and the uncached shape.
    top: f32,
    /// Content inserted above the shape inside the layer.
    inserted: bool,
    /// The layer's content wrapped in one more column: its widget states
    /// made anew.
    wrapped: bool,
    /// What the view is under.
    under: Under,
}

/// What a view is under: an animation host, or nothing. Settling needs
/// neither; both are checked to settle alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Under {
    /// An `iced_animate` host at the top of the view.
    Host,
    /// Nothing.
    Bare,
}

impl Under {
    fn wrap(self, root: El<'static>, motion: Option<&Motion>) -> El<'static> {
        match (self, motion) {
            (Self::Host, Some(motion)) => motion.host(root).into(),
            (Self::Host, None) => Motion::new().host(root).into(),
            (Self::Bare, _) => root,
        }
    }
}

const AT_REST: View = View {
    top: 4.0,
    inserted: false,
    wrapped: false,
    under: Under::Host,
};

fn edge() -> iced_animate::widget::Shape {
    shape()
        .width(30.0)
        .height(20.0)
        .fill(Color::from_rgb(0.9, 0.1, 0.1))
        .border_width(1.0)
        .border_color(Color::BLACK)
}

/// A layer holding a shape, beside an uncached shape, under `top` of space
/// (`top` an animated length when `motion` is given), centred in the window.
fn scene(cache: &TextureCache, view: View, motion: Option<&Motion>) -> El<'static> {
    let mut inside: Vec<El<'static>> = vec![space().height(2.7).into(), edge().into()];
    if view.inserted {
        inside.insert(0, space().height(3.3).into());
    }
    let inner: El<'static> = if view.wrapped {
        column![column(inside)].into()
    } else {
        column(inside).into()
    };
    let layer = Layer::with_cache(cache.clone(), container(inner).width(50.0).height(50.0));
    let top: El<'static> = match motion {
        // A box bound to a track: the spacer itself never asks.
        Some(motion) => shape()
            .width(1.0)
            .height(motion.to(key!(), QUICK, view.top))
            .into(),
        None => space().height(view.top).into(),
    };
    let body = column![top, row![layer, space().width(7.3), edge()]];
    view.under
        .wrap(container(body).center(Length::Fill).into(), motion)
}

/// A fresh window's settled shot of `root` at `size` (it stops asking).
fn fresh(renderer: fn() -> Renderer, size: Size, root: El<'static>) -> Vec<u8> {
    let mut window = Window::new(renderer(), size, root);
    let (shots, asks) = window.run(&[]);
    assert_eq!(
        asks.last(),
        Some(&false),
        "a fresh window stops asking: {asks:?}"
    );
    shots.last().expect("one frame").clone()
}

/// One change to a settled window: its frames match `want` (the asks), the
/// last equals a fresh window, and on wgpu a settling frame changed pixels.
fn check_change(
    name: &str,
    gpu: bool,
    window: &mut Window,
    events: &[Event],
    want: &[bool],
    reference: &[u8],
    failures: &mut Vec<String>,
) {
    let (shots, asks) = window.run(events);
    let last = shots.last().expect("one frame");
    let off = differing(last, reference);
    let settled_by = (shots.len() > 1).then(|| differing(&shots[0], last));
    println!(
        "{name}: asks {asks:?}, settling frame changed {settled_by:?} px, {off} px off a fresh window"
    );
    if asks != want {
        failures.push(format!("{name}: asks {asks:?}, want {want:?}"));
    }
    if off != 0 {
        failures.push(format!("{name}: {off} px off a fresh window"));
    }
    if gpu && want.len() > 1 && settled_by == Some(0) {
        failures.push(format!("{name}: the settling frame changed nothing"));
    }
}

fn settled(renderer: fn() -> Renderer, cache: &TextureCache, view: View) -> Window {
    let mut window = Window::new(renderer(), SIZE, scene(cache, view, None));
    let (_, asks) = window.run(&[]);
    assert_eq!(asks.last(), Some(&false), "settles: {asks:?}");
    window
}

/// A view change, a discrete resize and inserted content, under a host and
/// under nothing: the layer moved asks for its rest frame on both backends, the
/// uncached shape on wgpu; one frame serves both, and the chain ends.
fn assert_changes_settle(renderer: fn() -> Renderer, gpu: bool) {
    let mut failures = Vec::new();
    for under in [Under::Host, Under::Bare] {
        let view = View { under, ..AT_REST };
        let label = format!("{under:?}");
        // View change: everything moved by 6.2 px (7.75 device px).
        let cache = TextureCache::new();
        let mut window = settled(renderer, &cache, view);
        let moved = View { top: 10.2, ..view };
        window.build(scene(&cache, moved, None));
        let reference = fresh(renderer, SIZE, scene(&TextureCache::new(), moved, None));
        check_change(
            &format!("{label} view change"),
            gpu,
            &mut window,
            &[],
            &[true, false],
            &reference,
            &mut failures,
        );
        // Discrete resize: the centred content moves by half a pixel.
        let size = Size::new(SIZE.width + 1.0, SIZE.height + 1.0);
        window.resize(size);
        let reference = fresh(renderer, size, scene(&TextureCache::new(), moved, None));
        check_change(
            &format!("{label} resize"),
            gpu,
            &mut window,
            &[Event::Window(window::Event::Resized(size))],
            &[true, false],
            &reference,
            &mut failures,
        );
        // Inserted content inside the layer: new widget states, drawn as
        // drawn before (the layer's warm-up), nothing moved outside: no frame.
        let cache = TextureCache::new();
        let mut window = settled(renderer, &cache, view);
        let inserted = View {
            inserted: true,
            ..view
        };
        window.build(scene(&cache, inserted, None));
        let reference = fresh(renderer, SIZE, scene(&TextureCache::new(), inserted, None));
        check_change(
            &format!("{label} inserted inside"),
            gpu,
            &mut window,
            &[],
            &[false],
            &reference,
            &mut failures,
        );
        // Inserted content above the layer and the uncached shape.
        let above = View {
            top: 7.3,
            ..inserted
        };
        window.build(scene(&cache, above, None));
        let reference = fresh(renderer, SIZE, scene(&TextureCache::new(), above, None));
        check_change(
            &format!("{label} inserted above"),
            gpu,
            &mut window,
            &[],
            &[true, false],
            &reference,
            &mut failures,
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The layer's widget states made anew while everything glides (a host
/// animating the space above): once the motion ends, the window settles
/// and equals a fresh window.
fn assert_reconstruction_during_motion_settles(renderer: fn() -> Renderer) {
    let motion = Motion::new();
    let cache = TextureCache::new();
    let mut window = Window::new(renderer(), SIZE, scene(&cache, AT_REST, Some(&motion)));
    let (_, asks) = window.run(&[]);
    assert_eq!(asks.last(), Some(&false), "settles: {asks:?}");
    let target = View {
        top: 10.2,
        ..AT_REST
    };
    window.build(scene(&cache, target, Some(&motion)));
    let mut asks = Vec::new();
    let mut shot = Vec::new();
    for frame in 0..CAP * 4 {
        if frame == 3 {
            let wrapped = View {
                wrapped: true,
                ..target
            };
            window.build(scene(&cache, wrapped, Some(&motion)));
        }
        let (now, asked) = window.frame(&[]);
        shot = now;
        asks.push(asked);
        if !asked {
            break;
        }
    }
    assert_eq!(asks.last(), Some(&false), "stops asking: {asks:?}");
    let reference = fresh(
        renderer,
        SIZE,
        scene(
            &TextureCache::new(),
            View {
                wrapped: true,
                ..target
            },
            None,
        ),
    );
    let off = differing(&shot, &reference);
    println!(
        "reconstruction during motion: {} frames, {off} px off a fresh window",
        asks.len()
    );
    assert_eq!(off, 0, "{off} px off a fresh window");
}

/// A spacer whose height follows a shared step (`4 + 0.37 × step`) or, once
/// a time comes, steps up by 2.3: what moves everything below it.
struct Spacer {
    step: Rc<Cell<u32>>,
    /// The time from which it is taller (asking for a frame at it before).
    at: Option<Instant>,
}

impl Widget<(), iced::Theme, Renderer> for Spacer {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Cell<bool>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Cell::new(false))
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
        let timed = if tree.state.downcast_ref::<Cell<bool>>().get() {
            2.3
        } else {
            0.0
        };
        let height = 4.0 + 0.37 * self.step.get() as f32 + timed;
        layout::Node::new(Size::new(10.0, height))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, ()>,
        _viewport: &Rectangle,
    ) {
        let (Event::Window(window::Event::RedrawRequested(now)), Some(at)) = (event, self.at)
        else {
            return;
        };
        let taller = tree.state.downcast_ref::<Cell<bool>>();
        if taller.get() {
            return;
        }
        if *now >= at {
            taller.set(true);
            shell.invalidate_layout();
        } else {
            // A timed request, as a caret blink makes.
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

/// A widget that opens an overlay animating the shared step up to `to`,
/// one step a frame (asking for each next frame, laying the window out
/// again), from its own `RedrawRequested` updates, which iced makes apart
/// from the view's.
struct Opener {
    step: Rc<Cell<u32>>,
    to: u32,
    /// The frame that took the last step: iced may update an overlay more
    /// than once a frame.
    last: Rc<Cell<Option<Instant>>>,
}

struct Ticker {
    step: Rc<Cell<u32>>,
    to: u32,
    last: Rc<Cell<Option<Instant>>>,
}

impl iced::advanced::overlay::Overlay<(), iced::Theme, Renderer> for Ticker {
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
        shell: &mut Shell<'_, ()>,
    ) {
        let Event::Window(window::Event::RedrawRequested(now)) = event else {
            return;
        };
        if self.step.get() < self.to && self.last.replace(Some(*now)) != Some(*now) {
            self.step.set(self.step.get() + 1);
            shell.invalidate_layout();
        }
        if self.step.get() < self.to {
            shell.request_redraw();
        }
    }
}

impl Widget<(), iced::Theme, Renderer> for Opener {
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
        _tree: &'b mut Tree,
        _layout: Layout<'b>,
        _renderer: &Renderer,
        _viewport: &Rectangle,
        _translation: iced::Vector,
    ) -> Option<iced::advanced::overlay::Element<'b, (), iced::Theme, Renderer>> {
        Some(iced::advanced::overlay::Element::new(Box::new(Ticker {
            step: Rc::clone(&self.step),
            to: self.to,
            last: Rc::clone(&self.last),
        })))
    }
}

/// The scene under a host, below a [`Spacer`], with an [`Opener`] when
/// `to` is given.
fn spaced(
    cache: &TextureCache,
    step: &Rc<Cell<u32>>,
    at: Option<Instant>,
    to: Option<u32>,
) -> El<'static> {
    let layer = Layer::with_cache(cache.clone(), container(edge()).width(50.0).height(50.0));
    let mut body: Vec<El<'static>> = vec![iced_texture_cache::Element::new(Spacer {
        step: Rc::clone(step),
        at,
    })];
    if let Some(to) = to {
        body.push(iced_texture_cache::Element::new(Opener {
            step: Rc::clone(step),
            to,
            last: Rc::new(Cell::new(None)),
        }));
    }
    body.push(row![layer, space().width(7.3), edge()].into());
    Motion::new()
        .host(container(column(body)).center(Length::Fill))
        .into()
}

/// A widget that grows (1 → 3.7 tall) on the first cursor move it sees,
/// invalidating the layout and asking for nothing else.
struct Grower {
    grown: bool,
}

impl Widget<(), iced::Theme, Renderer> for Grower {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Cell<bool>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Cell::new(self.grown))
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
        let grown = tree.state.downcast_ref::<Cell<bool>>().get();
        layout::Node::new(Size::new(10.0, if grown { 3.7 } else { 1.0 }))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, ()>,
        _viewport: &Rectangle,
    ) {
        let grown = tree.state.downcast_ref::<Cell<bool>>();
        if matches!(event, Event::Mouse(mouse::Event::CursorMoved { .. })) && !grown.replace(true) {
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

/// A scene under nothing and `top` of space, centred, with a [`Grower`]
/// last (updated after every layer).
fn grown(cache: &TextureCache, top: f32, grown: bool) -> El<'static> {
    let layer = Layer::with_cache(cache.clone(), container(edge()).width(50.0).height(50.0));
    let body = column![
        space().height(top),
        row![layer, space().width(7.3), edge()],
        iced_texture_cache::Element::new(Grower { grown })
    ];
    Under::Bare.wrap(container(body).center(Length::Fill).into(), None)
}

/// A fresh window's settled shot of the spaced scene at `step`, taller or
/// not.
fn spaced_fresh(renderer: fn() -> Renderer, step: u32, taller: bool) -> Vec<u8> {
    // Past by the window's first frame (its clock starts after this).
    let at = taller.then(Instant::now);
    fresh(
        renderer,
        SIZE,
        spaced(&TextureCache::new(), &Rc::new(Cell::new(step)), at, None),
    )
}

/// Frames asked for by an overlay (an animation in it moving the
/// layout), by a timed request (due on the settling frame, moving the
/// layout then) and by a relayout with no event (a task, or a resize whose
/// event comes after the frame): each has a reason besides settling, and
/// the window settles equal to a fresh one.
fn assert_mixed_causes_settle(renderer: fn() -> Renderer, gpu: bool) {
    let mut failures = Vec::new();
    // An overlay's animation, ending on either parity of frame.
    for to in [3, 4] {
        let step = Rc::new(Cell::new(0));
        let cache = TextureCache::new();
        let mut window = Window::new(renderer(), SIZE, spaced(&cache, &step, None, None));
        let _ = window.run(&[]);
        window.build(spaced(&cache, &step, None, Some(to)));
        // A fresh window with the overlay's animation done.
        let reference = fresh(
            renderer,
            SIZE,
            spaced(
                &TextureCache::new(),
                &Rc::new(Cell::new(to)),
                None,
                Some(to),
            ),
        );
        let (shots, asks) = window.run(&[]);
        let off = differing(shots.last().expect("one frame"), &reference);
        println!("overlay animation to {to}: asks {asks:?}, {off} px off a fresh window");
        if off != 0 || asks.last() != Some(&false) {
            failures.push(format!("overlay to {to}: asks {asks:?}, {off} px off"));
        }
    }
    // A timed request due on the frame after a view change.
    {
        let step = Rc::new(Cell::new(0));
        let cache = TextureCache::new();
        let mut window = Window::new(renderer(), SIZE, spaced(&cache, &step, None, None));
        let _ = window.run(&[]);
        step.set(5);
        let at = window.now + Duration::from_millis(32);
        window.build(spaced(&cache, &step, Some(at), None));
        let reference = spaced_fresh(renderer, 5, true);
        check_change(
            "timed request",
            gpu,
            &mut window,
            &[],
            &[true, true, false],
            &reference,
            &mut failures,
        );
    }
    // A layout invalidated by an event between frames, by a widget updated
    // after every layer, on the frame after a view change: the moved
    // widgets ask again, and the window settles.
    {
        let cache = TextureCache::new();
        let mut window = Window::new(renderer(), SIZE, grown(&cache, 4.0, false));
        let _ = window.run(&[]);
        window.build(grown(&cache, 10.2, false));
        let (_, asked) = window.frame(&[]);
        let reference = fresh(renderer, SIZE, grown(&TextureCache::new(), 10.2, true));
        let moved = Event::Mouse(mouse::Event::CursorMoved {
            position: iced::Point::ORIGIN,
        });
        let mut asks = vec![asked];
        let (shots, more) = window.run(&[moved]);
        asks.extend(more);
        let off = differing(shots.last().expect("one frame"), &reference);
        println!(
            "layout by an event after every layer: asks {asks:?}, {off} px off a fresh window"
        );
        if asks != [true, true, false] || off != 0 {
            failures.push(format!("event layout: asks {asks:?}, {off} px off"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn mixed_causes_settle() {
    let _serial = serial();
    assert_mixed_causes_settle(headless_tiny_skia, false);
}

#[test]
fn changes_settle() {
    let _serial = serial();
    assert_changes_settle(headless_tiny_skia, false);
}

#[test]
fn reconstruction_during_motion_settles() {
    let _serial = serial();
    assert_reconstruction_during_motion_settles(headless_tiny_skia);
}

/// A filtered layer and a pane of named glass over a source: after a change
/// has settled, frames drawn again (an expose, another widget's redraw) run
/// no layer filter and no backdrop filter, and record nothing. Exact
/// counts: every counter must stay where it was.
fn assert_a_settled_frame_reruns_nothing(renderer: fn() -> Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length as CssLength;
    use iced_texture_cache::testing::{
        canonical_gpu_backdrop_filter_runs, canonical_software_backdrop_filter_runs, filter_runs,
        surface_evidence_walks,
    };

    let blurred = TextureCache::new();
    let source = TextureCache::new();
    let view = |top: f32| -> El<'static> {
        let stripes = row((0..6).map(|i| {
            shape()
                .width(8.0)
                .height(60.0)
                .fill(if i % 2 == 0 {
                    Color::from_rgb(0.9, 0.2, 0.1)
                } else {
                    Color::from_rgb(0.1, 0.3, 0.8)
                })
                .into()
        }));
        let filtered = Layer::with_cache(blurred.clone(), container(edge()).padding(6.0))
            .filter(FilterList::new([Filter::Blur(CssLength::px(2.0))]));
        // A group: a layer with a member layer, composited at half opacity
        // through one surface.
        let grouped = iced_texture_cache::layer(iced_texture_cache::stack![
            container(edge()).padding(2.0),
            iced_texture_cache::layer(
                shape()
                    .width(6.0)
                    .height(6.0)
                    .fill(Color::from_rgb(0.2, 0.7, 0.3))
            ),
        ])
        .opacity(0.5);
        let glass = iced_texture_cache::stack![
            Layer::with_cache(source.clone(), stripes),
            iced_texture_cache::frosted(source.clone())
                .radius(3.0)
                .border_radius(6.0)
                .width(30.0)
                .height(30.0),
        ];
        Under::Host.wrap(
            column![
                space().height(top),
                row![filtered, space().width(5.3), glass, grouped]
            ]
            .into(),
            None,
        )
    };
    let runs = || {
        filter_runs()
            + canonical_software_backdrop_filter_runs()
            + canonical_gpu_backdrop_filter_runs()
    };
    let mut window = Window::new(renderer(), SIZE, view(4.0));
    let (_, asks) = window.run(&[]);
    assert_eq!(asks.last(), Some(&false), "settles: {asks:?}");
    window.build(view(10.2));
    let (_, asks) = window.run(&[]);
    assert_eq!(asks.last(), Some(&false), "the change settles: {asks:?}");
    // Named glass publishes its source at a frame boundary: one frame more
    // lets it be read before the counters are taken.
    let _ = window.frame(&[]);

    let walks = surface_evidence_walks();
    let (before, records) = (runs(), (blurred.record_count(), source.record_count()));
    for _ in 0..3 {
        let (_, asked) = window.frame(&[]);
        assert!(!asked, "a settled frame asks for no other");
    }
    assert_eq!(runs() - before, 0, "filter runs on settled frames");
    // Exact: nothing in the scene changed, so the scene epoch held still and
    // no group surface walked its subtree (SCENE-6).
    assert_eq!(
        surface_evidence_walks() - walks,
        0,
        "group surfaces walked their evidence on settled frames"
    );
    assert_eq!(
        (blurred.record_count(), source.record_count()),
        records,
        "records on settled frames"
    );
}

#[test]
fn a_settled_frame_reruns_nothing() {
    let _serial = serial();
    assert_a_settled_frame_reruns_nothing(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced::advanced::renderer::Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn changes_settle() {
        let _serial = serial();
        assert_changes_settle(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn mixed_causes_settle() {
        let _serial = serial();
        assert_mixed_causes_settle(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reconstruction_during_motion_settles() {
        let _serial = serial();
        assert_reconstruction_during_motion_settles(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_settled_frame_reruns_nothing() {
        let _serial = serial();
        assert_a_settled_frame_reruns_nothing(headless_wgpu);
    }
}

/// A member's texture invalidated by the application, nothing else in the
/// scene changed, records its group's surface again: the scene epoch moves
/// with a texture's generation, not only with the nodes (SCENE-6).
fn assert_an_invalidated_member_rebuilds_its_group(renderer: fn() -> Renderer) {
    use iced_texture_cache::testing::group_surface_records;

    let member = TextureCache::new();
    let view = || -> El<'static> {
        Under::Host.wrap(
            iced_texture_cache::layer(iced_texture_cache::stack![
                container(edge()).padding(2.0),
                Layer::with_cache(
                    member.clone(),
                    shape()
                        .width(6.0)
                        .height(6.0)
                        .fill(Color::from_rgb(0.2, 0.7, 0.3)),
                ),
            ])
            .opacity(0.5)
            .into(),
            None,
        )
    };
    let mut window = Window::new(renderer(), SIZE, view());
    let (_, asks) = window.run(&[]);
    assert_eq!(asks.last(), Some(&false), "settles: {asks:?}");
    let _ = window.frame(&[]);
    let records = group_surface_records();
    member.invalidate();
    let _ = window.frame(&[]);
    // Exact: one group, recorded once more.
    assert_eq!(
        group_surface_records() - records,
        1,
        "the group surface follows its member's invalidation"
    );
}

#[test]
fn an_invalidated_member_rebuilds_its_group() {
    let _serial = serial();
    assert_an_invalidated_member_rebuilds_its_group(headless_tiny_skia);
}

/// The tests of this file one at a time: the scene epoch is process-wide,
/// so another test's scene changing in parallel would move it under
/// `a_settled_frame_reruns_nothing`'s count of evidence walks.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
