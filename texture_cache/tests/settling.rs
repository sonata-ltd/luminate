//! D32: settling frames. A frame that draws something soft-edged as moving
//! — `iced_animate`'s `Shape` after its box moved, a layer whose content
//! drew soft-edged quads on wgpu, a layer composited in motion — asks for
//! the frame after, which draws it at rest; the window's root (a host, or
//! `settle::root`) asks for at most one such frame per frame, and never in
//! a frame only settling asked for (`iced_animate::settle`). The same
//! through `iced_luminate`'s entry points, with no host and no root of the
//! application's own: `luminate/tests/settling_entry.rs`.
//!
//! Each case drives a window as iced's runtime does — the interface kept
//! across frames, built anew only when the view changes, a frame drawn only
//! while the last one asked — at scale 1.25, where a moved edge lands off
//! the device grid. Checked: the frames a change takes (the settling frame
//! coalesced and the chain ending), that the window then equals a fresh
//! window drawing the same view, and on wgpu that the settling frame
//! changes the pixels (it completes the settling).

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
use iced_animate::{Motion, curves::QUICK, key, settle};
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

/// What a view is under: the window's settling root (`settle`), or nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Under {
    /// An `iced_animate` host, a root at the top of the view.
    Host,
    /// `iced_animate::settle::root`, as `iced_luminate`'s entry points put
    /// it around every view.
    Root,
    /// Nothing: no settling frames.
    Bare,
}

impl Under {
    fn wrap(self, root: El<'static>, motion: Option<&Motion>) -> El<'static> {
        match (self, motion) {
            (Self::Host, Some(motion)) => motion.host(root).into(),
            (Self::Host, None) => Motion::new().host(root).into(),
            (Self::Root, Some(motion)) => settle::root(None, motion.host(root)).into(),
            (Self::Root, None) => settle::root(None, root).into(),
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
/// a root: the layer moved asks for its rest frame on both backends, the
/// uncached shape on wgpu; one frame serves both, and the chain ends.
fn assert_changes_settle(renderer: fn() -> Renderer, gpu: bool) {
    let mut failures = Vec::new();
    let unserved = settle::unserved_asks();
    for under in [Under::Host, Under::Root] {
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
        // drawn before (D30's warm-up), nothing moved outside: no frame.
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
    // D38: under a host or a root, every ask found its root.
    let unserved = settle::unserved_asks() - unserved;
    if unserved != 0 {
        failures.push(format!("{unserved} asks found no root"));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// D35, D38: a window under no root draws no settling frame (its asks go
/// nowhere), and its asks are diagnosed (counted, warned about once).
fn assert_a_bare_window_asks_nothing(renderer: fn() -> Renderer) {
    let view = View {
        under: Under::Bare,
        ..AT_REST
    };
    let unserved = settle::unserved_asks();
    let cache = TextureCache::new();
    let mut window = Window::new(renderer(), SIZE, scene(&cache, view, None));
    let (_, first) = window.run(&[]);
    window.build(scene(&cache, View { top: 10.2, ..view }, None));
    let (_, moved) = window.run(&[]);
    let unserved = settle::unserved_asks() - unserved;
    println!("bare: asks {first:?}, after a view change {moved:?}, {unserved} asks unserved");
    assert_eq!((first, moved), (vec![false], vec![false]));
    assert!(unserved > 0, "the missing root is diagnosed");
}

/// D41: two roots of one window side by side (each over half the view)
/// are diagnosed; each serves only its own half, and the window stops.
fn assert_roots_side_by_side_are_diagnosed(renderer: fn() -> Renderer) {
    let id = window::Id::unique();
    let halves = |cache: &TextureCache, top: f32| -> El<'static> {
        let half = |cache: &TextureCache| {
            let layer =
                Layer::with_cache(cache.clone(), container(edge()).width(50.0).height(50.0));
            settle::root(id, column![space().height(top), layer])
        };
        container(row![
            half(cache),
            space().width(7.3),
            half(&TextureCache::new())
        ])
        .center(Length::Fill)
        .into()
    };
    let duplicates = settle::duplicate_roots();
    let cache = TextureCache::new();
    let mut window = Window::new(renderer(), SIZE, halves(&cache, 4.0));
    let (_, first) = window.run(&[]);
    window.build(halves(&cache, 10.2));
    let (_, moved) = window.run(&[]);
    let duplicates = settle::duplicate_roots() - duplicates;
    println!("side by side: asks {first:?}, after a move {moved:?}, {duplicates} diagnosed");
    assert!(duplicates > 0, "diagnosed");
    assert!(
        moved.len() <= 2 && moved.last() == Some(&false),
        "{moved:?}"
    );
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

/// A widget whose height cycles with `period` on every frame, asking for
/// no frame itself: the layout of everything below cycles too.
struct Cycler {
    period: usize,
}

impl Widget<(), iced::Theme, Renderer> for Cycler {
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
        shell: &mut Shell<'_, ()>,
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

fn cycling(cache: &TextureCache, period: usize, under: Under) -> El<'static> {
    let layer = Layer::with_cache(cache.clone(), container(edge()).width(50.0).height(50.0));
    let body = column![
        iced_texture_cache::Element::new(Cycler { period }),
        row![layer, space().width(7.3), edge()]
    ];
    under.wrap(body.into(), None)
}

/// Termination: with a layout that cycles (periods 2 and 3) on every
/// frame, whatever it asks, a window stops after at most one settling
/// frame; a real change (a view built anew) asks again, and stops again.
fn assert_settling_terminates(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for under in [Under::Host, Under::Root] {
        for period in [2, 3] {
            let cache = TextureCache::new();
            let mut window = Window::new(renderer(), SIZE, cycling(&cache, period, under));
            let (_, first) = window.run(&[]);
            window.build(cycling(&cache, period, under));
            let (_, again) = window.run(&[]);
            println!("cycle of {period} ({under:?}): asks {first:?}, after a change {again:?}");
            for (when, asks) in [("first", &first), ("after a change", &again)] {
                if asks.len() > 2 || asks.last() != Some(&false) {
                    failures.push(format!("period {period}, {under:?}, {when}: {asks:?}"));
                }
            }
            if again.first() != Some(&true) {
                failures.push(format!(
                    "period {period}, {under:?}: a real change asked for no frame: {again:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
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
/// again), from its own `RedrawRequested` updates — which iced makes apart
/// from the root's.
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

/// A scene under a root and `top` of space, centred, with a [`Grower`]
/// last (updated after every layer).
fn grown(cache: &TextureCache, top: f32, grown: bool) -> El<'static> {
    let layer = Layer::with_cache(cache.clone(), container(edge()).width(50.0).height(50.0));
    let body = column![
        space().height(top),
        row![layer, space().width(7.3), edge()],
        iced_texture_cache::Element::new(Grower { grown })
    ];
    Under::Root.wrap(container(body).center(Length::Fill).into(), None)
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

/// D34: frames asked for by an overlay (an animation in it moving the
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
    // after every layer, on the frame after a view change: the root sees
    // the event. (A resize or a relayout task builds the interface anew in
    // iced 0.14, which the root sees as `diff`.)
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
    assert_mixed_causes_settle(headless_tiny_skia, false);
}

#[test]
fn changes_settle() {
    assert_changes_settle(headless_tiny_skia, false);
}

#[test]
fn reconstruction_during_motion_settles() {
    assert_reconstruction_during_motion_settles(headless_tiny_skia);
}

#[test]
fn settling_terminates() {
    assert_settling_terminates(headless_tiny_skia);
}

#[test]
fn a_bare_window_asks_nothing() {
    assert_a_bare_window_asks_nothing(headless_tiny_skia);
}

#[test]
fn roots_side_by_side_are_diagnosed() {
    assert_roots_side_by_side_are_diagnosed(headless_tiny_skia);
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
        assert_changes_settle(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn mixed_causes_settle() {
        assert_mixed_causes_settle(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reconstruction_during_motion_settles() {
        assert_reconstruction_during_motion_settles(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn settling_terminates() {
        assert_settling_terminates(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_bare_window_asks_nothing() {
        assert_a_bare_window_asks_nothing(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn roots_side_by_side_are_diagnosed() {
        assert_roots_side_by_side_are_diagnosed(headless_wgpu);
    }
}
