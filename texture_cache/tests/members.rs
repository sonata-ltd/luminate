//! A tiled group accounts for each member's change on its own before it
//! combines them: a member whose change no one was told of re-records its
//! whole footprint, even in a frame in which another member reports a
//! small region — and the picture, cached group tiles included, is the one
//! a full redraw gives.
//!
//! Tiles are forced and counted on the test's thread only (see `testing`),
//! so the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;

use std::cell::RefCell;
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::{Color, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{exact_sampling, force_tiles, headless_tiny_skia};
use iced_texture_cache::{Renderer, TextureCache, cached};
use iced_texture_cache::{container, scrollable};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

const WINDOW: Size = Size::new(1600.0, 1200.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

thread_local! {
    /// A cache the trigger invalidates during its `update`, after the layer
    /// holding it has propagated this frame: a change nobody is told of.
    static UNTOLD: RefCell<Option<TextureCache>> = const { RefCell::new(None) };
}

/// One colour over its bounds, with a 20 px patch at (10, 10) in another.
#[derive(Debug, Clone, Copy)]
struct Fill(Color, Color);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Fill {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), self.0);
        frame.fill_rectangle(PATCH.position(), PATCH.size(), self.1);
        vec![frame.into_geometry()]
    }
}

/// Where `y` changes, in its own box.
const PATCH: Rectangle = Rectangle {
    x: 10.0,
    y: 10.0,
    width: 20.0,
    height: 20.0,
};

/// Nothing to see; in `update`, invalidates [`UNTOLD`]'s cache, if any.
#[derive(Debug, Clone, Copy)]
struct Trigger;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Trigger {
    type State = ();

    fn update(
        &self,
        _state: &mut (),
        _event: &Event,
        _bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Option<canvas::Action<Message>> {
        UNTOLD.with(|untold| {
            if let Some(cache) = untold.borrow_mut().take() {
                cache.invalidate();
            }
        });
        None
    }

    fn draw(
        &self,
        _state: &(),
        _renderer: &Renderer,
        _theme: &iced::Theme,
        _bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        Vec::new()
    }
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    container(content)
        .padding(Padding::default().left(x).top(y))
        .into()
}

/// The group's texture and its two members'.
#[derive(Debug, Clone)]
struct Caches {
    group: TextureCache,
    x: TextureCache,
    y: TextureCache,
}

impl Caches {
    fn new() -> Self {
        Self {
            group: TextureCache::new(),
            x: TextureCache::new(),
            y: TextureCache::new(),
        }
    }
}

const X_AT: Point = Point::new(100.0, 100.0);
const Y_AT: Point = Point::new(1200.0, 900.0);

/// A group at half opacity, 3 000 px square (in tiles), with two members
/// far apart: `x` near its corner, `y` in another surface tile. The
/// trigger runs after both in `update`.
fn scene(caches: &Caches, colours: (Color, Color)) -> El<'static> {
    let (x, y) = (&caches.x, &caches.y);
    let group = cached(
        caches.group.clone(),
        stack![
            container(space())
                .width(3000.0)
                .height(3000.0)
                .style(|_| container::Style::default().background(Color::WHITE)),
            // iced's `Stack` updates its children last to first: the
            // trigger, before both members, runs after them.
            canvas(Trigger).width(1.0).height(1.0),
            at(
                cached(
                    x.clone(),
                    canvas(Fill(colours.0, colours.0))
                        .width(200.0)
                        .height(200.0)
                ),
                X_AT.x,
                X_AT.y
            ),
            at(
                cached(
                    y.clone(),
                    canvas(Fill(RED, colours.1)).width(200.0).height(200.0)
                ),
                Y_AT.x,
                Y_AT.y
            ),
        ],
    )
    .opacity(0.5);
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    scrollable(group)
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .width(WINDOW.width)
        .height(WINDOW.height)
        .into()
}

struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, WINDOW, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }
}

fn worst(a: &[u8], b: &[u8]) -> (u8, usize) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let pixels = a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count();
    (worst, pixels)
}

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const GREEN: Color = Color::from_rgb(0.0, 0.7, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);

/// The mixed case: in one frame `x` changes with nobody told (invalidated
/// after it propagated) while `y` reports a small region. The frame shows
/// both changes, and so does the next, each equal to a full redraw.
fn assert_an_untold_change_is_accounted_beside_a_told_region(renderer: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let caches = Caches::new();
    let (x, y) = (caches.x.clone(), caches.y.clone());
    let mut window = Window::new(renderer());
    for _ in 0..3 {
        let _ = window.frame(scene(&caches, (RED, RED)));
    }
    // x: changed, invalidated only after it propagated; y: a small region.
    UNTOLD.with(|untold| *untold.borrow_mut() = Some(x.clone()));
    y.invalidate_region(PATCH + Vector::new(Y_AT.x, Y_AT.y));
    let frames: Vec<Vec<u8>> = (0..3)
        .map(|_| window.frame(scene(&caches, (GREEN, BLUE))))
        .collect();
    let full = {
        let mut window = Window::new(renderer());
        let caches = Caches::new();
        for _ in 0..3 {
            let _ = window.frame(scene(&caches, (GREEN, BLUE)));
        }
        window.frame(scene(&caches, (GREEN, BLUE)))
    };
    force_tiles(false);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(
            worst(frame, &full),
            (0, 0),
            "frame {index} after the change"
        );
    }
}

/// A member overflowing its parent shows outside the parent's bounds
/// (overflow visible), whichever pass drew the parent last: its first
/// frames (a texture record), and after the parent is invalidated and
/// recorded again while the member re-records too (a reach).
fn assert_overflow_is_visible(renderer: fn() -> Renderer) {
    exact_sampling(true);
    let (parent, member) = (TextureCache::new(), TextureCache::new());
    let scene = |colour: Color| -> El<'static> {
        at(
            cached(
                parent.clone(),
                stack![
                    container(space())
                        .width(100.0)
                        .height(100.0)
                        .style(|_| container::Style::default().background(Color::WHITE)),
                    cached(
                        member.clone(),
                        canvas(Fill(colour, colour)).width(60.0).height(60.0)
                    )
                    .translate(Vector::new(80.0, 80.0)),
                ],
            ),
            50.0,
            50.0,
        )
    };
    let mut window = Window::new(renderer());
    let shown = |shot: &[u8]| {
        // (170, 170): inside the member's 130..190, outside the parent's
        // 50..150.
        let at = (170 * WINDOW.width as usize + 170) * 4;
        shot[at..at + 3].to_vec()
    };
    let _ = window.frame(scene(GREEN));
    let first = window.frame(scene(GREEN));
    parent.invalidate();
    member.invalidate();
    let again = window.frame(scene(BLUE));
    let settled = window.frame(scene(BLUE));
    let green = |p: Vec<u8>| p[1] > 150 && p[0] < 30 && p[2] < 30;
    let blue = |p: Vec<u8>| p[2] > 200 && p[0] < 30 && p[1] < 30;
    assert!(
        green(shown(&first)),
        "the first frames: {:?}",
        shown(&first)
    );
    assert!(
        blue(shown(&again)),
        "after both record again: {:?}",
        shown(&again)
    );
    assert!(blue(shown(&settled)), "settled: {:?}", shown(&settled));
}

#[test]
fn overflow_is_visible() {
    assert_overflow_is_visible(headless_tiny_skia);
}

#[test]
fn an_untold_change_is_accounted_beside_a_told_region() {
    assert_an_untold_change_is_accounted_beside_a_told_region(headless_tiny_skia);
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 128, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn overflow_is_visible() {
        assert_overflow_is_visible(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_untold_change_is_accounted_beside_a_told_region() {
        assert_an_untold_change_is_accounted_beside_a_told_region(headless_wgpu);
    }
}
