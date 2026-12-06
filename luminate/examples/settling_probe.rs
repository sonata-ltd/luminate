//! D35: settling in iced's real run loop (`iced_winit`), through
//! `iced_luminate::daemon`, with two windows and a probe counting each
//! window's frames.
//!
//! Once a second a tick (a subscription message, which iced answers by
//! redrawing every window) runs one step of a script: move window A's
//! content, move B's, close A, open C, move C. A moved window draws the
//! tick's frame and one settling frame; a window with nothing moved draws
//! the tick's frame only; then every window stops until the next tick.
//! The probe exits with an error when a tick took a window more frames
//! than that, or a window still drew frames late in a tick.
//!
//! Run it under a display, e.g. `xvfb-run -a cargo run -p iced_luminate
//! --example settling_probe`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Duration;

use iced_luminate::Renderer;
use iced_luminate::animate::widget::shape;
use iced_luminate::iced::advanced::layout::{self, Layout};
use iced_luminate::iced::advanced::renderer;
use iced_luminate::iced::advanced::widget::{Tree, Widget};
use iced_luminate::iced::advanced::{Clipboard, Shell};
use iced_luminate::iced::time::Instant;
use iced_luminate::iced::widget::{column, container, row, space};
use iced_luminate::iced::{
    self, Color, Element, Event, Length, Rectangle, Size, Subscription, Task, mouse, window,
};
use iced_luminate::texture::{TextureCache, layer};

thread_local! {
    /// Every frame drawn: its window and instant.
    static FRAMES: RefCell<Vec<(window::Id, Instant)>> = const { RefCell::new(Vec::new()) };
}

/// The steps, one a tick; the last ends the probe.
const STEPS: usize = 8;

#[derive(Debug, Clone, Copy)]
enum Message {
    Opened(window::Id),
    Tick,
}

struct Probe {
    tops: BTreeMap<window::Id, f32>,
    caches: BTreeMap<window::Id, TextureCache>,
    names: BTreeMap<window::Id, char>,
    /// The windows by name.
    by_name: BTreeMap<char, window::Id>,
    /// Each tick's instant and step.
    ticks: Vec<Instant>,
    next_name: char,
}

fn open() -> Task<Message> {
    let (_, opened) = window::open(window::Settings {
        size: Size::new(200.0, 140.0),
        ..window::Settings::default()
    });
    opened.map(Message::Opened)
}

impl Probe {
    fn new() -> (Self, Task<Message>) {
        let probe = Self {
            tops: BTreeMap::new(),
            caches: BTreeMap::new(),
            names: BTreeMap::new(),
            by_name: BTreeMap::new(),
            ticks: Vec::new(),
            next_name: 'A',
        };
        (probe, Task::batch([open(), open()]))
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Opened(id) => {
                let name = self.next_name;
                self.next_name = char::from(self.next_name as u8 + 1);
                let _ = self.tops.insert(id, 4.0);
                let _ = self.caches.insert(id, TextureCache::new());
                let _ = self.names.insert(id, name);
                let _ = self.by_name.insert(name, id);
                Task::none()
            }
            Message::Tick => {
                self.ticks.push(Instant::now());
                let step = self.ticks.len();
                let [a, b, c] = ['A', 'B', 'C'].map(|name| self.by_name.get(&name).copied());
                match step {
                    2 => self.nudge(a),
                    4 => self.nudge(b),
                    5 => {
                        if let Some(a) = a {
                            return window::close(a);
                        }
                    }
                    6 => return open(),
                    7 => self.nudge(c),
                    STEPS => {
                        self.report();
                        return iced::exit();
                    }
                    _ => {}
                }
                Task::none()
            }
        }
    }

    fn nudge(&mut self, window: Option<window::Id>) {
        if let Some(top) = window.and_then(|window| self.tops.get_mut(&window)) {
            *top += 6.2;
        }
    }

    fn view(&self, id: window::Id) -> Element<'_, Message, iced::Theme, Renderer> {
        let top = self.tops.get(&id).copied().unwrap_or(4.0);
        let cache = self.caches.get(&id).cloned().unwrap_or_default();
        let edge = || {
            shape()
                .width(30.0)
                .height(20.0)
                .fill(Color::from_rgb(0.9, 0.1, 0.1))
                .border_width(1.0)
                .border_color(Color::BLACK)
        };
        let layer = layer(container(edge()).width(50.0).height(50.0)).cache(cache);
        container(column![
            space().height(top),
            row![layer, space().width(7.3), edge()],
            Element::new(Counter { window: id }),
        ])
        .center(Length::Fill)
        .into()
    }

    /// Frames per window per tick, checked.
    fn report(&self) {
        let frames = FRAMES.with(|frames| frames.borrow().clone());
        let mut failures = Vec::new();
        for (tick, start) in self.ticks.iter().enumerate() {
            let end = self.ticks.get(tick + 1).copied();
            let mut line = format!("tick {}:", tick + 1);
            for (id, name) in &self.names {
                let drawn: Vec<Duration> = frames
                    .iter()
                    .filter(|(window, at)| {
                        window == id && at >= start && end.is_none_or(|end| *at < end)
                    })
                    .map(|(_, at)| *at - *start)
                    .collect();
                let _ = write!(line, " {name} {} frames", drawn.len());
                if let Some(last) = drawn.last() {
                    let _ = write!(line, " (last after {} ms)", last.as_millis());
                    if *last > Duration::from_millis(500) {
                        failures.push(format!(
                            "tick {}: {name} still drawing after {last:?}",
                            tick + 1
                        ));
                    }
                }
                // The tick's own frame, and a settling frame for the
                // window it moved (ticks 1 to 4 and 7; the others open
                // and close windows, with frames of their own).
                let moved = [(2, 'A'), (4, 'B'), (7, 'C')].contains(&(tick + 1, *name));
                // A closed at tick 5, C opened at tick 6.
                let alive = match name {
                    'A' => tick + 1 < 5,
                    'C' => tick + 1 >= 6,
                    _ => true,
                };
                if [1, 2, 3, 4, 7].contains(&(tick + 1)) && alive {
                    let want = if moved { 2 } else { 1 };
                    if drawn.len() != want {
                        failures.push(format!(
                            "tick {}: {name} drew {} frames, want {want}",
                            tick + 1,
                            drawn.len()
                        ));
                    }
                }
            }
            println!("{line}");
        }
        if failures.is_empty() {
            println!("settling probe: ok");
        } else {
            eprintln!("settling probe: FAILED {failures:#?}");
            std::process::exit(1);
        }
    }
}

/// Counts its window's frames (`FRAMES`): one per `RedrawRequested`
/// instant.
struct Counter {
    window: window::Id,
}

impl Widget<Message, iced::Theme, Renderer> for Counter {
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
        _shell: &mut Shell<'_, Message>,
        _viewport: &Rectangle,
    ) {
        if let Event::Window(window::Event::RedrawRequested(now)) = event {
            FRAMES.with(|frames| {
                let mut frames = frames.borrow_mut();
                if !frames.contains(&(self.window, *now)) {
                    frames.push((self.window, *now));
                }
            });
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

fn main() -> iced::Result {
    // `RUST_LOG=info` shows the backend and adapter.
    env_logger::init();
    iced_luminate::daemon(Probe::new, Probe::update, Probe::view)
        .subscription(|_: &Probe| -> Subscription<Message> {
            iced::time::every(Duration::from_secs(1)).map(|_| Message::Tick)
        })
        .run()
}
