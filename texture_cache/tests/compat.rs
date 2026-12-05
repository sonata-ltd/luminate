//! Luminate's containers against iced's, on the same inputs: a custom theme
//! implementing iced's catalogs styles both without adapters, and
//! luminate's scrollable scrolls, anchors, lays out its scrollbars, reports
//! its viewport and answers iced's scroll operations on both backends.
//! Relative offsets on axes where the content fits are defined as zero.
#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::renderer::{self, Headless};
use iced::advanced::widget::operation::scrollable as op;
use iced::advanced::widget::{Id, Operation};
use iced::advanced::{Renderer as _, clipboard};
use iced::time::Instant;
use iced::widget::{button, container, scrollable, space};
use iced::{Background, Color, Element, Event, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::Renderer;
use iced_texture_cache::testing::headless_tiny_skia;

const SIZE: Size = Size::new(120.0, 100.0);

fn headless_wgpu() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

/// Draws frames of an element, with events, operations and the messages it
/// produced.
struct Window<Theme> {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    theme: Theme,
}

impl<Theme> Window<Theme> {
    fn new(renderer: Renderer, theme: Theme) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            theme,
        }
    }

    fn frame<Message>(
        &mut self,
        root: Element<'_, Message, Theme, Renderer>,
        events: &[Event],
        operation: Option<&mut dyn Operation>,
    ) -> (Vec<u8>, Vec<Message>) {
        self.now += Duration::from_millis(16);
        let cursor = mouse::Cursor::Available(Point::new(40.0, 40.0));
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui = UserInterface::build(root, SIZE, cache, &mut self.renderer);
        if let Some(operation) = operation {
            ui.operate(&self.renderer, operation);
        }
        let mut all = events.to_vec();
        all.push(Event::Window(window::Event::RedrawRequested(self.now)));
        let mut messages = Vec::new();
        let _ = ui.update(
            &all,
            cursor,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        self.renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            &mut self.renderer,
            &self.theme,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            cursor,
        );
        self.cache = Some(ui.into_cache());
        let shot = self.renderer.screenshot(
            Size::new(SIZE.width as u32, SIZE.height as u32),
            1.0,
            Color::WHITE,
        );
        (shot, messages)
    }
}

// --- A custom theme implementing iced's catalogs --------------------------

/// A theme that is not iced's: it implements iced's catalogs, nothing else.
#[derive(Debug, Clone, Copy, Default)]
struct Plain;

impl container::Catalog for Plain {
    type Class<'a> = container::StyleFn<'a, Self>;

    fn default<'a>() -> Self::Class<'a> {
        Box::new(|_| container::Style::default().background(Color::from_rgb(0.2, 0.6, 0.3)))
    }

    fn style(&self, class: &Self::Class<'_>) -> container::Style {
        class(self)
    }
}

impl button::Catalog for Plain {
    type Class<'a> = button::StyleFn<'a, Self>;

    fn default<'a>() -> Self::Class<'a> {
        Box::new(|_, status| button::Style {
            background: Some(Background::Color(match status {
                button::Status::Hovered => Color::from_rgb(0.9, 0.3, 0.2),
                _ => Color::from_rgb(0.2, 0.3, 0.9),
            })),
            ..button::Style::default()
        })
    }

    fn style(&self, class: &Self::Class<'_>, status: button::Status) -> button::Style {
        class(self, status)
    }
}

impl scrollable::Catalog for Plain {
    type Class<'a> = scrollable::StyleFn<'a, Self>;

    fn default<'a>() -> Self::Class<'a> {
        Box::new(|_, _| {
            let rail = scrollable::Rail {
                background: Some(Background::Color(Color::from_rgb(0.8, 0.8, 0.8))),
                border: iced::Border::default(),
                scroller: scrollable::Scroller {
                    background: Background::Color(Color::from_rgb(0.1, 0.1, 0.1)),
                    border: iced::Border::default(),
                },
            };
            scrollable::Style {
                container: container::Style::default(),
                vertical_rail: rail,
                horizontal_rail: rail,
                gap: None,
                auto_scroll: scrollable::AutoScroll {
                    background: Background::Color(Color::WHITE),
                    border: iced::Border::default(),
                    shadow: iced::Shadow::default(),
                    icon: Color::BLACK,
                },
            }
        })
    }

    fn style(&self, class: &Self::Class<'_>, status: scrollable::Status) -> scrollable::Style {
        class(self, status)
    }
}

fn assert_a_custom_theme_styles_both(renderer: fn() -> Renderer) {
    type El<'a> = Element<'a, (), Plain, Renderer>;
    let stock = || -> El<'static> {
        scrollable(iced::widget::column![
            container(space().width(80).height(40)).padding(5),
            button(space().width(60).height(30)).on_press(()),
            space().height(200),
        ])
        .into()
    };
    let own = || -> El<'static> {
        iced_texture_cache::scrollable(iced_texture_cache::column![
            iced_texture_cache::container(space().width(80).height(40)).padding(5),
            iced_texture_cache::button(space().width(60).height(30)).on_press(()),
            space().height(200),
        ])
        .into()
    };
    let mut a = Window::new(renderer(), Plain);
    let mut b = Window::new(renderer(), Plain);
    for frame in 0..2 {
        let (x, _) = a.frame(stock(), &[], None);
        let (y, _) = b.frame(own(), &[], None);
        assert!(
            x == y,
            "a custom theme, frame {frame}: iced's and luminate's differ"
        );
    }
}

// --- The scrollable against iced's ----------------------------------------

/// What a viewport says, from either type.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Seen {
    absolute: (f32, f32),
    reversed: (f32, f32),
    relative: (f32, f32),
    bounds: Rectangle,
    content: Rectangle,
}

fn seen_iced(v: scrollable::Viewport) -> Seen {
    let (a, r, rel) = (
        v.absolute_offset(),
        v.absolute_offset_reversed(),
        v.relative_offset(),
    );
    // Luminate defines the relative offset on a fitting axis as zero.
    let relative = |offset, content, viewport| if content <= viewport { 0.0 } else { offset };
    Seen {
        absolute: (a.x, a.y),
        reversed: (r.x, r.y),
        relative: (
            relative(rel.x, v.content_bounds().width, v.bounds().width),
            relative(rel.y, v.content_bounds().height, v.bounds().height),
        ),
        bounds: v.bounds(),
        content: v.content_bounds(),
    }
}

fn seen_own(v: iced_texture_cache::scrollable::Viewport) -> Seen {
    let (a, r, rel) = (
        v.absolute_offset(),
        v.absolute_offset_reversed(),
        v.relative_offset(),
    );
    Seen {
        absolute: (a.x, a.y),
        reversed: (r.x, r.y),
        relative: (rel.x, rel.y),
        bounds: v.bounds(),
        content: v.content_bounds(),
    }
}

/// Striped content, 600 × 600: any offset shows.
fn stripes<'a>() -> Element<'a, Seen, iced::Theme, Renderer> {
    iced::widget::column((0..20).map(|i| {
        iced::widget::row((0..20).map(|j| {
            let colour = if (i + j) % 2 == 0 {
                Color::from_rgb(0.9, 0.2, 0.2)
            } else {
                Color::from_rgb(0.2, 0.2, 0.9)
            };
            container(space().width(30).height(30))
                .style(move |_| container::Style::default().background(colour))
                .into()
        }))
        .into()
    }))
    .into()
}

/// One configuration: the axis, the scrollbar settings and anchoring, built
/// for both widgets the same way.
#[derive(Debug, Clone, Copy)]
struct Case {
    name: &'static str,
    axis: u8,
    width: f32,
    margin: f32,
    scroller: f32,
    spacing: Option<f32>,
    end: bool,
}

fn iced_bar(case: Case) -> scrollable::Scrollbar {
    let bar = scrollable::Scrollbar::new()
        .width(case.width)
        .margin(case.margin)
        .scroller_width(case.scroller)
        .anchor(if case.end {
            scrollable::Anchor::End
        } else {
            scrollable::Anchor::Start
        });
    match case.spacing {
        Some(spacing) => bar.spacing(spacing),
        None => bar,
    }
}

fn own_bar(case: Case) -> iced_texture_cache::scrollable::Scrollbar {
    use iced_texture_cache::scrollable::{Anchor, Scrollbar};
    let bar = Scrollbar::new()
        .with_width(case.width)
        .with_margin(case.margin)
        .with_scroller_width(case.scroller)
        .with_anchor(if case.end { Anchor::End } else { Anchor::Start });
    match case.spacing {
        Some(spacing) => bar.with_spacing(spacing),
        None => bar,
    }
}

fn iced_scrollable(case: Case) -> Element<'static, Seen, iced::Theme, Renderer> {
    use scrollable::Direction;
    let bar = iced_bar(case);
    let direction = match case.axis {
        0 => Direction::Vertical(bar),
        1 => Direction::Horizontal(bar),
        _ => Direction::Both {
            vertical: bar,
            horizontal: bar,
        },
    };
    let mut s = scrollable(stripes())
        .id(Id::new("scrolled"))
        .direction(direction)
        .on_scroll(seen_iced);
    if case.end {
        s = s.anchor_bottom().anchor_right();
    }
    s.into()
}

fn own_scrollable(case: Case) -> Element<'static, Seen, iced::Theme, Renderer> {
    use iced_texture_cache::scrollable::Direction;
    let bar = own_bar(case);
    let direction = match case.axis {
        0 => Direction::Vertical(bar),
        1 => Direction::Horizontal(bar),
        _ => Direction::Both {
            vertical: bar,
            horizontal: bar,
        },
    };
    let mut s = iced_texture_cache::scrollable(stripes())
        .id(Id::new("scrolled"))
        .direction(direction)
        .on_scroll(seen_own);
    if case.end {
        s = s.anchor_bottom().anchor_right();
    }
    s.into()
}

fn wheel(x: f32, y: f32, lines: bool) -> Event {
    Event::Mouse(mouse::Event::WheelScrolled {
        delta: if lines {
            mouse::ScrollDelta::Lines { x, y }
        } else {
            mouse::ScrollDelta::Pixels { x, y }
        },
    })
}

#[test]
fn wheel_reports_zero_relative_offset_on_fitting_axes() {
    use iced_texture_cache::scrollable::{Direction, Scrollbar};

    let bar = Scrollbar::new();
    for (direction, width, height, expected) in [
        (Direction::Vertical(bar), 100.0, 400.0, (0.0, 0.1875)),
        (
            Direction::Vertical(bar.with_spacing(0)),
            90.0,
            400.0,
            (0.0, 0.1875),
        ),
        (Direction::Horizontal(bar), 420.0, 80.0, (0.1875, 0.0)),
        (
            Direction::Horizontal(bar.with_spacing(0)),
            420.0,
            70.0,
            (0.1875, 0.0),
        ),
    ] {
        let widget = iced_texture_cache::scrollable(space().width(width).height(height))
            .width(100)
            .height(80)
            .direction(direction)
            .on_scroll(seen_own);
        let mut window = Window::new(headless_tiny_skia(), iced::Theme::Light);
        let (_, messages) = window.frame(widget.into(), &[wheel(-60.0, -60.0, false)], None);
        let [viewport] = messages.as_slice() else {
            panic!("expected one scroll notification, got {messages:?}");
        };
        assert_eq!(viewport.bounds.size(), Size::new(100.0, 80.0));
        assert_eq!(viewport.content.size(), Size::new(width, height));
        assert_eq!(viewport.relative, expected);
    }
}

/// One step of input: events, or one of iced's scroll operations.
enum Step {
    Events(Vec<Event>),
    ScrollTo(f32, f32),
    SnapTo(f32, f32),
    ScrollBy(f32, f32),
}

fn steps() -> Vec<Step> {
    vec![
        Step::Events(Vec::new()),
        Step::Events(vec![wheel(0.0, -2.0, true)]),
        Step::Events(vec![wheel(-35.0, -47.0, false)]),
        Step::Events(vec![wheel(10.0, 15.0, false)]),
        Step::ScrollTo(20.0, 130.0),
        Step::Events(Vec::new()),
        Step::SnapTo(0.5, 0.75),
        Step::Events(Vec::new()),
        Step::ScrollBy(-12.0, 33.0),
        Step::Events(vec![wheel(0.0, -500.0, false)]),
        Step::Events(Vec::new()),
    ]
}

/// The events of a step, and the operation each scrollable gets.
type Input = (
    Vec<Event>,
    Option<Box<dyn Operation>>,
    Option<Box<dyn Operation>>,
);

#[allow(clippy::too_many_lines)] // one table of cases, one loop
fn assert_the_scrollable_behaves_as_iceds(renderer: fn() -> Renderer) {
    let cases = [
        Case {
            name: "vertical",
            axis: 0,
            width: 10.0,
            margin: 0.0,
            scroller: 10.0,
            spacing: None,
            end: false,
        },
        Case {
            name: "horizontal",
            axis: 1,
            width: 6.0,
            margin: 2.0,
            scroller: 4.0,
            spacing: None,
            end: false,
        },
        Case {
            name: "both, embedded",
            axis: 2,
            width: 8.0,
            margin: 1.0,
            scroller: 6.0,
            spacing: Some(3.0),
            end: false,
        },
        Case {
            name: "both, anchored at the end",
            axis: 2,
            width: 10.0,
            margin: 0.0,
            scroller: 10.0,
            spacing: None,
            end: true,
        },
        Case {
            name: "vertical, hidden",
            axis: 0,
            width: 0.0,
            margin: 0.0,
            scroller: 0.0,
            spacing: None,
            end: true,
        },
    ];
    for case in cases {
        let mut stock = Window::new(renderer(), iced::Theme::Light);
        let mut own = Window::new(renderer(), iced::Theme::Light);
        let mut offsets = Vec::new();
        let mut shots = Vec::new();
        for (index, step) in steps().into_iter().enumerate() {
            let target = || Id::new("scrolled");
            let (events, mut a_op, mut b_op): Input = match step {
                Step::Events(events) => (events, None, None),
                Step::ScrollTo(x, y) => {
                    let offset = op::AbsoluteOffset {
                        x: Some(x),
                        y: Some(y),
                    };
                    (
                        Vec::new(),
                        Some(Box::new(op::scroll_to(target(), offset))),
                        Some(Box::new(op::scroll_to(target(), offset))),
                    )
                }
                Step::SnapTo(x, y) => {
                    let offset = op::RelativeOffset {
                        x: Some(x),
                        y: Some(y),
                    };
                    (
                        Vec::new(),
                        Some(Box::new(op::snap_to(target(), offset))),
                        Some(Box::new(op::snap_to(target(), offset))),
                    )
                }
                Step::ScrollBy(x, y) => {
                    let offset = op::AbsoluteOffset { x, y };
                    (
                        Vec::new(),
                        Some(Box::new(op::scroll_by(target(), offset))),
                        Some(Box::new(op::scroll_by(target(), offset))),
                    )
                }
            };
            let (x, seen_x) = stock.frame(
                iced_scrollable(case),
                &events,
                a_op.as_mut().map(|op| op.as_mut() as &mut dyn Operation),
            );
            let (y, seen_y) = own.frame(
                own_scrollable(case),
                &events,
                b_op.as_mut().map(|op| op.as_mut() as &mut dyn Operation),
            );
            assert_eq!(
                seen_x, seen_y,
                "{}, step {index}: the viewports reported",
                case.name
            );
            offsets.extend(seen_y.iter().map(|seen| seen.absolute));
            shots.push(y);
            let differ = x
                .chunks(4)
                .zip(shots.last().expect("pushed above").chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differ, 0, "{}, step {index}: pixels differ", case.name);
        }
        // It did scroll: by events (several offsets reported), and by the
        // operations (the frames after them differ from the ones before).
        offsets.dedup();
        assert!(offsets.len() >= 2, "{}: offsets {offsets:?}", case.name);
        assert!(
            shots[3] != shots[5] && shots[5] != shots[7],
            "{}: the operations moved nothing",
            case.name
        );
    }
}

#[test]
fn the_anchor_converts_losslessly() {
    use iced_texture_cache::scrollable::Anchor;
    for anchor in [Anchor::Start, Anchor::End] {
        let theirs: scrollable::Anchor = anchor.into();
        assert_eq!(Anchor::from(theirs), anchor);
    }
    for theirs in [scrollable::Anchor::Start, scrollable::Anchor::End] {
        let ours: Anchor = theirs.into();
        assert_eq!(scrollable::Anchor::from(ours), theirs);
    }
}

#[test]
fn a_scrollbar_reads_what_it_was_set_to() {
    let bar = iced_texture_cache::scrollable::Scrollbar::new()
        .with_width(7)
        .with_margin(2)
        .with_scroller_width(-3.0)
        .with_anchor(iced_texture_cache::scrollable::Anchor::End)
        .with_spacing(4);
    assert_eq!(
        (
            bar.width(),
            bar.margin(),
            bar.scroller_width(),
            bar.anchor(),
            bar.spacing()
        ),
        (
            7.0,
            2.0,
            0.0,
            iced_texture_cache::scrollable::Anchor::End,
            Some(4.0)
        )
    );
    let defaults = iced_texture_cache::scrollable::Scrollbar::new();
    assert_eq!(
        (
            defaults.width(),
            defaults.scroller_width(),
            defaults.spacing()
        ),
        (10.0, 10.0, None)
    );
    // Hidden: both widths zero, as iced's.
    let hidden = iced_texture_cache::scrollable::Scrollbar::hidden();
    assert_eq!((hidden.width(), hidden.scroller_width()), (0.0, 0.0));
    let _ = Vector::ZERO;
}

macro_rules! both {
    ($($name:ident => $assert:ident;)*) => {
        $(
            #[test]
            fn $name() {
                $assert(headless_tiny_skia);
            }
        )*
        mod gpu {
            use super::*;
            $(
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*
        }
    };
}

both! {
    a_custom_theme_styles_both => assert_a_custom_theme_styles_both;
    the_scrollable_behaves_as_iceds => assert_the_scrollable_behaves_as_iceds;
}
