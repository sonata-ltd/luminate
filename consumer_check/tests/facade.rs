//! Trees built from `iced_luminate::widget` or directly from `iced::widget`
//! (through the renamed `lum` dependency) under a layer: told the content is
//! trusted, the layer finds its members with culled passes, and the picture
//! and the messages are the full traversal's; not told, it traverses in full.
//! The discovery counters are the drawing thread's, so each test counts its
//! own.
#![cfg(feature = "tiny-skia")]

mod digest;

use std::time::Duration;

use iced_test::runtime::user_interface::{self, UserInterface};
use lum::iced::advanced::renderer::{self, Headless as _};
use lum::iced::advanced::{Renderer as _, clipboard};
use lum::iced::time::Instant;
use lum::iced::{Color, Event, Point, Rectangle, Size, mouse, window};
use lum::texture::testing::{
    DiscoveryCounts, cull_members, discovery_counts, headless_tiny_skia, reset_discovery_counts,
};
use lum::widget::{button, column, container, layer, scrollable, space};
use lum::{Element, Renderer, Theme};

#[derive(Debug, Clone, PartialEq)]
enum Message {
    Pressed,
}

const SIZE: Size = Size::new(200.0, 100.0);

fn solid<'a>(colour: Color) -> Element<'a, Message> {
    container(space())
        .width(100)
        .height(50)
        .style(move |_| lum::widget::container::Style::default().background(colour))
        .into()
}

#[derive(Clone, Copy, PartialEq)]
enum Content {
    /// Through `iced_luminate::widget::column`.
    Facade,
    /// Directly through `iced::widget::column`.
    Stock,
}

/// A button, a member layer, then rows, in a layer drawn live in a 100 px
/// scrollable.
fn scene<'a>(content: Content, trusted: bool) -> Element<'a, Message> {
    let mut rows: Vec<Element<'a, Message>> = vec![
        button("press").on_press(Message::Pressed).into(),
        layer(solid(Color::from_rgb(1.0, 0.6, 0.0))).into(),
    ];
    rows.extend((0..30).map(|i| {
        solid(if i % 2 == 0 {
            Color::from_rgb(1.0, 0.0, 0.0)
        } else {
            Color::from_rgb(0.0, 0.0, 1.0)
        })
    }));
    let content: Element<'a, Message> = match content {
        Content::Facade => column(rows).into(),
        Content::Stock => lum::iced::widget::column(rows).into(),
    };
    scrollable(layer(content).live_at_rest(true).culled_discovery(trusted))
        .height(100)
        .into()
}

/// Three frames of the scene, a click on the button in the second; the
/// shots, the messages and the discovery counts.
fn run(content: Content, trusted: bool) -> (Vec<Vec<u8>>, Vec<Message>, DiscoveryCounts) {
    reset_discovery_counts();
    let mut renderer: Renderer = headless_tiny_skia();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    let mut shots = Vec::new();
    let mut messages = Vec::new();
    let press = Point::new(20.0, 10.0);
    for frame in 0..3 {
        now += Duration::from_millis(16);
        let mut ui: UserInterface<'_, Message, Theme, Renderer> =
            UserInterface::build(scene(content, trusted), SIZE, cache, &mut renderer);
        let mut events = vec![Event::Window(window::Event::RedrawRequested(now))];
        if frame == 1 {
            events.push(Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Left,
            )));
            events.push(Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left,
            )));
        }
        let cursor = mouse::Cursor::Available(press);
        let _ = ui.update(
            &events,
            cursor,
            &mut renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            &mut renderer,
            &Theme::default(),
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        shots.push(crate::digest::note(renderer.screenshot(
            Size::new(SIZE.width as u32, SIZE.height as u32),
            1.0,
            Color::WHITE,
        )));
    }
    (shots, messages, discovery_counts())
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count()
}

/// Not told: no culled pass. The reference for the two tests below.
fn full() -> (Vec<Vec<u8>>, Vec<Message>) {
    cull_members(true);
    let (full, full_messages, untrusted) = run(Content::Facade, false);
    assert_eq!(untrusted.culled_passes, 0, "not trusted: {untrusted:?}");
    assert_eq!(full_messages, [Message::Pressed]);
    (full, full_messages)
}

#[test]
fn facade_trees_traverse_in_full_when_not_trusted() {
    let _ = full();
}

#[test]
fn facade_trees_cull_when_trusted() {
    let (full, full_messages) = full();
    let (culled, messages, trusted) = run(Content::Facade, true);
    assert!(
        trusted.culled_passes >= 1,
        "trusted, built from the namespace: {trusted:?}"
    );
    assert_eq!((trusted.fallbacks, trusted.unknown), (0, 0), "{trusted:?}");
    assert_eq!(messages, full_messages);
    for (frame, (a, b)) in culled.iter().zip(&full).enumerate() {
        assert_eq!(differing(a, b), 0, "trusted, frame {frame}");
    }
}

#[test]
fn facade_trees_with_a_stock_container_cull_when_trusted() {
    let (full, full_messages) = full();
    let (stock, stock_messages, trusted) = run(Content::Stock, true);
    assert!(
        trusted.culled_passes >= 1,
        "a stock column culls natively: {trusted:?}"
    );
    assert_eq!((trusted.fallbacks, trusted.unknown), (0, 0), "{trusted:?}");
    assert_eq!(stock_messages, full_messages);
    for (frame, (a, b)) in stock.iter().zip(&full).enumerate() {
        assert_eq!(differing(a, b), 0, "stock column, frame {frame}");
    }
}
