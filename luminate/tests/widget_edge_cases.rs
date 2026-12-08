//! Edge-case, narrow-viewport, denial-of-service, and degenerate-layout regression tests for kit widgets.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use iced_luminate::iced::advanced::Shell;
use iced_luminate::iced::advanced::clipboard;
use iced_luminate::iced::advanced::layout::{Layout, Limits, Node};
use iced_luminate::iced::advanced::renderer;
use iced_luminate::iced::advanced::widget::{Operation, Tree};
use iced_luminate::iced::time::Instant;
use iced_luminate::iced::widget::text;
use iced_luminate::iced::{Color, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_luminate::texture::testing::headless_tiny_skia;
use iced_luminate::widget::collapsible_bar::header::header;
use iced_luminate::widget::collapsible_bar::sidebar::sidebar;
use iced_luminate::widget::dropdown::dropdown;
use iced_luminate::widget::error_bubble::error_bubble;
use iced_luminate::widget::multi_border::{Ring, Style as BorderStyle, multi_border};
use iced_luminate::widget::table::{column, table};
use iced_luminate::widget::virtual_list::VirtualList;
use iced_luminate::{Element, Theme};

fn frame_event() -> Event {
    Event::Window(window::Event::RedrawRequested(Instant::now()))
}

struct NoopOperation;
impl Operation for NoopOperation {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }
}

fn assert_non_negative_tree(node: &Node) {
    let size = node.size();
    assert!(
        size.width.is_finite() && size.width >= 0.0,
        "invalid width: {size:?}"
    );
    assert!(
        size.height.is_finite() && size.height >= 0.0,
        "invalid height: {size:?}"
    );
    for child in node.children() {
        assert_non_negative_tree(child);
    }
}

/// Runs a full `layout`, `update`, `draw`, `mouse_interaction`, `operate`, and `overlay` pass
/// on `element` under `viewport_size`, asserting that every layout node (the overlay's too) is
/// finite and non-negative and, with `check_within_max`, that the root fits the viewport.
fn exercise_at_size<Message: Clone + 'static>(
    mut element: Element<'_, Message>,
    viewport_size: Size,
    check_within_max: bool,
) {
    let mut renderer = headless_tiny_skia();
    let limits = Limits::new(Size::ZERO, viewport_size);
    let viewport = Rectangle::with_size(viewport_size);
    let mut tree = Tree::new(element.as_widget());

    let node = element
        .as_widget_mut()
        .layout(&mut tree, &renderer, &limits);
    assert_non_negative_tree(&node);
    if check_within_max {
        assert!(
            node.size().width <= viewport_size.width + 1e-4,
            "width {} exceeded limit {}",
            node.size().width,
            viewport_size.width
        );
        assert!(
            node.size().height <= viewport_size.height + 1e-4,
            "height {} exceeded limit {}",
            node.size().height,
            viewport_size.height
        );
    }

    let layout = Layout::new(&node);
    let mut messages = Vec::new();
    let mut shell = Shell::new(&mut messages);
    element.as_widget_mut().update(
        &mut tree,
        &frame_event(),
        layout,
        mouse::Cursor::Available(Point::ORIGIN),
        &renderer,
        &mut clipboard::Null,
        &mut shell,
        &viewport,
    );

    let theme = Theme::LIGHT;
    element.as_widget().draw(
        &tree,
        &mut renderer,
        &theme,
        &renderer::Style::default(),
        layout,
        mouse::Cursor::Available(Point::ORIGIN),
        &viewport,
    );
    let _ = element.as_widget().mouse_interaction(
        &tree,
        layout,
        mouse::Cursor::Available(Point::ORIGIN),
        &viewport,
        &renderer,
    );
    element
        .as_widget_mut()
        .operate(&mut tree, layout, &renderer, &mut NoopOperation);

    if let Some(mut overlay) =
        element
            .as_widget_mut()
            .overlay(&mut tree, layout, &renderer, &viewport, Vector::ZERO)
    {
        let overlay_node = overlay.as_overlay_mut().layout(&renderer, viewport_size);
        assert_non_negative_tree(&overlay_node);
        let overlay_layout = Layout::new(&overlay_node);
        let mut overlay_messages = Vec::new();
        let mut overlay_shell = Shell::new(&mut overlay_messages);
        overlay.as_overlay_mut().update(
            &frame_event(),
            overlay_layout,
            mouse::Cursor::Available(Point::ORIGIN),
            &renderer,
            &mut clipboard::Null,
            &mut overlay_shell,
        );
        overlay.as_overlay().draw(
            &mut renderer,
            &theme,
            &renderer::Style::default(),
            overlay_layout,
            mouse::Cursor::Available(Point::ORIGIN),
        );
    }
}

#[test]
fn kit_widgets_survive_zero_and_tiny_viewports_narrower_than_padding() {
    let items: Vec<String> = (0..10).map(|i| format!("Item {i}")).collect();

    for size in [Size::ZERO, Size::new(1.0, 1.0)] {
        // VirtualList with padding larger than viewport.
        let list: Element<'_, ()> = VirtualList::new(10, 32.0, |i| text(format!("Row {i}")).into())
            .padding(Padding::new(20.0))
            .into();
        exercise_at_size(list, size, false);

        // ErrorBubble with visible message overlay and padding larger than viewport.
        let bubble: Element<'_, ()> = error_bubble(text("Field"), Some("Validation error message"))
            .padding([12.0, 20.0])
            .into();
        exercise_at_size(bubble, size, false);

        // CollapsibleBar: Sidebar and Header with toggles enabled (header_size = 44 > 0/1).
        let side: Element<'_, bool> = sidebar([text("Nav").into()])
            .show_toggle(true)
            .header_size(44.0)
            .padding(16.0)
            .on_toggle(|v| v)
            .into();
        exercise_at_size(side, size, true);

        let head: Element<'_, bool> = header([text("Top").into()])
            .show_toggle(true)
            .header_size(44.0)
            .padding(16.0)
            .on_toggle(|v| v)
            .into();
        exercise_at_size(head, size, true);

        // MultiBorder with outer_thickness larger than viewport.
        let bordered: Element<'_, ()> = multi_border(text("Content"))
            .outer_thickness(10.0)
            .style(|_, _| BorderStyle::new().ring(Ring::outer(4.0, Color::BLACK).offset(2.0)))
            .into();
        exercise_at_size(bordered, size, false);

        // Table with inset larger than viewport.
        let tbl: Element<'_, ()> = table(
            [column(text("Name"), |item: &String| text(item.as_str()))],
            &items,
        )
        .inset(Padding::new(16.0))
        .height(200)
        .into();
        exercise_at_size(tbl, size, false);

        // Dropdown (closed) with padding larger than viewport.
        let dd: Element<'_, String> = dropdown(&items, None::<&String>, |s| s)
            .padding(Padding::new(12.0))
            .menu_padding(12.0)
            .into();
        exercise_at_size(dd, size, false);
    }
}

#[test]
fn open_dropdown_overlay_survives_zero_and_tiny_viewports() {
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    let items: Vec<String> = (0..10).map(|i| format!("Option {i}")).collect();
    let build = || -> Element<'_, String> {
        dropdown(&items, None::<&String>, |s| s)
            .padding(Padding::new(12.0))
            .menu_padding(12.0)
            .into()
    };

    let mut renderer = headless_tiny_skia();
    let mut clipboard = clipboard::Null;
    let mut messages = Vec::new();

    // Open at normal size so the overlay menu becomes active.
    let mut ui = UserInterface::build(
        build(),
        Size::new(300.0, 200.0),
        Cache::default(),
        &mut renderer,
    );
    let (_, statuses) = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(20.0, 15.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert!(
        statuses.contains(&iced_luminate::iced::event::Status::Captured),
        "the click must reach the dropdown and open its menu: {statuses:?}"
    );

    // Resize to 1x1 and 0x0 while the menu overlay is open.
    for tiny in [Size::new(1.0, 1.0), Size::ZERO] {
        ui = UserInterface::build(build(), tiny, ui.into_cache(), &mut renderer);
        let _ = ui.update(
            &[frame_event()],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard,
            &mut messages,
        );
        ui.draw(
            &mut renderer,
            &Theme::LIGHT,
            &renderer::Style::default(),
            mouse::Cursor::Unavailable,
        );
    }
}

#[test]
fn virtual_list_overscan_infinity_and_nan_stay_bounded_on_one_million_rows() {
    for overscan in [f32::INFINITY, f32::NAN, -100.0, f32::NEG_INFINITY, 1e20] {
        let built = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&built);
        let mut element: Element<'_, ()> = VirtualList::new(1_000_000, 32.0, move |i| {
            counter.fetch_add(1, Ordering::Relaxed);
            text(format!("Row {i}")).into()
        })
        .overscan(overscan)
        .into();

        let renderer = headless_tiny_skia();
        let limits = Limits::new(Size::ZERO, Size::new(400.0, f32::INFINITY));
        let viewport = Rectangle::with_size(Size::new(400.0, 400.0));
        let mut tree = Tree::new(element.as_widget());

        let node = element
            .as_widget_mut()
            .layout(&mut tree, &renderer, &limits);
        let mut messages = Vec::new();
        let mut shell = Shell::new(&mut messages);
        element.as_widget_mut().update(
            &mut tree,
            &frame_event(),
            Layout::new(&node),
            mouse::Cursor::Unavailable,
            &renderer,
            &mut clipboard::Null,
            &mut shell,
            &viewport,
        );

        built.store(0, Ordering::Relaxed);
        let _node = element
            .as_widget_mut()
            .layout(&mut tree, &renderer, &limits);

        let count = built.load(Ordering::Relaxed);
        assert!(
            count > 0 && count < 500,
            "overscan={overscan:?} materialized {count} rows out of 1_000_000"
        );
    }
}

#[test]
fn virtual_list_duplicate_row_keys_do_not_panic_or_drop_overlays() {
    let mut element: Element<'_, ()> = VirtualList::new(4, 32.0, |i| {
        error_bubble(text(format!("Row {i}")), Some(format!("Err {i}"))).into()
    })
    .key(|_| 42)
    .into();

    let mut renderer = headless_tiny_skia();
    let limits = Limits::new(Size::ZERO, Size::new(300.0, 200.0));
    let viewport = Rectangle::with_size(Size::new(300.0, 200.0));
    let mut tree = Tree::new(element.as_widget());

    let node = element
        .as_widget_mut()
        .layout(&mut tree, &renderer, &limits);
    let layout = Layout::new(&node);

    let mut messages = Vec::new();
    let mut shell = Shell::new(&mut messages);
    element.as_widget_mut().update(
        &mut tree,
        &frame_event(),
        layout,
        mouse::Cursor::Unavailable,
        &renderer,
        &mut clipboard::Null,
        &mut shell,
        &viewport,
    );

    element.as_widget().draw(
        &tree,
        &mut renderer,
        &Theme::LIGHT,
        &renderer::Style::default(),
        layout,
        mouse::Cursor::Unavailable,
        &viewport,
    );

    // Every duplicate-keyed row must keep its own tree so overlays stay intact.
    let mut overlay = element
        .as_widget_mut()
        .overlay(&mut tree, layout, &renderer, &viewport, Vector::ZERO)
        .expect("duplicate-keyed rows must still produce overlays");
    let overlay_node = overlay
        .as_overlay_mut()
        .layout(&renderer, Size::new(300.0, 200.0));
    assert_eq!(
        overlay_node.children().len(),
        4,
        "all 4 duplicate-keyed rows must retain distinct overlay trees"
    );
}

#[test]
fn degenerate_empty_child_layouts_do_not_panic() {
    fn exercise_empty<Message: Clone + 'static>(mut element: Element<'_, Message>) {
        let mut renderer = headless_tiny_skia();
        let empty_node = Node::new(Size::ZERO);
        let empty_layout = Layout::new(&empty_node);
        let viewport = Rectangle::with_size(Size::new(100.0, 100.0));
        let mut tree = Tree::new(element.as_widget());

        let mut messages = Vec::new();
        let mut shell = Shell::new(&mut messages);
        element.as_widget_mut().update(
            &mut tree,
            &frame_event(),
            empty_layout,
            mouse::Cursor::Unavailable,
            &renderer,
            &mut clipboard::Null,
            &mut shell,
            &viewport,
        );
        element.as_widget().draw(
            &tree,
            &mut renderer,
            &Theme::LIGHT,
            &renderer::Style::default(),
            empty_layout,
            mouse::Cursor::Unavailable,
            &viewport,
        );
        let _ = element.as_widget().mouse_interaction(
            &tree,
            empty_layout,
            mouse::Cursor::Unavailable,
            &viewport,
            &renderer,
        );
        element
            .as_widget_mut()
            .operate(&mut tree, empty_layout, &renderer, &mut NoopOperation);
        let _ = element.as_widget_mut().overlay(
            &mut tree,
            empty_layout,
            &renderer,
            &viewport,
            Vector::ZERO,
        );
    }

    let items = vec![String::from("Alpha"), String::from("Beta")];
    exercise_empty::<()>(error_bubble(text("x"), Some("err")).into());
    exercise_empty::<()>(multi_border(text("x")).into());
    exercise_empty::<String>(dropdown(&items, None::<&String>, |s| s).into());
    exercise_empty::<()>(
        table([column(text("Col"), |s: &String| text(s.as_str()))], &items)
            .height(100)
            .into(),
    );
}
