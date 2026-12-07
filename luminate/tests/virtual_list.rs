//! `VirtualList` keying: duplicate-key scroll stability and unique-key reordering.

use std::any::Any;
use std::cell::RefCell;
use std::rc::Rc;

use iced_luminate::iced::advanced::clipboard;
use iced_luminate::iced::advanced::layout::{self, Layout, Limits};
use iced_luminate::iced::advanced::renderer;
use iced_luminate::iced::advanced::widget::{Id, Operation, Tree, tree};
use iced_luminate::iced::advanced::{Shell, Widget};
use iced_luminate::iced::time::Instant;
use iced_luminate::iced::{Event, Length, Rectangle, Size, mouse, window};
use iced_luminate::texture::testing::headless_tiny_skia;
use iced_luminate::widget::virtual_list::VirtualList;
use iced_luminate::{Element, Renderer, Theme};

fn frame_event() -> Event {
    Event::Window(window::Event::RedrawRequested(Instant::now()))
}

#[derive(Debug)]
struct ProbeState {
    current_row: usize,
    created_for: usize,
    marker: usize,
}

/// A minimal stateful row widget whose tree records which row created it and an
/// arbitrary mutable marker, exposed through `Operation::custom`.
struct StatefulRow {
    row: usize,
}

impl Widget<(), Theme, Renderer> for StatefulRow {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<ProbeState>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(ProbeState {
            current_row: self.row,
            created_for: self.row,
            marker: 0,
        })
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fill, Length::Fill)
    }

    fn layout(&mut self, _tree: &mut Tree, _renderer: &Renderer, limits: &Limits) -> layout::Node {
        layout::Node::new(limits.max())
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        _renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let state = tree.state.downcast_mut::<ProbeState>();
        state.current_row = self.row;
        operation.custom(None, layout.bounds(), state);
    }
}

impl From<StatefulRow> for Element<'static, ()> {
    fn from(row: StatefulRow) -> Self {
        Element::new(row)
    }
}

struct Stamp<F>(F);

impl<F: FnMut(usize) -> usize + Send> Operation for Stamp<F> {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }

    fn custom(&mut self, _id: Option<&Id>, _bounds: Rectangle, state: &mut dyn Any) {
        if let Some(probe) = state.downcast_mut::<ProbeState>() {
            probe.marker = (self.0)(probe.current_row);
        }
    }
}

#[derive(Default)]
struct ReadStates(Vec<(usize, usize, usize)>);

impl Operation for ReadStates {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }

    fn custom(&mut self, _id: Option<&Id>, _bounds: Rectangle, state: &mut dyn Any) {
        if let Some(probe) = state.downcast_mut::<ProbeState>() {
            self.0
                .push((probe.current_row, probe.created_for, probe.marker));
        }
    }
}

fn settle(
    list: &mut Element<'_, ()>,
    tree: &mut Tree,
    renderer: &Renderer,
    limits: &Limits,
    viewport: Rectangle,
) -> layout::Node {
    let mut node = list.as_widget_mut().layout(tree, renderer, limits);
    let mut messages = Vec::new();
    let mut shell = Shell::new(&mut messages);
    list.as_widget_mut().update(
        tree,
        &frame_event(),
        Layout::new(&node),
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut shell,
        &viewport,
    );
    if shell.is_layout_invalid() {
        node = list.as_widget_mut().layout(tree, renderer, limits);
    }
    node
}

fn read_states(
    list: &mut Element<'_, ()>,
    tree: &mut Tree,
    node: &layout::Node,
    renderer: &Renderer,
) -> Vec<(usize, usize, usize)> {
    let mut reader = ReadStates::default();
    list.as_widget_mut()
        .operate(tree, Layout::new(node), renderer, &mut reader);
    reader.0
}

#[test]
fn duplicate_keys_do_not_transfer_state_between_rows_when_scrolling() {
    let renderer = headless_tiny_skia();
    let limits = Limits::new(Size::ZERO, Size::new(200.0, f32::INFINITY));

    let mut list: Element<'_, ()> = VirtualList::new(10, 20.0, |row| StatefulRow { row }.into())
        .key(|_| 0)
        .overscan(0.0)
        .into();
    let mut tree = Tree::new(list.as_widget());

    // Materialise rows 0..5.
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 0.0),
            Size::new(200.0, 100.0),
        ),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 0)]
    );

    // Stamp distinct widget state into rows 0..5.
    list.as_widget_mut().operate(
        &mut tree,
        Layout::new(&node),
        &renderer,
        &mut Stamp(|row| 100 + row),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (0, 0, 100),
            (1, 1, 101),
            (2, 2, 102),
            (3, 3, 103),
            (4, 4, 104),
        ]
    );

    // Scroll down by one row so wanted becomes 1..6.
    // Rows 1..5 must keep their own trees and markers; row 5 must start fresh.
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 20.0),
            Size::new(200.0, 100.0),
        ),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (1, 1, 101),
            (2, 2, 102),
            (3, 3, 103),
            (4, 4, 104),
            (5, 5, 0),
        ]
    );
}

#[test]
fn duplicate_key_retains_state_when_its_peer_scrolls_out_of_view() {
    let renderer = headless_tiny_skia();
    let limits = Limits::new(Size::ZERO, Size::new(200.0, f32::INFINITY));

    // Only rows 0 and 1 share key 999; every other row has a unique key.
    let mut list: Element<'_, ()> = VirtualList::new(10, 20.0, |row| StatefulRow { row }.into())
        .key(|row| if row <= 1 { 999 } else { row as u64 })
        .overscan(0.0)
        .into();
    let mut tree = Tree::new(list.as_widget());

    // Materialise rows 0..5 (both duplicate rows visible) and stamp state.
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 0.0),
            Size::new(200.0, 100.0),
        ),
    );
    list.as_widget_mut().operate(
        &mut tree,
        Layout::new(&node),
        &renderer,
        &mut Stamp(|row| 200 + row),
    );

    // Scroll down to 1..6: row 1 is now the only visible row with key 999,
    // and it must keep its own state rather than resetting.
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 20.0),
            Size::new(200.0, 100.0),
        ),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (1, 1, 201),
            (2, 2, 202),
            (3, 3, 203),
            (4, 4, 204),
            (5, 5, 0),
        ]
    );

    // Scroll back up to 0..5: row 1 keeps its state; row 0 gets a fresh tree.
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 0.0),
            Size::new(200.0, 100.0),
        ),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (0, 0, 0),
            (1, 1, 201),
            (2, 2, 202),
            (3, 3, 203),
            (4, 4, 204),
        ]
    );
}

#[test]
fn previously_unique_row_keeps_state_when_duplicate_scrolls_into_view() {
    let renderer = headless_tiny_skia();
    let limits = Limits::new(Size::ZERO, Size::new(200.0, f32::INFINITY));

    // Place the duplicate pair past INITIAL_ROWS (32) so row 41 is first built
    // alone as a unique key before row 40 scrolls into view.
    let mut list: Element<'_, ()> = VirtualList::new(50, 20.0, |row| StatefulRow { row }.into())
        .key(|row| {
            if row == 40 || row == 41 {
                999
            } else {
                row as u64
            }
        })
        .overscan(0.0)
        .into();
    let mut tree = Tree::new(list.as_widget());

    // Jump straight to rows 41..46 (only row 41 has key 999).
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 41.0 * 20.0),
            Size::new(200.0, 100.0),
        ),
    );
    list.as_widget_mut().operate(
        &mut tree,
        Layout::new(&node),
        &renderer,
        &mut Stamp(|row| 300 + row),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (41, 41, 341),
            (42, 42, 342),
            (43, 43, 343),
            (44, 44, 344),
            (45, 45, 345),
        ]
    );

    // Scroll up one row so rows 40..45 are built: row 40 and row 41 now share key 999.
    // Row 41 must retain its state and row 40 must start fresh.
    let node = settle(
        &mut list,
        &mut tree,
        &renderer,
        &limits,
        Rectangle::new(
            iced_luminate::iced::Point::new(0.0, 40.0 * 20.0),
            Size::new(200.0, 100.0),
        ),
    );
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (40, 40, 0),
            (41, 41, 341),
            (42, 42, 342),
            (43, 43, 343),
            (44, 44, 344),
        ]
    );
}

#[test]
fn unique_keys_follow_data_when_rows_are_reordered() {
    let renderer = headless_tiny_skia();
    let limits = Limits::new(Size::ZERO, Size::new(200.0, f32::INFINITY));
    let ids = Rc::new(RefCell::new(vec![10_u64, 20, 30, 40, 50]));

    let build = |ids: &Rc<RefCell<Vec<u64>>>| -> Element<'static, ()> {
        let keys = Rc::clone(ids);
        VirtualList::new(5, 20.0, |row| StatefulRow { row }.into())
            .key(move |row| keys.borrow()[row])
            .overscan(0.0)
            .into()
    };

    let mut list = build(&ids);
    let mut tree = Tree::new(list.as_widget());
    let viewport = Rectangle::new(iced_luminate::iced::Point::ORIGIN, Size::new(200.0, 100.0));

    let node = settle(&mut list, &mut tree, &renderer, &limits, viewport);
    let initial_ids = ids.borrow().clone();
    list.as_widget_mut().operate(
        &mut tree,
        Layout::new(&node),
        &renderer,
        &mut Stamp(move |row| 1000 + usize::try_from(initial_ids[row]).unwrap()),
    );

    // Reverse row order; state must follow each unique key to its new index.
    ids.borrow_mut().reverse();
    let mut list = build(&ids);
    let node = settle(&mut list, &mut tree, &renderer, &limits, viewport);
    assert_eq!(
        read_states(&mut list, &mut tree, &node, &renderer),
        vec![
            (0, 4, 1050),
            (1, 3, 1040),
            (2, 2, 1030),
            (3, 1, 1020),
            (4, 0, 1010),
        ]
    );
}
