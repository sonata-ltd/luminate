use std::rc::Rc;

use iced::advanced::widget::operation::Focusable;
use iced::advanced::widget::{Id, Operation, Tree, tree};
use iced::advanced::{Clipboard, Layout, Shell, Widget, layout, mouse, overlay, renderer};
use iced::border::Radius;
use iced::keyboard::{self, key};
use iced::{Alignment, Background, Color, Event, Length, Padding, Rectangle, Size, Vector, touch};

use super::layout::spans;
use super::{
    Catalog, RowRequest, Rows, Shared, Status, sanitize_non_negative, sanitize_padding,
    sanitize_row_height,
};
use crate::widget::virtual_list::scroll_into_view;
use crate::{Element, Renderer, Theme};

pub(super) struct Parts<'a, Message> {
    pub(super) headers: Vec<Element<'a, Message>>,
    pub(super) widths: Vec<Length>,
    pub(super) body: Element<'a, Message>,
    pub(super) data: Rc<Rows<'a, Message>>,
    pub(super) shared: Rc<Shared<'a>>,
    pub(super) width: Length,
    pub(super) height: Length,
    pub(super) row_height: f32,
    pub(super) header_height: f32,
    pub(super) cell_padding_x: f32,
    pub(super) inset: Padding,
    pub(super) scrolls: bool,
    /// The row keys, when the table has them: the active row follows its key.
    pub(super) key_of: Option<Rc<dyn Fn(usize) -> u64 + 'a>>,
    pub(super) id: Option<Id>,
}

pub(super) struct TableWidget<'a, Message> {
    parts: Parts<'a, Message>,
}

#[derive(Debug, Default)]
struct State {
    focus: Focus,
    active: Option<usize>,
    /// The key of the active row, when the table has keys.
    active_key: Option<u64>,
    keyboard: bool,
    request: RowRequest,
}

#[derive(Debug, Default)]
struct Focus {
    focused: bool,
}

impl State {
    /// A press takes the focus into the table or out of it, and hands the
    /// cursor over to the mouse, which hides the keyboard ring.
    fn focus_on_press<Message>(
        &mut self,
        event: &Event,
        inside: bool,
        shell: &mut Shell<'_, Message>,
    ) {
        if matches!(
            event,
            Event::Mouse(mouse::Event::ButtonPressed(_))
                | Event::Touch(touch::Event::FingerPressed { .. })
        ) {
            self.keyboard = false;

            if inside != self.focus.focused {
                self.focus.focused = inside;
                shell.request_redraw();
            }
        }
    }
}

impl Focusable for Focus {
    fn is_focused(&self) -> bool {
        self.focused
    }

    fn focus(&mut self) {
        self.focused = true;
    }

    fn unfocus(&mut self) {
        self.focused = false;
    }
}

impl<'a, Message> TableWidget<'a, Message> {
    pub(super) fn new(parts: Parts<'a, Message>) -> Self {
        Self { parts }
    }

    fn is_enabled(&self, row: usize) -> bool {
        !(self.parts.data.disabled)(row)
    }

    fn enabled_from(&self, from: usize) -> Option<usize> {
        (from..self.parts.data.count).find(|&row| self.is_enabled(row))
    }

    fn enabled_until(&self, from: usize) -> Option<usize> {
        let last = self.parts.data.count.checked_sub(1)?;
        (0..=from.min(last)).rev().find(|&row| self.is_enabled(row))
    }

    fn navigate(&self, active: Option<usize>, named: key::Named, page: usize) -> Option<usize> {
        let last = self.parts.data.count.checked_sub(1)?;
        let active = active.map(|row| row.min(last));

        match (named, active) {
            (key::Named::ArrowDown, None) | (key::Named::Home, _) => self.enabled_from(0),
            (key::Named::ArrowUp, None) | (key::Named::End, _) => self.enabled_until(last),
            (key::Named::ArrowDown, Some(row)) => {
                self.enabled_from(row.saturating_add(1)).or(Some(row))
            }
            (key::Named::ArrowUp, Some(row)) => row
                .checked_sub(1)
                .and_then(|above| self.enabled_until(above))
                .or(Some(row)),
            (key::Named::PageDown, row) => {
                let target = row.map_or(0, |row| row.saturating_add(page).min(last));
                self.enabled_from(target)
                    .or_else(|| self.enabled_until(target))
            }
            (key::Named::PageUp, row) => {
                let target = row.map_or(0, |row| row.saturating_sub(page));
                self.enabled_until(target)
                    .or_else(|| self.enabled_from(target))
            }
            _ => None,
        }
    }

    fn ensure_visible(
        &mut self,
        body: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        row: usize,
    ) {
        // A `Shrink` table scrolls with an ancestor it cannot reach.
        if !self.parts.scrolls {
            return;
        }

        let row_height = sanitize_row_height(self.parts.row_height);
        let top = row as f32 * row_height + sanitize_non_negative(self.parts.inset.top);
        scroll_into_view(
            &mut self.parts.body,
            body,
            layout,
            renderer,
            top,
            top + row_height,
        );
    }
}

pub(super) fn page_size(visible: f32, row_height: f32, count: usize) -> usize {
    crate::widget::sanitize::page_size(visible, sanitize_row_height(row_height), count)
}

fn measure_headers<Message>(
    headers: &mut [Element<'_, Message>],
    header_trees: &mut [Tree],
    widths: &[Length],
    header_height: f32,
    renderer: &Renderer,
) -> Vec<f32> {
    let unbounded = layout::Limits::new(Size::ZERO, Size::new(f32::INFINITY, header_height));
    headers
        .iter_mut()
        .zip(header_trees.iter_mut())
        .zip(widths.iter())
        .map(|((header, child), width)| match width {
            Length::Shrink => {
                header
                    .as_widget_mut()
                    .layout(child, renderer, &unbounded)
                    .size()
                    .width
            }
            _ => 0.0,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn body_max_height(
    scrolls: bool,
    limits: &layout::Limits,
    width: Length,
    height: Length,
    table_width: f32,
    header_height: f32,
    row_count: usize,
    row_height: f32,
    inset: Padding,
) -> f32 {
    if !scrolls {
        return f32::INFINITY;
    }

    let intrinsic_height = header_height + row_count as f32 * row_height + inset.top + inset.bottom;
    let intrinsic = Size::new(
        table_width,
        if intrinsic_height.is_finite() {
            intrinsic_height
        } else {
            f32::INFINITY
        },
    );
    let resolved = limits.resolve(width, height, intrinsic).height;
    if resolved.is_finite() {
        (resolved - header_height).max(0.0)
    } else {
        f32::INFINITY
    }
}

impl<Message: Clone> Widget<Message, Theme, Renderer> for TableWidget<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn children(&self) -> Vec<Tree> {
        self.parts
            .headers
            .iter()
            .map(|header| Tree::new(header.as_widget()))
            .chain(std::iter::once(Tree::new(self.parts.body.as_widget())))
            .collect()
    }

    fn diff(&self, tree: &mut Tree) {
        let children: Vec<&dyn Widget<Message, Theme, Renderer>> = self
            .parts
            .headers
            .iter()
            .map(Element::as_widget)
            .chain(std::iter::once(self.parts.body.as_widget()))
            .collect();

        tree.diff_children(&children);

        // The data may have moved under the active row: find it again by
        // key. Only a mismatch pays for the search.
        let state = tree.state.downcast_mut::<State>();
        if let (Some(key_of), Some(key)) = (&self.parts.key_of, state.active_key) {
            let count = self.parts.data.count;
            let still = state
                .active
                .is_some_and(|row| row < count && key_of(row) == key);
            if !still {
                state.active = (0..count).find(|&row| key_of(row) == key);
                if state.active.is_none() {
                    state.active_key = None;
                }
            }
        }
    }

    fn size(&self) -> Size<Length> {
        Size::new(self.parts.width, self.parts.height)
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let Parts {
            headers,
            widths,
            body,
            data,
            shared,
            width,
            height,
            row_height,
            header_height,
            cell_padding_x,
            inset,
            scrolls,
            ..
        } = &mut self.parts;

        let limits = limits.width(*width).height(*height);
        let row_height = sanitize_row_height(*row_height);
        let header_height = sanitize_non_negative(*header_height);
        let cell_padding_x = sanitize_non_negative(*cell_padding_x);
        let inset = sanitize_padding(*inset);
        let split = headers.len().min(tree.children.len());
        let (header_trees, body_tree) = tree.children.split_at_mut(split);
        let measured = measure_headers(headers, header_trees, widths, header_height, renderer);

        let indicator = shared.indicator.map(|metrics| Length::Fixed(metrics.size));
        let all_widths: Vec<Length> = indicator
            .into_iter()
            .chain(widths.iter().copied())
            .collect();
        let all_measured: Vec<f32> = indicator.map(|_| 0.0).into_iter().chain(measured).collect();

        let (columns, content_width) = spans(
            limits.max().width,
            &all_widths,
            &all_measured,
            cell_padding_x,
            inset,
        );
        let table_width = sanitize_non_negative(
            limits
                .resolve(*width, Length::Shrink, Size::new(content_width, 0.0))
                .width,
        );

        let first = usize::from(shared.indicator.is_some());
        let mut nodes: Vec<layout::Node> = headers
            .iter_mut()
            .zip(header_trees.iter_mut())
            .zip(&shared.aligns)
            .enumerate()
            .map(|(column, ((header, child), (align_x, _)))| {
                let span = columns.get(first + column).copied().unwrap_or_default();
                let space = Size::new(span.width.max(0.0), header_height);
                let mut node = header.as_widget_mut().layout(
                    child,
                    renderer,
                    &layout::Limits::new(Size::ZERO, space),
                );
                node.move_to_mut((span.x + inset.left, 0.0));
                node.align_mut(Alignment::from(*align_x), Alignment::Center, space);
                node
            })
            .collect();

        *shared.spans.borrow_mut() = columns;

        let body_max_height = body_max_height(
            *scrolls,
            &limits,
            *width,
            *height,
            table_width,
            header_height,
            data.count,
            row_height,
            inset,
        );

        let body_node = match body_tree.first_mut() {
            Some(body_tree) => body
                .as_widget_mut()
                .layout(
                    body_tree,
                    renderer,
                    &layout::Limits::new(Size::ZERO, Size::new(table_width, body_max_height)),
                )
                .move_to((0.0, header_height)),
            None => layout::Node::new(Size::ZERO).move_to((0.0, header_height)),
        };

        let size = limits.resolve(
            *width,
            *height,
            Size::new(table_width, header_height + body_node.size().height),
        );

        nodes.push(body_node);
        layout::Node::with_children(size, nodes)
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
        let header_count = self.parts.headers.len();
        let Tree {
            state, children, ..
        } = tree;
        let split = header_count.min(children.len());
        let (header_trees, body_trees) = children.split_at_mut(split);
        let body_layout = layout.children().nth(header_count);

        for ((header, child), layout) in self
            .parts
            .headers
            .iter_mut()
            .zip(header_trees.iter_mut())
            .zip(layout.children())
        {
            header.as_widget_mut().update(
                child, event, layout, cursor, renderer, clipboard, shell, viewport,
            );
        }

        if let (Some(body_tree), Some(body_layout)) = (body_trees.first_mut(), body_layout) {
            self.parts.body.as_widget_mut().update(
                body_tree,
                event,
                body_layout,
                cursor,
                renderer,
                clipboard,
                shell,
                viewport,
            );
        }

        let state = state.downcast_mut::<State>();
        let mut moved = None;

        state.focus_on_press(event, cursor.is_over(layout.bounds()), shell);

        if let Some(row) = self.parts.shared.pressed.take() {
            state.active = Some(row);
        }

        if let Some(row) = state.request.0.take()
            && let Some(last) = self.parts.data.count.checked_sub(1)
        {
            let row = row.min(last);
            state.active = Some(row);
            moved = Some(row);

            state.keyboard = true;

            shell.request_redraw();
        }

        if state.focus.focused
            && !shell.is_event_captured()
            && let Event::Keyboard(keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(named),
                ..
            }) = event
        {
            let visible = if self.parts.scrolls {
                body_layout.map_or(0.0, |body| body.bounds().height)
            } else {
                viewport.height
            };
            let page = page_size(visible, self.parts.row_height, self.parts.data.count);

            match named {
                key::Named::Enter | key::Named::Space => {
                    if let Some(row) = state.active
                        && row < self.parts.data.count
                        && let Some(message) = (self.parts.data.meta)(row).on_press
                    {
                        shell.publish(message);
                    }
                    state.keyboard = true;
                    shell.capture_event();
                }
                key::Named::Escape => {
                    state.focus.focused = false;
                    shell.capture_event();
                    shell.request_redraw();
                }
                named => {
                    if let Some(row) = self.navigate(state.active, *named, page) {
                        state.active = Some(row);
                        moved = Some(row);

                        state.keyboard = true;

                        shell.capture_event();
                        shell.request_redraw();
                    }
                }
            }
        }

        if let (Some(row), Some(body_tree), Some(body_layout)) =
            (moved, body_trees.first_mut(), body_layout)
        {
            self.ensure_visible(body_tree, body_layout, renderer, row);
        }

        if let Some(key_of) = &self.parts.key_of {
            state.active_key = state
                .active
                .filter(|&row| row < self.parts.data.count)
                .map(|row| key_of(row));
        }

        self.parts.shared.keyboard.set(state.keyboard);
        self.parts.shared.active.set(state.active);
        self.parts.shared.focused.set(state.focus.focused);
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
        let bounds = layout.bounds();
        let paint = theme.style(&self.parts.shared.class, Status::default());
        let header_count = self.parts.headers.len();

        let state = tree.state.downcast_ref::<State>();

        self.parts.shared.keyboard.set(state.keyboard);
        self.parts.shared.active.set(state.active);
        self.parts.shared.focused.set(state.focus.focused);

        if let Some(background) = paint.background {
            fill_snapped_quad(
                renderer,
                bounds,
                iced::Border {
                    radius: paint.border.radius,
                    ..iced::Border::default()
                },
                background,
            );
        }

        let header = Rectangle {
            height: self.parts.header_height,
            ..bounds
        };

        if let Some(background) = paint.header_background {
            fill_snapped_quad(
                renderer,
                header,
                iced::Border {
                    radius: Radius {
                        bottom_left: 0.0,
                        bottom_right: 0.0,
                        ..paint.border.radius
                    },
                    ..iced::Border::default()
                },
                background,
            );
        }

        let header_style = renderer::Style {
            text_color: paint.header_text,
        };

        for ((header, child), layout) in self
            .parts
            .headers
            .iter()
            .zip(&tree.children)
            .zip(layout.children())
        {
            header.as_widget().draw(
                child,
                renderer,
                theme,
                &header_style,
                layout,
                cursor,
                viewport,
            );
        }

        fill_snapped_quad(
            renderer,
            Rectangle {
                y: header.y + header.height - 1.0,
                height: 1.0,
                ..header
            },
            iced::Border::default(),
            Background::Color(paint.divider),
        );

        if let (Some(body_tree), Some(body_layout)) = (
            tree.children.get(header_count),
            layout.children().nth(header_count),
        ) {
            self.parts.body.as_widget().draw(
                body_tree,
                renderer,
                theme,
                style,
                body_layout,
                cursor,
                viewport,
            );
        }

        if paint.border.width > 0.0 {
            fill_snapped_quad(
                renderer,
                bounds,
                paint.border,
                Background::Color(Color::TRANSPARENT),
            );
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.parts
            .headers
            .iter()
            .chain(std::iter::once(&self.parts.body))
            .zip(&tree.children)
            .zip(layout.children())
            .map(|((child, state), layout)| {
                child
                    .as_widget()
                    .mouse_interaction(state, layout, cursor, viewport, renderer)
            })
            .max()
            .unwrap_or_default()
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let Tree {
            state, children, ..
        } = tree;
        let state = state.downcast_mut::<State>();
        let bounds = layout.bounds();

        operation.focusable(self.parts.id.as_ref(), bounds, &mut state.focus);
        operation.custom(self.parts.id.as_ref(), bounds, &mut state.request);

        operation.traverse(&mut |operation| {
            for ((child, state), layout) in self
                .parts
                .headers
                .iter_mut()
                .chain(std::iter::once(&mut self.parts.body))
                .zip(children.iter_mut())
                .zip(layout.children())
            {
                child
                    .as_widget_mut()
                    .operate(state, layout, renderer, operation);
            }
        });
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let children: Vec<_> = self
            .parts
            .headers
            .iter_mut()
            .chain(std::iter::once(&mut self.parts.body))
            .zip(tree.children.iter_mut())
            .zip(layout.children())
            .filter_map(|((child, state), layout)| {
                child
                    .as_widget_mut()
                    .overlay(state, layout, renderer, viewport, translation)
            })
            .collect();

        (!children.is_empty()).then(|| overlay::Group::with_children(children).overlay())
    }
}

fn fill_snapped_quad<Renderer: iced::advanced::Renderer>(
    renderer: &mut Renderer,
    bounds: Rectangle,
    border: iced::Border,
    background: Background,
) {
    renderer.fill_quad(
        renderer::Quad {
            bounds,
            border,
            snap: true,
            ..renderer::Quad::default()
        },
        background,
    );
}

#[cfg(test)]
mod tests {
    use super::page_size;

    #[test]
    fn page_size_never_overflows_on_zero_negative_or_non_finite_heights() {
        for row_height in [0.0, -5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for visible in [0.0, -10.0, 300.0, f32::NAN, f32::INFINITY] {
                let page = page_size(visible, row_height, 50);
                assert!((1..=50).contains(&page), "got {page}");
                assert_eq!(49_usize.saturating_add(page).min(49), 49);
            }
        }
    }
}
