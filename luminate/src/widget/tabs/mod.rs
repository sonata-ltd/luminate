//! A segmented tab bar with an animated selection backing.
//!
//! The bar is focusable: a click or a focus operation focuses it, and while
//! focused, Left/Right select the neighbouring tab and Home/End the first
//! and last one (each through `on_select`).

use iced::{
    Border, Color, Event, Length, Padding, Pixels, Rectangle, Shadow, Size, Vector,
    advanced::{
        Layout, Widget, layout, mouse, overlay,
        renderer::{self, Quad},
        widget::{Id, Tree, operation::Focusable, tree},
    },
    border::Radius,
    keyboard::{self, key::Named},
    touch,
};
use iced_animate::{Anim, Motion, MotionKey, curves::QUICK};

use crate::widget::sanitize::non_negative;
use crate::widget::tabs::separator::SeparatorState;

mod separator;

/// Colours a [`Tabs`] bar is drawn with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    /// Fill of the bar.
    pub background: Color,
    /// Outline of the bar.
    pub border_color: Color,
    /// Fill of the selection backing under the active tab.
    pub backing: Color,
    /// Shadow of the selection backing.
    pub backing_shadow: Shadow,
    /// Colour of the line between two inactive neighbours.
    pub separator: Color,
    /// Outline of the bar while it has keyboard focus.
    pub focus_ring: Color,
}

/// Computes the [`Style`].
pub type StyleFn<'a, Theme> = Box<dyn Fn(&Theme) -> Style + 'a>;

/// A theme that can style this widget. Implemented by Luminate's
/// [`Theme`](crate::Theme), from its tokens (`theme/catalog.rs`).
pub trait Catalog {
    /// The item class of the [`Catalog`].
    type Class<'a>;

    /// The default class produced by the [`Catalog`].
    fn default<'a>() -> Self::Class<'a>;

    /// The [`Style`] of a class.
    fn style(&self, class: &Self::Class<'_>) -> Style;
}

const DEFAULT_PADDING: f32 = 4.0;
const DEFAULT_SPACING: f32 = 5.0;
const DEFAULT_RADIUS: f32 = 8.0;
const DEFAULT_BACKING_RADIUS: f32 = 5.0;

/// Width of the line drawn between two tabs.
const SEPARATOR_WIDTH: f32 = 1.0;

/// How far a separator stops short of the bar's top and bottom edges.
const SEPARATOR_INSET: f32 = 7.0;

/// A segmented tab bar: the children side by side, the one at
/// [`active`](Tabs::active) on a backing that glides between tabs.
///
/// Indices are the caller's: every child pushed is a tab, so
/// [`on_select`](Tabs::on_select) and [`active`](Tabs::active) count the same
/// children the application handed in.
pub struct Tabs<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer>
where
    Theme: Catalog,
{
    children: Vec<iced::Element<'a, Message, Theme, Renderer>>,
    width: Length,
    height: Length,
    active_index: usize,
    on_select: Option<Box<dyn Fn(usize) -> Message + 'a>>,
    motion: Option<Motion>,
    padding: f32,
    spacing: f32,
    radius: f32,
    backing_radius: f32,
    id: Option<Id>,
    class: Theme::Class<'a>,
}

impl<Message, Theme, Renderer> std::fmt::Debug for Tabs<'_, Message, Theme, Renderer>
where
    Theme: Catalog,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tabs")
            .field("children", &self.children.len())
            .field("width", &self.width)
            .field("height", &self.height)
            .field("active_index", &self.active_index)
            .field("motion", &self.motion)
            .field("padding", &self.padding)
            .field("spacing", &self.spacing)
            .field("radius", &self.radius)
            .field("backing_radius", &self.backing_radius)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct State {
    backing_pos_key: MotionKey,
    backing_pos: Anim<f32>,

    backing_width_key: MotionKey,
    backing_width: Anim<f32>,

    backing_target_position: Option<f32>,
    backing_target_width: Option<f32>,

    separators: Vec<SeparatorState>,

    focus: Focus,
}

/// Keyboard focus of the bar; the ring shows only while the keyboard drives
/// it (after a focus operation or a key press), not after a click.
#[derive(Debug, Default)]
struct Focus {
    focused: bool,
    keyboard: bool,
}

impl Focusable for Focus {
    fn is_focused(&self) -> bool {
        self.focused
    }

    fn focus(&mut self) {
        self.focused = true;
        self.keyboard = true;
    }

    fn unfocus(&mut self) {
        self.focused = false;
        self.keyboard = false;
    }
}

impl State {
    fn new() -> Self {
        Self {
            backing_pos_key: MotionKey::unique(),
            backing_pos: Anim::constant(0.0),

            backing_width_key: MotionKey::unique(),
            backing_width: Anim::constant(0.0),

            backing_target_position: None,
            backing_target_width: None,

            separators: Vec::new(),

            focus: Focus::default(),
        }
    }

    fn retarget(&mut self, motion: Option<&Motion>, pos: f32, width: f32) {
        let pos = pos.clamp(0.0, 1.0);
        let width = width.clamp(0.0, 1.0);

        let position_changed = self
            .backing_target_position
            .is_none_or(|target| (target - pos).abs() > f32::EPSILON);

        let width_changed = self
            .backing_target_width
            .is_none_or(|target| (target - width).abs() > f32::EPSILON);

        if !position_changed && !width_changed {
            return;
        }

        self.backing_target_position = Some(pos);
        self.backing_target_width = Some(width);

        if let Some(motion) = motion {
            self.backing_pos = motion.to(self.backing_pos_key, QUICK, pos);
            self.backing_width = motion.to(self.backing_width_key, QUICK, width);
        } else {
            self.backing_pos = Anim::constant(pos);
            self.backing_width = Anim::constant(width);
        }
    }

    fn position(&self) -> f32 {
        self.backing_pos.get().clamp(0.0, 1.0)
    }

    fn width(&self) -> f32 {
        self.backing_width.get().clamp(0.0, 1.0)
    }

    fn sync_separators(&mut self, motion: Option<&Motion>, tabs_len: usize, active_index: usize) {
        let count = tabs_len.saturating_sub(1);

        if self.separators.len() != count {
            self.separators.resize_with(count, SeparatorState::new);
        }

        for (i, separator) in self.separators.iter_mut().enumerate() {
            let neighbor_active = active_index == i || active_index == i + 1;
            let target = if neighbor_active { 0.0 } else { 1.0 };
            separator.retarget(motion, target);
        }
    }
}

impl<'a, Message, Theme, Renderer> Tabs<'a, Message, Theme, Renderer>
where
    Theme: Catalog,
    Renderer: renderer::Renderer,
{
    /// Creates an empty [`Tabs`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_children(Vec::new())
    }

    /// Creates a [`Tabs`] with the given tabs.
    #[must_use]
    pub fn with_children(
        children: impl IntoIterator<Item = iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        Self {
            children: Vec::new(),
            width: Length::Fill,
            height: Length::Shrink,
            active_index: 0,
            motion: None,
            on_select: None,
            padding: DEFAULT_PADDING,
            spacing: DEFAULT_SPACING,
            radius: DEFAULT_RADIUS,
            backing_radius: DEFAULT_BACKING_RADIUS,
            id: None,
            class: Theme::default(),
        }
        .extend(children)
    }

    /// Adds a tab. Every child is a tab, even an empty one, so indices stay
    /// the caller's.
    #[must_use]
    pub fn push(mut self, child: impl Into<iced::Element<'a, Message, Theme, Renderer>>) -> Self {
        let child = child.into();
        let size = child.as_widget().size_hint();

        self.height = self.height.enclose(size.height);
        self.children.push(child);

        self
    }

    /// Adds every tab in `children`, as [`push`](Self::push) does.
    #[must_use]
    pub fn extend(
        self,
        children: impl IntoIterator<Item = iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        children.into_iter().fold(self, Self::push)
    }

    /// Selects the tab at index `i` (clamped to the last tab when the bar is
    /// laid out, so it may be called before or after the tabs are pushed).
    #[must_use]
    pub fn active(mut self, i: usize) -> Self {
        self.active_index = i;
        self
    }

    /// Sets the id, for focus operations.
    #[must_use]
    pub fn id(mut self, id: impl Into<Id>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// The selected index, clamped to the tabs there are.
    fn active_index(&self) -> usize {
        self.active_index.min(self.children.len().saturating_sub(1))
    }

    /// The message produced when a tab is pressed, given its index.
    #[must_use]
    pub fn on_select(mut self, on_select: impl Fn(usize) -> Message + 'a) -> Self {
        self.on_select = Some(Box::new(on_select));
        self
    }

    /// Animates the selection backing and the separators through `motion`.
    /// Without one they jump.
    #[must_use]
    pub fn motion(mut self, motion: Motion) -> Self {
        self.motion = Some(motion);
        self
    }

    /// Sets the width of the bar (default `Fill`).
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Padding between the bar's edge and the tabs; also the inset of the
    /// selection backing (default 4).
    #[must_use]
    pub fn padding(mut self, padding: impl Into<Pixels>) -> Self {
        self.padding = non_negative(padding.into().0);
        self
    }

    /// Gap between neighbouring tabs (default 5).
    #[must_use]
    pub fn spacing(mut self, spacing: impl Into<Pixels>) -> Self {
        self.spacing = non_negative(spacing.into().0);
        self
    }

    /// Corner radius of the bar (default 8).
    #[must_use]
    pub fn radius(mut self, radius: impl Into<Pixels>) -> Self {
        self.radius = non_negative(radius.into().0);
        self
    }

    /// Corner radius of the selection backing (default 5).
    #[must_use]
    pub fn backing_radius(mut self, radius: impl Into<Pixels>) -> Self {
        self.backing_radius = non_negative(radius.into().0);
        self
    }

    /// Sets the style of the bar from a closure.
    #[must_use]
    pub fn style(mut self, style: impl Fn(&Theme) -> Style + 'a) -> Self
    where
        Theme::Class<'a>: From<StyleFn<'a, Theme>>,
    {
        self.class = (Box::new(style) as StyleFn<'a, Theme>).into();
        self
    }

    /// Uses a class from the theme's catalog.
    #[must_use]
    pub fn class(mut self, class: impl Into<Theme::Class<'a>>) -> Self {
        self.class = class.into();
        self
    }

    fn backing_geometry(tabs: iced::Rectangle, tab: iced::Rectangle) -> (f32, f32) {
        if tabs.width <= 0.0 {
            return (0.0, 0.0);
        }

        let pos = (tab.x - tabs.x) / tabs.width;
        let width = tab.width / tabs.width;

        (pos.clamp(0.0, 1.0), width.clamp(0.0, 1.0))
    }
}

impl<Message, Theme, Renderer> Default for Tabs<'_, Message, Theme, Renderer>
where
    Theme: Catalog,
    Renderer: renderer::Renderer,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Tabs<'_, Message, Theme, Renderer>
where
    Theme: Catalog,
    Renderer: renderer::Renderer,
{
    fn size(&self) -> iced::Size<Length> {
        Size::new(self.width, self.height)
    }

    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new())
    }

    fn children(&self) -> Vec<tree::Tree> {
        self.children.iter().map(Tree::new).collect()
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(&self.children);
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: iced::advanced::Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn iced::advanced::widget::Operation,
    ) {
        let state = tree.state.downcast_mut::<State>();
        operation.focusable(self.id.as_ref(), layout.bounds(), &mut state.focus);
        operation.container(self.id.as_ref(), layout.bounds());
        operation.traverse(&mut |operation| {
            for ((child, tree), layout) in self
                .children
                .iter_mut()
                .zip(&mut tree.children)
                .zip(layout.children())
            {
                child
                    .as_widget_mut()
                    .operate(tree, layout, renderer, operation);
            }
        });
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &iced::Event,
        layout: iced::advanced::Layout<'_>,
        cursor: iced::advanced::mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn iced::advanced::Clipboard,
        shell: &mut iced::advanced::Shell<'_, Message>,
        viewport: &iced::Rectangle,
    ) {
        // A finger selects a tab as a click does: the children are usually
        // plain text, with no press handling of their own to fall back on.
        // The hit test reads the cursor, which the runtime moves to a touch
        // as well, never the event's own position: an ancestor scrollable
        // translates the cursor into the layout's coordinates and passes
        // the event on untouched.
        let is_press = matches!(
            event,
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                | Event::Touch(touch::Event::FingerPressed { .. })
        );

        if is_press {
            let state = tree.state.downcast_mut::<State>();
            let inside = cursor.is_over(layout.bounds());
            if state.focus.focused != inside || state.focus.keyboard {
                state.focus.focused = inside;
                state.focus.keyboard = false;
                shell.request_redraw();
            }
        }

        if is_press && let Some(on_select) = &self.on_select {
            for (index, child_layout) in layout.children().enumerate() {
                if cursor.is_over(child_layout.bounds()) {
                    shell.capture_event();
                    shell.publish(on_select(index));
                }
            }
        }

        if let Event::Keyboard(keyboard::Event::KeyPressed { key, modifiers, .. }) = event
            && !shell.is_event_captured()
            && tree.state.downcast_ref::<State>().focus.focused
            && let Some(on_select) = &self.on_select
            && let keyboard::Key::Named(named) = key
            && !modifiers.command()
            && !modifiers.alt()
        {
            let last = self.children.len().saturating_sub(1);
            let active = self.active_index();
            let target = match named {
                Named::ArrowLeft => Some(active.saturating_sub(1)),
                Named::ArrowRight => Some((active + 1).min(last)),
                Named::Home => Some(0),
                Named::End => Some(last),
                _ => None,
            };

            if let Some(target) = target
                && !self.children.is_empty()
            {
                let state = tree.state.downcast_mut::<State>();
                if !state.focus.keyboard {
                    state.focus.keyboard = true;
                    shell.request_redraw();
                }
                shell.capture_event();
                if target != active {
                    shell.publish(on_select(target));
                }
            }
        }

        for ((child, tree), child_layout) in self
            .children
            .iter_mut()
            .zip(&mut tree.children)
            .zip(layout.children())
        {
            child.as_widget_mut().update(
                tree,
                event,
                child_layout,
                cursor,
                renderer,
                clipboard,
                shell,
                viewport,
            );
        }
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &iced::advanced::layout::Limits,
    ) -> iced::advanced::layout::Node {
        let node = layout::flex::resolve(
            layout::flex::Axis::Horizontal,
            renderer,
            limits,
            self.width,
            self.height,
            Padding::from(self.padding),
            self.spacing,
            iced::Alignment::Center,
            &mut self.children,
            &mut tree.children,
        );

        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: node.size().width,
            height: node.size().height,
        };

        let active_index = self.active_index();

        if let Some(active_layout) = node.children().get(active_index) {
            let tab = active_layout.bounds();

            let (position, width) = Self::backing_geometry(bounds, tab);

            tree.state
                .downcast_mut::<State>()
                .retarget(self.motion.as_ref(), position, width);
        }

        tree.state.downcast_mut::<State>().sync_separators(
            self.motion.as_ref(),
            self.children.len(),
            active_index,
        );

        node
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: layout::Layout<'_>,
        cursor: iced::advanced::mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();

        let Some(visible) = bounds.intersection(viewport) else {
            return;
        };

        let state = tree.state.downcast_ref::<State>();
        let colors = theme.style(&self.class);

        let position = state.position();
        let width = state.width();

        let background = Rectangle {
            x: bounds.x,
            y: bounds.y,
            width: bounds.width,
            height: bounds.height,
        };

        // Draw background
        renderer.fill_quad(
            Quad {
                bounds: background,
                border: if state.focus.focused && state.focus.keyboard {
                    Border {
                        color: colors.focus_ring,
                        width: 2.0,
                        radius: Radius::from(self.radius),
                    }
                } else {
                    Border {
                        color: colors.border_color,
                        width: 1.0,
                        radius: Radius::from(self.radius),
                    }
                },
                snap: false,
                ..Default::default()
            },
            colors.background,
        );

        let backing = Rectangle {
            x: bounds.x + position * bounds.width,
            y: bounds.y + self.padding,
            width: width * bounds.width,
            height: (bounds.height - self.padding * 2.0).max(0.0),
        };

        // Draw separators
        let child_bounds: Vec<Rectangle> = layout.children().map(|l| l.bounds()).collect();

        for (i, pair) in child_bounds.windows(2).enumerate() {
            let opacity = state.separators.get(i).map_or(0.0, SeparatorState::value);

            if opacity <= 0.0 {
                continue;
            }

            let [left, right] = pair else { continue };
            let center_x = (left.x + left.width + right.x) / 2.0;

            let separator = Rectangle {
                x: center_x - SEPARATOR_WIDTH / 2.0,
                y: bounds.y + SEPARATOR_INSET,
                width: SEPARATOR_WIDTH,
                height: (bounds.height - SEPARATOR_INSET * 2.0).max(0.0),
            };

            renderer.fill_quad(
                Quad {
                    bounds: separator,
                    border: Border::default(),
                    snap: false,
                    ..Default::default()
                },
                Color {
                    a: colors.separator.a * opacity,
                    ..colors.separator
                },
            );
        }

        // Draw the backing first
        renderer.fill_quad(
            Quad {
                bounds: backing,
                border: Border {
                    color: Color::TRANSPARENT,
                    width: 0.0,
                    radius: Radius::from(self.backing_radius),
                },
                shadow: colors.backing_shadow,
                snap: false,
            },
            colors.backing,
        );

        for ((child, child_tree), child_layout) in self
            .children
            .iter()
            .zip(&tree.children)
            .zip(layout.children())
        {
            if !child_layout.bounds().intersects(&visible) {
                continue;
            }

            child.as_widget().draw(
                child_tree,
                renderer,
                theme,
                style,
                child_layout,
                cursor,
                &visible,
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
        self.children
            .iter()
            .zip(&tree.children)
            .zip(layout.children())
            .map(|((child, tree), layout)| {
                child
                    .as_widget()
                    .mouse_interaction(tree, layout, cursor, viewport, renderer)
            })
            .max()
            .unwrap_or_default()
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        overlay::from_children(
            &mut self.children,
            tree,
            layout,
            renderer,
            viewport,
            translation,
        )
    }
}

impl<'a, Message, Theme, Renderer> From<Tabs<'a, Message, Theme, Renderer>>
    for iced::Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: Catalog + 'a,
    Renderer: renderer::Renderer + 'a,
{
    fn from(tabs: Tabs<'a, Message, Theme, Renderer>) -> Self {
        Self::new(tabs)
    }
}

/// Creates a [`Tabs`] widget.
#[must_use]
pub fn tabs<'a, Message, Theme, Renderer>(
    children: impl IntoIterator<Item = iced::Element<'a, Message, Theme, Renderer>>,
) -> Tabs<'a, Message, Theme, Renderer>
where
    Theme: Catalog,
    Renderer: renderer::Renderer,
{
    Tabs::with_children(children)
}

#[cfg(test)]
mod tests {
    use iced::widget::text;
    use iced::{Point, Size};
    use iced_test::Simulator;

    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Select(usize);

    fn bar() -> iced::Element<'static, Select, crate::Theme, crate::Renderer> {
        tabs([text("One").into(), text("Two").into()])
            .on_select(Select)
            .into()
    }

    /// The centre of tab `index` in a bar laid out at 300 x 60.
    fn centre_of(index: usize) -> Point {
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        let label = if index == 0 { "One" } else { "Two" };
        let target = ui.find(label).expect("the tab is laid out");
        target.bounds().center()
    }

    #[test]
    fn a_click_selects_the_tab_under_it() {
        let at = centre_of(1);
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        ui.point_at(at);
        let _ = ui.simulate(iced_test::simulator::click());
        assert_eq!(ui.into_messages().collect::<Vec<_>>(), vec![Select(1)]);
    }

    /// Only mouse presses used to select: the tabs are plain text, so a
    /// finger had nothing at all to press.
    #[test]
    fn a_touch_selects_the_tab_under_it() {
        let at = centre_of(1);
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        // The runtime moves the cursor to a touch before delivering it.
        ui.point_at(at);
        let _ = ui.simulate([Event::Touch(touch::Event::FingerPressed {
            id: touch::Finger(0),
            position: at,
        })]);
        assert_eq!(ui.into_messages().collect::<Vec<_>>(), vec![Select(1)]);
    }

    /// An empty child is still a tab: the indices are the caller's.
    #[test]
    fn an_empty_tab_keeps_the_indices_of_the_others() {
        let bar = || -> iced::Element<'static, Select, crate::Theme, crate::Renderer> {
            tabs([
                iced::widget::Space::new().width(0).height(0).into(),
                text("One").into(),
            ])
            .on_select(Select)
            .into()
        };
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        let at = ui
            .find("One")
            .expect("the tab is laid out")
            .bounds()
            .center();
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        ui.point_at(at);
        let _ = ui.simulate(iced_test::simulator::click());
        assert_eq!(ui.into_messages().collect::<Vec<_>>(), vec![Select(1)]);
    }

    /// Once focused, the arrows, Home and End move the selection.
    #[test]
    fn the_keyboard_moves_the_selection_of_a_focused_bar() {
        let at = centre_of(0);
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        ui.point_at(at);
        let _ = ui.simulate(iced_test::simulator::click());
        let _ = ui.tap_key(keyboard::Key::Named(keyboard::key::Named::ArrowRight));
        let _ = ui.tap_key(keyboard::Key::Named(keyboard::key::Named::Home));
        let _ = ui.tap_key(keyboard::Key::Named(keyboard::key::Named::End));
        // The bar is not told the new selection (the application owns it),
        // so each key moves from tab 0, and Home (already there) publishes
        // nothing.
        assert_eq!(
            ui.into_messages().collect::<Vec<_>>(),
            vec![Select(0), Select(1), Select(1)]
        );
    }

    /// An unfocused bar leaves the keys to the rest of the window.
    #[test]
    fn an_unfocused_bar_ignores_the_keyboard() {
        let mut ui = Simulator::with_size(iced::Settings::default(), Size::new(300.0, 60.0), bar());
        let _ = ui.tap_key(keyboard::Key::Named(keyboard::key::Named::ArrowRight));
        assert_eq!(ui.into_messages().collect::<Vec<_>>(), Vec::<Select>::new());
    }

    /// Metrics that are not finite or are negative are taken as zero.
    #[test]
    fn metrics_are_sanitised() {
        let bar: Tabs<'_, Select> = Tabs::new()
            .padding(f32::NAN)
            .spacing(-4.0)
            .radius(f32::INFINITY)
            .backing_radius(-1.0);
        assert_eq!(
            (bar.padding, bar.spacing, bar.radius, bar.backing_radius),
            (0.0, 0.0, 0.0, 0.0)
        );
    }
}
