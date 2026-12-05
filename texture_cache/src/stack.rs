//! Content on top of other content, its layers marked as stacking.
//!
//! The same widget as `iced::widget::Stack` (adapted from `iced_widget`
//! 0.14, MIT), with one difference: the layer it opens for every child after
//! the first, which only orders that child over the ones before, is opened
//! through [`TextureRenderer::with_stacking_layer`], so a renderer can tell
//! it from a clip. Inside a [`Layer`](crate::Layer)'s content, a layer that
//! is a member of the one around overflows this stack's viewport, as CSS's
//! `overflow: visible` does; under `iced::widget::Stack`, whose layers the
//! renderer cannot tell from clips, it is cut at the viewport. Every other
//! renderer draws the two alike.
use iced_core::layout;
use iced_core::mouse;
use iced_core::overlay;
use iced_core::renderer;
use iced_core::widget::{Operation, Tree};
use iced_core::{
    Clipboard, Element, Event, Layout, Length, Rectangle, Shell, Size, Vector, Widget,
};

use crate::record::TextureRenderer;

/// The tree tag of a [`Stack`]: see `Widget::tag`.
struct StackTag;

/// A container that displays children on top of each other; see the module.
///
/// The first [`Element`] dictates the intrinsic [`Size`] of a [`Stack`] and
/// is displayed as the base layer. Every consecutive [`Element`] is rendered
/// on top, on a stacking layer of its own: it clips nothing a layer's member
/// keeps (unless [`clip`](Self::clip) asks for it).
///
/// [`push_under`](Self::push_under) pushes an [`Element`] under the current
/// [`Stack`] without affecting its intrinsic [`Size`].
pub struct Stack<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer> {
    width: Length,
    height: Length,
    children: Vec<Element<'a, Message, Theme, Renderer>>,
    clip: bool,
    base_layer: usize,
}

impl<'a, Message, Theme, Renderer> Stack<'a, Message, Theme, Renderer>
where
    Renderer: iced_core::Renderer,
{
    /// An empty [`Stack`].
    #[must_use]
    pub fn new() -> Self {
        Self::from_vec(Vec::new())
    }

    /// An empty [`Stack`] with room for `capacity` children.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::from_vec(Vec::with_capacity(capacity))
    }

    /// A [`Stack`] of `children`.
    #[must_use]
    pub fn with_children(
        children: impl IntoIterator<Item = Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        let iterator = children.into_iter();
        Self::with_capacity(iterator.size_hint().0).extend(iterator)
    }

    /// A [`Stack`] of an already allocated [`Vec`], not inspected: with a
    /// child of [`Length::Fill`], set [`width`](Self::width) or
    /// [`height`](Self::height) accordingly.
    #[must_use]
    pub fn from_vec(children: Vec<Element<'a, Message, Theme, Renderer>>) -> Self {
        Self {
            width: Length::Shrink,
            height: Length::Shrink,
            children,
            clip: false,
            base_layer: 0,
        }
    }

    /// Sets the width.
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Sets the height.
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = height.into();
        self
    }

    /// Adds an element on top.
    #[must_use]
    pub fn push(mut self, child: impl Into<Element<'a, Message, Theme, Renderer>>) -> Self {
        let child = child.into();
        let child_size = child.as_widget().size_hint();
        if !child_size.is_void() {
            if self.children.is_empty() {
                self.width = self.width.enclose(child_size.width);
                self.height = self.height.enclose(child_size.height);
            }
            self.children.push(child);
        }
        self
    }

    /// Adds an element under the stack, not affecting its intrinsic size.
    #[must_use]
    pub fn push_under(mut self, child: impl Into<Element<'a, Message, Theme, Renderer>>) -> Self {
        self.children.insert(0, child.into());
        self.base_layer += 1;
        self
    }

    /// Adds `children` on top.
    #[must_use]
    pub fn extend(
        self,
        children: impl IntoIterator<Item = Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        children.into_iter().fold(self, Self::push)
    }

    /// Whether the stack clips what overflows its bounds: its layers are
    /// then real clips, cutting a layer's members too. Off by default.
    #[must_use]
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }
}

impl<Message, Theme, Renderer> std::fmt::Debug for Stack<'_, Message, Theme, Renderer> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stack")
            .field("children", &self.children.len())
            .field("clip", &self.clip)
            .finish_non_exhaustive()
    }
}

impl<Message, Renderer> Default for Stack<'_, Message, iced_core::Theme, Renderer>
where
    Renderer: iced_core::Renderer,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, Message, Theme, Renderer> Stack<'a, Message, Theme, Renderer>
where
    Renderer: iced_core::Renderer + TextureRenderer,
{
    /// Draws each child inside a clip when clipping is enabled. Otherwise
    /// only children after the first need a stacking layer.
    #[allow(clippy::too_many_arguments)]
    fn draw_layers(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let layers_under = if cursor.is_over(layout.bounds()) {
            self.children
                .iter()
                .rev()
                .zip(tree.children.iter().rev())
                .zip(layout.children().rev())
                .position(|((layer, tree), layout)| {
                    layer
                        .as_widget()
                        .mouse_interaction(tree, layout, cursor, viewport, renderer)
                        != mouse::Interaction::None
                })
                .map(|i| self.children.len() - i - 1)
                .unwrap_or_default()
        } else {
            0
        };
        let clip = self.clip;
        let mut draw_layer = |i: usize,
                              layer: &Element<'a, Message, Theme, Renderer>,
                              tree: &Tree,
                              layout: Layout<'_>,
                              cursor: mouse::Cursor| {
            let draw = |renderer: &mut Renderer| {
                layer
                    .as_widget()
                    .draw(tree, renderer, theme, style, layout, cursor, viewport);
            };
            if clip {
                // Even the first child can paint past its layout bounds.
                crate::report::clip_to_viewport(renderer, viewport, draw);
            } else if i == 0 {
                draw(renderer);
            } else {
                // Only to order the child over those before it.
                renderer.with_stacking_layer(*viewport, draw);
            }
        };
        let mut layers = self
            .children
            .iter()
            .zip(&tree.children)
            .zip(layout.children())
            .enumerate();
        let layers = layers.by_ref();
        for (i, ((layer, tree), layout)) in layers.take(layers_under) {
            draw_layer(i, layer, tree, layout, mouse::Cursor::Unavailable);
        }
        for (i, ((layer, tree), layout)) in layers {
            draw_layer(i, layer, tree, layout, cursor);
        }
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Stack<'_, Message, Theme, Renderer>
where
    Renderer: iced_core::Renderer + TextureRenderer,
{
    fn tag(&self) -> iced_core::widget::tree::Tag {
        // Not iced's `Stack`: swapping one for the other is a new subtree,
        // its layers new members that reach the layer around — whose clips
        // between it and them changed.
        iced_core::widget::tree::Tag::of::<StackTag>()
    }

    fn state(&self) -> iced_core::widget::tree::State {
        iced_core::widget::tree::State::new(crate::pointer::ClipContacts::default())
    }

    fn children(&self) -> Vec<Tree> {
        self.children.iter().map(Tree::new).collect()
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(&self.children);
    }

    fn size(&self) -> Size<Length> {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let limits = limits.width(self.width).height(self.height);
        if self.children.len() <= self.base_layer {
            return layout::Node::new(limits.resolve(self.width, self.height, Size::ZERO));
        }
        let base = self.children[self.base_layer].as_widget_mut().layout(
            &mut tree.children[self.base_layer],
            renderer,
            &limits,
        );
        let size = limits.resolve(self.width, self.height, base.size());
        let limits = layout::Limits::new(Size::ZERO, size);
        let (under, above) = self.children.split_at_mut(self.base_layer);
        let (tree_under, tree_above) = tree.children.split_at_mut(self.base_layer);
        let nodes = under
            .iter_mut()
            .zip(tree_under)
            .map(|(layer, tree)| layer.as_widget_mut().layout(tree, renderer, &limits))
            .chain(std::iter::once(base))
            .chain(
                above[1..]
                    .iter_mut()
                    .zip(&mut tree_above[1..])
                    .map(|(layer, tree)| layer.as_widget_mut().layout(tree, renderer, &limits)),
            )
            .collect();
        layout::Node::with_children(size, nodes)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        operation.container(None, layout.bounds());
        crate::report::operate(self, tree, layout, renderer, operation);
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
        if self.children.is_empty() {
            return;
        }
        let clip;
        let (event, mut cursor, viewport) = if self.clip {
            clip = layout.bounds().intersection(viewport).unwrap_or_default();
            let contacts = tree.state.downcast_mut::<crate::pointer::ClipContacts>();
            let (event, cursor) = contacts.route(event, cursor, clip);
            (event, cursor, &clip)
        } else {
            (event, cursor, viewport)
        };
        let is_over = cursor.is_over(layout.bounds());
        let end = self.children.len() - 1;
        for (i, ((child, tree), layout)) in self
            .children
            .iter_mut()
            .rev()
            .zip(tree.children.iter_mut().rev())
            .zip(layout.children().rev())
            .enumerate()
        {
            child.as_widget_mut().update(
                tree, event, layout, cursor, renderer, clipboard, shell, viewport,
            );
            if shell.is_event_captured() {
                return;
            }
            if i < end && is_over && !cursor.is_levitating() {
                let interaction = child
                    .as_widget()
                    .mouse_interaction(tree, layout, cursor, viewport, renderer);
                if interaction != mouse::Interaction::None {
                    cursor = cursor.levitate();
                }
            }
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
        let clip;
        let viewport = if self.clip {
            clip = layout.bounds().intersection(viewport).unwrap_or_default();
            if !cursor.is_over(clip) {
                return mouse::Interaction::None;
            }
            &clip
        } else {
            viewport
        };
        self.children
            .iter()
            .rev()
            .zip(tree.children.iter().rev())
            .zip(layout.children().rev())
            .map(|((child, tree), layout)| {
                child
                    .as_widget()
                    .mouse_interaction(tree, layout, cursor, viewport, renderer)
            })
            .find(|&interaction| interaction != mouse::Interaction::None)
            .unwrap_or_default()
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
        let Some(intersection) = bounds.intersection(viewport) else {
            return;
        };
        let clip = self.clip;
        let cursor = if clip {
            crate::pointer::clipped_cursor(cursor, intersection)
        } else {
            cursor
        };
        // Cut to its bounds when asked to clip: a narrowed viewport, handed
        // through `report::hand` so that a culled pass keeps the full one.
        crate::report::hand(
            renderer,
            viewport,
            |viewport| {
                if clip {
                    bounds.intersection(viewport)
                } else {
                    Some(*viewport)
                }
            },
            |renderer, viewport| {
                self.draw_layers(tree, renderer, theme, style, layout, cursor, viewport);
            },
        );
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

impl<Message, Theme, Renderer> crate::report::DrawReporting<Renderer>
    for Stack<'_, Message, Theme, Renderer>
where
    Renderer: iced_core::Renderer + TextureRenderer,
{
    /// A clipping stack draws every child inside the intersection of its
    /// bounds and the viewport. An overflowing stack only tests whether
    /// its bounds meet the viewport before drawing the children.
    fn draw_report(&self, _tree: &Tree, layout: Layout<'_>) -> crate::report::DrawReport {
        let bounds = layout.bounds();
        crate::report::DrawReport::new().children(layout.children().map(|_| {
            let child = crate::report::ChildReport::new();
            if self.clip {
                child.clipped_to(bounds)
            } else {
                child.culled_by(bounds)
            }
        }))
    }

    fn operate_child(
        &mut self,
        index: usize,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        if let (Some(child), Some(layout)) =
            (self.children.get_mut(index), layout.children().nth(index))
        {
            child
                .as_widget_mut()
                .operate(&mut tree.children[index], layout, renderer, operation);
        }
    }
}

impl<'a, Message, Theme, Renderer> From<Stack<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: iced_core::Renderer + TextureRenderer + 'a,
{
    fn from(stack: Stack<'a, Message, Theme, Renderer>) -> Self {
        Self::new(stack)
    }
}

/// A [`Stack`] of `children`; see the module.
#[must_use]
pub fn stack<'a, Message, Theme, Renderer>(
    children: impl IntoIterator<Item = Element<'a, Message, Theme, Renderer>>,
) -> Stack<'a, Message, Theme, Renderer>
where
    Renderer: iced_core::Renderer,
{
    Stack::with_children(children)
}

/// A [`Stack`] of the given children: luminate's, its layers marked as
/// stacking (see [`Stack`]).
#[macro_export]
macro_rules! stack {
    () => (
        $crate::Stack::new()
    );
    ($($x:expr),+ $(,)?) => (
        $crate::Stack::with_children([$($crate::__private::Element::from($x)),+])
    );
}
