//! How a container draws its children, reported so that a
//! [`Layer`](crate::Layer) can find its members without drawing what is out
//! of view.
//!
//! # Why
//!
//! A layer's members (the layers inside its content) join it only while its
//! content is drawn: a member records itself where its own `draw` runs
//! (`Widget::operate` can find a member, but cannot draw it). A layer drawn
//! live, captured, or in tiles therefore used to draw *all* of its content,
//! out of view included, to find them. A layer whose whole content reports
//! how it draws now draws it for a *culled* viewport instead: the part of it
//! in view, widened to the layout boxes on the way to every member whose
//! transformed footprint is in view, so that those members' own `draw` runs.
//!
//! # The contract
//!
//! A reporting widget does two things, and they must agree:
//!
//! 1. In `operate`, it announces a [`DrawReport`] — for each child, in the
//!    order it draws them, what it does to the viewport and the renderer
//!    around that child ([`ChildReport`]) — through [`operate`], which calls
//!    `Operation::custom` with the report and a marker before each child.
//!    That is how the report crosses iced's erased widget interface: a
//!    [`Layer`](crate::Layer) runs its own operation over its content and
//!    downcasts what `custom` hands it. A widget implements
//!    [`DrawReporting`] and routes its `Widget::operate` through
//!    [`operate`]; implementing the trait alone reaches nothing.
//! 2. In `draw`, it hands each child the viewport the report says, through
//!    [`hand`], and opens a clip the report names only through [`clip`] (or
//!    [`clip_to_viewport`]). These keep, next to the culled viewport, the
//!    viewport a full traversal would have handed down at the same point,
//!    so that a clip opened under the culled viewport cuts members exactly
//!    as a full traversal's does: a narrower culling viewport never narrows
//!    (and never widens) a clip a member keeps.
//!
//! The [`Reported`] wrapper ([`reported`]) is the same contract as a widget:
//! it *does* what it reports — clips its content to its bounds
//! ([`Reported::clip`]), draws it translated ([`Reported::translate`]), or
//! neither ([`Reported::forwards_unchanged`]) — and its content is walked in
//! turn. It cannot vouch for its content: a clip opened inside the content
//! by a widget that does not report stays unknown.
//!
//! # What falls back
//!
//! Every layer not told its content is trusted (the default), and, in a
//! trusted one, anything not positively reported. A layer walks its content first; if
//! any widget in it that has children asks to traverse them without having
//! announced a report — every stock iced container (`column`, `row`,
//! `container`, `button`, `scrollable`, `stack`, `pane_grid`, `tooltip`, …),
//! or a third-party one — the layer draws its whole content, as before: it
//! still works, at the first-frame cost of a full traversal. A missing
//! report is never read as "no clip". Luminate's own [`Column`](crate::Column),
//! [`Row`](crate::Row), [`Grid`](crate::Grid),
//! [`keyed::Column`](crate::keyed::Column), [`Container`](crate::Container),
//! [`Button`](crate::Button), [`Scrollable`](crate::Scrollable),
//! [`Stack`](crate::Stack), [`Layer`](crate::Layer) and [`Reported`] report.
//!
//! # Trust: why culling is opt-in
//!
//! A widget can hand its tree tag, state, children, layout, `operate` and
//! drawing to its content (iced's `container`-like wrappers `pin`,
//! `themer`, `mouse_area`, `sensor`, `float`, `responsive`, `Element::map`
//! do, and any third-party widget may). Such a widget is invisible to every
//! walk and to every observation of a draw: nothing in iced's erased widget
//! interface tells it apart, and one that clips, translates or draws
//! differently only under a larger viewport behaves exactly like a
//! forwarder under a culled one. No check can prove it harmless. So a
//! [`Layer`](crate::Layer) draws its content culled only when told its
//! content is trusted — [`Layer::culled_discovery`](crate::Layer::culled_discovery),
//! off by default, whose documentation states the promise (no hidden
//! widget whose drawing depends on the viewport beyond skipping what lies
//! outside it; every widget painting within its layout box). Without it, a
//! layer traverses its content in full, which is always sound.
//!
//! # The safety net
//!
//! Within trusted content, a culled pass is still *checked* as it runs:
//! every member that joins must be one the reports predicted under the
//! culled viewport, in order, at the predicted translation, with no clip of
//! unknown provenance open between the layer and it, and every viewport a
//! reporting widget is handed must be the one the reports predicted.
//! Anything else discards the whole pass — its membership and its pixels
//! (a pass drawn on screen is captured first and shown only if sound) —
//! and the layer draws its content in full. The check catches what the
//! drawing shows; it cannot catch a hidden widget that behaves differently
//! only under the full viewport, which is what the trust promises away.
//!
//! # Refresh
//!
//! The walk runs on every `RedrawRequested` (an `operate` walk: no drawing,
//! no text, no canvas), and the layer's culled membership is found again
//! whenever what it reports changes: a layout change, a change of structure
//! (members added, removed or moved in the tree), a scroll offset (a
//! [`Scrollable`](crate::Scrollable) reports its translation), or a
//! report's [`generation`](DrawReport::generation) — the explicit hook a
//! custom widget bumps when something else its draw depends on changed. It
//! is found again, too, when a member's transformed footprint comes into
//! view, or the visible region leaves what the last culled pass covered.
//! The cost of a refresh is a culled pass, which can approach a full one: a
//! member far from where its transform shows it widens the pass by every
//! layout box on its way (see the design note's measurements).
//!
//! Content that is never in view is not drawn; content a culled widget
//! paints outside its own layout box (a shadow, overflowing text) is culled
//! with it, as iced's own containers cull it.
use std::any::Any;

use iced_core::layout::{self, Layout};
use iced_core::mouse;
use iced_core::overlay;
use iced_core::renderer;
use iced_core::widget::{Operation, Tree};
use iced_core::{
    Clipboard, Element, Event, InputMethod, Length, Rectangle, Shell, Size, Vector, Widget,
};

use crate::record::TextureRenderer;

/// One thing a container does around a child, in the order it does it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Step {
    /// The child is drawn only where `0` meets the viewport.
    Culled(Rectangle),
    /// The viewport is cut to `0`; nothing is drawn where they do not meet.
    Narrowed(Rectangle),
    /// The viewport is cut to `0` where they meet, and kept whole where
    /// they do not (iced's `button` with `clip(true)`).
    NarrowedOrKept(Rectangle),
    /// A clip over `0` cut to the viewport, which is cut alike; nothing is
    /// drawn where they do not meet.
    Clipped(Rectangle),
    /// The child is drawn translated by `0`, and the viewport moved back.
    Translated(Vector),
}

/// What a container does around one of its children when it draws it, in
/// the order it does it: see the [module](self).
///
/// Each setter appends a step; the steps apply in the order they are set.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChildReport {
    pub(crate) steps: Vec<Step>,
}

impl ChildReport {
    /// A child handed the viewport its container was handed, untouched.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The child is drawn only where `bounds` meets the viewport (iced's
    /// `column` culls each child by its own bounds, and itself by its own).
    #[must_use]
    pub fn culled_by(mut self, bounds: Rectangle) -> Self {
        self.steps.push(Step::Culled(bounds));
        self
    }

    /// The child is handed the viewport cut to `bounds`, and not drawn
    /// where they do not meet (a container that clips its viewport). No
    /// renderer clip is opened.
    #[must_use]
    pub fn narrowed_to(mut self, bounds: Rectangle) -> Self {
        self.steps.push(Step::Narrowed(bounds));
        self
    }

    /// The child is handed the viewport cut to `bounds` where they meet, and
    /// the viewport whole where they do not (iced's `button` with
    /// `clip(true)`, `button.rs:395`–`396`). No renderer clip is opened.
    #[must_use]
    pub fn narrowed_or_kept(mut self, bounds: Rectangle) -> Self {
        self.steps.push(Step::NarrowedOrKept(bounds));
        self
    }

    /// The child is drawn inside a clip over `bounds` cut to the viewport,
    /// opened through [`clip`], and handed that rectangle as its viewport;
    /// it is not drawn where they do not meet.
    #[must_use]
    pub fn clipped_to(mut self, bounds: Rectangle) -> Self {
        self.steps.push(Step::Clipped(bounds));
        self
    }

    /// The child is drawn under a translation by `offset`, and handed the
    /// viewport moved back by it, as a scrollable draws its content.
    #[must_use]
    pub fn translated_by(mut self, offset: Vector) -> Self {
        self.steps.push(Step::Translated(offset));
        self
    }
}

/// How a container draws its children: one [`ChildReport`] per child, in
/// the order it draws them, and a generation. See the [module](self).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DrawReport {
    pub(crate) children: Vec<ChildReport>,
    pub(crate) generation: u64,
}

impl DrawReport {
    /// A report of no children.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The next child.
    #[must_use]
    pub fn child(mut self, child: ChildReport) -> Self {
        self.children.push(child);
        self
    }

    /// The next children.
    #[must_use]
    pub fn children(mut self, children: impl IntoIterator<Item = ChildReport>) -> Self {
        self.children.extend(children);
        self
    }

    /// The explicit invalidation hook: a number the widget changes whenever
    /// something its drawing depends on changed that the rest of the report
    /// does not show. A layer finds its members again when it changes.
    #[must_use]
    pub fn generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }
}

/// A widget that reports how it draws its children: see the
/// [module](self).
///
/// Implementing the trait is not enough: the widget's `Widget::operate`
/// must call [`operate`] with it, which is how a layer, holding only an
/// erased `Element`, receives the report (through `Operation::custom`).
pub trait DrawReporting<Renderer> {
    /// How the widget, laid out at `layout`, draws its children now.
    fn draw_report(&self, tree: &Tree, layout: Layout<'_>) -> DrawReport;

    /// Runs `operation` over the child at `index` (as `Widget::operate`
    /// does over each child).
    fn operate_child(
        &mut self,
        index: usize,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    );
}

/// What a reporting widget hands an operation through `Operation::custom`.
#[derive(Debug)]
pub(crate) enum Announcement {
    /// The report of the widget about to traverse its children.
    Report(DrawReport),
    /// The child about to be operated on.
    Child(usize),
    /// A layer: a member of the layer walking, whose content is its own.
    Layer(std::rc::Rc<crate::node::Node>),
}

/// `Widget::operate` for a reporting widget: announces its report, then
/// operates on each child, announcing it first. Every other operation sees
/// a `custom` call it does not know (with no id) and a traversal of the
/// children, as for any container.
pub fn operate<W, Renderer>(
    widget: &mut W,
    tree: &mut Tree,
    layout: Layout<'_>,
    renderer: &Renderer,
    operation: &mut dyn Operation,
) where
    W: DrawReporting<Renderer> + ?Sized,
{
    let report = widget.draw_report(tree, layout);
    let count = report.children.len();
    let bounds = layout.bounds();
    announce(operation, bounds, Announcement::Report(report));
    operation.traverse(&mut |operation| {
        for index in 0..count {
            announce(operation, bounds, Announcement::Child(index));
            widget.operate_child(index, tree, layout, renderer, operation);
        }
    });
}

pub(crate) fn announce(
    operation: &mut dyn Operation,
    bounds: Rectangle,
    announcement: Announcement,
) {
    let mut announcement = announcement;
    operation.custom(None, bounds, &mut announcement as &mut dyn Any);
}

/// Hands a child the viewport `derive` makes of `viewport` (the one this
/// widget was handed), and draws it with `draw`; `derive` returning `None`
/// draws nothing. Inside a layer's culled pass this also derives, the same
/// way, the viewport a full traversal would hand the child, and hands the
/// child the culled one cut to it; it checks that `viewport` is the one the
/// reports predicted (see the [module](self)).
pub fn hand<R: TextureRenderer>(
    renderer: &mut R,
    viewport: &Rectangle,
    derive: impl Fn(&Rectangle) -> Option<Rectangle>,
    draw: impl FnOnce(&mut R, &Rectangle),
) {
    match crate::discovery::viewports(viewport) {
        None => {
            if let Some(child) = derive(viewport) {
                draw(renderer, &child);
            }
        }
        Some((culled, full)) => {
            let Some(full) = derive(&full) else {
                return;
            };
            let Some(culled) = derive(&culled).and_then(|culled| culled.intersection(&full)) else {
                return;
            };
            crate::discovery::with_viewports(culled, full, || draw(renderer, &culled));
        }
    }
}

/// Opens a clip over `bounds` cut to `viewport` (the one this widget was
/// handed) and draws `draw` in it, handed that rectangle as its viewport;
/// nothing where they do not meet — as `iced_widget` 0.14's scrollable
/// clips its content (`scrollable.rs:1152`, `1188`). Inside a layer's
/// culled pass, the members inside are cut by `bounds` cut to the viewport a
/// full traversal would have handed this widget, never by the culled one.
pub fn clip<R: TextureRenderer>(
    renderer: &mut R,
    bounds: Rectangle,
    viewport: &Rectangle,
    draw: impl FnOnce(&mut R, &Rectangle),
) {
    match crate::discovery::viewports(viewport) {
        None => {
            let Some(visible) = bounds.intersection(viewport) else {
                return;
            };
            renderer.with_reported_layer(visible, visible, |renderer| draw(renderer, &visible));
        }
        Some((culled, full)) => {
            let Some(full) = bounds.intersection(&full) else {
                return;
            };
            let Some(visible) = bounds.intersection(&culled) else {
                return;
            };
            renderer.with_reported_layer(visible, full, |renderer| {
                crate::discovery::with_viewports(visible, full, || draw(renderer, &visible));
            });
        }
    }
}

/// Opens a clip over `viewport` itself (the one this widget was handed) and
/// draws `draw` in it — as a clipping [`Stack`](crate::Stack) does. Inside a
/// layer's culled pass, the members inside are cut by the viewport a full
/// traversal would have handed this widget.
pub fn clip_to_viewport<R: TextureRenderer>(
    renderer: &mut R,
    viewport: &Rectangle,
    draw: impl FnOnce(&mut R),
) {
    match crate::discovery::viewports(viewport) {
        None => renderer.with_reported_layer(*viewport, *viewport, draw),
        Some((culled, full)) => renderer.with_reported_layer(culled, full, draw),
    }
}

/// A wrapper that reports what it does to its content: see [`reported`].
///
/// It *does* what it reports: [`clip`](Self::clip) clips the content to the
/// wrapper's bounds, [`translate`](Self::translate) draws it translated,
/// [`forwards_unchanged`](Self::forwards_unchanged) does neither. It reports
/// only itself: its content is walked in turn, and a widget in it that does
/// not report stays unknown.
#[allow(missing_debug_implementations)]
pub struct Reported<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer> {
    content: Element<'a, Message, Theme, Renderer>,
    clip: bool,
    translation: Vector,
    generation: u64,
}

/// Wraps `content` in a [`Reported`], which forwards it unchanged until told
/// otherwise.
#[must_use]
pub fn reported<'a, Message, Theme, Renderer>(
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> Reported<'a, Message, Theme, Renderer> {
    Reported {
        content: content.into(),
        clip: false,
        translation: Vector::ZERO,
        generation: 0,
    }
}

impl<Message, Theme, Renderer> Reported<'_, Message, Theme, Renderer> {
    /// Whether the content is clipped to the wrapper's bounds (cut to the
    /// viewport, through [`clip`]).
    #[must_use]
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }

    /// Draws the content translated by `offset` (after the clip, if any).
    #[must_use]
    pub fn translate(mut self, offset: impl Into<Vector>) -> Self {
        self.translation = offset.into();
        self
    }

    /// Neither clips nor translates the content: the viewport and the
    /// renderer reach it as they reach the wrapper.
    #[must_use]
    pub fn forwards_unchanged(mut self) -> Self {
        self.clip = false;
        self.translation = Vector::ZERO;
        self
    }

    /// The explicit invalidation hook (see [`DrawReport::generation`]):
    /// change it whenever something the content's drawing depends on
    /// changed that its layout and reports do not show.
    #[must_use]
    pub fn generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    fn visible_viewport(&self, bounds: Rectangle, viewport: Rectangle) -> Rectangle {
        if self.clip {
            bounds
                .intersection(&viewport)
                .unwrap_or_else(|| Rectangle::new(viewport.position(), Size::ZERO))
        } else {
            viewport
        }
    }

    fn local_cursor(&self, cursor: mouse::Cursor, visible: Rectangle) -> mouse::Cursor {
        if self.clip && !cursor.is_over(visible) {
            mouse::Cursor::Unavailable
        } else {
            cursor - self.translation
        }
    }
}

impl<Message, Theme, Renderer> DrawReporting<Renderer> for Reported<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    fn draw_report(&self, _tree: &Tree, layout: Layout<'_>) -> DrawReport {
        let mut child = ChildReport::new();
        if self.clip {
            child = child.clipped_to(layout.bounds());
        }
        if self.translation != Vector::ZERO {
            child = child.translated_by(self.translation);
        }
        DrawReport::new().child(child).generation(self.generation)
    }

    fn operate_child(
        &mut self,
        _index: usize,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(&mut tree.children[0], layout, renderer, operation);
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Reported<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.content));
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        operate(self, tree, layout, renderer, operation);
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
        let visible = self.visible_viewport(layout.bounds(), *viewport);
        let cursor = self.local_cursor(cursor, visible);
        let local_event = crate::pointer::translate_pointer_event(event, -self.translation);
        let had_input_method = shell.input_method().is_enabled();
        self.content.as_widget_mut().update(
            &mut tree.children[0],
            local_event.as_ref().unwrap_or(event),
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            &(visible - self.translation),
        );
        if !had_input_method && let InputMethod::Enabled { cursor, .. } = shell.input_method_mut() {
            *cursor = *cursor + self.translation;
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
        let visible = self.visible_viewport(layout.bounds(), *viewport);
        let cursor = self.local_cursor(cursor, visible);
        self.content.as_widget().mouse_interaction(
            &tree.children[0],
            layout,
            cursor,
            &(visible - self.translation),
            renderer,
        )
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
        let cursor = if self.clip {
            // Culling may narrow the drawing viewport below the actual hit region.
            let full = crate::discovery::viewports(viewport).map_or(*viewport, |(_, full)| full);
            self.local_cursor(cursor, self.visible_viewport(layout.bounds(), full))
        } else {
            cursor - self.translation
        };
        let translation = self.translation;
        let content = |renderer: &mut Renderer, viewport: &Rectangle| {
            if translation == Vector::ZERO {
                self.content.as_widget().draw(
                    &tree.children[0],
                    renderer,
                    theme,
                    style,
                    layout,
                    cursor,
                    viewport,
                );
                return;
            }
            renderer.with_translation(translation, |renderer| {
                hand(
                    renderer,
                    viewport,
                    |viewport| Some(*viewport - translation),
                    |renderer, viewport| {
                        self.content.as_widget().draw(
                            &tree.children[0],
                            renderer,
                            theme,
                            style,
                            layout,
                            cursor,
                            viewport,
                        );
                    },
                );
            });
        };
        if self.clip {
            clip(renderer, layout.bounds(), viewport, content);
        } else {
            content(renderer, viewport);
        }
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let visible = self.visible_viewport(layout.bounds() + translation, *viewport);
        self.content.as_widget_mut().overlay(
            &mut tree.children[0],
            layout,
            renderer,
            &visible,
            translation + self.translation,
        )
    }
}

impl<'a, Message, Theme, Renderer> From<Reported<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + TextureRenderer + 'a,
{
    fn from(reported: Reported<'a, Message, Theme, Renderer>) -> Self {
        Element::new(reported)
    }
}
