//! [`Luminate::card`], its builder and the layout widget behind it.

use std::fmt;

use iced::advanced::layout::{Layout, Limits, Node};
use iced::advanced::widget::{Operation, Tree};
use iced::advanced::{Clipboard, Shell, Widget, mouse, overlay, renderer};
use iced::widget::{Space, container};
use iced::{Event, Length, Pixels, Point, Rectangle, Size, Vector, border};
use iced_texture_cache::{Layer, TextureCache};

use crate::kit::Luminate;
use crate::theme::typography::styled_text;
use crate::theme::{CardTheme, ContainerClass};
use crate::{Element, Renderer, Theme};

/// A Luminate card, from [`Luminate::card`]: a titled header, the content
/// and an optional controls row on the theme's card surface with its
/// shadows. With [`max_height`](Self::max_height) the content shrinks so the
/// header and the controls stay fully visible.
pub struct Card<'a, Message> {
    tokens: CardTheme,
    title: &'a str,
    content: Option<Element<'a, Message>>,
    controls: Option<Element<'a, Message>>,
    height: Option<Length>,
    max_height: Option<Pixels>,
    width: Length,
    header_cache: Option<TextureCache>,
    no_content_screen: Option<Element<'a, Message>>,
    background_shadow: bool,
    decorations: bool,
    clip: bool,
}

impl Luminate {
    /// A card titled `title`, as wide as the card tokens say, with nothing
    /// in it yet. For pages that slide, pass a [`Luminate::pager`] as the
    /// [`content`](Card::content).
    #[must_use]
    pub fn card<'a, M>(&self, title: &'a str) -> Card<'a, M> {
        let tokens = self.theme.card;

        Card {
            tokens,
            title,
            content: None,
            controls: None,
            height: None,
            max_height: None,
            width: Length::Fixed(tokens.width),
            header_cache: None,
            no_content_screen: None,
            background_shadow: true,
            decorations: true,
            clip: false,
        }
    }
}

impl<'a, Message> Card<'a, Message> {
    /// The body of the card.
    #[must_use]
    pub fn content(mut self, content: impl Into<Element<'a, Message>>) -> Self {
        self.content = Some(content.into());
        self
    }

    /// An element shown below the content.
    #[must_use]
    pub fn controls(mut self, controls: impl Into<Element<'a, Message>>) -> Self {
        self.controls = Some(controls.into());
        self
    }

    /// Sets the card's height (default `Shrink`).
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = Some(height.into());
        self
    }

    /// Caps the card's height; the content shrinks to leave the header and
    /// the controls fully visible.
    #[must_use]
    pub fn max_height(mut self, max_height: impl Into<Pixels>) -> Self {
        self.max_height = Some(max_height.into());
        self
    }

    /// Sets the card's width (default from the card tokens).
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Caches the header's rasterization under `cache` (store the handle in
    /// application state so it survives rebuilds).
    #[must_use]
    pub fn header_cache(mut self, cache: TextureCache) -> Self {
        self.header_cache = Some(cache);
        self
    }

    /// Shown in place of the content while there is none (default nothing).
    #[must_use]
    pub fn no_content_screen(mut self, screen: impl Into<Element<'a, Message>>) -> Self {
        self.no_content_screen = Some(screen.into());
        self
    }

    /// Whether the wide halo shadow is drawn around the card (default `true`).
    #[must_use]
    pub fn background_shadow(mut self, enabled: bool) -> Self {
        self.background_shadow = enabled;
        self
    }

    /// Whether the header is drawn (default `true`).
    #[must_use]
    pub fn decorations(mut self, enabled: bool) -> Self {
        self.decorations = enabled;
        self
    }

    /// Clips what overflows the card (default `false`).
    #[must_use]
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }
}

impl<'a, M: Clone + 'a> From<Card<'a, M>> for Element<'a, M> {
    fn from(card: Card<'a, M>) -> Self {
        let Card {
            tokens,
            title,
            content,
            controls,
            height,
            max_height,
            width,
            header_cache,
            no_content_screen,
            background_shadow,
            decorations,
            clip,
        } = card;

        let header = if decorations {
            build_header(tokens, title, header_cache)
        } else {
            Space::new().into()
        };

        let content = content
            .or(no_content_screen)
            .unwrap_or_else(|| Space::new().into());

        let controls = controls.unwrap_or_else(|| Space::new().into());

        // Two layers, inside out: the body, clipped to the card's rounded
        // rectangle and capped by `max_height`, on the card fill with its
        // tight outline shadow; then the wide halo shadow underneath.
        let mut card = container(Body::new(header, content, controls).disable_header(!decorations))
            .class(ContainerClass::Card)
            .width(width)
            .clip(true);

        if let Some(height) = height {
            card = card.height(height);
        }

        if let Some(max_height) = max_height {
            card = card.max_height(max_height);
        }

        let mut wrapped = container(card).width(width).clip(clip);

        if background_shadow {
            wrapped = wrapped.class(ContainerClass::CardHalo);
        } else {
            wrapped = wrapped.style(move |_| container::Style {
                border: border::rounded(tokens.radius),
                ..Default::default()
            });
        }

        wrapped.into()
    }
}

fn build_header<'a, M: Clone + 'a>(
    tokens: CardTheme,
    title: &'a str,
    header_cache: Option<TextureCache>,
) -> Element<'a, M> {
    let header = container(styled_text(title, tokens.header_style))
        .class(ContainerClass::CardHeader)
        .height(tokens.header_height())
        .width(Length::Fill)
        .padding(tokens.header_padding);

    match header_cache {
        // The default `PixelSnap::LayoutOnly` is what this wants: the
        // header animates nothing itself, but the card's height does, and
        // a card centred in its parent travels as that height
        // interpolates.
        Some(cache) => Layer::with_cache(cache, header).into(),
        None => header.into(),
    }
}

impl<Message> fmt::Debug for Card<'_, Message> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Card")
            .field("title", &self.title)
            .field("content", &self.content.is_some())
            .field("controls", &self.controls.is_some())
            .field("height", &self.height)
            .field("max_height", &self.max_height)
            .field("width", &self.width)
            .field("header_cache", &self.header_cache.is_some())
            .field("no_content_screen", &self.no_content_screen.is_some())
            .field("background_shadow", &self.background_shadow)
            .field("decorations", &self.decorations)
            .field("clip", &self.clip)
            .finish()
    }
}

const HEADER: usize = 0;
const CONTENT: usize = 1;
const CONTROLS: usize = 2;

/// Header, content and controls in a column, measured so the content gets
/// the height the other two leave.
///
/// iced's `Column` measures shrink children in order and hands each the
/// space the previous ones left, so under a height cap the controls (last)
/// would get nothing. This widget measures the header and the
/// controls first, then the content with the remainder.
struct Body<'a, M> {
    children: [Element<'a, M>; 3],
    has_header: bool,
}

impl<'a, M> Body<'a, M> {
    fn new(header: Element<'a, M>, content: Element<'a, M>, controls: Element<'a, M>) -> Self {
        Self {
            children: [header, content, controls],
            has_header: true,
        }
    }

    fn disable_header(mut self, disabled: bool) -> Self {
        self.has_header = !disabled;
        self
    }
}

impl<M> Widget<M, Theme, Renderer> for Body<'_, M> {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fill, Length::Shrink)
    }

    fn children(&self) -> Vec<Tree> {
        self.children.iter().map(Tree::new).collect()
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(&self.children);
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &Limits) -> Node {
        let max = limits.max();
        let unbounded = Limits::new(Size::ZERO, max);

        let header = if self.has_header {
            self.children[HEADER].as_widget_mut().layout(
                &mut tree.children[HEADER],
                renderer,
                &unbounded,
            )
        } else {
            Node::new(Size::ZERO)
        };

        let controls = self.children[CONTROLS].as_widget_mut().layout(
            &mut tree.children[CONTROLS],
            renderer,
            &unbounded,
        );

        let used = header.size().height + controls.size().height;
        let remaining = (max.height - used).max(0.0);
        let content = self.children[CONTENT].as_widget_mut().layout(
            &mut tree.children[CONTENT],
            renderer,
            &Limits::new(Size::ZERO, Size::new(max.width, remaining)),
        );

        let header_height = if self.has_header {
            header.size().height
        } else {
            0.0
        };

        let content_height = content.size().height;
        let intrinsic = Size::new(
            if self.has_header {
                header.size().width
            } else {
                0.0
            }
            .max(content.size().width)
            .max(controls.size().width),
            header_height + content_height + controls.size().height,
        );
        let size = limits.resolve(Length::Fill, Length::Shrink, intrinsic);

        Node::with_children(
            size,
            vec![
                header.move_to(Point::ORIGIN),
                content.move_to(Point::new(0.0, header_height)),
                controls.move_to(Point::new(0.0, header_height + content_height)),
            ],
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
        for ((child, tree), layout) in self
            .children
            .iter()
            .zip(&tree.children)
            .zip(layout.children())
        {
            child
                .as_widget()
                .draw(tree, renderer, theme, style, layout, cursor, viewport);
        }
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, M>,
        viewport: &Rectangle,
    ) {
        for ((child, tree), layout) in self
            .children
            .iter_mut()
            .zip(&mut tree.children)
            .zip(layout.children())
        {
            child.as_widget_mut().update(
                tree, event, layout, cursor, renderer, clipboard, shell, viewport,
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

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        operation.container(None, layout.bounds());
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

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, M, Theme, Renderer>> {
        overlay::from_children(
            &mut self.children[..],
            tree,
            layout,
            renderer,
            viewport,
            translation,
        )
    }
}

impl<'a, M: 'a> From<Body<'a, M>> for Element<'a, M> {
    fn from(body: Body<'a, M>) -> Self {
        Self::new(body)
    }
}
