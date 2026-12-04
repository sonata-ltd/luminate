//! An outside consumer of `iced_luminate::widget`, depending on the crate
//! under another name (`lum`) and on nothing else: constructors, macros,
//! module and style paths, explicit widget types, a custom theme and a custom
//! renderer, compiled as any application would. `cargo build -p
//! luminate_consumer_check` (alone, so no other crate's features unify in)
//! builds it with the fewest features an application can run with.

use lum::Element;
use lum::widget::{
    self, Button, Column, Container, Grid, Row, Scrollable, Stack, button, center, column,
    container, grid, keyed, layer, row, scrollable, stack, text,
};

/// What the views below produce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// A button was pressed.
    Pressed(usize),
}

/// The empty forms of the macros, their types written out (Luminate's theme
/// and renderer are the defaults).
#[must_use]
pub fn empty<'a>() -> (Column<'a, Message>, Row<'a, Message>, Stack<'a, Message>) {
    (column![], row![], stack![])
}

/// Every reporting container, built by its function and its macro, its
/// type inferred into an [`Element`].
#[must_use]
pub fn inferred<'a>() -> Element<'a, Message> {
    let buttons: Row<'a, Message> = row![
        button(text("one")).on_press(Message::Pressed(1)),
        button("two")
            .on_press(Message::Pressed(2))
            .padding(widget::button::DEFAULT_PADDING),
    ]
    .spacing(4);
    let list: keyed::Column<'a, usize, Message> =
        keyed::column((0..3).map(|i| (i, text(i.to_string()).into())));
    let cells: Grid<'a, Message> = grid((0..4).map(|i| text(i.to_string()).into())).columns(2);
    let scrolled: Scrollable<'a, Message> = scrollable(column(
        (0..20).map(|i| text(format!("row {i}")).into()),
    ))
    .direction(widget::scrollable::Direction::Vertical(
        widget::scrollable::Scrollbar::new().with_width(6),
    ));
    let boxed: Container<'a, Message> = container(scrolled).height(120);
    let pressed: Button<'a, Message> = button("three");
    column![
        buttons,
        list,
        cells,
        boxed,
        center(pressed),
        stack![text("under"), text("over")],
        layer(column![text("in a layer")]).culled_discovery(true),
    ]
    .into()
}

/// Filters and backdrop filters through the namespace's compositing
/// module: a filter chain, a backdrop over the backdrop root, and glass
/// over a named source with a chain.
#[must_use]
pub fn filtered<'a>() -> Element<'a, Message> {
    use lum::animate::values::Length;
    use lum::iced::{Color, Vector};
    use widget::compositing::{
        Backdrop, BackdropEdge, DropShadow, Filter, FilterList, TextureCache, frosted,
    };
    let source = TextureCache::new();
    let chain = FilterList::new([
        Filter::Blur(Length::px(2.0)),
        Filter::DropShadow(DropShadow::new(Vector::new(0.0, 4.0), Color::BLACK)),
    ]);
    column![
        layer(text("filtered")).filter(chain),
        layer(text("backdrop"))
            .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
            .backdrop(Backdrop::root().with_edge(BackdropEdge::Surrounding)),
        layer(text("source")).cache(source.clone()),
        frosted(source)
            .radius(6.0)
            .filter(Filter::Grayscale(1.0))
            .height(20),
    ]
    .into()
}

/// Iced's style types and Catalogs, through the namespace's module paths.
#[must_use]
pub fn styled<'a>() -> Element<'a, Message> {
    let style = |_: &lum::Theme, _: widget::button::Status| widget::button::Style::default();
    let boxed = |_: &lum::Theme| widget::container::Style::default();
    let bar = |theme: &lum::Theme, status: widget::scrollable::Status| {
        <lum::Theme as widget::scrollable::Catalog>::style(
            theme,
            &<lum::Theme as widget::scrollable::Catalog>::default(),
            status,
        )
    };
    container(scrollable(button("styled").style(style)).style(bar))
        .style(boxed)
        .into()
}

/// A theme of the application's own: the namespace's widgets take any theme
/// implementing iced's Catalogs.
#[derive(Debug, Clone, Copy, Default)]
pub struct Plain;

impl widget::text::Catalog for Plain {
    type Class<'a> = ();
    fn default<'a>() -> Self::Class<'a> {}
    fn style(&self, (): &Self::Class<'_>) -> widget::text::Style {
        widget::text::Style::default()
    }
}

impl widget::button::Catalog for Plain {
    type Class<'a> = ();
    fn default<'a>() -> Self::Class<'a> {}
    fn style(&self, (): &Self::Class<'_>, _: widget::button::Status) -> widget::button::Style {
        widget::button::Style::default()
    }
}

impl widget::container::Catalog for Plain {
    type Class<'a> = ();
    fn default<'a>() -> Self::Class<'a> {}
    fn style(&self, (): &Self::Class<'_>) -> widget::container::Style {
        widget::container::Style::default()
    }
}

impl widget::scrollable::Catalog for Plain {
    type Class<'a> = ();
    fn default<'a>() -> Self::Class<'a> {}
    fn style(
        &self,
        (): &Self::Class<'_>,
        status: widget::scrollable::Status,
    ) -> widget::scrollable::Style {
        widget::scrollable::default(&lum::iced::Theme::Light, status)
    }
}

/// The same containers under [`Plain`] and Luminate's renderer.
#[must_use]
pub fn custom_theme<'a>() -> Column<'a, Message, Plain> {
    column![
        row![button("a").on_press(Message::Pressed(0)), text("b")],
        container(scrollable(column![text("c")])),
        stack![text("d")],
    ]
}

/// ... and under any renderer of the application's own: the namespace's
/// containers take every renderer that implements
/// [`TextureRenderer`](lum::texture::TextureRenderer) (what reporting and
/// compositing need), as iced's take every `iced::advanced::Renderer`.
#[must_use]
pub fn custom_renderer<'a, R>() -> Column<'a, Message, Plain, R>
where
    R: lum::texture::TextureRenderer + lum::iced::advanced::text::Renderer + 'a,
{
    column![row![text("a")], container(text("b")), stack![text("c")]]
}
