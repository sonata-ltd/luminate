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

/// Every layout container, built by its function and its macro, its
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
    let scrolled: Scrollable<'a, Message> =
        scrollable(column((0..20).map(|i| text(format!("row {i}")).into()))).direction(
            widget::scrollable::Direction::Vertical(widget::scrollable::Scrollbar::new().width(6)),
        );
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
    use lum::iced::{Color, Vector};
    use widget::compositing::{
        Anchor, Backdrop, BackdropEdge, BackfaceVisibility, BlendMode, ClipPath, Corner, Corners,
        DesktopOrigins, DropShadow, Filter, FilterList, FilterQuality, Fit, FitAlign, Frosted,
        GenieShape, Gradient, GradientLayer, Inset, Isolation, Layer, Length, LengthPercentage,
        Mapping, MaskLayer, MaskList, Morph, NamedBackdrop, Pager, PixelSnap, PublicationScope,
        Publisher, Publishing, RootBackdrop, SourceMapping, Stack, TextureCache, TransformList,
        TransformOrigin, TransformStyle, Warp, frosted, gradient, layer, pager, publishing, stack,
    };
    let source = TextureCache::new();
    let chain = FilterList::new([
        Filter::Blur(Length::px(2.0)),
        Filter::DropShadow(DropShadow::new(Vector::new(0.0, 4.0), Color::BLACK)),
    ]);
    let root_bg: RootBackdrop = Backdrop::root().edge(BackdropEdge::Surrounding);
    let named_bg: NamedBackdrop = Backdrop::of(source.clone())
        .edge(BackdropEdge::Mirror)
        .mapping(Mapping::at_origin());
    let _: SourceMapping = SourceMapping::from(Mapping::at_origin());
    let _: (Anchor, Fit, FitAlign) = (Anchor::Pane, Fit::Fill, FitAlign::CENTER);
    let _: (
        PixelSnap,
        FilterQuality,
        TransformOrigin,
        TransformStyle,
        BackfaceVisibility,
        LengthPercentage,
        Corner,
        Warp,
        Corners,
    ) = (
        PixelSnap::LayoutOnly,
        FilterQuality::Bilinear,
        TransformOrigin::CENTER,
        TransformStyle::Flat,
        BackfaceVisibility::Visible,
        LengthPercentage::fraction(0.5),
        Corner::BottomRight,
        Warp::None,
        Corners::default(),
    );
    let scope = PublicationScope::new();
    let _: Publishing<'a, Message> = publishing(
        scope.publisher(lum::iced::window::Id::unique()),
        text("pub"),
    );
    let _ = (
        std::any::type_name::<DesktopOrigins>(),
        std::any::type_name::<GenieShape>(),
        std::any::type_name::<Morph>(),
        std::any::type_name::<Publisher>(),
        std::any::type_name::<Gradient>(),
        std::any::type_name::<GradientLayer>(),
        gradient as fn(Gradient) -> GradientLayer,
    );
    // Verify `widget::compositing` widget types default to `lum::Theme` and
    // convert directly into `lum::Element<'_, Message>`.
    let typed_layer: Layer<'a, Message> = Layer::new(text("filtered"))
        .filter(chain)
        .mix_blend_mode(BlendMode::Multiply)
        .isolation(Isolation::Isolate)
        .clip_path(ClipPath::inset(Inset::uniform(Length::px(2.0))))
        .mask(MaskList::from(MaskLayer::none()))
        .transform(TransformList::new());
    let typed_cached: Layer<'a, Message> = Layer::with_cache(source.clone(), text("source"));
    let typed_frosted: Frosted<Message> = frosted(source.clone())
        .radius(6.0)
        .filter(Filter::Grayscale(1.0))
        .mapping(Mapping::at_origin())
        .height(20);
    let typed_pager: Pager<'a, Message> = pager([text("p0")]);
    let typed_cstack: Pager<'a, Message> = pager([text("c0")]).fixed_layout(true);
    let typed_stack: Stack<'a, Message> = stack(vec![text("s0").into()]);
    let _: Element<'a, Message> = Layer::new(text("direct")).into();
    column![
        typed_layer,
        layer(text("backdrop"))
            .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
            .backdrop(root_bg),
        layer(text("named"))
            .backdrop_filter(FilterList::new([Filter::Invert(0.5)]))
            .backdrop(named_bg),
        typed_cached,
        typed_frosted,
        typed_pager,
        typed_cstack,
        typed_stack,
    ]
    .into()
}

/// Analytic decorative strokes through the namespace's compositing module.
#[must_use]
pub fn decorated<'a>() -> Element<'a, Message> {
    use lum::iced::{Color, Point};
    use widget::compositing::{
        DashPattern, DecorationCache, DecorationLayer, DecorationLine, DecorationPaint,
        DecorationRenderer, DecorationStyle, StrokeCap, Wave, decoration,
    };
    fn assert_decoration_renderer<R: DecorationRenderer>() {}

    assert_decoration_renderer::<lum::Renderer>();
    let line = DecorationLine::wavy(2.0, Color::BLACK)
        .with_style(DecorationStyle::wavy_with(Wave::new(12.0, 3.0)))
        .with_cap(StrokeCap::Round);
    let _ = (
        DashPattern::dashed(6.0, 4.0),
        DecorationCache::new(),
        DecorationPaint::horizontal(line.clone(), Point::ORIGIN, 80.0),
        decoration as fn(DecorationLine) -> DecorationLayer,
    );
    let typed: DecorationLayer = decoration(line).width(120);
    typed.into()
}

/// Scroll- and view-progress timelines driving compositing layers and a
/// [`widget::FadingScrollable`].
#[must_use]
pub fn scroll_driven<'a>() -> Element<'a, Message> {
    use lum::animate::transform::TransformPose;
    use lum::animate::{Anim, Keyframes};
    use lum::iced::Degrees;
    use widget::compositing::{
        AnimationRange, ScrollAxis, ScrollTimeline, TimelineRegistry, TransformList, ViewTimeline,
        layer,
    };

    let registry = TimelineRegistry::new();
    let named = registry.scroll("article", ScrollAxis::Block);
    let scroll_tl = ScrollTimeline::new(ScrollAxis::Block);
    let view_tl = ViewTimeline::new(ScrollAxis::Block).with_range(AnimationRange::entry());

    let fade = Anim::from_timeline(&scroll_tl, Keyframes::between(0.2_f32, 1.0));
    let pose = TransformPose::from_timeline(
        &view_tl,
        Keyframes::between(
            TransformList::new(),
            TransformList::new().rotate(Degrees(12.0)),
        ),
    );
    let named_opacity = Anim::from_timeline(&named, Keyframes::between(0.0_f32, 1.0));

    let content = column![
        layer(text("scroll-driven fade")).opacity(fade),
        layer(text("view-driven pose"))
            .transform(pose)
            .opacity(named_opacity),
    ];

    widget::fading_scrollable(content)
        .scroll_timeline(scroll_tl)
        .height(160)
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

/// ... and under any renderer of the application's own: `stack!` takes any
/// renderer implementing [`TextureRenderer`](lum::texture::TextureRenderer),
/// and stock containers take every `iced::advanced::Renderer`.
#[must_use]
pub fn custom_renderer<'a, R>() -> Column<'a, Message, Plain, R>
where
    R: lum::texture::TextureRenderer + lum::iced::advanced::text::Renderer + 'a,
{
    column![row![text("a")], container(text("b")), stack![text("c")]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compositing_widgets_default_to_luminate_theme_and_element() {
        use widget::compositing::{
            Backdrop, BackdropEdge, Frosted, Layer, Pager, PublicationScope, Publishing, Stack,
            TextureCache, frosted, layer, pager, publishing, stack,
        };

        let cache = TextureCache::new();
        let scope = PublicationScope::new();

        // Each widget alias defaults to `Theme = lum::Theme, Renderer = lum::Renderer`
        // and converts straight into `lum::Element<'_, ()>`.
        let l: Layer<'_, ()> = layer(text("hello"));
        let _: Element<'_, ()> = l.into();

        let l_cached: Layer<'_, ()> = Layer::with_cache(cache.clone(), text("cached"))
            .backdrop(Backdrop::root().edge(BackdropEdge::Mirror));
        let _: Element<'_, ()> = l_cached.into();

        let f: Frosted<()> = frosted(cache).radius(8.0);
        let _: Element<'_, ()> = f.into();

        let p: Pager<'_, ()> = pager([text("a")]);
        let _: Element<'_, ()> = p.into();

        let cs: Pager<'_, ()> = pager([text("a")]).fixed_layout(true);
        let _: Element<'_, ()> = cs.into();

        let s: Stack<'_, ()> = stack(vec![text("a").into()]);
        let _: Element<'_, ()> = s.into();

        let pub_w: Publishing<'_, ()> =
            publishing(scope.publisher(lum::iced::window::Id::unique()), text("p"));
        let _: Element<'_, ()> = pub_w.into();

        // Exercise the top-level view helpers as well.
        let _ = empty();
        let _ = inferred();
        let _ = filtered();
        let _ = decorated();
        let _ = scroll_driven();
        let _ = styled();
        let _ = custom_theme();
    }
}
