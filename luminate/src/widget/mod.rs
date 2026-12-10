//! The widget namespace: iced's widgets under iced's names, with
//! Luminate's containers where it has its own, and the widgets the Luminate
//! kit is built from.
//!
//! ```no_run
//! use iced_luminate::Element;
//! use iced_luminate::widget::{button, column, container, layer, row, scrollable, text};
//!
//! # #[derive(Clone)] enum Message { Save }
//! fn view<'a>() -> Element<'a, Message> {
//!     let rows = column((0..100).map(|i| text(i).height(40).into()));
//!     column![
//!         row![text("Inbox"), button("Save").on_press(Message::Save)],
//!         // The list's content is all built here, from this namespace: it is
//!         // trusted, and the layer draws only what is in view to find the
//!         // layers in it.
//!         scrollable(layer(rows).live_at_rest(true).culled_discovery(true)),
//!         container(text("footer")).padding(8),
//!     ]
//!     .into()
//! }
//! ```
//!
//! # Layout containers and `Stack`
//!
//! `column`, `row`, `grid`, `keyed::column`, `container` (and iced's
//! alignment helpers `center`, `right`, `bottom`, …), `button`, and
//! `scrollable` are stock `iced::widget::*` types with type aliases defaulting
//! to Luminate's [`Theme`](crate::Theme) and [`Renderer`](crate::Renderer);
//! any theme implementing iced's Catalogs and any iced renderer work too.
//! Every stock iced container works natively inside a [`Layer`] with
//! [`Layer::culled_discovery`].
//!
//! `stack` (`Stack` and `stack!`) is [`iced_texture_cache::Stack`]: identical
//! to `iced::widget::Stack` except that its layers only stack (so a layer's
//! members may overflow it unless [`Stack::clip`](iced_texture_cache::Stack::clip)
//! is set).
//!
//! Names Luminate takes for its own widgets: `progress_bar` and `table`
//! here are Luminate's (`iced::widget::{progress_bar, table}` remain
//! reachable through [`iced`]). Layers and compositing are in
//! [`compositing`].
//!
//! Each kit widget is styled through its own `Catalog`, implemented for
//! Luminate's [`Theme`](crate::Theme) in `theme/` (from the Luminate
//! tokens); Luminate has one theme. A `Style` holds paint only; sizes reach a
//! widget through its builder methods.
//!
//! The kit widgets and their helper functions are re-exported here
//! ([`Tabs`]/[`tabs()`], [`Dropdown`]/[`dropdown()`], …), next to iced's.
//! Per-widget `Style`, `Status`, `Catalog` and `StyleFn` live in their
//! modules (`widget::multi_border::Style`, …), as in `iced::widget`.

pub mod animated_text;
pub mod collapsible_bar;
pub mod dropdown;
pub mod error_bubble;
pub mod fading_scrollable;
pub mod interaction_override;
pub mod multi_border;
pub mod pick_indicator;
pub mod progress_bar;
mod sanitize;
pub use collapsible_bar::{header, sidebar};
pub mod table;
pub mod tabs;
mod tap;
pub mod virtual_list;

// The kit widgets at the namespace root, as iced puts its own.
pub use animated_text::{AnimatedText, animated_text};
pub use collapsible_bar::header::{Header, header};
pub use collapsible_bar::sidebar::{Sidebar, sidebar};
pub use dropdown::{Dropdown, dropdown};
pub use error_bubble::{ErrorBubble, error_bubble};
pub use fading_scrollable::{FadingScrollable, fading_scrollable};
pub use interaction_override::{InteractionOverride, interaction_override};
pub use multi_border::{MultiBorder, multi_border};
pub use pick_indicator::{PickIndicator, pick_indicator};
pub use progress_bar::{ProgressBar, progress_bar};
pub use table::{Table, table};
pub use tabs::{Tabs, tabs};
pub use virtual_list::{VirtualList, virtual_list};

// --- The canonical widget namespace ---------------------------------------
//
// Stock `iced::widget::*` containers with type aliases defaulting to
// Luminate's `Theme` and `Renderer` (and `iced_texture_cache::Stack` for
// overflow-preserving stacking). Every stock container works natively with
// `Layer::culled_discovery(true)`.

/// Distribute content vertically (stock [`iced::widget::Column`], defaulting
/// to Luminate's theme and renderer).
pub mod column {
    /// A container that distributes its contents vertically.
    pub type Column<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::Column<'a, Message, Theme, Renderer>;

    /// Creates a [`Column`] with the given children.
    #[must_use]
    pub fn column<'a, Message, Theme, Renderer>(
        children: impl IntoIterator<Item = iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Column<'a, Message, Theme, Renderer>
    where
        Renderer: iced::advanced::Renderer,
    {
        Column::with_children(children)
    }
}
pub use column::{Column, column};

/// Distribute content horizontally (stock [`iced::widget::Row`]).
pub mod row {
    /// A container that distributes its contents horizontally.
    pub type Row<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::Row<'a, Message, Theme, Renderer>;

    /// A [`Row`] that wraps its contents.
    pub type Wrapping<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::row::Wrapping<'a, Message, Theme, Renderer>;

    /// Creates a [`Row`] with the given children.
    #[must_use]
    pub fn row<'a, Message, Theme, Renderer>(
        children: impl IntoIterator<Item = iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Row<'a, Message, Theme, Renderer>
    where
        Renderer: iced::advanced::Renderer,
    {
        Row::with_children(children)
    }
}
pub use row::{Row, row};

/// Distribute content on a grid (stock [`iced::widget::Grid`]).
pub mod grid {
    pub use iced::widget::grid::{Sizing, aspect_ratio};

    /// A container that distributes its contents on a responsive grid.
    pub type Grid<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::Grid<'a, Message, Theme, Renderer>;

    /// Creates a [`Grid`] with the given children.
    #[must_use]
    pub fn grid<'a, Message, Theme, Renderer>(
        children: impl IntoIterator<Item = iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Grid<'a, Message, Theme, Renderer>
    where
        Renderer: iced::advanced::Renderer,
    {
        Grid::with_children(children)
    }
}
pub use grid::{Grid, grid};

/// Keyed widgets (stock [`iced::widget::keyed::Column`]).
pub mod keyed {
    /// A column whose children keep their state by key.
    pub type Column<'a, Key, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::keyed::Column<'a, Key, Message, Theme, Renderer>;

    /// Creates a keyed [`Column`] with the given children.
    #[must_use]
    pub fn column<'a, Key, Message, Theme, Renderer>(
        children: impl IntoIterator<Item = (Key, iced::Element<'a, Message, Theme, Renderer>)>,
    ) -> Column<'a, Key, Message, Theme, Renderer>
    where
        Key: Copy + PartialEq,
        Renderer: iced::advanced::Renderer,
    {
        Column::with_children(children)
    }
}
pub use keyed::column as keyed_column;

/// Align content inside a box (stock [`iced::widget::Container`]).
pub mod container {
    pub use iced::widget::container::{
        Catalog, Style, StyleFn, background, bordered_box, danger, dark, draw_background, layout,
        primary, rounded_box, secondary, success, transparent, warning,
    };
    pub use iced::widget::{
        bottom, bottom_center, bottom_right, center, center_x, center_y, right, right_center,
    };

    /// A widget that aligns its contents inside its boundaries.
    pub type Container<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::Container<'a, Message, Theme, Renderer>;

    /// Creates a new [`Container`] with the provided content.
    #[must_use]
    pub fn container<'a, Message, Theme, Renderer>(
        content: impl Into<iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Container<'a, Message, Theme, Renderer>
    where
        Theme: Catalog + 'a,
        Renderer: iced::advanced::Renderer,
    {
        Container::new(content)
    }
}
pub use container::{
    Container, bottom, bottom_center, bottom_right, center, center_x, center_y, container, right,
    right_center,
};

/// Buttons (stock [`iced::widget::Button`]).
pub mod button {
    pub use iced::widget::button::{
        Catalog, DEFAULT_PADDING, Status, Style, StyleFn, background, danger, primary, secondary,
        subtle, success, text, warning,
    };

    /// A widget that produces a message when pressed.
    pub type Button<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::Button<'a, Message, Theme, Renderer>;

    /// Creates a new [`Button`] with the provided content.
    #[must_use]
    pub fn button<'a, Message, Theme, Renderer>(
        content: impl Into<iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Button<'a, Message, Theme, Renderer>
    where
        Theme: Catalog + 'a,
        Renderer: iced::advanced::Renderer,
    {
        Button::new(content)
    }
}
pub use button::{Button, button};

/// Scrollables (stock [`iced::widget::Scrollable`]).
pub mod scrollable {
    pub use iced::widget::scrollable::{
        AbsoluteOffset, Anchor, AutoScroll, Catalog, Direction, Rail, RelativeOffset, Scrollbar,
        Scroller, Status, Style, StyleFn, Viewport, default,
    };

    /// A widget that can display an infinite amount of content with a
    /// scrollbar.
    pub type Scrollable<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced::widget::Scrollable<'a, Message, Theme, Renderer>;

    /// Creates a new [`Scrollable`] with the provided content.
    #[must_use]
    pub fn scrollable<'a, Message, Theme, Renderer>(
        content: impl Into<iced::Element<'a, Message, Theme, Renderer>>,
    ) -> Scrollable<'a, Message, Theme, Renderer>
    where
        Theme: Catalog + 'a,
        Renderer: iced::advanced::text::Renderer,
    {
        Scrollable::new(content)
    }
}
pub use scrollable::{Scrollable, scrollable};

/// Content on top of other content: Luminate's stack, whose layers only
/// stack (so a layer's members may overflow it).
pub mod stack {
    /// A [`Stack`] of the given children (function and `stack!` macro).
    pub use iced_texture_cache::stack;

    /// A container that displays its children on top of each other.
    pub type Stack<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Stack<'a, Message, Theme, Renderer>;
}
pub use stack::{Stack, stack};

// `column!` and `row!`; `stack!` comes with the `stack` function above
// (`iced_texture_cache` exports them under one name). All three expand
// through `$crate` paths only.
#[doc(inline)]
pub use crate::{__luminate_column as column, __luminate_row as row};

pub mod compositing {
    //! Layers and compositing: what draws a subtree once and composites it every
    //! frame (transforms, 3D, opacity, filters, gradients, glass, and
    //! cross-window publication).
    //!
    //! Widget types ([`Layer`], [`Frosted`], [`Pager`],
    //! [`Stack`], [`Publishing`]) default to Luminate's [`Theme`](crate::Theme)
    //! and [`Renderer`](crate::Renderer) so they convert directly into
    //! [`crate::Element`].
    /// CSS compositing, blending, clipping, and masking for
    /// [`Layer::mix_blend_mode`], [`Layer::isolation`], [`Layer::clip_path`],
    /// and [`Layer::mask`].
    pub use iced_animate::compositing::{
        BlendMode, ClipPath, ClipShape, FillRule, Inset, Isolation, MaskClip, MaskComposite,
        MaskDimension, MaskLayer, MaskList, MaskMode, MaskRepeat, MaskRepeatAxis, MaskSize,
        MaskSource, Position, ShapeRadius,
    };
    /// Decorative strokes for [`DecorationLayer`].
    pub use iced_animate::decoration::{DecorationLine, DecorationStyle, StrokeCap, Wave};
    /// CSS filters for [`Layer::filter`] and [`Layer::backdrop_filter`].
    pub use iced_animate::filter::{DropShadow, Filter, FilterList};
    /// CSS gradients for [`GradientLayer`].
    pub use iced_animate::gradient::Gradient;
    /// Dash patterns for [`DecorationStyle::Dashed`].
    pub use iced_animate::path::DashPattern;
    /// CSS box and text shadows for [`Layer::box_shadow`] and
    /// [`Layer::text_shadow`].
    pub use iced_animate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
    /// Scroll- and view-progress timelines for driving animated layers and
    /// widgets from scroll position.
    pub use iced_animate::timeline;
    pub use iced_animate::timeline::{
        AnimationRange, RangeOffset, ScrollAxis, ScrollMetrics, ScrollTimeline, Timeline,
        TimelineName, TimelineOptions, TimelinePhase, TimelineRegistry, TimelineSample, ViewInset,
        ViewMetrics, ViewRangeName, ViewTimeline,
    };
    /// 2D and 3D transforms for [`Layer::transform`], [`Layer::perspective`],
    /// and [`Layer::transform_style`].
    pub use iced_animate::transform::scene::{BackfaceVisibility, TransformStyle};
    pub use iced_animate::transform::{TransformList, TransformOrigin, TransformPose};
    /// CSS length units for filter radii, transform origins, and layouts.
    pub use iced_animate::values::{Length, LengthPercentage};
    /// Animation composition and discrete interpolation for stacking
    /// clock-driven and timeline-driven layers.
    pub use iced_animate::{
        AnimLayer, AnimationOptions, Compose, CompositeOperation, Discrete,
        IterationCompositeOperation,
    };
    /// Backdrop configuration, source mapping, and cross-window publishers.
    pub use iced_texture_cache::effect::{
        Anchor, Backdrop, BackdropEdge, DesktopOrigins, Fit, FitAlign, Mapping, NamedBackdrop,
        Publisher, RootBackdrop, SourceMapping,
    };
    pub use iced_texture_cache::{
        Corner, Corners, DecorationCache, DecorationLayer, DecorationPaint, DecorationRenderer,
        FilterQuality, GenieShape, GradientLayer, Morph, MorphFrame, MorphPath, PixelSnap,
        PublicationScope, TextureCache, TextureCacheId, Warp, decoration, frosted, gradient, layer,
        pager, publishing, stack,
    };

    /// A compositing layer defaulting to Luminate's [`Theme`](crate::Theme)
    /// and [`Renderer`](crate::Renderer).
    pub type Layer<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Layer<'a, Message, Theme, Renderer>;

    /// A pane of frosted glass defaulting to Luminate's [`Theme`](crate::Theme)
    /// and [`Renderer`](crate::Renderer).
    pub type Frosted<Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Frosted<Message, Theme, Renderer>;

    /// A sliding page container defaulting to Luminate's
    /// [`Theme`](crate::Theme) and [`Renderer`](crate::Renderer).
    pub type Pager<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Pager<'a, Message, Theme, Renderer>;

    /// An overflow-preserving stack defaulting to Luminate's
    /// [`Theme`](crate::Theme) and [`Renderer`](crate::Renderer).
    pub type Stack<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Stack<'a, Message, Theme, Renderer>;

    /// A cross-window publication scope wrapper defaulting to Luminate's
    /// [`Theme`](crate::Theme).
    pub type Publishing<'a, Message, Theme = crate::Theme> =
        iced_texture_cache::Publishing<'a, Message, Theme>;
}
pub use compositing::{Layer, layer};

// Other stock iced widgets and helpers, re-exported by name.
pub use iced::widget::{
    Checkbox, ComboBox, Float, Id, MouseArea, PaneGrid, PickList, Pin, Radio, Responsive, Rule,
    Sensor, Slider, Space, Svg, Text, TextEditor, TextInput, Themer, Toggler, Tooltip,
    VerticalSlider, checkbox, combo_box, float, hover, mouse_area, opaque, operation, pane_grid,
    pick_list, pin, radio, responsive, rich_text, rule, sensor, slider, space, span, svg, text,
    text_editor, text_input, themer, toggler, tooltip, value, vertical_slider,
};

#[cfg(feature = "image")]
pub use iced::widget::{Image, image};

#[cfg(feature = "canvas")]
pub use iced::widget::{Canvas, canvas};

#[cfg(test)]
mod tests {
    #[test]
    fn compositing_reexports_are_accessible() {
        use super::compositing::{
            AnimLayer, AnimationOptions, AnimationRange, BlendMode, ClipPath, ClipShape, Compose,
            CompositeOperation, DashPattern, DecorationCache, DecorationLayer, DecorationLine,
            DecorationPaint, DecorationRenderer, DecorationStyle, Discrete, FillRule, Inset,
            Isolation, IterationCompositeOperation, Length, MaskClip, MaskComposite, MaskDimension,
            MaskLayer, MaskList, MaskMode, MaskRepeat, MaskRepeatAxis, MaskSize, MaskSource,
            Position, RangeOffset, ScrollAxis, ScrollMetrics, ScrollTimeline, ShapeRadius,
            StrokeCap, Timeline, TimelineName, TimelineOptions, TimelinePhase, TimelineRegistry,
            TimelineSample, TransformList, TransformPose, ViewInset, ViewMetrics, ViewRangeName,
            ViewTimeline, Wave, decoration, timeline,
        };
        fn assert_renderer<R: DecorationRenderer>() {}
        fn assert_compose<T: Compose>() {}

        let _ = BlendMode::Normal;
        let _ = Isolation::Auto;
        let _ = ClipPath::none();
        let _ = ClipShape::Inset(Inset::uniform(Length::px(0.0)));
        let _ = FillRule::NonZero;
        let _ = ShapeRadius::ClosestSide;
        let _ = Position::center();
        let _ = MaskList::none();
        let _ = MaskLayer::none();
        let _ = MaskSource::None;
        let _ = MaskMode::MatchSource;
        let _ = MaskComposite::Add;
        let _ = MaskClip::BorderBox;
        let _ = MaskRepeat::REPEAT;
        let _ = MaskRepeatAxis::Repeat;
        let _ = MaskSize::Auto;
        let _ = MaskDimension::Auto;

        let scroll_tl = ScrollTimeline::new(ScrollAxis::Block);
        let view_tl = ViewTimeline::new(ScrollAxis::Block);
        let registry = TimelineRegistry::new();
        let _ = (
            Timeline::from(&scroll_tl),
            Timeline::from(&view_tl),
            TimelineName::from("page"),
            TimelineOptions::default(),
            TimelinePhase::Active,
            TimelineSample {
                phase: TimelinePhase::Active,
                progress: 0.5,
                raw_progress: 0.5,
            },
            ScrollMetrics::vertical(0.0, 500.0, 200.0),
            ViewMetrics::new(
                ScrollMetrics::vertical(0.0, 500.0, 200.0),
                iced::Rectangle::with_size(iced::Size::new(100.0, 50.0)),
            ),
            ViewInset::ZERO,
            ViewRangeName::Cover,
            RangeOffset::entry(Length::px(0.0)),
            AnimationRange::cover(),
            registry.scroll("page", ScrollAxis::Block),
            std::any::type_name::<timeline::ScrollTimeline>(),
        );

        let line = DecorationLine::wavy(2.0, iced::Color::BLACK)
            .with_cap(StrokeCap::Round)
            .with_style(DecorationStyle::wavy_with(Wave::new(12.0, 3.0)));
        let _ = DashPattern::dashed(6.0, 4.0);
        let _ = DecorationCache::new();
        let _ = DecorationPaint::horizontal(line.clone(), iced::Point::ORIGIN, 60.0);
        let dec: DecorationLayer = decoration(line);
        let _: crate::Element<'_, ()> = dec.into();
        assert_renderer::<crate::Renderer>();

        assert_compose::<f32>();
        assert_compose::<TransformList>();
        assert_compose::<Discrete<u8>>();
        let composed_pose = TransformPose::compose(
            TransformList::new(),
            [AnimLayer::anim(
                iced_animate::Anim::constant(TransformList::new()),
                CompositeOperation::Add,
            )],
        );
        let _ = (
            TransformPose::from(TransformList::new()),
            composed_pose,
            AnimationOptions::new()
                .with_composite(CompositeOperation::Accumulate)
                .with_iteration_composite(IterationCompositeOperation::Accumulate),
            CompositeOperation::Replace,
            IterationCompositeOperation::Replace,
            Discrete::new(42_u8),
        );
    }
}
