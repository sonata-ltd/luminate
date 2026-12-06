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
//! Each widget is styled through its own `Catalog`, implemented for
//! `iced::Theme` here (neutral colours derived from the theme's extended
//! palette) and for [`theme::Theme`](crate::theme::Theme) in `theme/` (from
//! the Luminate tokens). A `Style` holds paint only; sizes reach a widget
//! through its builder methods.
//!
//! Only the widget types and their helper functions are re-exported here.
//! Per-widget `Style`, `Status`, `Catalog` and `StyleFn` live in their
//! modules (`widget::multi_border::Style`, …), as in `iced::widget`.

/// Generates the `StyleFn` alias, the `Catalog` trait and its `iced::Theme`
/// implementation for the widget module it is invoked in.
///
/// The module must define `Style` (and `Status` for the first form). The
/// closure is the `iced::Theme` default class. The implementation for
/// `crate::theme::Theme` lives in `theme/`, next to the tokens it reads.
macro_rules! catalog {
    // A style that depends on an interaction status.
    (status: $status:ty, |$theme:ident, $st:ident| $default:expr) => {
        /// Computes the [`Style`] for a status.
        pub type StyleFn<'a, Theme> = Box<dyn Fn(&Theme, $status) -> Style + 'a>;

        /// A theme that can style this widget.
        pub trait Catalog {
            /// The item class of the [`Catalog`].
            type Class<'a>;

            /// The default class produced by the [`Catalog`].
            fn default<'a>() -> Self::Class<'a>;

            /// The [`Style`] of a class with the given status.
            fn style(&self, class: &Self::Class<'_>, status: $status) -> Style;
        }

        impl Catalog for iced::Theme {
            type Class<'a> = StyleFn<'a, Self>;

            fn default<'a>() -> Self::Class<'a> {
                Box::new(|$theme: &iced::Theme, $st: $status| $default)
            }

            fn style(&self, class: &Self::Class<'_>, status: $status) -> Style {
                class(self, status)
            }
        }
    };
    // A style that depends on the theme alone.
    (|$theme:ident| $default:expr) => {
        /// Computes the [`Style`].
        pub type StyleFn<'a, Theme> = Box<dyn Fn(&Theme) -> Style + 'a>;

        /// A theme that can style this widget.
        pub trait Catalog {
            /// The item class of the [`Catalog`].
            type Class<'a>;

            /// The default class produced by the [`Catalog`].
            fn default<'a>() -> Self::Class<'a>;

            /// The [`Style`] of a class.
            fn style(&self, class: &Self::Class<'_>) -> Style;
        }

        impl Catalog for iced::Theme {
            type Class<'a> = StyleFn<'a, Self>;

            fn default<'a>() -> Self::Class<'a> {
                Box::new(|$theme: &iced::Theme| $default)
            }

            fn style(&self, class: &Self::Class<'_>) -> Style {
                class(self)
            }
        }
    };
}

pub mod animated_text;
pub mod collapsible_bar;
pub mod dropdown;
pub mod error_bubble;
pub mod fading_scrollable;
pub mod interaction_override;
pub mod multi_border;
pub mod pick_indicator;
pub mod progress_bar;
pub use collapsible_bar::{header, sidebar};
pub mod table;
pub mod tabs;
mod tap;
pub mod virtual_list;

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
    //! Widget types ([`Layer`], [`Frosted`], [`Pager`], [`ContentStack`],
    //! [`Stack`], [`Publishing`]) default to Luminate's [`Theme`](crate::Theme)
    //! and [`Renderer`](crate::Renderer) so they convert directly into
    //! [`crate::Element`].
    /// CSS filters for [`Layer::filter`] and [`Layer::backdrop_filter`].
    pub use iced_animate::filter::{DropShadow, Filter, FilterList};
    /// CSS gradients for [`GradientLayer`].
    pub use iced_animate::gradient::Gradient;
    /// 2D and 3D transforms for [`Layer::transform`], [`Layer::perspective`],
    /// and [`Layer::transform_style`].
    pub use iced_animate::transform::scene::{BackfaceVisibility, TransformStyle};
    pub use iced_animate::transform::{TransformList, TransformOrigin};
    /// CSS length units for filter radii, transform origins, and layouts.
    pub use iced_animate::values::{Length, LengthPercentage};
    /// Backdrop configuration, source mapping, and cross-window publishers.
    pub use iced_texture_cache::effect::{
        Anchor, Backdrop, BackdropEdge, DesktopOrigins, Fit, FitAlign, Mapping, NamedBackdrop,
        Publisher, RootBackdrop, SourceMapping,
    };
    pub use iced_texture_cache::{
        Corner, Corners, FilterQuality, GenieShape, GradientLayer, Morph, MorphFrame, MorphPath,
        PixelSnap, PublicationScope, TextureCache, TextureCacheId, Warp, content_stack, frosted,
        gradient, layer, pager, publishing, stack,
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

    /// A cross-fading content stack defaulting to Luminate's
    /// [`Theme`](crate::Theme) and [`Renderer`](crate::Renderer).
    pub type ContentStack<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::ContentStack<'a, Message, Theme, Renderer>;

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
