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
//! # Reporting containers
//!
//! `column`, `row`, `grid`, `keyed::column`, `container` (and iced's
//! alignment helpers `center`, `right`, `bottom`, …), `button`,
//! `scrollable` and `stack`, with the `column!`, `row!` and `stack!`
//! macros, are Luminate's: iced's API and style types (`button::Style`,
//! `container::Catalog`, …), plus a report of how they draw
//! ([`iced_texture_cache::report`]). A [`Layer`] whose content is built from
//! them, and told it is trusted ([`Layer::culled_discovery`]), finds the
//! layers inside it by drawing only what is in view and the way to them.
//! Their types default to Luminate's [`Theme`](crate::Theme) and
//! [`Renderer`](crate::Renderer); any theme implementing iced's Catalogs and
//! any renderer implementing [`TextureRenderer`](iced_texture_cache::TextureRenderer)
//! work too. The scrollable's `Direction`, `Scrollbar`, `Anchor` and
//! `Viewport` are Luminate's own, with iced's meaning.
//!
//! # Fallback, and what an import cannot do
//!
//! Every other iced widget is re-exported here by name (`text`, `checkbox`,
//! `slider`, `tooltip`, `pane_grid`, `mouse_area`, …; `image` and `canvas`
//! behind their features), never by wildcard. Those that hold content do
//! not report: inside a layer they make it traverse its content in full,
//! which is always correct, only slower. Importing this namespace changes
//! nothing about widgets constructed elsewhere: an `iced::widget::column`
//! built in another module, or by a library, stays iced's — a Rust import
//! cannot intercept another path's constructor — and a generic wrapper
//! that reports its own clip or translation cannot vouch for what a hidden
//! child does. Hence trust is a per-layer promise, not something the
//! namespace grants.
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
// Luminate's containers report how they draw (see
// `iced_texture_cache::report`); a layer whose content is built from them,
// and told its content is trusted (`Layer::culled_discovery`), finds its
// members without drawing what is out of view. Their types default to
// Luminate's `Theme` and `Renderer`. Every other iced widget is re-exported
// by name below — never by a wildcard, so that no iced container can stand
// in for a reporting one unnoticed.

/// Distribute content vertically: Luminate's reporting column
/// (`iced::widget::column`'s API; see [`iced_texture_cache::Column`]).
pub mod column {
    pub use iced_texture_cache::column::column;

    /// A container that distributes its contents vertically.
    pub type Column<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Column<'a, Message, Theme, Renderer>;

    /// A [`Column`] that wraps its contents.
    pub type Wrapping<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::column::Wrapping<'a, Message, Theme, Renderer>;
}
pub use column::{Column, column};

/// Distribute content horizontally: Luminate's reporting row.
pub mod row {
    pub use iced_texture_cache::row::row;

    /// A container that distributes its contents horizontally.
    pub type Row<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Row<'a, Message, Theme, Renderer>;

    /// A [`Row`] that wraps its contents.
    pub type Wrapping<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::row::Wrapping<'a, Message, Theme, Renderer>;
}
pub use row::{Row, row};

/// Distribute content on a grid: Luminate's reporting grid.
pub mod grid {
    pub use iced_texture_cache::grid::{Sizing, aspect_ratio, grid};

    /// A container that distributes its contents on a responsive grid.
    pub type Grid<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Grid<'a, Message, Theme, Renderer>;
}
pub use grid::{Grid, grid};

/// Keyed widgets: Luminate's reporting keyed column.
pub mod keyed {
    pub use iced_texture_cache::keyed::column;

    /// A column whose children keep their state by key.
    pub type Column<'a, Key, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::keyed::Column<'a, Key, Message, Theme, Renderer>;
}
pub use keyed::column as keyed_column;

/// Align content inside a box: Luminate's reporting container, with iced's
/// style types.
pub mod container {
    pub use iced_texture_cache::container::{
        Catalog, Style, StyleFn, background, bordered_box, bottom, bottom_center, bottom_right,
        center, center_x, center_y, container, danger, dark, draw_background, layout, primary,
        right, right_center, rounded_box, secondary, success, transparent, warning,
    };

    /// A widget that aligns its contents inside its boundaries.
    pub type Container<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Container<'a, Message, Theme, Renderer>;
}
pub use container::{
    Container, bottom, bottom_center, bottom_right, center, center_x, center_y, container, right,
    right_center,
};

/// Buttons: Luminate's reporting button, with iced's style types.
pub mod button {
    pub use iced_texture_cache::button::{
        Catalog, DEFAULT_PADDING, Status, Style, StyleFn, background, button, danger, primary,
        secondary, subtle, success, text, warning,
    };

    /// A widget that produces a message when pressed.
    pub type Button<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Button<'a, Message, Theme, Renderer>;
}
pub use button::{Button, button};

/// Scrollables: Luminate's reporting scrollable. Its style types are iced's;
/// its [`Direction`](scrollable::Direction), [`Scrollbar`](scrollable::Scrollbar),
/// [`Anchor`](scrollable::Anchor) and [`Viewport`](scrollable::Viewport) are
/// Luminate's own (iced keeps theirs' fields private), with iced's meaning.
pub mod scrollable {
    pub use iced_texture_cache::scrollable::{
        AbsoluteOffset, Anchor, AutoScroll, Catalog, Direction, Gutter, Rail, RelativeOffset,
        Scrollbar, Scroller, Status, Style, StyleFn, Viewport, default, scrollable,
    };

    /// A widget that can display an infinite amount of content with a
    /// scrollbar.
    pub type Scrollable<'a, Message, Theme = crate::Theme, Renderer = crate::Renderer> =
        iced_texture_cache::Scrollable<'a, Message, Theme, Renderer>;
}
pub use scrollable::{Scrollable, scrollable};

/// Content on top of other content: Luminate's stack, whose layers only
/// stack (so a layer's members may overflow it) and which reports how it
/// draws.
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

/// Layers and compositing: what draws a subtree once and composites it every
/// frame (transforms, 3D, opacity, filters, glass), and the reporting
/// contract its culled discovery rests on.
pub mod compositing {
    /// CSS filters for [`Layer::filter`] and [`Layer::backdrop_filter`].
    pub use iced_animate::filter::{DropShadow, Filter, FilterList};
    /// Where a [`Layer::backdrop_filter`] reads, and its edges.
    pub use iced_texture_cache::effect::{Backdrop, BackdropEdge};
    pub use iced_texture_cache::{
        Cached, ContentStack, FilterQuality, Frosted, Layer, Morph, MorphFrame, MorphPath, Pager,
        PixelSnap, TextureCache, TextureCacheId, cached, content_stack, frosted, layer, pager,
        report,
    };
}
pub use compositing::{Layer, layer};

// Stock iced widgets and helpers, by name. Containers among them (tooltip,
// pane_grid, mouse_area, pin, float, sensor, themer, responsive, hover,
// opaque) do not report how they draw: inside a layer they are drawn in
// full, or (forwarding invisibly) fall under the layer's trust promise.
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
