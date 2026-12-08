use iced::{Background, Border, Color};

use crate::widget::pick_indicator::{self, Pick};

/// What a row is like while it is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Status {
    /// The cursor is over the row.
    pub hovered: bool,
    /// The mouse button is down on the row.
    pub pressed: bool,
    /// The pick state of the row.
    pub pick: Pick,
    /// The row cannot be selected.
    pub disabled: bool,
    /// An odd row of a striped table.
    pub odd: bool,
    /// The keyboard cursor is on the row and the table is focused.
    pub active: bool,
}

/// Colors of the table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    /// Background of the table.
    pub background: Option<Background>,
    /// Border of the table.
    pub border: Border,
    /// Background of the header.
    pub header_background: Option<Background>,
    /// Default text color of the headers.
    pub header_text: Color,
    /// Line under the header.
    pub divider: Color,
    /// Background of a row in its state.
    pub row_background: Option<Background>,
    /// Veil over the content of a disabled row.
    pub row_veil: Option<Background>,
    /// Radius of the cell.
    pub cell_radius: f32,
    /// Border of the keyboard cursor.
    pub focus_ring: Border,
    /// Colors of the pick indicator.
    pub indicator: pick_indicator::Style,
}

/// Computes the [`Style`] for a status.
pub type StyleFn<'a, Theme> = Box<dyn Fn(&Theme, Status) -> Style + 'a>;

/// A theme that can style this widget. Implemented by Luminate's
/// [`Theme`](crate::Theme), from its tokens (`theme/catalog.rs`).
pub trait Catalog {
    /// The item class of the [`Catalog`].
    type Class<'a>;

    /// The default class produced by the [`Catalog`].
    fn default<'a>() -> Self::Class<'a>;

    /// The [`Style`] of a class with the given status.
    fn style(&self, class: &Self::Class<'_>, status: Status) -> Style;
}
