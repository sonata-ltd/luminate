use iced::{Background, Border, Color, Shadow};

/// State of the field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Waiting.
    Active,
    /// The cursor is over the field.
    Hovered,
    /// The menu is open.
    Opened,
    /// The dropdown is disabled.
    Disabled,
}

/// Colors of the dropdown: field, menu and items.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    /// Field background.
    pub background: Background,
    /// Field border.
    pub border: Border,
    /// Color of the selected value.
    pub text: Color,
    /// Color of the placeholder.
    pub placeholder: Color,
    /// Color of the chevron.
    pub handle: Color,
    /// Menu background.
    pub menu_background: Background,
    /// Menu border.
    pub menu_border: Border,
    /// Menu shadow.
    pub menu_shadow: Shadow,
    /// Background of the highlighted item.
    pub item_hovered: Background,
    /// Background of the selected item.
    pub item_selected: Background,
    /// Corner radius of an item background.
    pub item_radius: f32,
    /// Text color of an item.
    pub item_text: Color,
    /// Text color of the selected item.
    pub item_selected_text: Color,
    /// Color of the check mark.
    pub check: Color,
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
