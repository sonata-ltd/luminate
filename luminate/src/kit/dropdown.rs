//! [`Luminate::dropdown`] and its builder.

use std::borrow::Borrow;
use std::fmt::{self, Display};
use std::sync::Arc;

use iced::advanced::widget::Id;
use iced::widget::text::LineHeight;
use iced::{Font, Length, Padding, Pixels};

use super::field::{Decoration, decorate};
use crate::Element;
use crate::kit::Luminate;
use crate::theme::Theme;
use crate::widget::dropdown::{self, Status, Style};
use crate::widget::multi_border::Focus;

/// A Luminate dropdown, from [`Luminate::dropdown`]: a
/// [`widget::Dropdown`](crate::widget::Dropdown) with the input metrics,
/// font and menu tokens applied, in a focus ring, with an optional label,
/// hint, error bubble and action beside it.
///
/// Every method of the widget is available here too and overrides the token
/// it sets.
pub struct Dropdown<'a, T, Message> {
    theme: Arc<Theme>,
    widget: dropdown::Dropdown<'a, T, Message>,
    decoration: Decoration<'a, Message>,
}

impl Luminate {
    /// A dropdown over `options` with `selected` chosen, publishing
    /// `on_select(option)` on a pick, styled as a Luminate input.
    #[must_use]
    pub fn dropdown<'a, T, V, M>(
        &self,
        options: &'a [T],
        selected: Option<V>,
        on_select: impl Fn(T) -> M + 'a,
    ) -> Dropdown<'a, T, M>
    where
        T: PartialEq + 'a,
        V: Borrow<T>,
    {
        let input = self.theme.input;
        let tokens = self.theme.dropdown;

        let dropdown = dropdown::dropdown(options, selected, on_select)
            .height(input.height)
            .padding(input.padding)
            .text_size(Pixels(input.text_style.size))
            .text_line_height(input.text_style.line_height())
            .font(input.text_style.font())
            .menu_height(tokens.menu_height)
            .menu_padding(tokens.menu_padding)
            .item_height(tokens.item_height)
            .item_padding(tokens.item_padding)
            .handle_size(tokens.handle_size)
            .motion(self.motion.clone());

        Dropdown {
            theme: Arc::clone(&self.theme),
            widget: dropdown,
            decoration: Decoration::default(),
        }
    }
}

/// Forwards builder methods to the wrapped widget.
macro_rules! forward {
    ($($(#[$doc:meta])* $name:ident($($arg:ident: $ty:ty),*);)*) => {
        $(
            $(#[$doc])*
            #[must_use]
            pub fn $name(mut self, $($arg: $ty),*) -> Self {
                self.widget = self.widget.$name($($arg),*);
                self
            }
        )*
    };
}

impl<'a, T, Message> Dropdown<'a, T, Message> {
    forward! {
        /// Text shown while nothing is selected.
        placeholder(placeholder: &'a str);
        /// Text shown when the search matches nothing.
        empty(text: &'a str);
        /// Builds the content of a menu item. Defaults to the option's `Display`.
        item(view: impl Fn(&'a T) -> Element<'a, Message> + 'a);
        /// Enables search; see [`widget::Dropdown::search`](crate::widget::Dropdown::search).
        search(query: &'a str, on_search: impl Fn(String) -> Message + 'a);
        /// Text matched against the query for an option.
        search_key(key: impl Fn(&'a T) -> String + 'a);
        /// Revision counter of the options and search keys.
        options_revision(revision: u64);
        /// Whether Enter selects an exact search-key match.
        select_on_exact_match(enabled: bool);
        /// Whether filtering and exact matches distinguish letter case.
        search_case_sensitive(enabled: bool);
        /// Whether the widget filters options by the query.
        filter(filter: bool);
        /// Width of the field (default `Fill`).
        width(width: impl Into<Length>);
        /// Height of the field (default from the input tokens).
        height(height: impl Into<Pixels>);
        /// Padding of the field (default from the input tokens).
        padding(padding: impl Into<Padding>);
        /// Largest height of the menu (default from the dropdown tokens).
        menu_height(height: impl Into<Pixels>);
        /// Padding around the items (default from the dropdown tokens).
        menu_padding(padding: impl Into<Pixels>);
        /// Padding inside an item (default from the dropdown tokens).
        item_padding(padding: impl Into<Padding>);
        /// Size of the chevron (default from the dropdown tokens).
        handle_size(size: impl Into<Pixels>);
        /// Minimum height of an item (default from the dropdown tokens).
        item_height(height: impl Into<Pixels>);
        /// Text size of the field and the items (default from the input tokens).
        text_size(size: impl Into<Pixels>);
        /// Line height of the field and the items (default from the input tokens).
        text_line_height(line_height: impl Into<LineHeight>);
        /// Font of the field and the items (default from the input tokens).
        font(font: impl Into<Font>);
        /// Message published when the menu opens.
        on_open(message: Message);
        /// Message published when the menu closes.
        on_close(message: Message);
        /// Id of the dropdown, for focus operations.
        id(id: impl Into<Id>);
        /// Style function in place of the theme's style. The error look
        /// still paints the border red.
        style(style: impl Fn(&Theme, Status) -> Style + 'a);
    }

    /// Like the `on_select` of [`Luminate::dropdown`], if `Some`; `None`
    /// disables the dropdown.
    #[must_use]
    pub fn on_select_maybe<F>(mut self, on_select: Option<F>) -> Self
    where
        F: Fn(T) -> Message + 'a,
    {
        self.widget = self.widget.on_select_maybe(on_select);
        self
    }

    /// Caption above the field.
    #[must_use]
    pub fn label(mut self, label: &'a str) -> Self {
        self.decoration.label = Some(label);
        self
    }

    /// Hint below the field.
    #[must_use]
    pub fn hint(mut self, hint: &'a str) -> Self {
        self.decoration.hint = Some(hint);
        self
    }

    /// `Some(message)` shows the error look and floats the message in a
    /// bubble next to the field; `None` the normal look.
    #[must_use]
    pub fn error(mut self, message: Option<&'a str>) -> Self {
        self.decoration.error = message;
        self
    }

    /// An element placed to the right of the field.
    #[must_use]
    pub fn action(mut self, action: impl Into<Element<'a, Message>>) -> Self {
        self.decoration.action = Some(action.into());
        self
    }
}

impl<'a, T, M> From<Dropdown<'a, T, M>> for Element<'a, M>
where
    T: Clone + Display + 'a,
    M: Clone + 'a,
{
    fn from(builder: Dropdown<'a, T, M>) -> Self {
        let Dropdown {
            theme,
            widget: dropdown,
            decoration,
        } = builder;

        let enabled = dropdown.is_enabled();
        let height = dropdown.field_height();
        let dropdown = if decoration.error.is_some() {
            dropdown.error_border()
        } else {
            dropdown
        };

        decorate(
            &theme,
            dropdown.into(),
            Focus::Custom(Box::new(dropdown::is_engaged)),
            enabled,
            height,
            Length::Shrink,
            decoration,
        )
    }
}

impl<T, Message> fmt::Debug for Dropdown<'_, T, Message> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropdown")
            .field("dropdown", &self.widget)
            .field("label", &self.decoration.label)
            .field("hint", &self.decoration.hint)
            .field("error", &self.decoration.error)
            .field("action", &self.decoration.action.is_some())
            .finish_non_exhaustive()
    }
}
