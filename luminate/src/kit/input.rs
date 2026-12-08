//! [`Luminate::input`] and its builder.

use std::fmt;
use std::sync::Arc;

use iced::advanced::widget;
use iced::advanced::widget::tree::{self, Tag};
use iced::widget::text::LineHeight;
use iced::widget::text_input;
use iced::{Font, Length, Padding, Pixels};

use super::field::{Decoration, decorate};
use crate::kit::Luminate;
use crate::theme::{InputClass, Theme};
use crate::widget::multi_border::Focus;
use crate::{Element, Renderer};

/// Whether any `text_input` in `tree` is focused.
fn text_input_focused(tree: &tree::Tree) -> bool {
    type Paragraph = <Renderer as iced::advanced::text::Renderer>::Paragraph;

    if tree.tag == Tag::of::<text_input::State<Paragraph>>() {
        return tree
            .state
            .downcast_ref::<text_input::State<Paragraph>>()
            .is_focused();
    }

    tree.children.iter().any(text_input_focused)
}

/// A Luminate text input, from [`Luminate::input`]: the field with its
/// focus ring, and an optional label above, hint below and error bubble.
/// Without [`on_input`](Self::on_input) it is read-only.
///
/// Height, padding, font, text size and line height come from the input
/// tokens until a builder method sets them; the colours come from the
/// theme's [`InputClass`] until [`style`](Self::style) replaces them.
pub struct Input<'a, Message> {
    theme: Arc<Theme>,
    value: &'a str,
    placeholder: &'a str,
    label: Option<&'a str>,
    hint: Option<&'a str>,
    error: Option<&'a str>,
    height: f32,
    width: Length,
    padding: Padding,
    font: Font,
    size: Pixels,
    line_height: LineHeight,
    id: Option<widget::Id>,
    secure: bool,
    on_change: Option<Box<dyn Fn(String) -> Message + 'a>>,
    on_submit: Option<Message>,
    style: Option<text_input::StyleFn<'a, Theme>>,
}

impl Luminate {
    /// A text input showing `value`, with `placeholder` while it is empty.
    #[must_use]
    pub fn input<'a, M>(&self, placeholder: &'a str, value: &'a str) -> Input<'a, M> {
        let tokens = self.theme.input;

        Input {
            theme: Arc::clone(&self.theme),
            value,
            placeholder,
            label: None,
            hint: None,
            error: None,
            height: tokens.height,
            width: Length::Fill,
            padding: tokens.padding,
            font: tokens.text_style.font(),
            size: Pixels(tokens.text_style.size),
            line_height: tokens.text_style.line_height(),
            id: None,
            secure: false,
            on_change: None,
            on_submit: None,
            style: None,
        }
    }
}

impl<'a, Message> Input<'a, Message> {
    /// Enables editing and sets the message published on every change.
    #[must_use]
    pub fn on_input(mut self, on_input: impl Fn(String) -> Message + 'a) -> Self {
        self.on_change = Some(Box::new(on_input));
        self
    }

    /// Enables the input if `on_input` is `Some`, makes it read-only
    /// otherwise.
    #[must_use]
    pub fn on_input_maybe<F>(mut self, on_input: Option<F>) -> Self
    where
        F: Fn(String) -> Message + 'a,
    {
        self.on_change =
            on_input.map(|on_input| Box::new(on_input) as Box<dyn Fn(String) -> Message + 'a>);
        self
    }

    /// Message published when Enter is pressed.
    #[must_use]
    pub fn on_submit(mut self, message: Message) -> Self {
        self.on_submit = Some(message);
        self
    }

    /// Like [`on_submit`](Self::on_submit) when `Some`.
    #[must_use]
    pub fn on_submit_maybe(mut self, message: Option<Message>) -> Self {
        self.on_submit = message;
        self
    }

    /// Caption above the field.
    #[must_use]
    pub fn label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    /// Hint below the field.
    #[must_use]
    pub fn hint(mut self, hint: &'a str) -> Self {
        self.hint = Some(hint);
        self
    }

    /// `Some(message)` shows the error look (red border, red hint) and
    /// floats the message in a bubble next to the field; `None` the normal
    /// look.
    #[must_use]
    pub fn error(mut self, message: Option<&'a str>) -> Self {
        self.error = message;
        self
    }

    /// Sets the height of the field (default from the input tokens).
    #[must_use]
    pub fn height(mut self, height: impl Into<Pixels>) -> Self {
        self.height = height.into().0;
        self
    }

    /// Sets the width of the field, label and hint (default `Fill`).
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Sets the padding inside the field (default from the input tokens).
    #[must_use]
    pub fn padding(mut self, padding: impl Into<Padding>) -> Self {
        self.padding = padding.into();
        self
    }

    /// Sets the font (default from the input tokens).
    #[must_use]
    pub fn font(mut self, font: Font) -> Self {
        self.font = font;
        self
    }

    /// Sets the text size (default from the input tokens).
    #[must_use]
    pub fn size(mut self, size: impl Into<Pixels>) -> Self {
        self.size = size.into();
        self
    }

    /// Sets the line height (default from the input tokens).
    #[must_use]
    pub fn line_height(mut self, line_height: impl Into<LineHeight>) -> Self {
        self.line_height = line_height.into();
        self
    }

    /// Sets the widget id, for `text_input::focus` and friends.
    #[must_use]
    pub fn id(mut self, id: impl Into<widget::Id>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Masks the text (passwords).
    #[must_use]
    pub fn secure(mut self, secure: bool) -> Self {
        self.secure = secure;
        self
    }

    /// Replaces the field's colours with a style closure (the error look
    /// included).
    #[must_use]
    pub fn style(
        mut self,
        style: impl Fn(&Theme, text_input::Status) -> text_input::Style + 'a,
    ) -> Self {
        self.style = Some(Box::new(style));
        self
    }
}

impl<'a, M: Clone + 'a> From<Input<'a, M>> for Element<'a, M> {
    fn from(builder: Input<'a, M>) -> Self {
        let Input {
            theme,
            value,
            placeholder,
            label,
            hint,
            error,
            height,
            width,
            padding,
            font,
            size,
            line_height,
            id,
            secure,
            on_change: on_input,
            on_submit,
            style,
        } = builder;

        let enabled = on_input.is_some();
        let class = match style {
            Some(style) => InputClass::Custom(style),
            None if error.is_some() => InputClass::Error,
            None => InputClass::Normal,
        };

        let mut input: text_input::TextInput<'a, M, Theme, Renderer> =
            text_input::TextInput::new(placeholder, value)
                .font(font)
                .size(size)
                .line_height(line_height)
                .padding(padding)
                .width(width)
                .secure(secure)
                .on_input_maybe(on_input)
                .on_submit_maybe(on_submit)
                .class(class);

        if let Some(id) = id {
            input = input.id(id);
        }

        decorate(
            &theme,
            input.into(),
            Focus::Custom(Box::new(text_input_focused)),
            enabled,
            height,
            width,
            Decoration {
                label,
                hint,
                error,
                action: None,
            },
        )
    }
}

impl<Message> fmt::Debug for Input<'_, Message> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Input")
            .field("value", &self.value)
            .field("placeholder", &self.placeholder)
            .field("label", &self.label)
            .field("hint", &self.hint)
            .field("error", &self.error)
            .field("height", &self.height)
            .field("width", &self.width)
            .field("id", &self.id)
            .field("secure", &self.secure)
            .field("size", &self.size)
            .field("editable", &self.on_change.is_some())
            .field("submits", &self.on_submit.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_is_one_option() {
        let kit = Luminate::new();
        let i = kit.input::<()>("p", "v").error(Some("bad"));
        assert_eq!(i.error, Some("bad"));
        let i = i.error(None);
        assert_eq!(i.error, None);
    }

    #[test]
    fn debug_reports_the_closures_as_flags() {
        let i = Luminate::new()
            .input("p", "v")
            .on_input(|_| ())
            .on_submit(());
        let text = format!("{i:?}");
        assert!(
            text.contains("editable: true") && text.contains("submits: true"),
            "{text}"
        );
    }

    #[test]
    fn the_tokens_are_defaults_the_application_overrides() {
        let kit = Luminate::new();
        let tokens = kit.theme().input;
        let i = kit.input::<()>("p", "v");
        assert_eq!(i.height, tokens.height);
        assert_eq!(i.padding, tokens.padding);

        let i = i.height(50.0).padding(2);
        assert_eq!(i.height, 50.0);
        assert_eq!(i.padding, Padding::new(2.0));
    }
}
