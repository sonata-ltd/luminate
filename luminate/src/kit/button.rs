//! [`Luminate::button`] and its builder.

use std::fmt;

use iced::Alignment::Center;
use iced::Length::{self, Fill};
use iced::Padding;
use iced::advanced::{svg, widget};
use iced::alignment::Horizontal;
use iced::widget::text::LineHeight;
use iced::widget::{Svg, button, container, row};

use crate::kit::Luminate;
use crate::theme::typography::styled_text;
use crate::theme::{ButtonClass, ButtonTheme, SvgClass, Theme};
use crate::widget::interaction_override::interaction_override;
use crate::widget::multi_border::{Ring, Style, multi_border};
use crate::{Element, Renderer};

/// Visual weight of a button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ButtonHierarchy {
    /// Accent-filled default.
    #[default]
    Primary,
    /// Neutral fill.
    Secondary,
    /// Text only, no fill.
    Tertiary,
    /// Red fill for dangerous actions.
    Destructive,
}

/// Size preset of a button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ButtonSize {
    /// Compact preset; the default.
    #[default]
    Small,
    /// Middle preset.
    Medium,
    /// Largest preset.
    Large,
}

/// What a button shows.
#[derive(Debug, Clone)]
pub enum ButtonContent<'a> {
    /// A text label.
    Text(&'a str),
    /// An icon only.
    Icon(svg::Handle),
    /// An icon followed by a text label.
    Combined {
        /// The icon, drawn before the text.
        icon: svg::Handle,
        /// The label.
        text: &'a str,
    },
}

/// A Luminate button, from [`Luminate::button`] or
/// [`Luminate::icon_button`]. Without [`on_press`](Self::on_press) it is
/// disabled.
///
/// The padding comes from the button tokens for the size preset and the
/// content, unless [`padding`](Self::padding) sets it; the colours come from
/// the theme's [`ButtonClass`] for the hierarchy, unless
/// [`style`](Self::style) replaces them.
pub struct Button<'a, Message> {
    tokens: ButtonTheme,
    content: ButtonContent<'a>,
    hierarchy: ButtonHierarchy,
    size: ButtonSize,
    padding: Option<Padding>,
    width: Length,
    height: Length,
    align_x: Horizontal,
    line_height: Option<LineHeight>,
    id: Option<widget::Id>,
    on_press: Option<Message>,
    default_interaction: bool,
    flat: bool,
    style: Option<button::StyleFn<'a, Theme>>,
}

impl Luminate {
    /// A text button in the theme's look: [`ButtonHierarchy::Primary`],
    /// [`ButtonSize::Small`], with the pressed ring of the button tokens.
    #[must_use]
    pub fn button<'a, M>(&self, label: &'a str) -> Button<'a, M> {
        Button::new(&self.theme.button, ButtonContent::Text(label))
    }

    /// An icon-only button in the theme's look; add a label with
    /// [`Button::label`].
    #[must_use]
    pub fn icon_button<'a, M>(&self, icon: impl Into<svg::Handle>) -> Button<'a, M> {
        Button::new(&self.theme.button, ButtonContent::Icon(icon.into()))
    }
}

impl<'a, Message> Button<'a, Message> {
    fn new(tokens: &ButtonTheme, content: ButtonContent<'a>) -> Self {
        Self {
            tokens: *tokens,
            content,
            hierarchy: ButtonHierarchy::default(),
            size: ButtonSize::default(),
            padding: None,
            width: Length::Shrink,
            height: Length::Shrink,
            align_x: Horizontal::Center,
            line_height: None,
            id: None,
            on_press: None,
            default_interaction: false,
            flat: false,
            style: None,
        }
    }

    /// Sets the text; combined with the icon if one is set.
    #[must_use]
    pub fn label(mut self, text: &'a str) -> Self {
        self.content = match self.content {
            ButtonContent::Icon(icon) | ButtonContent::Combined { icon, .. } => {
                ButtonContent::Combined { icon, text }
            }
            ButtonContent::Text(_) => ButtonContent::Text(text),
        };
        self
    }

    /// Sets the icon; combined with the text if one is set.
    #[must_use]
    pub fn icon(mut self, icon: impl Into<svg::Handle>) -> Self {
        let icon = icon.into();
        self.content = match self.content {
            ButtonContent::Text(text) | ButtonContent::Combined { text, .. } => {
                ButtonContent::Combined { icon, text }
            }
            ButtonContent::Icon(_) => ButtonContent::Icon(icon),
        };
        self
    }

    /// Visual weight (default [`ButtonHierarchy::Primary`]).
    #[must_use]
    pub fn hierarchy(mut self, hierarchy: ButtonHierarchy) -> Self {
        self.hierarchy = hierarchy;
        self
    }

    /// Size preset (default [`ButtonSize::Small`]); picks the padding
    /// unless [`padding`](Self::padding) is set.
    #[must_use]
    pub fn size(mut self, size: ButtonSize) -> Self {
        self.size = size;
        self
    }

    /// Overrides the padding the size preset gives.
    #[must_use]
    pub fn padding(mut self, padding: impl Into<Padding>) -> Self {
        self.padding = Some(padding.into());
        self
    }

    /// Sets the width (default `Shrink`).
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Sets the height (default `Shrink`).
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = height.into();
        self
    }

    /// Aligns the label horizontally (default `Center`). With an icon, it
    /// aligns the label in the space after the icon.
    #[must_use]
    pub fn align_x(mut self, alignment: Horizontal) -> Self {
        self.align_x = alignment;
        self
    }

    /// Overrides the label's line height.
    #[must_use]
    pub fn line_height(mut self, line_height: impl Into<LineHeight>) -> Self {
        self.line_height = Some(line_height.into());
        self
    }

    /// Sets the widget id.
    #[must_use]
    pub fn id(mut self, id: impl Into<widget::Id>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Enables the button and sets the message it publishes.
    #[must_use]
    pub fn on_press(mut self, message: Message) -> Self {
        self.on_press = Some(message);
        self
    }

    /// Enables the button if `message` is `Some`, disables it otherwise.
    #[must_use]
    pub fn on_press_maybe(mut self, message: Option<Message>) -> Self {
        self.on_press = message;
        self
    }

    /// Keeps the default cursor over the button instead of the pointer.
    #[must_use]
    pub fn default_interaction(mut self) -> Self {
        self.default_interaction = true;
        self
    }

    /// Draws no pressed ring, and keeps the default cursor.
    #[must_use]
    pub fn flat(mut self) -> Self {
        self.flat = true;
        self
    }

    /// Replaces the colours of the hierarchy with a style closure.
    #[must_use]
    pub fn style(mut self, style: impl Fn(&Theme, button::Status) -> button::Style + 'a) -> Self {
        self.style = Some(Box::new(style));
        self
    }
}

impl<'a, M: Clone + 'a> From<Button<'a, M>> for Element<'a, M> {
    fn from(builder: Button<'a, M>) -> Self {
        let Button {
            tokens,
            content,
            hierarchy,
            size,
            padding,
            width,
            height,
            align_x,
            line_height,
            id,
            on_press,
            default_interaction,
            flat,
            style,
        } = builder;

        let is_disabled = on_press.is_none();
        let size_tokens = tokens.padding(size);
        let padding = padding.unwrap_or_else(|| size_tokens.for_content(&content));

        let label = move |text: &'a str| {
            let mut label = styled_text::<Theme, Renderer>(text, tokens.label)
                .align_x(align_x)
                .width(Fill);
            if let Some(line_height) = line_height {
                label = label.line_height(line_height);
            }
            label
        };
        // The icon follows the label colour per status through the theme's
        // `svg::Catalog`, like the label does through `button::Catalog`.
        let icon = move |handle| {
            Svg::<Theme>::new(handle)
                .width(tokens.icon_size)
                .height(tokens.icon_size)
                .class(SvgClass::ButtonIcon {
                    hierarchy,
                    disabled: is_disabled,
                })
        };

        let content: Element<'a, M> = match content {
            ButtonContent::Text(text) => label(text).into(),
            ButtonContent::Icon(handle) => icon(handle).into(),
            ButtonContent::Combined { icon: handle, text } => row![icon(handle), label(text)]
                .spacing(size_tokens.icon_spacing)
                .align_y(Center)
                .into(),
        };

        let class = match style {
            Some(style) => ButtonClass::Custom(style),
            None => ButtonClass::Hierarchy(hierarchy),
        };

        let mut button: Element<'_, M> = button(content)
            .padding(padding)
            .width(width)
            .height(height)
            .on_press_maybe(on_press)
            .class(class)
            .into();

        // The pressed ring is drawn outside the layout box, so a row of
        // buttons sits as tightly at rest as it would with no ring at all;
        // an ancestor that clips will cut it. The closure reads the tokens
        // from the theme it is handed, capturing only the hierarchy.
        if !flat {
            button = multi_border(button)
                .disabled(is_disabled)
                .style(move |theme: &Theme, status| {
                    if !status.is_pressed || status.is_disabled {
                        return Style::new();
                    }

                    let t = theme.button;
                    let variant = t.variant(hierarchy);

                    Style::new().ring(
                        Ring::outer(t.ring_width, variant.ring)
                            .offset(t.ring_offset)
                            .radius(t.ring_radius)
                            .overflowing(),
                    )
                })
                .into();
        }

        // The default interaction is `None`, which drops the pointer cursor
        // the button asks for without proposing another.
        let area: Element<'a, M> = if default_interaction || flat {
            interaction_override(button).into()
        } else {
            button
        };

        match id {
            Some(id) => container(area).id(id).into(),
            None => area,
        }
    }
}

impl<Message> fmt::Debug for Button<'_, Message> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Button")
            .field("content", &self.content)
            .field("hierarchy", &self.hierarchy)
            .field("size", &self.size)
            .field("padding", &self.padding)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("align_x", &self.align_x)
            .field("line_height", &self.line_height)
            .field("id", &self.id)
            .field("enabled", &self.on_press.is_some())
            .field("flat", &self.flat)
            .field("styled", &self.style.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn icon() -> svg::Handle {
        svg::Handle::from_memory(b"<svg xmlns='http://www.w3.org/2000/svg'/>".as_slice())
    }

    #[test]
    fn label_and_icon_combine_in_either_order() {
        let kit = Luminate::new();
        let a = kit.button::<()>("Go").icon(icon());
        let b = kit.icon_button::<()>(icon()).label("Go");
        assert!(matches!(
            a.content,
            ButtonContent::Combined { text: "Go", .. }
        ));
        assert!(matches!(
            b.content,
            ButtonContent::Combined { text: "Go", .. }
        ));
    }

    #[test]
    fn setting_a_label_twice_replaces_it() {
        let b = Luminate::new().button::<()>("One").label("Two");
        assert!(matches!(b.content, ButtonContent::Text("Two")));
    }

    #[test]
    fn debug_needs_no_debug_message() {
        struct Opaque;
        let text = format!("{:?}", Luminate::new().button("x").on_press(Opaque));
        assert!(text.contains("enabled: true"), "{text}");
    }

    #[test]
    fn on_press_maybe_disables_with_none() {
        let b = Luminate::new().button("x").on_press(1).on_press_maybe(None);
        assert!(b.on_press.is_none());
    }

    #[test]
    fn a_padding_set_by_the_application_wins_over_the_size_preset() {
        let b = Luminate::new()
            .button::<()>("x")
            .padding(3)
            .size(ButtonSize::Large);
        assert_eq!(b.padding, Some(Padding::new(3.0)));
    }
}
