//! The decoration a form field shares between [`Input`](super::Input) and
//! [`Dropdown`](super::Dropdown): the focus ring, the error bubble, the label
//! above and the hint below.

use iced::widget::{Column, Row};
use iced::{Alignment, Length};

use crate::Element;
use crate::theme::typography::styled_text;
use crate::theme::{TextClass, Theme};
use crate::widget::error_bubble::ErrorBubble;
use crate::widget::multi_border::{Focus, Ring, Style, multi_border};

/// The captions and state around a field.
pub(super) struct Decoration<'a, M> {
    pub label: Option<&'a str>,
    pub hint: Option<&'a str>,
    pub error: Option<&'a str>,
    pub action: Option<Element<'a, M>>,
}

impl<M> Default for Decoration<'_, M> {
    fn default() -> Self {
        Self {
            label: None,
            hint: None,
            error: None,
            action: None,
        }
    }
}

/// Wraps `field` in its focus ring and error bubble and stacks the label and
/// hint around it, with the metrics of `theme`'s input and error-bubble
/// tokens. The ring's colours are read from the theme the runtime draws
/// with.
///
/// Like the button's pressed ring, the focus ring is drawn outside the
/// layout box: a field keeps the same footprint focused or not, so focusing
/// one never nudges the form around it.
pub(super) fn decorate<'a, M: 'a>(
    theme: &Theme,
    field: Element<'a, M>,
    focus: Focus<'a>,
    enabled: bool,
    height: f32,
    width: Length,
    decoration: Decoration<'a, M>,
) -> Element<'a, M> {
    let Decoration {
        label,
        hint,
        error,
        action,
    } = decoration;
    let tokens = theme.input;
    let is_error = error.is_some();

    let bordered = multi_border(field)
        .disabled(!enabled)
        .focus(focus)
        .style(move |theme: &Theme, status| {
            if status.is_disabled || !status.is_focused {
                return Style::new();
            }

            let t = theme.input;
            let color = if is_error { t.ring_error } else { t.ring };

            Style::new().ring(
                Ring::outer(t.ring_width, color)
                    .offset(t.ring_offset)
                    .radius(t.ring_radius)
                    .overflowing(),
            )
        })
        .height(height);

    // The bubble's colours come from the theme's `error_bubble::Catalog`
    // default class; the metrics are the tokens'.
    let bubble = theme.error_bubble;
    let field: Element<'a, M> = ErrorBubble::new(bordered, error)
        .padding(bubble.padding)
        .gap(bubble.gap)
        .arrow(bubble.arrow_width, bubble.arrow_height)
        .arrow_offset(bubble.arrow_right_offset)
        .right_offset(bubble.right_offset)
        .text_style(
            bubble.text_style.font(),
            bubble.text_style.size,
            bubble.text_style.line_height(),
        )
        .into();

    let field: Element<'a, M> = match action {
        Some(action) => Row::new()
            .push(field)
            .push(action)
            .spacing(tokens.spacing)
            .align_y(Alignment::Center)
            .into(),
        None => field,
    };

    if label.is_none() && hint.is_none() {
        return field;
    }

    let mut column = Column::new().width(width);

    if let Some(label) = label {
        column = column.push(styled_text(label, tokens.label_style).class(TextClass::Label));
    }

    column = column.push(field);

    if let Some(hint) = hint {
        let class = if is_error {
            TextClass::HintError
        } else {
            TextClass::Hint
        };
        column = column.push(styled_text(hint, tokens.hint_style).class(class));
    }

    column.spacing(tokens.spacing).into()
}
