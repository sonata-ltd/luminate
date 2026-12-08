//! [`Luminate::tabs`] and its builder.

use std::fmt;

use iced::widget::container;
use iced::{Alignment, Color, Length, Padding, Pixels};
use iced_texture_cache::stack;

use crate::kit::Luminate;
use crate::theme::TabsTheme;
use crate::theme::typography::styled_text;
use crate::widget::tabs::{self, Style};
use crate::{Element, Theme};

/// A Luminate tab bar, from [`Luminate::tabs`]: a
/// [`widget::Tabs`](crate::widget::Tabs) on the kit's engine with every
/// metric and colour from the tabs tokens, the selected tab's label in the
/// active look and the others in the inactive one.
///
/// The application owns the selection: pass the current index on every
/// rebuild and update it when [`on_select`](Self::on_select) fires; the
/// backing glides to whatever it is handed.
pub struct Tabs<'a, Message> {
    tokens: TabsTheme,
    labels: Vec<&'a str>,
    active: usize,
    bar: tabs::Tabs<'a, Message>,
}

impl Luminate {
    /// A tab bar labelled `labels`, with the first one selected.
    #[must_use]
    pub fn tabs<'a, M>(&self, labels: impl IntoIterator<Item = &'a str>) -> Tabs<'a, M> {
        let tokens = self.theme.tabs;

        Tabs {
            tokens,
            labels: labels.into_iter().collect(),
            active: 0,
            bar: tabs::Tabs::new()
                .padding(tokens.padding)
                .spacing(tokens.spacing)
                .radius(tokens.radius)
                .backing_radius(tokens.backing_radius)
                .motion(self.motion.clone()),
        }
    }
}

impl<'a, Message> Tabs<'a, Message> {
    /// Appends a tab.
    #[must_use]
    pub fn push(mut self, label: &'a str) -> Self {
        self.labels.push(label);
        self
    }

    /// The selected tab (clamped to the last one); the backing animates to
    /// it.
    #[must_use]
    pub fn active(mut self, active: usize) -> Self {
        self.active = active;
        self
    }

    /// Message published with the index of the tab pressed, or picked with
    /// the keyboard.
    #[must_use]
    pub fn on_select(mut self, on_select: impl Fn(usize) -> Message + 'a) -> Self {
        self.bar = self.bar.on_select(on_select);
        self
    }

    /// Sets the width of the bar (default `Fill`).
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.bar = self.bar.width(width);
        self
    }

    /// Padding between the bar's edge and the tabs (default from the tokens).
    #[must_use]
    pub fn padding(mut self, padding: impl Into<Pixels>) -> Self {
        self.bar = self.bar.padding(padding);
        self
    }

    /// Gap between neighbouring tabs (default from the tokens).
    #[must_use]
    pub fn spacing(mut self, spacing: impl Into<Pixels>) -> Self {
        self.bar = self.bar.spacing(spacing);
        self
    }

    /// Corner radius of the bar (default from the tokens).
    #[must_use]
    pub fn radius(mut self, radius: impl Into<Pixels>) -> Self {
        self.bar = self.bar.radius(radius);
        self
    }

    /// Corner radius of the selection backing (default from the tokens).
    #[must_use]
    pub fn backing_radius(mut self, radius: impl Into<Pixels>) -> Self {
        self.bar = self.bar.backing_radius(radius);
        self
    }

    /// Sets the id, for focus operations.
    #[must_use]
    pub fn id(mut self, id: impl Into<iced::advanced::widget::Id>) -> Self {
        self.bar = self.bar.id(id);
        self
    }

    /// Replaces the bar's colours with a style closure.
    #[must_use]
    pub fn style(mut self, style: impl Fn(&Theme) -> Style + 'a) -> Self {
        self.bar = self.bar.style(style);
        self
    }
}

impl<'a, M: 'a> From<Tabs<'a, M>> for Element<'a, M> {
    fn from(builder: Tabs<'a, M>) -> Self {
        let Tabs {
            tokens,
            labels,
            active,
            bar,
        } = builder;

        let active = active.min(labels.len().saturating_sub(1));
        let items = labels
            .into_iter()
            .enumerate()
            .map(|(index, label)| tab_label(tokens, label, index == active));

        bar.extend(items).active(active).into()
    }
}

/// A centred label in the active or inactive look. A transparent copy in
/// the active look sits under it, so the tab keeps the width of its heavier
/// state and the bar does not shift when the selection moves.
fn tab_label<'a, M: 'a>(tokens: TabsTheme, label: &'a str, selected: bool) -> Element<'a, M> {
    let (style, color) = if selected {
        (tokens.selected_label_style, tokens.selected_label_color)
    } else {
        (tokens.label_style, tokens.label_color)
    };

    let text = |style, color| {
        styled_text(label, style)
            .color(color)
            .width(Length::Fill)
            .align_x(Alignment::Center)
    };

    container(stack![
        text(tokens.selected_label_style, Color::TRANSPARENT),
        text(style, color),
    ])
    .padding(Padding::from(tokens.item_padding))
    .width(Length::Fill)
    .into()
}

impl<Message> fmt::Debug for Tabs<'_, Message> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tabs")
            .field("labels", &self.labels)
            .field("active", &self.active)
            .field("bar", &self.bar)
            .finish()
    }
}
