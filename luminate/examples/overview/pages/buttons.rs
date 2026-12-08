//! Button hierarchies, and `Action::navigate_with`: "Go to inputs" carries
//! `NavigationOptions` to the inputs page.

use iced::Alignment;
use iced_luminate::kit::{ButtonHierarchy, ButtonSize};
use iced_luminate::router::{Action, Page, Registry};
use iced_luminate::widget::column;
use iced_luminate::widget::row;
use iced_luminate::{Element, Luminate, Renderer, Theme};

use crate::assets::{ARROW_RIGHT, DOWNLOAD_03, SETTINGS_02};
use crate::hero::{Hero, category};
use crate::iso::scenes_flat;

/// Messages of the buttons page.
#[derive(Debug, Clone)]
pub(crate) enum Message {
    /// A plain action button was pressed.
    ActionPressed,
}

/// Three hierarchies of the same button.
pub(crate) struct ButtonsPage {
    luminate: Luminate,
}

impl Page for ButtonsPage {
    type Message = Message;
    type NavigationOptions = ();
    type Context = Luminate;
    type Theme = Theme;
    type Renderer = Renderer;

    fn new(luminate: &Luminate, _: &Registry) -> Self {
        Self {
            luminate: luminate.clone(),
        }
    }

    fn update(&mut self, message: Message) -> Action<Message> {
        match message {
            Message::ActionPressed => {
                log::info!("overview: action pressed");
                Action::none()
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let luminate = &self.luminate;

        Hero::new(
            luminate,
            &scenes_flat::BUTTONS,
            "Buttons",
            "Three hierarchies of one control",
            example(luminate),
        )
        .showcase(luminate.button("Action").on_press(Message::ActionPressed))
        .view()
    }
}

fn example(luminate: &Luminate) -> Element<'_, Message> {
    column![
        category(
            luminate,
            "Variants",
            row![
                luminate.button("Primary").on_press(Message::ActionPressed),
                luminate
                    .button("Secondary")
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
                luminate
                    .button("Tertiary")
                    .hierarchy(ButtonHierarchy::Tertiary)
                    .on_press(Message::ActionPressed),
                luminate
                    .button("Destructive")
                    .hierarchy(ButtonHierarchy::Destructive)
                    .on_press(Message::ActionPressed),
            ]
            .spacing(luminate.theme().spacing.lg)
        ),
        category(
            luminate,
            "Sizes",
            row![
                luminate
                    .button("Small")
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
                luminate
                    .button("Medium")
                    .hierarchy(ButtonHierarchy::Secondary)
                    .size(ButtonSize::Medium)
                    .on_press(Message::ActionPressed),
                luminate
                    .button("Large")
                    .hierarchy(ButtonHierarchy::Secondary)
                    .size(ButtonSize::Large)
                    .on_press(Message::ActionPressed),
            ]
            .align_y(Alignment::Center)
            .spacing(luminate.theme().spacing.lg)
        ),
        category(
            luminate,
            "With icons",
            row![
                luminate
                    .icon_button(DOWNLOAD_03.clone())
                    .label("Download")
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
                luminate
                    .icon_button(ARROW_RIGHT.clone())
                    .label("Next")
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
                luminate
                    .icon_button(SETTINGS_02.clone())
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
            ]
            .spacing(luminate.theme().spacing.lg)
        ),
        category(
            luminate,
            "Left-aligned labels",
            row![
                luminate
                    .button("Download")
                    .width(220)
                    .align_x(iced::alignment::Horizontal::Left)
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
                luminate
                    .button("Download")
                    .icon(DOWNLOAD_03.clone())
                    .width(220)
                    .align_x(iced::alignment::Horizontal::Left)
                    .hierarchy(ButtonHierarchy::Secondary)
                    .on_press(Message::ActionPressed),
            ]
            .spacing(luminate.theme().spacing.lg)
        ),
    ]
    .spacing(luminate.theme().spacing.xl)
    .into()
}
