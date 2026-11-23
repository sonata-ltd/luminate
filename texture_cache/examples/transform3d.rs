//! A 3D rendering context: `Layer::transform_style(Preserve3d)`.
//!
//! Two cards inside one layer, turned about the vertical axis in opposite
//! directions under the layer's perspective. Kept in 3D, each is in front
//! on its own side of the line where they cross, the line anti-aliased by
//! four coverage samples per pixel, and a click presses the card in front.
//! Flat, the later card simply covers the earlier one. A third card shows
//! its hidden back as nothing.
//!
//! The cards are recorded once; turning them, or switching the style,
//! records nothing.

use iced::widget::{mouse_area, slider, text};
use iced::{Alignment, Color, Degrees, Length};
use iced_texture_cache::stack;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::{BackfaceVisibility, TransformStyle};
use iced_texture_cache::{Element, layer};
use iced_texture_cache::{button, column, container, row};
use luminate_examples_support::MUTED;

fn main() -> iced::Result {
    env_logger::init();

    iced::application(App::default, App::update, App::view)
        .title("iced_texture_cache: 3D rendering contexts")
        .run()
}

#[derive(Debug, Clone, Copy)]
enum Message {
    Turn(f32),
    Style,
    Pressed(&'static str),
}

struct App {
    turn: f32,
    preserve: bool,
    pressed: &'static str,
}

impl Default for App {
    fn default() -> Self {
        Self {
            turn: 40.0,
            preserve: true,
            pressed: "nothing yet",
        }
    }
}

impl App {
    fn update(&mut self, message: Message) {
        match message {
            Message::Turn(turn) => self.turn = turn,
            Message::Style => self.preserve = !self.preserve,
            Message::Pressed(card) => self.pressed = card,
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let card = |label: &'static str, colour: Color, turn: f32| -> Element<'_, Message> {
            container(
                layer(
                    mouse_area(
                        container(text(label).size(18).color(Color::WHITE))
                            .center(160)
                            .style(move |_| container::Style {
                                background: Some(colour.into()),
                                ..Default::default()
                            }),
                    )
                    .on_press(Message::Pressed(label)),
                )
                .transform(TransformList::new().rotate_y(Degrees(turn)))
                .border_radius(0.0),
            )
            .padding(20)
            .into()
        };
        let style = if self.preserve {
            TransformStyle::Preserve3d
        } else {
            TransformStyle::Flat
        };
        let context = layer(stack![
            container(text("")).width(200).height(200),
            card("red", Color::from_rgb(0.85, 0.2, 0.2), self.turn),
            card("blue", Color::from_rgb(0.2, 0.35, 0.85), -self.turn),
        ])
        .perspective(400.0)
        .transform_style(style);

        let back = layer(
            container(
                layer(
                    container(text("back").color(Color::WHITE))
                        .center(120)
                        .style(|_| container::Style {
                            background: Some(Color::from_rgb(0.2, 0.6, 0.3).into()),
                            ..Default::default()
                        }),
                )
                .transform(TransformList::new().rotate_y(Degrees(self.turn * 4.5)))
                .backface_visibility(BackfaceVisibility::Hidden),
            )
            .center(200),
        )
        .perspective(400.0)
        .transform_style(TransformStyle::Preserve3d);

        column![
            text("3D rendering contexts").size(28),
            text("Planes in one context are drawn by depth and cut where they cross.")
                .size(13)
                .color(MUTED),
            row![
                button(text(if self.preserve { "preserve-3d" } else { "flat" }))
                    .on_press(Message::Style),
                slider(0.0..=80.0, self.turn, Message::Turn).width(200),
                text(format!("turn {:.0}°", self.turn)),
            ]
            .spacing(12)
            .align_y(Alignment::Center),
            row![context, back].spacing(24),
            text(format!("pressed: {}", self.pressed)).size(13),
        ]
        .spacing(14)
        .padding(20)
        .width(Length::Fill)
        .into()
    }
}
