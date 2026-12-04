//! CSS filters on layers: a chain on a card (blur, hue-rotate, a drop
//! shadow), animated by a spring; backdrop filters over stripes, mirrored at
//! the pane's box or reading past it; and a pane of glass with a chain.

use crate::{hero::Hero, iso::scenes_flat};
use iced_luminate::animate::filter::{DropShadow, Filter, FilterList};
use iced_luminate::animate::values::Length as CssLength;
use iced_luminate::descriptor::Button;
use iced_luminate::iced::{Color, Degrees, Length, Vector};
use iced_luminate::router::{Action, Page, Registry};
use iced_luminate::stack;
use iced_luminate::texture::effect::{Backdrop, BackdropEdge};
use iced_luminate::texture::{TextureCache, cached, frosted, layer};
use iced_luminate::widget::{column, container, row, slider, text};
use iced_luminate::{Element, Luminate, Renderer, Theme};

#[derive(Debug, Clone)]
pub(crate) enum Message {
    Blur(f32),
    Hue(f32),
    Shadow(f32),
    Toggle,
    Edge,
}

pub(crate) struct FilterPage {
    luminate: Luminate,
    blur: f32,
    hue: f32,
    shadow: f32,
    /// Which of two chains the animated card shows.
    toggled: bool,
    /// The backdrop's edges: mirrored (CSS) or read past the pane.
    surrounding: bool,
    stripes: TextureCache,
}

impl Page for FilterPage {
    type Message = Message;
    type NavigationOptions = ();
    type Context = Luminate;
    type Theme = Theme;
    type Renderer = Renderer;

    fn new(luminate: &Luminate, _: &Registry) -> Self {
        Self {
            luminate: luminate.clone(),
            blur: 0.0,
            hue: 0.0,
            shadow: 6.0,
            toggled: false,
            surrounding: false,
            stripes: TextureCache::new(),
        }
    }

    fn update(&mut self, message: Message) -> Action<Message> {
        match message {
            Message::Blur(blur) => self.blur = blur,
            Message::Hue(hue) => self.hue = hue,
            Message::Shadow(shadow) => self.shadow = shadow,
            Message::Toggle => self.toggled = !self.toggled,
            Message::Edge => self.surrounding = !self.surrounding,
        }
        Action::none()
    }

    fn view(&self) -> Element<'_, Message> {
        let chain = FilterList::new([
            Filter::Blur(CssLength::px(self.blur)),
            Filter::HueRotate(Degrees(self.hue)),
            Filter::DropShadow(
                DropShadow::new(Vector::new(0.0, 6.0), Color::from_rgba(0.0, 0.0, 0.0, 0.45))
                    .with_blur(CssLength::px(self.shadow)),
            ),
        ]);
        let filtered = layer(card("filter: blur hue-rotate drop-shadow"))
            .border_radius(12.0)
            .filter(chain);
        // Animated: between two chains that correspond function by function.
        let target = if self.toggled {
            FilterList::new([Filter::Saturate(3.0), Filter::Invert(0.8)])
        } else {
            FilterList::new([Filter::Saturate(1.0), Filter::Invert(0.0)])
        };
        let animated = self.luminate.motion().to(
            iced_luminate::animate::key!(),
            iced_luminate::animate::curves::BOUNCY,
            target,
        );
        let toggled = row![
            layer(card("filter: saturate invert, sprung"))
                .border_radius(12.0)
                .filter(animated),
            self.luminate
                .button(Button::new("Toggle").on_press(Message::Toggle)),
        ]
        .spacing(16);
        // A pane over stripes with a backdrop filter.
        let edge = if self.surrounding {
            BackdropEdge::Surrounding
        } else {
            BackdropEdge::Mirror
        };
        let pane = container(
            layer(
                container(text("backdrop-filter"))
                    .padding(16)
                    .width(260)
                    .height(80),
            )
            .border_radius(16.0)
            .backdrop_filter(FilterList::new([
                Filter::Blur(CssLength::px(8.0)),
                Filter::Saturate(1.8),
                Filter::Brightness(1.2),
            ]))
            .backdrop(Backdrop::root().with_edge(edge)),
        )
        .padding(30);
        let backdrop = layer(stack![stripes(), pane]);
        let glass = self.glass();
        let control =
            |label, value: f32, range, on_change: fn(f32) -> Message| -> Element<'_, Message> {
                row![
                    text(format!("{label}: {value:.1}")).width(170),
                    slider(range, value, on_change).step(0.1_f32)
                ]
                .spacing(16)
                .into()
            };
        Hero::new(
            &self.luminate,
            &scenes_flat::RADIAL,
            "Filters",
            "CSS filter and backdrop-filter, the same arithmetic on both backends",
            column![
                sample("A chain on a layer", filtered.into()),
                control("Blur", self.blur, 0.0..=20.0, Message::Blur),
                control("Hue", self.hue, 0.0..=360.0, Message::Hue),
                control("Shadow blur", self.shadow, 0.0..=24.0, Message::Shadow),
                sample("Animated", toggled.into()),
                sample("Backdrop filter", backdrop.into()),
                row![
                    text(if self.surrounding {
                        "Edges: read past the pane"
                    } else {
                        "Edges: mirrored (CSS)"
                    })
                    .width(260),
                    self.luminate
                        .button(Button::new("Switch").on_press(Message::Edge)),
                ]
                .spacing(16),
                sample("Glass with a chain", glass),
            ]
            .spacing(16)
            .width(Length::Fill),
        )
        .view()
    }
}

impl FilterPage {
    /// A pane of glass over a named source, with a chain after its blur.
    fn glass(&self) -> Element<'_, Message> {
        stack![
            cached(self.stripes.clone(), stripes()),
            container(
                frosted(self.stripes.clone())
                    .radius(6.0)
                    .filter(FilterList::new([Filter::Grayscale(1.0)]))
                    .border_radius(16.0)
                    .width(260)
                    .height(80),
            )
            .padding(30),
        ]
        .into()
    }
}

/// A sample: its label over its content.
fn sample<'a>(label: &'static str, content: Element<'a, Message>) -> Element<'a, Message> {
    column![text(label).size(14), content]
        .spacing(8)
        .width(Length::Fill)
        .into()
}

/// Stripes of three colours, 24 px wide.
fn stripes<'a>() -> iced_luminate::widget::Row<'a, Message> {
    row((0..24).map(|i| {
        container(text(""))
            .width(24)
            .height(140)
            .style(move |_: &Theme| {
                let colors = [
                    Color::from_rgb8(220, 60, 60),
                    Color::from_rgb8(60, 160, 90),
                    Color::from_rgb8(50, 90, 220),
                ];
                iced_luminate::widget::container::Style::default().background(colors[i % 3])
            })
            .into()
    }))
}

/// A card of solid colour with a label.
fn card<'a>(label: &'static str) -> Element<'a, Message> {
    container(text(label))
        .padding(16)
        .width(Length::Fill)
        .height(90)
        .style(|_: &Theme| {
            iced_luminate::widget::container::Style::default()
                .background(Color::from_rgb8(250, 210, 90))
        })
        .into()
}
