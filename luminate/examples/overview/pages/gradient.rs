//! CSS gradients as paint layers: linear, radial, conic and repeating,
//! interpolated in a chosen colour space, layered over interactive content.

use crate::{hero::Hero, iso::scenes_flat};
use iced_luminate::animate::gradient::{
    CircleSize, ColorSpace, Component, Extent, Gradient, HueMethod, Interpolation, LineOffset,
    PolarSpace, Position, RadialShape, RectangularSpace, Side, StopColor,
};
use iced_luminate::animate::values::LengthPercentage;
use iced_luminate::iced::{Color, Degrees, Length};
use iced_luminate::router::{Action, Page, Registry};
use iced_luminate::texture::{TextureCache, gradient, layer};
use iced_luminate::widget::{column, container, pick_list, row, slider, stack, text};
use iced_luminate::{Element, Luminate, Renderer, Theme};

/// An interpolation space a sample can be shown in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Space {
    Srgb,
    SrgbLinear,
    Oklab,
    OklchShorter,
    OklchLonger,
}

impl Space {
    const ALL: [Self; 5] = [
        Self::Srgb,
        Self::SrgbLinear,
        Self::Oklab,
        Self::OklchShorter,
        Self::OklchLonger,
    ];

    fn method(self) -> Interpolation {
        match self {
            Self::Srgb => Interpolation::Rectangular(RectangularSpace::Srgb),
            Self::SrgbLinear => Interpolation::Rectangular(RectangularSpace::SrgbLinear),
            Self::Oklab => Interpolation::Rectangular(RectangularSpace::Oklab),
            Self::OklchShorter => Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter),
            Self::OklchLonger => Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer),
        }
    }
}

impl std::fmt::Display for Space {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Srgb => "in srgb",
            Self::SrgbLinear => "in srgb-linear",
            Self::Oklab => "in oklab",
            Self::OklchShorter => "in oklch shorter hue",
            Self::OklchLonger => "in oklch longer hue",
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Message {
    Angle(f32),
    Hint(f32),
    Space(Space),
    Period(f32),
    Corners(f32),
    Play,
    Morph,
}

pub(crate) struct GradientPage {
    luminate: Luminate,
    angle: f32,
    hint: f32,
    space: Space,
    period: f32,
    corners: f32,
    clicks: u32,
    /// Which of the morph's gradients is the target.
    morphed: bool,
    cache: TextureCache,
}

impl Page for GradientPage {
    type Message = Message;
    type NavigationOptions = ();
    type Context = Luminate;
    type Theme = Theme;
    type Renderer = Renderer;

    fn new(luminate: &Luminate, _: &Registry) -> Self {
        Self {
            luminate: luminate.clone(),
            angle: 90.0,
            hint: 0.5,
            space: Space::Oklab,
            period: 24.0,
            corners: 16.0,
            clicks: 0,
            morphed: false,
            cache: TextureCache::new(),
        }
    }

    fn update(&mut self, message: Message) -> Action<Message> {
        match message {
            Message::Angle(angle) => self.angle = angle,
            Message::Hint(hint) => self.hint = hint,
            Message::Space(space) => self.space = space,
            Message::Period(period) => self.period = period,
            Message::Corners(corners) => self.corners = corners,
            Message::Play => self.clicks += 1,
            Message::Morph => self.morphed = !self.morphed,
        }
        Action::none()
    }

    fn view(&self) -> Element<'_, Message> {
        let [linear, radial, conic, stripes] = self.samples();
        let corners = self.corners;
        let fill = |g: Gradient| {
            gradient(g)
                .border_radius(corners)
                .width(Length::Fill)
                .height(120)
        };
        let card: Element<'_, Message> = stack![
            container(
                column![
                    text("Ready to launch"),
                    self.luminate.button("Play").on_press(Message::Play),
                    text(format!("Clicks: {}", self.clicks)).size(14),
                ]
                .spacing(8)
            )
            .padding(16)
            .width(Length::Fill)
            .height(120),
            fill(radial.clone()),
        ]
        .into();
        let sample = |label: &'static str, content| {
            column![text(label).size(14), content]
                .spacing(8)
                .width(Length::Fill)
        };
        let control =
            |label, value: f32, range, on_change: fn(f32) -> Message| -> Element<'_, Message> {
                row![
                    text(format!("{label}: {value:.2}")).width(170),
                    slider(range, value, on_change).step(0.01_f32)
                ]
                .spacing(16)
                .into()
            };
        Hero::new(
            &self.luminate,
            &scenes_flat::RADIAL,
            "Gradients",
            "CSS gradients, filtered per pixel on both backends",
            column![
                row![
                    sample("Linear, with a hint", fill(linear).into()),
                    sample("Conic", fill(conic).into()),
                ]
                .spacing(16),
                row![
                    sample("Repeating", fill(stripes).into()),
                    sample(
                        "Radial, inside cached",
                        layer(fill(radial)).cache(self.cache.clone()).into()
                    ),
                ]
                .spacing(16),
                sample("Over a button", card),
                sample("Animated (CSS Images 4 §7.4)", self.morph()),
                row![
                    text("Interpolation").width(170),
                    pick_list(Space::ALL, Some(self.space), Message::Space),
                ]
                .spacing(16),
                control("Angle", self.angle, 0.0..=360.0, Message::Angle),
                control("Hint", self.hint, 0.0..=1.0, Message::Hint),
                control("Stripe period", self.period, 0.5..=64.0, Message::Period),
                control("Corner radius", self.corners, 0.0..=60.0, Message::Corners),
            ]
            .spacing(16)
            .width(Length::Fill),
        )
        .view()
    }
}

impl GradientPage {
    /// A gradient animated by a spring: between two linear gradients the
    /// angle and stops move; to the conic one it cross-fades.
    fn morph(&self) -> Element<'_, Message> {
        let motion = self.luminate.motion();
        let curve = iced_luminate::animate::curves::BOUNCY;
        let target = if self.morphed {
            Gradient::conic(Degrees(0.0), Position::center())
                .stop(Color::from_rgb(1.0, 0.75, 0.0))
                .stop(Color::from_rgb(0.6, 0.0, 0.9))
                .stop(Color::from_rgb(1.0, 0.75, 0.0))
        } else {
            Gradient::linear(Degrees(self.angle))
                .stop(Color::from_rgb(0.1, 0.5, 1.0))
                .stop(Color::from_rgb(1.0, 0.3, 0.4))
        };
        let fill = motion.to(iced_luminate::animate::key!(), curve, target);
        row![
            gradient(fill)
                .border_radius(self.corners)
                .width(Length::Fill)
                .height(120),
            self.luminate.button("Morph").on_press(Message::Morph),
        ]
        .spacing(16)
        .into()
    }

    /// The four samples: linear (with a hint), radial, conic and repeating.
    fn samples(&self) -> [Gradient; 4] {
        // Explicit colours are the paint samples, not theme tokens.
        let blue = StopColor::new(
            ColorSpace::Oklch,
            [
                Component::Value(0.55),
                Component::Value(0.2),
                Component::Value(260.0),
            ],
            Component::Value(1.0),
        )
        .expect("finite");
        let linear = Gradient::linear(Degrees(self.angle))
            .stop(Color::from_rgb8(255, 0, 17))
            .hint(LineOffset::fraction(self.hint))
            .stop(blue)
            .with_interpolation(self.space.method());
        let radial = Gradient::radial(
            RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                Position::new(
                    LengthPercentage::fraction(0.3),
                    LengthPercentage::fraction(0.3),
                ),
            ),
        )
        .stop(Color::from_rgb8(7, 255, 7))
        .stop(Color::from_rgba8(7, 255, 102, 0.4))
        .stop(Color::TRANSPARENT);
        let conic = Gradient::conic(Degrees(0.0), Position::center())
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(blue)
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .with_interpolation(self.space.method());
        let stripes = Gradient::linear(Side::Right)
            .stop_between(
                Color::from_rgb8(30, 30, 30),
                LineOffset::px(0.0),
                LineOffset::px(self.period / 2.0),
            )
            .stop_between(
                Color::from_rgb8(240, 200, 40),
                LineOffset::px(self.period / 2.0),
                LineOffset::px(self.period),
            )
            .with_repeating(true);
        [linear, radial, conic, stripes]
    }
}
