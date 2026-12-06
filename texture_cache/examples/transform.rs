//! 2D transforms on composites: `Layer::transform` driven by
//! `Motion::transition`.
//!
//! Each card is recorded upright once and resampled under its transform on
//! every frame: rotating, skewing and mirroring cost no relayout and no
//! record. `Motion::transition` interpolates the lists the CSS way — the
//! "matched" card turns through a full 360° function by function, the
//! "mismatched" one, whose lists share no functions, blends as a matrix and
//! loses the whole turn, exactly as a browser would. The button is pressed
//! where it is drawn, rotated or not.
//!
//! `ANIM_AUTOPLAY=1` flips the poses every 1.5 s for unattended captures.

use std::time::Instant;

use iced::widget::text;
use iced::widget::{button, column, container, row};
use iced::{Alignment, Color, Degrees, Length, Subscription};
use iced_texture_cache::iced_animate::curves::SMOOTH;
use iced_texture_cache::iced_animate::{Anim, Motion, key};
use iced_texture_cache::transform::{Offset, TransformList, TransformOrigin, TransformPose};
use iced_texture_cache::{Element, FilterQuality, Layer, TextureCache};
use luminate_examples_support::{Autoplay, CellStyle, MUTED, cell};

const STYLE: CellStyle = CellStyle {
    stage_width: Length::Fixed(220.0),
    code_first: false,
    code_size: 10.0,
    fill: false,
};

fn main() -> iced::Result {
    env_logger::init();

    iced::application(App::new, App::update, App::view)
        .subscription(App::subscription)
        .title("iced_texture_cache: transforms")
        .run()
}

#[derive(Debug, Clone, Copy)]
enum Message {
    Toggle,
    Frame(Instant),
    Clicked,
}

struct App {
    motion: Motion,
    on: bool,
    caches: [TextureCache; 6],
    autoplay: Autoplay,
    clicks: u32,
}

impl App {
    fn new() -> Self {
        Self {
            motion: Motion::new(),
            on: false,
            caches: std::array::from_fn(|_| TextureCache::new()),
            autoplay: Autoplay::from_env(),
            clicks: 0,
        }
    }

    fn subscription(&self) -> Subscription<Message> {
        self.autoplay.subscription().map(Message::Frame)
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::Toggle => self.on = !self.on,
            Message::Clicked => self.clicks += 1,
            Message::Frame(now) => {
                if self.autoplay.tick(now) {
                    self.on = !self.on;
                }
            }
        }
    }

    /// One of two lists, by the pose.
    fn pick(&self, rest: TransformList, moved: TransformList) -> TransformList {
        if self.on { moved } else { rest }
    }

    /// The five cards' transforms, each a CSS transition between its two
    /// poses: rotate, mismatched, skew, mirror, the button.
    fn transforms(&self) -> [Anim<TransformPose>; 6] {
        let m = &self.motion;

        let rotate = m.to(
            key!(),
            SMOOTH,
            self.pick(
                TransformList::new().rotate(Degrees(0.0)),
                TransformList::new().rotate(Degrees(360.0 + 25.0)),
            ),
        );
        let skew = m.to(
            key!(),
            SMOOTH,
            self.pick(
                TransformList::new().skew_x(Degrees(0.0)),
                TransformList::new().skew_x(Degrees(-20.0)),
            ),
        );
        let mirror = m.to(
            key!(),
            SMOOTH,
            self.pick(
                TransformList::new().scale(1.0, 1.0),
                TransformList::new().scale(-1.0, 1.0),
            ),
        );
        // The two lists share no function: the blend is a matrix one, and
        // the full turn of the target is lost, as CSS specifies.
        let mismatched = m.to(
            key!(),
            SMOOTH,
            self.pick(
                TransformList::new().translate(Offset::with_fraction(0.0), 0.0),
                TransformList::new().rotate(Degrees(360.0 + 25.0)),
            ),
        );
        let pressable = m.to(
            key!(),
            SMOOTH,
            self.pick(
                TransformList::new().rotate(Degrees(0.0)),
                TransformList::new().rotate(Degrees(90.0)),
            ),
        );

        // 3D: a card flipped about its vertical axis under perspective,
        // its near edge growing and its far edge shrinking as it turns.
        let flip = m.to(
            key!(),
            SMOOTH,
            self.pick(
                TransformList::new()
                    .perspective(500.0)
                    .rotate_y(Degrees(0.0)),
                TransformList::new()
                    .perspective(500.0)
                    .rotate_y(Degrees(-55.0)),
            ),
        );

        [rotate, mismatched, skew, mirror, pressable, flip]
    }

    fn view(&self) -> Element<'_, Message> {
        let [rotate, mismatched, skew, mirror, pressable, flip] = self.transforms();

        let cells = column![
            row![
                cell(
                    "rotate (matched)",
                    "transition(rotate(0) → rotate(385deg))",
                    Layer::with_cache(self.caches[0].clone(), card("rotate"))
                        .filter_quality(FilterQuality::CatmullRom)
                        .transform(rotate)
                        .into(),
                    STYLE,
                ),
                cell(
                    "rotate (mismatched)",
                    "transition(translate(0) → rotate(385deg))\n// matrix blend: the turn is lost",
                    Layer::with_cache(self.caches[1].clone(), card("matrix"))
                        .transform(mismatched)
                        .into(),
                    STYLE,
                ),
            ]
            .spacing(16),
            row![
                cell(
                    "skewX",
                    "transition(skewX(0) → skewX(-20deg))",
                    Layer::with_cache(self.caches[2].clone(), card("skew"))
                        .transform(skew)
                        .border_radius(10.0)
                        .into(),
                    STYLE,
                ),
                cell(
                    "mirror about the left edge",
                    "transition(scale(1, 1) → scale(-1, 1))\n.transform_origin(0 50%)",
                    Layer::with_cache(self.caches[3].clone(), card("mirror"))
                        .transform(mirror)
                        .transform_origin(TransformOrigin::new(
                            Offset::ZERO,
                            Offset::with_fraction(0.5),
                        ))
                        .into(),
                    STYLE,
                ),
            ]
            .spacing(16),
            row![
                cell(
                    "hit-testing",
                    "// pressed where it is drawn",
                    Layer::with_cache(
                        self.caches[4].clone(),
                        button(text(format!("clicked {}", self.clicks))).on_press(Message::Clicked),
                    )
                    .transform(pressable)
                    .into(),
                    STYLE,
                ),
                cell(
                    "3D: perspective",
                    "transition(perspective(500px) rotateY(0)\n  → perspective(500px) rotateY(-55deg))",
                    Layer::with_cache(
                        self.caches[5].clone(),
                        button(text(format!("clicked {}", self.clicks))).on_press(Message::Clicked),
                    )
                    .transform(flip)
                    .into(),
                    STYLE,
                ),
            ]
            .spacing(16),
        ]
        .spacing(16);

        let page = column![
            text("Transforms").size(28),
            text(
                "Each card is recorded once, upright, and resampled under its \
                 transform every frame."
            )
            .size(13)
            .color(MUTED),
            button(text(if self.on { "Reset" } else { "Play" })).on_press(Message::Toggle),
            cells,
            text(format!(
                "records: {}",
                self.caches
                    .iter()
                    .map(|cache| cache.record_count().to_string())
                    .collect::<Vec<_>>()
                    .join(" / ")
            ))
            .size(12)
            .color(MUTED),
        ]
        .spacing(14)
        .padding(20)
        .align_x(Alignment::Start);

        self.motion.host(page).into()
    }
}

/// A coloured card with a label: something asymmetric enough to show a
/// mirror.
fn card(label: &str) -> Element<'_, Message> {
    container(text(format!("{label} →")).size(16).color(Color::WHITE))
        .padding([18, 28])
        .style(|_| container::Style {
            background: Some(iced::Background::Color(Color::from_rgb(0.24, 0.42, 0.86))),
            border: iced::border::rounded(10),
            ..Default::default()
        })
        .into()
}
