//! Diagnostic control: stock iced widgets/application/renderer only.
//! No luminate initialization, composition runs, cached surfaces or filters.
use iced::widget::{button, column, container, text};
use iced::{Element, Length, Subscription, Task};

#[path = "stock_startup/backend.rs"]
mod backend;

static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn main() -> iced::Result {
    let _ = START.set(std::time::Instant::now());
    env_logger::init();
    if std::env::var_os("LUMINATE_STOCK_MATCHED").is_some() {
        // Font registration only, identical to overview. No luminate
        // renderer/compositor/widget or composition-run initialization.
        iced_luminate::Luminate::load_fonts();
        println!(
            "stock startup control: stock iced 0.14 Engine/Renderer/window::present, diagnostic public-wgpu device bootstrap, explicit8xMSAA, bundled Inter; no luminate rendering"
        );
        return iced::application(App::default, App::update, App::view::<backend::Renderer>)
            .title("stock iced matched startup control")
            .window_size((1024., 768.))
            .antialiasing(true)
            .default_font(iced_luminate::theme::typography::FONT)
            .subscription(App::subscription)
            .run();
    }
    println!(
        "stock startup control: stock iced 0.14 renderer, antialiasing=true, default font; no luminate rendering"
    );
    iced::application(App::default, App::update, App::view::<iced::Renderer>)
        .title("stock iced startup control")
        .window_size((1024., 768.))
        .antialiasing(true)
        .subscription(App::subscription)
        .run()
}

#[derive(Default)]
struct App {
    last: Option<iced::time::Instant>,
    intervals: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
enum Message {
    Frame(iced::time::Instant),
    Click,
}

impl App {
    fn subscription(_state: &Self) -> Subscription<Message> {
        iced::window::frames().map(Message::Frame)
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        let Message::Frame(now) = message else {
            return Task::none();
        };
        if let Some(last) = self.last.replace(now) {
            self.intervals.push((now - last).as_secs_f64() * 1000.);
        } else {
            println!(
                "stock startup: main to first frame callback {:.2} ms (not a GPU-present timestamp)",
                START.get().unwrap().elapsed().as_secs_f64() * 1000.
            );
        }
        if self.intervals.len() == 30 {
            let cold = self.intervals[..10].iter().copied().fold(0., f64::max);
            let mut steady = self.intervals[10..].to_vec();
            steady.sort_by(f64::total_cmp);
            println!(
                "stock frames: first10 max={cold:.2} ms steady20 median={:.2} ms max={:.2} ms; all intervals={:?}",
                steady[9], steady[19], self.intervals
            );
            return iced::exit();
        }
        Task::none()
    }

    fn view<R: iced::advanced::text::Renderer<Font = iced::Font> + 'static>(
        _state: &Self,
    ) -> Element<'_, Message, iced::Theme, R> {
        container(
            column![
                text("Stock iced startup control").size(28),
                button("Primary action").on_press(Message::Click),
                button("Secondary action").on_press(Message::Click),
                text("No cached textures, context composition or luminate widgets."),
            ]
            .spacing(16),
        )
        .padding(24)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }
}
