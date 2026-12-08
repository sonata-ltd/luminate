//! The Luminate overview: every kit control, the theme, the router and the
//! motion engine in one window.
//!
//! Run it with `cargo run --example overview --features canvas`: the page
//! headers draw their isometric icons on a canvas, so the feature is required.
//!
//! Each page's module says which feature it demonstrates. Everything is
//! reached through `iced_luminate` paths (`iced_luminate::iced`,
//! `iced_luminate::router`, `iced_luminate::kit`, …): an application needs
//! one dependency line.
//!
//! Widgets come from `iced_luminate::widget`: iced's own layout containers
//! defaulted to Luminate's theme and renderer, Luminate's `stack` (which
//! preserves member overflow), and the kit's widgets. Every stock iced
//! container works natively with `Layer::culled_discovery(true)`.

use iced_luminate::iced::{self, Length, Subscription, Task};
use iced_luminate::kit::ButtonHierarchy;
use iced_luminate::router::{Registry, RouteMessage};
use iced_luminate::widget::{container, fading_scrollable, row, text};
use iced_luminate::{Element, Luminate, Router, Theme};
use iced_texture_cache::{FilterQuality, set_filter_quality};

use crate::pages::dropdown::DropdownPage;
use crate::pages::filter::FilterPage;
use crate::pages::gradient::GradientPage;
use crate::pages::table::TablePage;
use crate::pages::tabs::Tabs;
use crate::pages::typo::Typography;
use crate::pages::{
    buttons::ButtonsPage, card::CardPage, inputs::InputsPage, motion::MotionPage,
    nested_sidebar::NestedSidebar, showcase::ShowcasePage, snapshot::SnapshotPage,
    svg_toolset::SvgToolsetPage, weight::WeightPage,
};

mod assets;
mod bench;
mod hero;
mod iso;
mod pages;

fn main() -> iced::Result {
    // `RUST_LOG=info` shows the adapter and the surface-format choice.
    env_logger::init();
    // Off unless a `LUMINATE_BENCH*` switch is set (see `bench.rs`).
    bench::init();

    // The sharpest reconstruction tier, for every cached composite in the
    // process. Left to itself the tier is picked per adapter, and an
    // integrated GPU would take the cheaper single tap — worth having, but it
    // softens sliding text enough that the moment a `Pager` stops compositing
    // and draws its page directly reads as a change in sharpness. This is a
    // showcase; it can afford the taps. Set it once, here: the override is
    // process-wide, so a page that sets it in passing changes the whole app.
    set_filter_quality(FilterQuality::CatmullRom);

    // The kit's application: the bundled fonts, the kit's theme and default
    // font, and the view inside the engine's host, so everything animates.
    let luminate = Luminate::with_theme(Theme::LIGHT);
    let kit = luminate.clone();
    luminate
        .application(move || App::new(kit.clone()), App::update, App::view)
        .title("iced_luminate: overview")
        // Triangle primitives, which is what a canvas emits, are drawn with
        // no multisampling unless this is on. Without it the isometric icons
        // come out hard-edged.
        .antialiasing(true)
        .subscription(App::subscription)
        .run()
}

/// The application: one `Luminate` (theme + motion engine) and the page router.
struct App {
    luminate: Luminate,
    router: Router,
    bench: bench::Harness,
}

/// Application messages.
#[derive(Debug, Clone)]
pub(crate) enum Message {
    /// A sidebar entry was clicked: show the page with this index.
    Navigate(usize),
    /// Anything addressed to a page or to the router's history.
    Route(RouteMessage),
    /// The benchmark harness, while a `LUMINATE_BENCH*` switch is set.
    Bench(bench::Message),
}

impl App {
    fn new(luminate: Luminate) -> (Self, Task<Message>) {
        bench::apply_render_mode();

        let mut router = Router::new(Registry::new(), luminate.clone());
        router
            .add::<ButtonsPage>("Buttons")
            .add::<InputsPage>("Inputs")
            .add::<SnapshotPage>("Snapshot")
            .add::<CardPage>("Card")
            .add::<MotionPage>("Motion")
            .add::<SvgToolsetPage>("SVG toolset")
            .add::<GradientPage>("Gradients")
            .add::<FilterPage>("Filters")
            .add::<WeightPage>("Weight")
            .add::<ShowcasePage>("Showcase")
            .add::<NestedSidebar>("Nested sidebar")
            .add::<Typography>("Typography")
            .add::<Tabs>("Tabs")
            .add::<TablePage>("Table")
            .add::<DropdownPage>("Dropdown");
        router
            .navigate::<ButtonsPage>()
            .expect("ButtonsPage was added above");

        (
            Self {
                luminate,
                router,
                bench: bench::Harness::from_env(),
            },
            Task::none(),
        )
    }

    fn subscription(&self) -> Subscription<Message> {
        if self.bench.waiting() {
            return Subscription::none();
        }
        Subscription::batch([
            self.router.subscription().map(Message::Route),
            self.bench.subscription().map(Message::Bench),
        ])
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Navigate(index) => {
                if let Err(error) = self.router.navigate_index(index) {
                    log::warn!("overview: {error}");
                }
                Task::none()
            }
            Message::Route(message) => self.router.update(message).map(Message::Route),
            Message::Bench(message) => self
                .bench
                .update(&mut self.router, message)
                .map(Message::Bench),
        }
    }

    fn view(&self) -> Element<'_, Message> {
        bench::apply_render_mode();
        let items: Vec<Element<'_, Message>> = self
            .router
            .pages()
            .map(|page| {
                self.luminate
                    .button(page.name)
                    .width(Length::Fill)
                    .hierarchy(if page.is_current {
                        ButtonHierarchy::Secondary
                    } else {
                        ButtonHierarchy::Tertiary
                    })
                    .on_press(Message::Navigate(page.index))
                    .flat()
                    .into()
            })
            .collect();

        let page: Element<'_, Message> = match self.router.view() {
            Some(page) => fading_scrollable(page.map(Message::Route))
                .motion(self.luminate.motion().clone())
                .margin(5)
                .into(),
            None => container(text("no page")).padding(15).into(),
        };

        row![
            self.luminate.sidebar(items).width(200).height(Length::Fill),
            page,
        ]
        .into()
    }
}
