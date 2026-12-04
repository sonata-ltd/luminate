//! The Luminate overview: every descriptor, the theme, the router and the
//! motion engine in one window.
//!
//! Run it with `cargo run --example overview --features canvas`: the page
//! headers draw their isometric icons on a canvas, so the feature is required.
//!
//! Each page's module says which feature it demonstrates. Everything is
//! reached through `iced_luminate` paths (`iced_luminate::iced`,
//! `iced_luminate::router`, `iced_luminate::descriptor`, …): an application needs
//! one dependency line.
//!
//! Widgets come from `iced_luminate::widget`: iced's names, with Luminate's
//! containers (which report how they draw, so a layer around them can skip
//! what is out of view) for `column`, `row`, `container`, `button`,
//! `scrollable` and `stack`. The import does not change widgets built
//! elsewhere: an `iced::widget::column` stays iced's, and a layer holding
//! one draws its content in full, correctly.

use iced_luminate::descriptor::{Axis, Button, ButtonHierarchy, Sidebar};
use iced_luminate::iced::{self, Length, Subscription, Task};
use iced_luminate::router::{Registry, RouteMessage};
use iced_luminate::theme::typography::FONT;
use iced_luminate::widget::fading_scrollable::fading_scrollable;
use iced_luminate::widget::{container, row, text};
use iced_luminate::{Element, Luminate, Router, Theme};
use iced_texture_cache::{FilterQuality, set_filter_quality};
use luminate_examples_support::bench::Bench;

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
mod hero;
mod iso;
mod pages;

static BENCH_START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

// These switches are thread-local. Apply them on the application's drawing
// thread as well as before renderer creation, without changing library defaults.
fn bench_render_mode() -> bool {
    let on = std::env::var("LUMINATE_BENCH_RUNS").is_ok_and(|value| value == "1");
    if std::env::var_os("LUMINATE_BENCH_RUNS").is_some()
        || std::env::var_os("LUMINATE_BENCH_PAGES").is_some()
    {
        iced_texture_cache::testing::composition_runs(on);
        #[cfg(feature = "wgpu")]
        iced_texture_cache::testing::legacy_frame_format(
            std::env::var("LUMINATE_BENCH_LEGACY_FRAME").is_ok_and(|value| value == "1"),
        );
        #[cfg(feature = "tiny-skia")]
        iced_texture_cache::testing::exact_coverage(on);
    }
    on
}

fn main() -> iced::Result {
    let _ = BENCH_START.set(std::time::Instant::now());
    #[cfg(feature = "wgpu")]
    if std::env::var("LUMINATE_BENCH_CPU").is_ok_and(|value| value == "1") {
        let _ = iced_texture_cache::testing::host_timestamp_us(std::time::Instant::now());
    }
    // `RUST_LOG=info` shows the adapter and the surface-format choice.
    env_logger::init();
    let runs = bench_render_mode();
    let page_bench_enabled = std::env::var("LUMINATE_BENCH_PAGES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .is_some_and(|frames| frames > 0);
    let gpu_timestamps = std::env::var("LUMINATE_BENCH_GPU").is_ok_and(|value| value == "1");
    if page_bench_enabled {
        let legacy = std::env::var("LUMINATE_BENCH_LEGACY_FRAME").is_ok_and(|value| value == "1");
        println!(
            "overview benchmark: runs={runs} exact_resample={runs} quality=CatmullRom legacy_frame={legacy}"
        );
        println!(
            "overview diagnostics: host_spans={} gpu_timestamps={} interval_archive={}",
            std::env::var("LUMINATE_BENCH_CPU").is_ok_and(|value| value == "1"),
            gpu_timestamps,
            std::env::var("LUMINATE_BENCH_INTERVALS").is_ok_and(|value| value == "1"),
        );
    }

    // The sharpest reconstruction tier, for every cached composite in the
    // process. Left to itself the tier is picked per adapter, and an
    // integrated GPU would take the cheaper single tap — worth having, but it
    // softens sliding text enough that the moment a `Pager` stops compositing
    // and draws its page directly reads as a change in sharpness. This is a
    // showcase; it can afford the taps. Set it once, here: the override is
    // process-wide, so a page that sets it in passing changes the whole app.
    set_filter_quality(FilterQuality::CatmullRom);

    // The page bench's GPU breakdown (`LUMINATE_BENCH_GPU=1`): the device
    // must be requested with timestamp queries, so this goes before `run`.
    if gpu_timestamps {
        iced_texture_cache::testing::gpu_timestamps(true);
    }

    // The bundled Inter faces (feature `bundled-font`, on by default), before
    // the application starts: text shaped earlier would not see them.
    Luminate::load_fonts();

    // iced's `application`, the window's view under its settling root.
    iced_luminate::application(App::new, App::update, App::view)
        .title("iced_luminate: overview")
        // Triangle primitives, which is what a canvas emits, are drawn with
        // no multisampling unless this is on. Without it the isometric icons
        // come out hard-edged.
        .antialiasing(true)
        .theme(|app: &App| *app.luminate.theme())
        .default_font(FONT)
        .subscription(App::subscription)
        .run()
}

/// The application: one `Luminate` (theme + motion engine) and the page router.
struct App {
    luminate: Luminate,
    router: Router,
    bench: Bench,
    pages: PageBench,
}

/// D76's release check: with `LUMINATE_BENCH_PAGES=<frames>`, every page in
/// turn is shown for that many frames (redrawn every frame), the time
/// between frames recorded, one line printed per page, and the application
/// exits after the last page. Off otherwise.
struct PageBench {
    /// Frames per page; 0 is off.
    frames: usize,
    page: usize,
    last: Option<iced::time::Instant>,
    /// Redraw of the preceding page, including an unmeasured startup page.
    previous_page_last: Option<iced::time::Instant>,
    /// Interval ending at this page's first redraw, outside its own intervals.
    entry_ms: Option<f64>,
    /// This page's frame intervals in milliseconds, in order.
    times: Vec<f64>,
    /// Report all intervals and numeric readiness transitions only at page end.
    archive: bool,
    readiness: Vec<(usize, usize)>,
    ready_count: Option<usize>,
    /// `LUMINATE_BENCH_GPU=1`: also time the crate's passes on the GPU
    /// (D46 timestamps) and print each pass kind's GPU ms per steady frame.
    gpu: bool,
    /// This page's steady GPU time per pass kind: (nanoseconds, passes).
    gpu_sums: std::collections::BTreeMap<&'static str, (f64, usize)>,
    gpu_cold: std::collections::BTreeMap<&'static str, (f64, usize)>,
    gpu_pending: usize,
    gpu_failed: usize,
    startup_reported: bool,
    /// `LUMINATE_BENCH_SHOTS=<dir>`: each measured page's last frame saved
    /// there as raw RGBA, to compare two builds' pixels.
    shots: Option<String>,
    /// A screenshot is on its way: frames are not counted meanwhile.
    waiting: bool,
}

/// Frames on a page before its steady frames are counted: the page's first
/// layout, recordings and pipelines (their cost is printed apart).
const PAGE_WARMUP: usize = 10;

impl PageBench {
    fn from_env() -> Self {
        let frames = std::env::var("LUMINATE_BENCH_PAGES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let capacity = if frames == 0 {
            0
        } else {
            frames.saturating_add(PAGE_WARMUP)
        };
        let archive = std::env::var("LUMINATE_BENCH_INTERVALS").is_ok_and(|value| value == "1");
        Self {
            frames,
            page: 0,
            last: None,
            previous_page_last: None,
            entry_ms: None,
            times: Vec::with_capacity(capacity),
            archive,
            readiness: Vec::with_capacity(if archive { capacity } else { 0 }),
            ready_count: None,
            gpu: std::env::var("LUMINATE_BENCH_GPU").is_ok_and(|value| value == "1"),
            gpu_sums: std::collections::BTreeMap::new(),
            gpu_cold: std::collections::BTreeMap::new(),
            gpu_pending: 0,
            gpu_failed: 0,
            startup_reported: false,
            shots: std::env::var("LUMINATE_BENCH_SHOTS").ok(),
            waiting: false,
        }
    }

    /// Whether the page named `name` is measured (`LUMINATE_BENCH_ONLY`).
    fn measured(name: &str) -> bool {
        std::env::var("LUMINATE_BENCH_ONLY")
            .map_or(true, |only| only.split(',').any(|page| page == name))
    }

    fn enabled(&self) -> bool {
        self.frames > 0
    }

    /// One frame at `now`: `Some(next page)` when this page is done (the
    /// next index; past the last, the application exits).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn report_page(&mut self, name: &str) {
        let (first, steady) = self.times.split_at(PAGE_WARMUP);
        let mut sorted = steady.to_vec();
        sorted.sort_by(f64::total_cmp);
        let at =
            |q: f64| sorted[((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1];
        let first_max = first.iter().copied().fold(0.0, f64::max);
        let over_frame = sorted.iter().filter(|ms| **ms > 1000.0 / 60.0).count();
        println!(
            "page {:>2} {name:<16} steady {} frames: median {:6.2} ms  p95 {:6.2}  max {:6.2}  \
             over 16.7 ms {over_frame}; first {PAGE_WARMUP} frames max {first_max:7.2} ms",
            self.page,
            sorted.len(),
            at(0.5),
            at(0.95),
            sorted.last().copied().unwrap_or(0.0),
        );
        if self.archive {
            println!(
                "overview entry interval: page={name} ms={:?}",
                self.entry_ms
            );
            println!(
                "overview interval archive: page={name} first={PAGE_WARMUP} values_ms={:?}",
                self.times,
            );
            println!(
                "overview readiness archive: page={name} interval_variant_count={:?}",
                self.readiness,
            );
        }
        if self.gpu {
            let frames = sorted.len() as f64;
            let line: Vec<String> = self
                .gpu_sums
                .iter()
                .map(|(pass, (ns, count))| {
                    format!(
                        "{pass} {:.2} ms/frame ({:.1}/frame)",
                        ns / 1e6 / frames,
                        *count as f64 / frames
                    )
                })
                .collect();
            println!("        gpu collected during steady: {}", line.join(", "));
            println!(
                "        gpu collected during cold: {:?} (ns,passes); pending={} failed={}",
                self.gpu_cold, self.gpu_pending, self.gpu_failed
            );
            self.gpu_sums.clear();
            self.gpu_cold.clear();
        }
    }

    fn trace_callback(&self, now: iced::time::Instant, name: &str) {
        #[cfg(not(feature = "wgpu"))]
        let _ = now;
        if std::env::var("LUMINATE_BENCH_CPU").is_ok_and(|value| value == "1") {
            #[cfg(feature = "wgpu")]
            {
                let received = std::time::Instant::now();
                println!(
                    "overview host event: page={name} intervals={} redraw_us={} receipt_us={}",
                    self.times.len(),
                    iced_texture_cache::testing::host_timestamp_us(now),
                    iced_texture_cache::testing::host_timestamp_us(received),
                );
            }
            println!(
                "overview callback: page={name} intervals={} cumulative_segment_metrics={:?} cumulative_undecided={}",
                self.times.len(),
                iced_texture_cache::testing::context_segment_metrics(),
                iced_texture_cache::testing::undecided_context_pixels(),
            );
            if name == "Gradients" {
                println!(
                    "overview gradient counters: edges={:?} raster_pixels={} background={:?} range_fallbacks={} variants={:?}",
                    iced_texture_cache::testing::gradient_edge_work(),
                    iced_texture_cache::testing::gradient_raster_pixels(),
                    iced_texture_cache::testing::gradient_background_builds(),
                    iced_texture_cache::testing::gradient_range_fallbacks(),
                    iced_texture_cache::testing::gradient_variants_drawn(),
                );
            }
        }
    }

    fn tick(&mut self, now: iced::time::Instant, name: &str) -> Option<usize> {
        self.trace_callback(now, name);
        if !self.startup_reported {
            if let Some(start) = BENCH_START.get() {
                println!(
                    "overview startup: main to first frame callback {:.2} ms (not a GPU-present timestamp)",
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
            self.startup_reported = true;
        }
        // `LUMINATE_BENCH_ONLY=<name>,<name>`: the other pages are skipped.
        if !Self::measured(name) {
            self.page += 1;
            self.times.clear();
            self.last = None;
            self.previous_page_last = Some(now);
            return Some(self.page);
        }
        if let Some(last) = self.last.replace(now) {
            self.times.push((now - last).as_secs_f64() * 1e3);
            #[cfg(feature = "wgpu")]
            if self.archive && name == "Gradients" {
                let ready = iced_texture_cache::testing::gradient_variant_count();
                if self.ready_count != Some(ready) {
                    self.readiness.push((self.times.len() - 1, ready));
                    self.ready_count = Some(ready);
                }
            }
            if name == "Gradients"
                && std::env::var("LUMINATE_BENCH_CPU").is_ok_and(|value| value == "1")
            {
                println!(
                    "overview gradient interval: index={} ms={:.6}",
                    self.times.len() - 1,
                    self.times.last().unwrap(),
                );
            }
        } else {
            self.entry_ms = self
                .previous_page_last
                .take()
                .map(|last| (now - last).as_secs_f64() * 1e3);
        }
        if self.gpu {
            // These bins name the collection phase, not the issue frame:
            // timestamp readback is asynchronous. Keep cold and late pairs.
            let (timings, pending, failed) = iced_texture_cache::testing::take_gpu_timings();
            self.gpu_pending = pending;
            self.gpu_failed += failed;
            let sums = if self.times.len() > PAGE_WARMUP {
                &mut self.gpu_sums
            } else {
                &mut self.gpu_cold
            };
            for timing in timings {
                if self.times.len() <= PAGE_WARMUP
                    && std::env::var_os("LUMINATE_BENCH_DETAIL").is_some()
                {
                    println!(
                        "overview GPU cold receipt: page={name} callback_interval={} pass={} ms={:.6} (asynchronous receipt, not issue-frame attribution)",
                        self.times.len(),
                        timing.pass,
                        timing.nanoseconds / 1e6,
                    );
                }
                let sum = sums.entry(timing.pass).or_insert((0.0, 0));
                sum.0 += timing.nanoseconds;
                sum.1 += 1;
            }
        }
        if self.times.len() < self.frames + PAGE_WARMUP {
            return None;
        }
        self.report_page(name);
        self.page += 1;
        self.times.clear();
        self.readiness.clear();
        self.ready_count = None;
        self.previous_page_last = self.last.take();
        Some(self.page)
    }
}

/// Application messages.
#[derive(Debug, Clone)]
pub(crate) enum Message {
    /// A sidebar entry was clicked: show the page with this index.
    Navigate(usize),
    /// Anything addressed to a page or to the router's history.
    Route(RouteMessage),
    /// A frame timestamp, while `LUMINATE_BENCH=1`.
    Tick(iced::time::Instant),
    /// The page bench's screenshot of a finished page
    /// (`LUMINATE_BENCH_SHOTS=<dir>`), then the next page (its index).
    Shot(String, usize, iced::window::Screenshot),
    GpuDrained(usize, GpuDrain),
}

#[derive(Debug, Clone)]
pub(crate) struct GpuDrain {
    timings: Vec<iced_texture_cache::testing::GpuTiming>,
    pending: usize,
    failed: usize,
    milliseconds: f64,
}

impl App {
    fn new() -> (Self, Task<Message>) {
        bench_render_mode();
        let luminate = Luminate::with_theme(Theme::LIGHT);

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
                bench: Bench::from_env(),
                pages: PageBench::from_env(),
            },
            Task::none(),
        )
    }

    fn subscription(&self) -> Subscription<Message> {
        if self.pages.waiting {
            return Subscription::none();
        }
        Subscription::batch([
            self.router.subscription().map(Message::Route),
            if self.pages.enabled() {
                iced::window::frames().map(Message::Tick)
            } else {
                self.bench.subscription().map(Message::Tick)
            },
        ])
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Navigate(index) => {
                if let Err(error) = self.router.navigate_index(index) {
                    eprintln!("overview: {error}");
                }
                Task::none()
            }
            Message::Route(message) => self.router.update(message).map(Message::Route),
            Message::Tick(now) => {
                if self.pages.enabled() {
                    let name = self
                        .router
                        .pages()
                        .find(|page| page.is_current)
                        .map_or_else(String::new, |page| page.name.to_owned());
                    if self.pages.waiting {
                        return Task::none();
                    }
                    if let Some(next) = self.pages.tick(now, &name) {
                        if self.pages.shots.is_some() && PageBench::measured(&name) {
                            // The page as it is now, then the next one.
                            self.pages.waiting = true;
                            return iced::window::latest()
                                .and_then(iced::window::screenshot)
                                .map(move |shot| Message::Shot(name.clone(), next, shot));
                        }
                        return self.finish_page(next);
                    }
                    return Task::none();
                }
                self.bench.tick(now);
                Task::none()
            }
            Message::Shot(name, next, shot) => {
                if let Some(dir) = &self.pages.shots {
                    let path = format!(
                        "{dir}/{}-{}x{}.rgba",
                        name.replace(' ', "_"),
                        shot.size.width,
                        shot.size.height
                    );
                    if let Err(error) = std::fs::write(&path, &shot.rgba) {
                        eprintln!("overview: {path}: {error}");
                    }
                }
                self.pages.waiting = false;
                self.finish_page(next)
            }
            Message::GpuDrained(next, drained) => {
                iced_texture_cache::testing::gpu_timestamp_capture(true);
                let mut sums = std::collections::BTreeMap::new();
                for timing in drained.timings {
                    let sum = sums.entry(timing.pass).or_insert((0.0, 0));
                    sum.0 += timing.nanoseconds / 1e6;
                    sum.1 += 1;
                }
                println!(
                    "        gpu late drain: {sums:?} (ms,passes); pending={} failed={} drain_wall={:.2} ms",
                    drained.pending, drained.failed, drained.milliseconds
                );
                self.pages.waiting = false;
                if drained.pending != 0 || drained.failed != 0 {
                    eprintln!(
                        "overview benchmark INCOMPLETE: GPU timestamps did not drain cleanly"
                    );
                    return iced::exit();
                }
                self.next_page(next)
            }
        }
    }

    fn finish_page(&mut self, next: usize) -> Task<Message> {
        if !self.pages.gpu {
            return self.next_page(next);
        }
        self.pages.waiting = true;
        // The preceding frame has been submitted before this update.
        // Do not let a later redraw add an unsubmitted pair while the
        // diagnostic worker maps the already-submitted queue.
        iced_texture_cache::testing::gpu_timestamp_capture(false);
        let initial_failures = std::mem::take(&mut self.pages.gpu_failed);
        Task::perform(
            async move {
                let (send, receive) = iced::futures::channel::oneshot::channel();
                std::thread::spawn(move || {
                    let start = std::time::Instant::now();
                    let mut timings = Vec::new();
                    let mut failed = initial_failures;
                    loop {
                        // Poll only. The UI and GPU never wait on this
                        // diagnostic worker; an incomplete drain is reported.
                        let (ready, pending, errors) =
                            iced_texture_cache::testing::take_gpu_timings();
                        timings.extend(ready);
                        failed += errors;
                        if pending == 0 || start.elapsed().as_secs() >= 10 {
                            let _ = send.send(GpuDrain {
                                timings,
                                pending,
                                failed,
                                milliseconds: start.elapsed().as_secs_f64() * 1000.0,
                            });
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                });
                receive
                    .await
                    .expect("timestamp diagnostic worker completed")
            },
            move |drained| Message::GpuDrained(next, drained),
        )
    }

    /// The page bench's next page, or the end.
    fn next_page(&mut self, next: usize) -> Task<Message> {
        // A selected-page diagnostic must not render every skipped page
        // and compile its pipelines on the way to the next measurement.
        let next = if self.pages.enabled() {
            self.router
                .pages()
                .find(|page| page.index >= next && PageBench::measured(page.name))
                .map_or(self.router.pages().count(), |page| page.index)
        } else {
            next
        };
        self.pages.page = next;
        if next >= self.router.pages().count() {
            return iced::exit();
        }
        if let Err(error) = self.router.navigate_index(next) {
            eprintln!("overview: {error}");
        }
        Task::none()
    }

    fn view(&self) -> Element<'_, Message> {
        bench_render_mode();
        let items: Vec<Element<'_, Message>> = self
            .router
            .pages()
            .map(|page| {
                self.luminate.button(
                    Button::new(page.name)
                        .width(Length::Fill)
                        .hierarchy(if page.is_current {
                            ButtonHierarchy::Secondary
                        } else {
                            ButtonHierarchy::Tertiary
                        })
                        .on_press(Message::Navigate(page.index))
                        .flat(),
                )
            })
            .collect();

        let page: Element<'_, Message> = match self.router.view() {
            Some(page) => fading_scrollable(page.map(Message::Route))
                .motion(self.luminate.motion().clone())
                .margin(5)
                .into(),
            None => container(text("no page")).padding(15).into(),
        };

        // `host` wraps the root in the engine's clock: without it nothing
        // animates.
        self.luminate.host(row![
            self.luminate.sidebar(
                Sidebar::new(items)
                    .width(200)
                    .height(Length::Fill)
                    .axis(Axis::Vertical)
            ),
            page,
        ])
    }
}
