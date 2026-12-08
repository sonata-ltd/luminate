//! The overview's benchmark harness: the page bench the release check runs
//! (`LUMINATE_BENCH_PAGES=<frames>`) and the frame bench of the examples
//! (`LUMINATE_BENCH=1`). None of it is needed by an application; it lives
//! here so `main.rs` reads as the wiring it is. Every switch is read once.

use std::sync::OnceLock;

use iced_luminate::Router;
use iced_luminate::iced::{self, Subscription, Task};
use luminate_examples_support::bench::Bench;

/// The `LUMINATE_BENCH_*` switches, read once at startup.
#[derive(Debug, Default)]
struct Settings {
    /// `LUMINATE_BENCH_PAGES`: frames per page; 0 is off.
    pages: usize,
    /// `LUMINATE_BENCH_RUNS=1`.
    runs: bool,
    /// `LUMINATE_BENCH_LEGACY_FRAME=1`.
    legacy_frame: bool,
    /// `LUMINATE_BENCH_CPU=1`: host spans and counters per callback.
    cpu: bool,
    /// `LUMINATE_BENCH_GPU=1`.
    gpu: bool,
    /// `LUMINATE_BENCH_INTERVALS=1`.
    intervals: bool,
    /// `LUMINATE_BENCH_DETAIL` set.
    detail: bool,
    /// `LUMINATE_BENCH_ONLY=<name>,<name>`.
    only: Option<Vec<String>>,
    /// `LUMINATE_BENCH_SHOTS=<dir>`.
    shots: Option<String>,
}

fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();

    SETTINGS.get_or_init(|| {
        let on = |name: &str| std::env::var(name).is_ok_and(|value| value == "1");
        Settings {
            pages: std::env::var("LUMINATE_BENCH_PAGES")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0),
            runs: on("LUMINATE_BENCH_RUNS"),
            legacy_frame: on("LUMINATE_BENCH_LEGACY_FRAME"),
            cpu: on("LUMINATE_BENCH_CPU"),
            gpu: on("LUMINATE_BENCH_GPU"),
            intervals: on("LUMINATE_BENCH_INTERVALS"),
            detail: std::env::var_os("LUMINATE_BENCH_DETAIL").is_some(),
            only: std::env::var("LUMINATE_BENCH_ONLY")
                .ok()
                .map(|only| only.split(',').map(str::to_owned).collect()),
            shots: std::env::var("LUMINATE_BENCH_SHOTS").ok(),
        }
    })
}

static BENCH_START: OnceLock<std::time::Instant> = OnceLock::new();

/// Before the application starts: the switches that must be set before the
/// renderer exists, and the startup clock.
pub(crate) fn init() {
    let _ = BENCH_START.set(std::time::Instant::now());
    let settings = settings();
    #[cfg(feature = "wgpu")]
    if settings.cpu {
        let _ = iced_texture_cache::testing::host_timestamp_us(std::time::Instant::now());
    }
    apply_render_mode();
    if settings.pages > 0 {
        println!(
            "overview benchmark: runs={} exact_resample={} quality=CatmullRom legacy_frame={}",
            settings.runs, settings.runs, settings.legacy_frame
        );
        println!(
            "overview diagnostics: host_spans={} gpu_timestamps={} interval_archive={}",
            settings.cpu, settings.gpu, settings.intervals,
        );
    }
    // The page bench's GPU breakdown: the device must be requested with
    // timestamp queries, so this goes before `run`.
    if settings.gpu {
        iced_texture_cache::testing::gpu_timestamps(true);
    }
}

/// The bench's thread-local render switches, applied on the calling thread:
/// call it before the renderer exists and on the drawing thread (from
/// `view`). Cheap: the switches were read once.
pub(crate) fn apply_render_mode() {
    let settings = settings();
    if settings.runs || settings.pages > 0 {
        #[cfg(feature = "wgpu")]
        iced_texture_cache::testing::legacy_frame_format(settings.legacy_frame);
    }
}

/// The bench's messages.
#[derive(Debug, Clone)]
pub(crate) enum Message {
    /// A frame timestamp.
    Tick(iced::time::Instant),
    /// The page bench's screenshot of a finished page
    /// (`LUMINATE_BENCH_SHOTS=<dir>`), then the next page (its index).
    Shot(String, usize, iced::window::Screenshot),
    /// The GPU timings drained after a page, then the next page.
    GpuDrained(usize, GpuDrain),
}

/// Both benches; both off unless their switch is set.
pub(crate) struct Harness {
    bench: Bench,
    pages: PageBench,
}

impl Harness {
    pub(crate) fn from_env() -> Self {
        Self {
            bench: Bench::from_env(),
            pages: PageBench::from_env(),
        }
    }

    pub(crate) fn subscription(&self) -> Subscription<Message> {
        if self.pages.waiting {
            Subscription::none()
        } else if self.pages.enabled() {
            iced::window::frames().map(Message::Tick)
        } else {
            self.bench.subscription().map(Message::Tick)
        }
    }

    /// Whether the bench holds the application's own subscriptions back
    /// (while a screenshot or a GPU drain is on its way).
    pub(crate) fn waiting(&self) -> bool {
        self.pages.waiting
    }

    pub(crate) fn update(&mut self, router: &mut Router, message: Message) -> Task<Message> {
        match message {
            Message::Tick(now) => {
                if !self.pages.enabled() {
                    self.bench.tick(now);
                    return Task::none();
                }
                let name = router
                    .pages()
                    .find(|page| page.is_current)
                    .map_or_else(String::new, |page| page.name.to_owned());
                if self.pages.waiting {
                    return Task::none();
                }
                let Some(next) = self.pages.tick(now, &name) else {
                    return Task::none();
                };
                if self.pages.shots.is_some() && PageBench::measured(&name) {
                    // The page as it is now, then the next one.
                    self.pages.waiting = true;
                    return iced::window::latest()
                        .and_then(iced::window::screenshot)
                        .map(move |shot| Message::Shot(name.clone(), next, shot));
                }
                self.finish_page(router, next)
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
                        log::warn!("overview: {path}: {error}");
                    }
                }
                self.pages.waiting = false;
                self.finish_page(router, next)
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
                    println!("overview benchmark INCOMPLETE: GPU timestamps did not drain cleanly");
                    return iced::exit();
                }
                self.next_page(router, next)
            }
        }
    }

    fn finish_page(&mut self, router: &mut Router, next: usize) -> Task<Message> {
        if !self.pages.gpu {
            return self.next_page(router, next);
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
    fn next_page(&mut self, router: &mut Router, next: usize) -> Task<Message> {
        // A selected-page diagnostic must not render every skipped page
        // and compile its pipelines on the way to the next measurement.
        let next = if self.pages.enabled() {
            router
                .pages()
                .find(|page| page.index >= next && PageBench::measured(page.name))
                .map_or(router.pages().count(), |page| page.index)
        } else {
            next
        };
        self.pages.page = next;
        if next >= router.pages().count() {
            return iced::exit();
        }
        if let Err(error) = router.navigate_index(next) {
            log::warn!("overview: {error}");
        }
        Task::none()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GpuDrain {
    timings: Vec<iced_texture_cache::testing::GpuTiming>,
    pending: usize,
    failed: usize,
    milliseconds: f64,
}

/// The release check: with `LUMINATE_BENCH_PAGES=<frames>`, every page in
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
    /// (timestamp queries) and print each pass kind's GPU ms per steady frame.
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
        let frames = settings().pages;
        let capacity = if frames == 0 {
            0
        } else {
            frames.saturating_add(PAGE_WARMUP)
        };
        let archive = settings().intervals;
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
            gpu: settings().gpu,
            gpu_sums: std::collections::BTreeMap::new(),
            gpu_cold: std::collections::BTreeMap::new(),
            gpu_pending: 0,
            gpu_failed: 0,
            startup_reported: false,
            shots: settings().shots.clone(),
            waiting: false,
        }
    }

    /// Whether the page named `name` is measured (`LUMINATE_BENCH_ONLY`).
    fn measured(name: &str) -> bool {
        settings()
            .only
            .as_ref()
            .is_none_or(|only| only.iter().any(|page| page == name))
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
        if settings().cpu {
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
                "overview callback: page={name} intervals={} cumulative_segment_metrics={:?}",
                self.times.len(),
                iced_texture_cache::testing::context_segment_metrics(),
            );
            if name == "Gradients" {
                println!(
                    "overview gradient counters: raster_pixels={}",
                    iced_texture_cache::testing::gradient_raster_pixels(),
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
            if name == "Gradients" && settings().cpu {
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
                if self.times.len() <= PAGE_WARMUP && settings().detail {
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

#[cfg(test)]
mod tests {
    /// The switches are read from the environment only: reading them must
    /// not ask for themselves (a recursive `OnceLock` init hangs startup).
    #[test]
    fn the_switches_are_read_without_recursion() {
        let settings = super::settings();
        assert!(std::ptr::eq(settings, super::settings()), "read once");
    }
}
