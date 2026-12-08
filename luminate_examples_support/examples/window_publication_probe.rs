//! Real stock-iced window-loop acceptance for publication wakes: a reader
//! window redraws by itself when the texture a source window publishes changes.
//!
//! This is a self-checking probe, not an interactive example. It opens a
//! source and a reader window. After both are completely idle, a task changes
//! only the source cache and resizes only the source window. The reader must
//! subsequently redraw without input or a timer message, and its already
//! presented frame is captured before the screenshot message's redraw.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use iced_luminate::Renderer;
use iced_luminate::animate::DeviceGrid as _;
use iced_luminate::animate::filter::Filter;
use iced_luminate::iced::advanced::layout::{self, Layout};
use iced_luminate::iced::advanced::renderer::{self, Renderer as _};
use iced_luminate::iced::advanced::widget::{Tree, Widget};
use iced_luminate::iced::advanced::{Clipboard, Shell};
use iced_luminate::iced::widget::{container, space, stack};
use iced_luminate::iced::{
    self, Background, Color, Element, Event, Length, Padding, Rectangle, Size, Subscription, Task,
    mouse, window,
};
use iced_luminate::texture::effect::{Mapping, Publisher};
use iced_luminate::texture::{PublicationScope, TextureCache, frosted, layer, publishing};

const WINDOW: Size = Size::new(240.0, 180.0);
const SOURCE_SIZE: Size = Size::new(96.0, 72.0);
const SOURCE_AT: f32 = 48.0;
const QUIET: Duration = Duration::from_millis(800);
const LIMIT: Duration = Duration::from_secs(25);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Luminate,
    Plain,
    Control,
}

impl Mode {
    fn from_env() -> Self {
        match std::env::var("LUMINATE_PROBE_ENTRY").as_deref() {
            Ok("plain") => Self::Plain,
            Ok("control") => Self::Control,
            Ok("luminate") | Err(_) => Self::Luminate,
            Ok(other) => panic!("unknown LUMINATE_PROBE_ENTRY {other:?}"),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Luminate => "luminate-daemon",
            Self::Plain => "plain-daemon-explicit-wakes",
            Self::Control => "plain-daemon-no-wakes-control",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Source,
    Reader,
}

impl Role {
    const fn label(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Reader => "reader",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Boot,
    FirstCaptured,
    Rescaled,
    Mutating,
    Finished,
}

#[derive(Debug)]
struct Observed {
    start: Instant,
    source_frames: u64,
    reader_frames: u64,
    source_last_event: Option<iced::time::Instant>,
    reader_last_event: Option<iced::time::Instant>,
    reader_last_wall: Option<Instant>,
    source_scales: Vec<u32>,
    reader_scales: Vec<u32>,
    mutation_reader_frames: Option<u64>,
    mutation_source_frames: Option<u64>,
    phase: Phase,
    custom_messages: u64,
    explicit_wakes: u64,
    publication_complete: bool,
    failure: Option<String>,
}

impl Default for Observed {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            source_frames: 0,
            reader_frames: 0,
            source_last_event: None,
            reader_last_event: None,
            reader_last_wall: None,
            source_scales: Vec::new(),
            reader_scales: Vec::new(),
            mutation_reader_frames: None,
            mutation_source_frames: None,
            phase: Phase::Boot,
            custom_messages: 0,
            explicit_wakes: 0,
            publication_complete: false,
            failure: None,
        }
    }
}

#[derive(Debug, Default)]
struct Monitor(Mutex<Observed>);

impl Monitor {
    fn record(&self, role: Role, event: iced::time::Instant, scale: f32) {
        let mut observed = self.0.lock().expect("monitor lock");
        let frames = match role {
            Role::Source => {
                if observed.source_last_event == Some(event) {
                    return;
                }
                observed.source_last_event = Some(event);
                observed.source_frames += 1;
                observed.source_scales.push(scale.to_bits());
                observed.source_frames
            }
            Role::Reader => {
                if observed.reader_last_event == Some(event) {
                    return;
                }
                observed.reader_last_event = Some(event);
                observed.reader_frames += 1;
                observed.reader_scales.push(scale.to_bits());
                observed.reader_last_wall = Some(Instant::now());
                observed.reader_frames
            }
        };
        println!(
            "FRAME role={} n={} scale={} phase={:?} exports={} imports={} after_ms={}",
            role.label(),
            frames,
            scale,
            observed.phase,
            iced_luminate::texture::testing::transport_exports(),
            iced_luminate::texture::testing::transport_imports(),
            observed.start.elapsed().as_millis()
        );
    }

    fn custom_message(&self) {
        let mut observed = self.0.lock().expect("monitor lock");
        observed.custom_messages += 1;
        println!(
            "CUSTOM_SUBSCRIPTION message={} after_ms={}",
            observed.custom_messages,
            observed.start.elapsed().as_millis()
        );
    }

    fn explicit_wake(&self) {
        let mut observed = self.0.lock().expect("monitor lock");
        observed.explicit_wakes += 1;
        println!(
            "EXPLICIT_PUBLICATION_WAKE n={} after_ms={}",
            observed.explicit_wakes,
            observed.start.elapsed().as_millis()
        );
    }

    fn publication_complete(&self) {
        let mut observed = self.0.lock().expect("monitor lock");
        observed.publication_complete = true;
        println!(
            "PUBLICATION_COMPLETE exports={} imports={} after_ms={}",
            iced_luminate::texture::testing::transport_exports(),
            iced_luminate::texture::testing::transport_imports(),
            observed.start.elapsed().as_millis()
        );
    }

    fn set_phase(&self, phase: Phase) {
        self.0.lock().expect("monitor lock").phase = phase;
    }

    fn wait_for_reader_scale(&self, scale: f32, require_complete: bool) -> Result<(), String> {
        let started = Instant::now();
        loop {
            {
                let observed = self.0.lock().expect("monitor lock");
                let at_scale = observed.reader_scales.last() == Some(&scale.to_bits());
                let quiet = observed
                    .reader_last_wall
                    .is_some_and(|last| last.elapsed() >= QUIET);
                if at_scale
                    && quiet
                    && observed.custom_messages == 1
                    && (!require_complete || observed.publication_complete)
                {
                    return Ok(());
                }
            }
            if started.elapsed() >= LIMIT {
                return Err(format!("reader never settled at scale {scale}"));
            }
            std::thread::sleep(Duration::from_millis(40));
        }
    }

    fn idle_then_mutate(&self, cache: &TextureCache, red: &std::sync::atomic::AtomicBool) {
        std::thread::sleep(Duration::from_millis(400));
        let (baseline, at) = {
            let observed = self.0.lock().expect("monitor lock");
            (observed.reader_frames, Instant::now())
        };
        std::thread::sleep(Duration::from_millis(1_000));
        let mut observed = self.0.lock().expect("monitor lock");
        if observed.reader_frames != baseline {
            observed.failure = Some(format!(
                "reader was not idle: frames changed from {baseline} to {}",
                observed.reader_frames
            ));
        }
        println!(
            "IDLE_READER frames={} unchanged_ms={}",
            observed.reader_frames,
            at.elapsed().as_millis()
        );
        observed.phase = Phase::Mutating;
        observed.mutation_reader_frames = Some(observed.reader_frames);
        observed.mutation_source_frames = Some(observed.source_frames);
        println!(
            "SOURCE_ONLY_MUTATION reader_frames={} after_ms={}",
            observed.reader_frames,
            observed.start.elapsed().as_millis()
        );
        drop(observed);
        red.store(true, std::sync::atomic::Ordering::Release);
        cache.invalidate();
    }

    fn wait_for_reader_after_mutation(&self) -> Result<(), String> {
        let started = Instant::now();
        loop {
            {
                let observed = self.0.lock().expect("monitor lock");
                let after = observed
                    .mutation_reader_frames
                    .is_some_and(|before| observed.reader_frames > before);
                let quiet = observed
                    .reader_last_wall
                    .is_some_and(|last| last.elapsed() >= QUIET);
                if observed.phase == Phase::Mutating && after && quiet {
                    println!(
                        "NATURAL_READER_WAKE frames_before={} frames_now={} quiet_ms={} after_ms={}",
                        observed.mutation_reader_frames.unwrap_or_default(),
                        observed.reader_frames,
                        observed
                            .reader_last_wall
                            .map_or(0, |last| last.elapsed().as_millis()),
                        observed.start.elapsed().as_millis()
                    );
                    return Ok(());
                }
            }
            if started.elapsed() >= LIMIT {
                return Err("reader did not redraw and settle after source-only mutation".into());
            }
            std::thread::sleep(Duration::from_millis(40));
        }
    }

    fn observe_disabled_wake_control(&self) -> Result<(), String> {
        let started = Instant::now();
        while started.elapsed() < Duration::from_millis(1_600) {
            std::thread::sleep(Duration::from_millis(40));
        }
        let observed = self.0.lock().expect("monitor lock");
        let source_before = observed
            .mutation_source_frames
            .ok_or_else(|| "control never recorded the source baseline".to_owned())?;
        let reader_before = observed
            .mutation_reader_frames
            .ok_or_else(|| "control never recorded the reader baseline".to_owned())?;
        if observed.source_frames <= source_before {
            return Err(format!(
                "control stimulus did not redraw the source: {source_before} -> {}",
                observed.source_frames
            ));
        }
        if observed.reader_frames != reader_before {
            return Err(format!(
                "disabled wake control redrew the reader: {reader_before} -> {}",
                observed.reader_frames
            ));
        }
        println!(
            "NEGATIVE_CONTROL source_frames={source_before}->{} reader_frames={reader_before} unchanged_ms={}",
            observed.source_frames,
            started.elapsed().as_millis()
        );
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum Message {
    Opened(Role, window::Id),
    CustomSubscription,
    ExplicitWake,
    PublicationComplete,
    CaptureFirst(Result<(), String>),
    FirstSourceShot(window::Screenshot),
    FirstShot(window::Screenshot),
    CaptureRescaled(Result<(), String>),
    RescaledShot(window::Screenshot),
    CaptureFinal(Result<(), String>),
    FinalShot(window::Screenshot),
    ControlObserved(Result<(), String>),
    Watchdog,
}

struct Probe {
    mode: Mode,
    source: window::Id,
    reader: window::Id,
    opened: [bool; 2],
    source_cache: TextureCache,
    red: Arc<std::sync::atomic::AtomicBool>,
    reader_scale: f32,
    monitor: Arc<Monitor>,
    scope: Option<PublicationScope>,
    wakes_enabled: bool,
    source_checked: bool,
}

fn open() -> (window::Id, Task<window::Id>) {
    window::open(window::Settings {
        size: WINDOW,
        resizable: true,
        ..window::Settings::default()
    })
}

impl Probe {
    fn new(mode: Mode) -> (Self, Task<Message>) {
        let (source, source_opened) = open();
        let (reader, reader_opened) = open();
        assert_ne!(source, reader, "window identities must be distinct");
        let monitor = Arc::new(Monitor::default());
        let first_monitor = Arc::clone(&monitor);
        let source_cache = TextureCache::new();
        let scope = (mode != Mode::Luminate).then(PublicationScope::new);
        let mut tasks = vec![
            source_opened.map(|id| Message::Opened(Role::Source, id)),
            reader_opened.map(|id| Message::Opened(Role::Reader, id)),
        ];
        if let Some(scope) = &scope {
            let scope = scope.clone();
            let publisher = scope.publisher(source);
            let source_id = source_cache.id();
            tasks.push(Task::future(async move {
                iced_luminate::texture::testing::wait_for_publication(&scope, publisher, source_id)
                    .await;
                Message::PublicationComplete
            }));
        }
        let require_complete = scope.is_some();
        tasks.push(Task::future(on_thread(move || {
            Message::CaptureFirst(first_monitor.wait_for_reader_scale(1.5, require_complete))
        })));
        tasks.push(Task::future(on_thread(|| {
            std::thread::sleep(Duration::from_secs(40));
            Message::Watchdog
        })));
        let probe = Self {
            mode,
            source,
            reader,
            opened: [false; 2],
            source_cache,
            red: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            reader_scale: 1.5,
            monitor,
            scope,
            wakes_enabled: true,
            source_checked: false,
        };
        println!(
            "ROOT_IDENTITIES mode={} source={source:?} reader={reader:?}",
            mode.label()
        );
        (probe, Task::batch(tasks))
    }

    fn rescaled_shot(&mut self, shot: &window::Screenshot) -> Task<Message> {
        check_shot(shot, 1.25, [0, 0, 255, 255], [255, 0, 255, 255], "rescaled");
        self.monitor.set_phase(Phase::Rescaled);
        if self.mode == Mode::Control {
            self.wakes_enabled = false;
            println!("NEGATIVE_CONTROL publication subscription removed");
        }
        let mutation_monitor = Arc::clone(&self.monitor);
        let completion_monitor = Arc::clone(&self.monitor);
        let cache = self.source_cache.clone();
        let red = Arc::clone(&self.red);
        let source = self.source;
        let control = self.mode == Mode::Control;
        Task::batch([
            Task::future(on_thread(move || {
                mutation_monitor.idle_then_mutate(&cache, &red);
            }))
            .then(move |()| window::resize(source, Size::new(241.0, 181.0))),
            Task::future(on_thread(move || {
                if control {
                    Message::ControlObserved(completion_monitor.observe_disabled_wake_control())
                } else {
                    Message::CaptureFinal(completion_monitor.wait_for_reader_after_mutation())
                }
            })),
        ])
    }

    fn final_shot(&mut self, shot: &window::Screenshot) -> Task<Message> {
        check_shot(
            shot,
            1.25,
            [255, 0, 0, 255],
            [255, 0, 255, 255],
            "publication",
        );
        let mut observed = self.monitor.0.lock().expect("monitor lock");
        if let Some(error) = observed.failure.take() {
            panic!("{error}");
        }
        assert_eq!(
            observed.custom_messages, 1,
            "custom subscription did not run once"
        );
        assert!(
            self.source_checked,
            "source extent screenshot was not checked"
        );
        if self.mode == Mode::Plain {
            assert!(
                observed.explicit_wakes > 0,
                "explicit scope subscription never woke"
            );
        }
        observed.phase = Phase::Finished;
        println!(
            "PASS mode={} source_frames={} reader_frames={} custom_messages={} explicit_wakes={}",
            self.mode.label(),
            observed.source_frames,
            observed.reader_frames,
            observed.custom_messages,
            observed.explicit_wakes
        );
        println!("TEARDOWN source={:?} reader={:?}", self.source, self.reader);
        drop(observed);
        Task::batch([window::close(self.reader), window::close(self.source)]).chain(iced::exit())
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Opened(role, id) => {
                let expected = match role {
                    Role::Source => self.source,
                    Role::Reader => self.reader,
                };
                assert_eq!(id, expected, "opened identity changed");
                self.opened[usize::from(role == Role::Reader)] = true;
                println!("OPENED role={} id={id:?}", role.label());
                Task::none()
            }
            Message::CustomSubscription => {
                self.monitor.custom_message();
                Task::none()
            }
            Message::ExplicitWake => {
                self.monitor.explicit_wake();
                Task::none()
            }
            Message::PublicationComplete => {
                self.monitor.publication_complete();
                Task::none()
            }
            Message::CaptureFirst(result) => {
                result.unwrap_or_else(|error| panic!("{error}"));
                Task::batch([
                    window::screenshot(self.source).map(Message::FirstSourceShot),
                    window::screenshot(self.reader).map(Message::FirstShot),
                ])
            }
            Message::FirstSourceShot(shot) => {
                check_shot(
                    &shot,
                    1.0,
                    [0, 0, 255, 255],
                    [255, 255, 0, 255],
                    "source-extent",
                );
                self.source_checked = true;
                Task::none()
            }
            Message::FirstShot(shot) => {
                assert!(self.opened.into_iter().all(|opened| opened));
                check_shot(
                    &shot,
                    1.5,
                    [0, 0, 255, 255],
                    [0, 255, 0, 255],
                    "first-visible",
                );
                self.reader_scale = 1.25;
                self.monitor.set_phase(Phase::FirstCaptured);
                let monitor = Arc::clone(&self.monitor);
                Task::future(on_thread(move || {
                    Message::CaptureRescaled(monitor.wait_for_reader_scale(1.25, false))
                }))
            }
            Message::CaptureRescaled(result) => {
                result.unwrap_or_else(|error| panic!("{error}"));
                window::screenshot(self.reader).map(Message::RescaledShot)
            }
            Message::RescaledShot(shot) => self.rescaled_shot(&shot),
            Message::CaptureFinal(result) => {
                result.unwrap_or_else(|error| panic!("{error}"));
                window::screenshot(self.reader).map(Message::FinalShot)
            }
            Message::FinalShot(shot) => self.final_shot(&shot),
            Message::ControlObserved(result) => {
                result.unwrap_or_else(|error| panic!("{error}"));
                assert!(
                    self.source_checked,
                    "source extent screenshot was not checked"
                );
                println!("PASS mode={} negative-control=true", self.mode.label());
                println!("TEARDOWN source={:?} reader={:?}", self.source, self.reader);
                Task::batch([window::close(self.reader), window::close(self.source)])
                    .chain(iced::exit())
            }
            Message::Watchdog => panic!("window publication probe exceeded its watchdog"),
        }
    }

    fn scale_factor(&self, id: window::Id) -> f32 {
        if id == self.reader {
            self.reader_scale
        } else {
            assert_eq!(id, self.source, "unknown window requested a scale");
            1.0
        }
    }

    fn subscription(&self) -> Subscription<Message> {
        let custom = Subscription::run(custom_subscription);
        match (&self.scope, self.wakes_enabled) {
            (Some(scope), true) => {
                Subscription::batch([custom, scope.wakes().map(|()| Message::ExplicitWake)])
            }
            _ => custom,
        }
    }

    fn view(&self, id: window::Id) -> Element<'_, Message, iced::Theme, Renderer> {
        let role = if id == self.source {
            Role::Source
        } else {
            assert_eq!(id, self.reader, "view requested for an unknown window");
            Role::Reader
        };
        let content: Element<'_, Message, iced::Theme, Renderer> = match role {
            Role::Source => layer(Element::new(DynamicBlock {
                red: Arc::clone(&self.red),
            }))
            .cache(self.source_cache.clone())
            .into(),
            Role::Reader => {
                let mut pane = frosted(self.source_cache.clone())
                    .mapping(Mapping::at_origin())
                    .filter(Filter::Brightness(1.0))
                    .width(SOURCE_SIZE.width)
                    .height(SOURCE_SIZE.height);
                let publisher = match &self.scope {
                    Some(scope) => scope.publisher(self.source),
                    None => Publisher::window(self.source),
                };
                assert_eq!(publisher.id(), self.source);
                pane = pane.publisher(publisher);
                pane.into()
            }
        };
        let placed = container(content)
            .padding(Padding {
                top: SOURCE_AT,
                right: 0.0,
                bottom: 0.0,
                left: SOURCE_AT,
            })
            .width(Length::Fill)
            .height(Length::Fill);
        let background = container(space())
            .width(Length::Fill)
            .height(Length::Fill)
            .style(|_| container::Style::default().background(Color::BLACK));
        let root: Element<'_, Message, iced::Theme, Renderer> = stack![
            background,
            placed,
            Element::new(FrameMarker {
                role,
                monitor: Arc::clone(&self.monitor),
            })
        ]
        .width(Length::Fill)
        .height(Length::Fill)
        .into();
        match &self.scope {
            Some(scope) => publishing(scope.publisher(id), root).into(),
            None => root,
        }
    }
}

fn custom_subscription() -> impl iced::futures::Stream<Item = Message> {
    iced::futures::stream::once(on_thread(|| {
        std::thread::sleep(Duration::from_millis(180));
        Message::CustomSubscription
    }))
}

async fn on_thread<T: Send + 'static>(run: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = iced::futures::channel::oneshot::channel();
    let _ = std::thread::Builder::new()
        .name("window-probe-wait".into())
        .spawn(move || {
            let _ = sender.send(run());
        })
        .expect("window probe wait thread");
    receiver.await.expect("window probe wait thread returns")
}

struct DynamicBlock {
    red: Arc<std::sync::atomic::AtomicBool>,
}

impl Widget<Message, iced::Theme, Renderer> for DynamicBlock {
    fn size(&self) -> Size<Length> {
        Size::new(
            Length::Fixed(SOURCE_SIZE.width),
            Length::Fixed(SOURCE_SIZE.height),
        )
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(SOURCE_SIZE)
    }

    fn draw(
        &self,
        _tree: &Tree,
        renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        let color = if self.red.load(std::sync::atomic::Ordering::Acquire) {
            Color::from_rgb8(255, 0, 0)
        } else {
            Color::from_rgb8(0, 0, 255)
        };
        renderer.fill_quad(
            renderer::Quad {
                bounds: layout.bounds(),
                ..renderer::Quad::default()
            },
            Background::Color(color),
        );
    }
}

struct FrameMarker {
    role: Role,
    monitor: Arc<Monitor>,
}

impl Widget<Message, iced::Theme, Renderer> for FrameMarker {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(16.0), Length::Fixed(16.0))
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        _limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(Size::new(16.0, 16.0))
    }

    fn update(
        &mut self,
        _tree: &mut Tree,
        event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        _shell: &mut Shell<'_, Message>,
        _viewport: &Rectangle,
    ) {
        if let Event::Window(window::Event::RedrawRequested(at)) = event {
            let scale = renderer
                .device_scale()
                .expect("luminate renderer has a device grid");
            self.monitor.record(self.role, *at, scale);
        }
    }

    fn draw(
        &self,
        _tree: &Tree,
        renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        let scale = renderer
            .device_scale()
            .expect("luminate renderer has a device grid");
        let color = match (self.role, scale.to_bits()) {
            (Role::Source, bits) if bits == 1.0_f32.to_bits() => Color::from_rgb8(255, 255, 0),
            (Role::Reader, bits) if bits == 1.5_f32.to_bits() => Color::from_rgb8(0, 255, 0),
            (Role::Reader, bits) if bits == 1.25_f32.to_bits() => Color::from_rgb8(255, 0, 255),
            _ => Color::from_rgb8(255, 255, 255),
        };
        renderer.fill_quad(
            renderer::Quad {
                bounds: layout.bounds(),
                ..renderer::Quad::default()
            },
            Background::Color(color),
        );
    }
}

fn check_shot(
    shot: &window::Screenshot,
    scale: f32,
    content: [u8; 4],
    marker: [u8; 4],
    label: &str,
) {
    assert_eq!(
        shot.scale_factor.to_bits(),
        scale.to_bits(),
        "{label}: viewport scale"
    );
    let at = |logical_x: f32, logical_y: f32| {
        let x = (logical_x * scale) as u32;
        let y = (logical_y * scale) as u32;
        assert!(
            x < shot.size.width && y < shot.size.height,
            "{label}: sample is in bounds"
        );
        let offset = ((y * shot.size.width + x) * 4) as usize;
        <[u8; 4]>::try_from(&shot.rgba[offset..offset + 4]).expect("one RGBA pixel")
    };
    let got_marker = at(8.0, 8.0);
    let got_content = at(80.0, 72.0);
    println!(
        "SCREENSHOT label={label} scale={} size={:?} marker={got_marker:?} content={got_content:?}",
        shot.scale_factor, shot.size
    );
    assert_eq!(got_marker, marker, "{label}: DeviceGrid marker");
    assert_eq!(got_content, content, "{label}: named-source content");
}

fn run(mode: Mode) -> iced::Result {
    match mode {
        Mode::Luminate => {
            iced_luminate::daemon(move || Probe::new(mode), Probe::update, Probe::view)
                .title(|state: &Probe, id| {
                    if id == state.source {
                        "source".to_owned()
                    } else {
                        "reader".to_owned()
                    }
                })
                .subscription(Probe::subscription)
                .scale_factor(Probe::scale_factor)
                .run()
        }
        Mode::Plain | Mode::Control => {
            iced::daemon(move || Probe::new(mode), Probe::update, Probe::view)
                .title(|state: &Probe, id| {
                    if id == state.source {
                        "source".to_owned()
                    } else {
                        "reader".to_owned()
                    }
                })
                .subscription(Probe::subscription)
                .scale_factor(Probe::scale_factor)
                .run()
        }
    }
}

fn main() -> iced::Result {
    env_logger::init();
    run(Mode::from_env())
}
