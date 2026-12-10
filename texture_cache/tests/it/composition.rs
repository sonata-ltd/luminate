//! Rendered integration and real-GPU tests for CSS Animations Level 2 / Web
//! Animations Level 1 composition (`CompositeOperation`,
//! `IterationCompositeOperation`, `AnimLayer`, `Anim::compose`, and
//! `TransformPose::compose`).
//!
//! Contracts checked:
//! - `Layer::transform` with `TransformPose::compose` mixing a `ScrollTimeline`
//!   percentage-translation layer (`CompositeOperation::Add`, resolved against
//!   `bounds.size()`) with a clock-driven hover transform layer
//!   (`CompositeOperation::Add` and `CompositeOperation::Accumulate` with
//!   `IterationCompositeOperation::Accumulate`) renders exact composed pixels
//!   on both `tiny-skia` and `wgpu` (`<= GPU_VS_REFERENCE`);
//! - Pointer hit-testing routes clicks to a button at its composed transformed
//!   position and misses the un-transformed and scroll-only positions;
//! - Composed transform, opacity, filter, and box-shadow stacks never
//!   re-record `own_cache` (`TextureCache::record_count() == 1`) across scroll
//!   updates and clock ticks, and settle cleanly to `RedrawRequest::Wait` once
//!   the clock finishes and scroll is stationary;
//! - Stacked `Layer::opacity`, `Layer::filter`, and `Layer::box_shadow` via
//!   `Anim::compose` mix `ScrollTimeline` and clock layers and transparently
//!   skip `Fill::None` layers after completion and `Motion::cancel`led layers
//!   immediately, with CPU and real-GPU (`wgpu`) parity.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{button, container, space};
use iced::{Color, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::shadow::{BoxShadow, BoxShadowList};
use iced_animate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline, TimelineOptions};
use iced_animate::transform::{Offset, TransformList, TransformPose};
use iced_animate::{
    Anim, AnimLayer, AnimationOptions, CompositeOperation, Curve, Fill,
    IterationCompositeOperation, Keyframes, Motion, Repeat, TimingFunction, key,
};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::{Renderer, TextureCache, layer};
use luminate_testkit::space::Space;
use luminate_testkit::tolerance::{EXACT, GPU_VS_REFERENCE, assert_close, pixel};

type El<'a> = iced_texture_cache::Element<'a, Message>;

const FRAME: Duration = Duration::from_millis(16);
const MAX_SETTLE_FRAMES: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Message {
    Clicked,
}

/// Persistent headless window driving one `UserInterface` across frames on a
/// deterministic synthetic clock, exposing every frame's `RedrawRequest` and
/// published messages.
struct Window {
    renderer: Renderer,
    ui: Option<UserInterface<'static, Message, iced::Theme, Renderer>>,
    size: Size,
    bg: Color,
    now: Instant,
    messages: Vec<Message>,
}

impl Window {
    fn new(renderer: Renderer, size: Size, bg: Color, now: Instant, root: El<'static>) -> Self {
        let mut window = Self {
            renderer,
            ui: None,
            size,
            bg,
            now,
            messages: Vec::new(),
        };
        window.ui = Some(UserInterface::build(
            root,
            size,
            user_interface::Cache::default(),
            &mut window.renderer,
        ));
        window
    }

    fn space(&self) -> Space {
        Space::of(&self.renderer)
    }

    /// Runs one `RedrawRequested` frame (plus optional extra events) against
    /// the persistent `UserInterface`, returning `(rgba8, redraw_request)`.
    fn step(&mut self, cursor: mouse::Cursor, extra: &[Event]) -> (Vec<u8>, window::RedrawRequest) {
        self.now += FRAME;
        let ui = self.ui.as_mut().expect("window UI built");
        let mut events = Vec::with_capacity(1 + extra.len());
        events.push(Event::Window(window::Event::RedrawRequested(self.now)));
        events.extend_from_slice(extra);

        let mut passes = 0;
        let state = loop {
            let (state, _) = ui.update(
                &events,
                cursor,
                &mut self.renderer,
                &mut clipboard::Null,
                &mut self.messages,
            );
            passes += 1;
            if !state.has_layout_changed() || passes == 3 {
                break state;
            }
            events.truncate(1);
        };
        let request = match state {
            user_interface::State::Updated { redraw_request, .. } => redraw_request,
            user_interface::State::Outdated => window::RedrawRequest::NextFrame,
        };
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            cursor,
        );
        let physical = Size::new(
            self.size.width.round() as u32,
            self.size.height.round() as u32,
        );
        let shot = self.renderer.screenshot(physical, 1.0, self.bg);
        (shot, request)
    }

    fn frame(&mut self) -> (Vec<u8>, window::RedrawRequest) {
        self.step(mouse::Cursor::Unavailable, &[])
    }

    /// Advances frames until `RedrawRequest::Wait`, then verifies one extra
    /// stationary frame also returns `Wait` with identical pixels.
    fn settle(&mut self, context: &str) -> Vec<u8> {
        let mut last = Vec::new();
        let mut settled = false;
        for _ in 0..MAX_SETTLE_FRAMES {
            let (shot, req) = self.frame();
            last = shot;
            if matches!(req, window::RedrawRequest::Wait) {
                settled = true;
                break;
            }
        }
        assert!(
            settled,
            "{context}: window did not settle to RedrawRequest::Wait within {MAX_SETTLE_FRAMES} frames"
        );
        let (again, req) = self.frame();
        assert!(
            matches!(req, window::RedrawRequest::Wait),
            "{context}: stationary frame requested {req:?} instead of Wait"
        );
        assert_close(
            &again,
            &last,
            EXACT,
            &format!("{context}: stationary redraw drifted"),
        );
        last
    }

    /// Moves the pointer to `pos`, clicks the left button, and returns any
    /// messages published during the click.
    fn click(&mut self, pos: Point) -> Vec<Message> {
        self.messages.clear();
        let cursor = mouse::Cursor::Available(pos);
        let _ = self.step(
            cursor,
            &[Event::Mouse(mouse::Event::CursorMoved { position: pos })],
        );
        let _ = self.step(
            cursor,
            &[Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Left,
            ))],
        );
        let _ = self.step(
            cursor,
            &[Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left,
            ))],
        );
        std::mem::take(&mut self.messages)
    }
}

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

fn solid_button(colour: Color, width: f32, height: f32) -> El<'static> {
    button(space())
        .width(width)
        .height(height)
        .padding(0)
        .style(move |_, _| button::Style {
            background: Some(colour.into()),
            ..button::Style::default()
        })
        .on_press(Message::Clicked)
        .into()
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    container(content)
        .padding(Padding {
            top: y,
            right: 0.0,
            bottom: 0.0,
            left: x,
        })
        .into()
}

fn rgb_u8(color: Color) -> [u8; 3] {
    [
        (f64::from(color.r) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(color.g) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(color.b) * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

fn expected_over(space: Space, fg: Color, alpha: f64, bg: Color) -> [u8; 4] {
    let fg = rgb_u8(fg);
    let bg = rgb_u8(bg);
    [
        space.over(fg[0], alpha, bg[0]).round().clamp(0.0, 255.0) as u8,
        space.over(fg[1], alpha, bg[1]).round().clamp(0.0, 255.0) as u8,
        space.over(fg[2], alpha, bg[2]).round().clamp(0.0, 255.0) as u8,
        255,
    ]
}

fn assert_pixel_close(got: [u8; 4], want: [u8; 4], levels: u8, context: &str) {
    for c in 0..4 {
        assert!(
            got[c].abs_diff(want[c]) <= levels,
            "{context}: channel {c} got {got:?}, want {want:?} (tol <= {levels})"
        );
    }
}

/// Renders an exact `f64` reference image for a single axis-aligned opaque box
/// over opaque `bg` at `alpha` in `space`.
fn reference_box_rgba(
    size: Size<u32>,
    rect: Rectangle,
    fg: Color,
    alpha: f64,
    bg: Color,
    space: Space,
) -> Vec<u8> {
    let bg_px = [rgb_u8(bg)[0], rgb_u8(bg)[1], rgb_u8(bg)[2], 255];
    let fg_px = expected_over(space, fg, alpha, bg);
    let mut out = Vec::with_capacity((size.width * size.height * 4) as usize);
    for y in 0..size.height {
        for x in 0..size.width {
            let cx = x as f32 + 0.5;
            let cy = y as f32 + 0.5;
            let inside = cx >= rect.x
                && cx < rect.x + rect.width
                && cy >= rect.y
                && cy < rect.y + rect.height;
            out.extend_from_slice(if inside { &fg_px } else { &bg_px });
        }
    }
    out
}

/// Tests `Layer::transform` with `TransformPose::compose`:
/// 1. `ScrollTimeline` `%` translation (`Add`) + clock hover translation
///    (`Add`), checking exact rendered pixels, zero `own_cache` re-records,
///    clean settle to `RedrawRequest::Wait`, and pointer hit-testing at the
///    composed position vs misses at the un-transformed and scroll-only
///    positions;
/// 2. `ScrollTimeline` (`Accumulate` with `%` translate + 1-based scale) +
///    clock (`Accumulate` + `IterationCompositeOperation::Accumulate`),
///    checking exact composed pixels, zero `own_cache` re-records, and clean
///    settle to `RedrawRequest::Wait`.
fn assert_transform_pose_compose(make_renderer: fn() -> Renderer, label: &str) {
    assert_transform_pose_add_and_hit_testing(make_renderer, label);
    assert_transform_pose_accumulate_with_iterations(make_renderer, label);
}

fn assert_transform_pose_add_and_hit_testing(make_renderer: fn() -> Renderer, label: &str) {
    let size = Size::new(160.0, 100.0);
    let bg = Color::WHITE;
    let red = Color::from_rgb8(220, 40, 60);
    let start_now = Instant::now();

    let motion = Motion::new();
    iced_animate::testing::declare_at(&motion, Some(start_now));

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));

    // Base: translate_x(10) on a 40×20 button placed at (20, 40).
    let base = TransformList::new().translate_x(10.0);
    // Layer 1 (ScrollTimeline, Add): translate(0% -> 100%, 0), where 100% of
    // the 40 px width resolves to +40 px against `bounds.size()`.
    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(
            TransformList::new().translate(Offset::with_fraction(0.0), 0.0),
            TransformList::new().translate(Offset::with_fraction(1.0), 0.0),
        ),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Add),
    );
    // Layer 2 (Clock hover, Add): translate(0, 0) -> translate(20, 10) over 80 ms.
    let hover_curve =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(80)).fill(Fill::Both);
    let hover_layer = AnimLayer::clock(
        &motion,
        key!(),
        &hover_curve,
        Keyframes::between(
            TransformList::new().translate(0.0, 0.0),
            TransformList::new().translate(20.0, 10.0),
        ),
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );

    let pose = TransformPose::compose(base, [scroll_layer, hover_layer]);
    let own_cache = TextureCache::new();
    let card = layer(solid_button(red, 40.0, 20.0))
        .cache(own_cache.clone())
        .transform(pose);
    let root: El<'static> = motion.host(at(card, 20.0, 40.0)).into();

    let mut win = Window::new(make_renderer(), size, bg, start_now, root);
    let space = win.space();

    // Frame 1 (t = 16 ms = 20% of 80 ms): clock is mid-flight, so window asks
    // for NextFrame and own_cache is recorded once.
    let (_, req1) = win.frame();
    assert!(
        matches!(req1, window::RedrawRequest::NextFrame),
        "{label} add frame 1 should still be animating"
    );
    assert_eq!(own_cache.record_count(), 1, "{label} recorded once");

    // Settle clock at scroll = 0%, 50%, 100%:
    // - 0%:   shift = (10 +  0 + 20, 10) = (30, 10) => [50..90, 50..70]
    // - 50%:  shift = (10 + 20 + 20, 10) = (50, 10) => [70..110, 50..70]
    // - 100%: shift = (10 + 40 + 20, 10) = (70, 10) => [90..130, 50..70]
    for (offset, want_x, pct) in [
        (0.0_f32, 50.0_f32, "0%"),
        (100.0, 70.0, "50%"),
        (200.0, 90.0, "100%"),
    ] {
        scroll.update(ScrollMetrics::vertical(offset, 300.0, 100.0));
        let shot = win.settle(&format!("{label} add scroll={pct}"));
        assert_eq!(
            own_cache.record_count(),
            1,
            "{label} scroll {pct} must not re-record own_cache"
        );
        let want = reference_box_rgba(
            Size::new(160, 100),
            Rectangle::new(Point::new(want_x, 50.0), Size::new(40.0, 20.0)),
            red,
            1.0,
            bg,
            space,
        );
        assert_close(
            &shot,
            &want,
            GPU_VS_REFERENCE,
            &format!("{label} add scroll={pct}"),
        );
    }

    // Hit-testing: un-transformed position (40, 50) and scroll-only position
    // (80, 50) must miss; composed position (110, 60) must hit.
    assert!(
        win.click(Point::new(40.0, 50.0)).is_empty(),
        "{label} click at un-transformed position must miss"
    );
    assert!(
        win.click(Point::new(80.0, 50.0)).is_empty(),
        "{label} click at scroll-only position must miss"
    );
    assert_eq!(
        win.click(Point::new(110.0, 60.0)),
        vec![Message::Clicked],
        "{label} click at composed position must hit button"
    );
}

fn assert_transform_pose_accumulate_with_iterations(make_renderer: fn() -> Renderer, label: &str) {
    let size = Size::new(160.0, 100.0);
    let bg = Color::WHITE;
    let blue = Color::from_rgb8(40, 100, 220);
    let start_now = Instant::now();

    let motion = Motion::new();
    iced_animate::testing::declare_at(&motion, Some(start_now));

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0)); // 100%

    // Base: translate(10, 0) scale(1.0, 1.0) on a 40×20 box at (20, 40).
    let base = TransformList::new().translate(10.0, 0.0).scale(1.0, 1.0);

    // Layer 1 (ScrollTimeline, Accumulate): at 100%, translate(50%, 0) = 20 px
    // and scale(1.5, 1.0) accumulate onto base => translate(30, 0) scale(1.5, 1.0).
    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(
            TransformList::new()
                .translate(Offset::with_fraction(0.0), 0.0)
                .scale(1.0, 1.0),
            TransformList::new()
                .translate(Offset::with_fraction(0.5), 0.0)
                .scale(1.5, 1.0),
        ),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Accumulate),
    );

    // Layer 2 (Clock, Accumulate + IterationCompositeOperation::Accumulate,
    // 2 iterations of 48 ms): each iteration adds translate(10, 0) and 1-based
    // scale(+0.25, +0.0). After 2 iterations: translate(20, 0) scale(1.5, 1.0).
    // Accumulated onto Layer 1 => translate(50, 0) scale(2.0, 1.0).
    // Box centre (40, 50), half-size (20, 10) scaled 2× in X -> half-size (40, 10),
    // shifted +50 in X -> centre (90, 50) -> exact rectangle [50..130, 40..60].
    let pulse_curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(48))
        .repeat(Repeat::times(2))
        .fill(Fill::Both);
    let clock_layer = AnimLayer::clock(
        &motion,
        key!(),
        &pulse_curve,
        Keyframes::between(
            TransformList::new().translate(0.0, 0.0).scale(1.0, 1.0),
            TransformList::new().translate(10.0, 0.0).scale(1.25, 1.0),
        ),
        AnimationOptions::new()
            .with_composite(CompositeOperation::Accumulate)
            .with_iteration_composite(IterationCompositeOperation::Accumulate),
    );

    let pose = TransformPose::compose(base, [scroll_layer, clock_layer]);
    let own_cache = TextureCache::new();
    let card = layer(solid(blue, 40.0, 20.0))
        .cache(own_cache.clone())
        .transform(pose);
    let root: El<'static> = motion.host(at(card, 20.0, 40.0)).into();

    let mut win = Window::new(make_renderer(), size, bg, start_now, root);
    let space = win.space();

    let shot = win.settle(&format!("{label} accumulate settled"));
    assert_eq!(
        own_cache.record_count(),
        1,
        "{label} accumulate ticks must never re-record own_cache"
    );

    // Compare against a fresh window rendered directly with the exact analytic
    // composed transform `translate(50, 0) scale(2.0, 1.0)` (matching every
    // pixel including the 2×-scaled anti-aliased edges), and spot-check both
    // ends of `[50..130, 40..60]` against the expected colours.
    let expected_transform = TransformList::new().translate(50.0, 0.0).scale(2.0, 1.0);
    let fresh_root = at(
        layer(solid(blue, 40.0, 20.0)).transform(expected_transform),
        20.0,
        40.0,
    );
    let mut fresh = Window::new(make_renderer(), size, bg, start_now, fresh_root);
    let want = fresh.settle(&format!("{label} accumulate fresh reference"));
    assert_close(
        &shot,
        &want,
        EXACT,
        &format!("{label} accumulate 2-iteration scroll+clock matches exact analytic transform"),
    );

    let want_blue = expected_over(space, blue, 1.0, bg);
    let want_white = [255, 255, 255, 255];
    assert_pixel_close(
        pixel(&shot, 160, 53, 50),
        want_blue,
        GPU_VS_REFERENCE.levels,
        &format!("{label} accumulate left interior blue"),
    );
    assert_pixel_close(
        pixel(&shot, 160, 127, 50),
        want_blue,
        GPU_VS_REFERENCE.levels,
        &format!("{label} accumulate right interior blue"),
    );
    assert_pixel_close(
        pixel(&shot, 160, 47, 50),
        want_white,
        GPU_VS_REFERENCE.levels,
        &format!("{label} accumulate outside left white"),
    );
    assert_pixel_close(
        pixel(&shot, 160, 133, 50),
        want_white,
        GPU_VS_REFERENCE.levels,
        &format!("{label} accumulate outside right white"),
    );
}

/// Tests stacked `Layer::opacity`, `Layer::filter`, and `Layer::box_shadow`
/// via `Anim::compose`, mixing `ScrollTimeline` and clock layers including
/// `Fill::None` transparent skip and `Motion::cancel` transparent skip.
fn assert_stacked_opacity_filter_shadow_compose(make_renderer: fn() -> Renderer, label: &str) {
    assert_stacked_opacity_fill_none_and_cancel(make_renderer, label);
    assert_stacked_filter_accumulate_and_cancel(make_renderer, label);
    assert_stacked_box_shadow_add_and_fill_none(make_renderer, label);
}

fn assert_stacked_opacity_fill_none_and_cancel(make_renderer: fn() -> Renderer, label: &str) {
    let size = Size::new(100.0, 80.0);
    let bg = Color::WHITE;
    let red = Color::from_rgb8(220, 40, 60);
    let start_now = Instant::now();

    let motion = Motion::new();
    iced_animate::testing::declare_at(&motion, Some(start_now));

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(100.0, 300.0, 100.0)); // 50% -> +0.2

    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(0.0_f32, 0.4),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Add),
    );

    // Fill::None layer (+0.4 for 64 ms = 4 frames, then transparently skipped).
    let fill_none_key = key!();
    let fill_none_curve =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(64)).fill(Fill::None);
    let fill_none_layer = AnimLayer::clock(
        &motion,
        fill_none_key,
        &fill_none_curve,
        Keyframes::between(0.4_f32, 0.4),
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );

    // Fill::Both layer (+0.2 for 160 ms, then cancelled mid-flight to verify
    // Cancel skips the layer even under Fill::Both).
    let cancel_key = key!();
    let cancel_curve =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(160)).fill(Fill::Both);
    let cancel_layer = AnimLayer::clock(
        &motion,
        cancel_key,
        &cancel_curve,
        Keyframes::between(0.2_f32, 0.2),
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );

    let opacity = Anim::compose(0.2_f32, [scroll_layer, fill_none_layer, cancel_layer]);
    let own_cache = TextureCache::new();
    let box_layer = layer(solid(red, 40.0, 40.0))
        .cache(own_cache.clone())
        .opacity(opacity);
    let root: El<'static> = motion.host(at(box_layer, 30.0, 20.0)).into();

    let mut win = Window::new(make_renderer(), size, bg, start_now, root);
    let space = win.space();

    // Frame 1 (t = 16 ms): base (0.2) + scroll (0.2) + fill_none (0.4) + cancel (0.2) = 1.0.
    let (shot1, req1) = win.frame();
    assert!(matches!(req1, window::RedrawRequest::NextFrame));
    assert_pixel_close(
        pixel(&shot1, 100, 50, 40),
        expected_over(space, red, 1.0, bg),
        GPU_VS_REFERENCE.levels,
        &format!("{label} opacity all layers active (1.0)"),
    );

    // Advance past 64 ms (frames 2..=5 -> t = 80 ms): fill_none layer has
    // finished and is transparently skipped; cancel layer is still active.
    // Total = base (0.2) + scroll (0.2) + cancel (0.2) = 0.6.
    let mut shot_after_fill_none = Vec::new();
    for _ in 0..4 {
        let (shot, _) = win.frame();
        shot_after_fill_none = shot;
    }
    assert_pixel_close(
        pixel(&shot_after_fill_none, 100, 50, 40),
        expected_over(space, red, 0.6, bg),
        GPU_VS_REFERENCE.levels,
        &format!("{label} opacity after Fill::None skip (0.6)"),
    );

    // Cancel the Fill::Both layer -> transparently skipped immediately.
    // Total = base (0.2) + scroll (0.2) = 0.4, and settles to Wait.
    motion.cancel(cancel_key);
    let shot_cancelled = win.settle(&format!("{label} opacity after Cancel skip"));
    assert_pixel_close(
        pixel(&shot_cancelled, 100, 50, 40),
        expected_over(space, red, 0.4, bg),
        GPU_VS_REFERENCE.levels,
        &format!("{label} opacity after Cancel skip (0.4)"),
    );
    assert_eq!(
        own_cache.record_count(),
        1,
        "{label} opacity stack must never re-record own_cache"
    );
}

fn assert_stacked_filter_accumulate_and_cancel(make_renderer: fn() -> Renderer, label: &str) {
    let size = Size::new(100.0, 80.0);
    let bg = Color::WHITE;
    let pure_red = Color::from_rgb8(255, 0, 0);
    let start_now = Instant::now();

    let motion = Motion::new();
    iced_animate::testing::declare_at(&motion, Some(start_now));

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0)); // 100% -> invert(0.5)

    // Base invert(0.25) + scroll Accumulate invert(0.5) = invert(0.75).
    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(
            FilterList::new([Filter::Invert(0.0)]),
            FilterList::new([Filter::Invert(0.5)]),
        ),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Accumulate),
    );

    // Clock Accumulate invert(0.25) over 120 ms with Fill::Both:
    // while active => invert(0.25 + 0.5 + 0.25 = 1.0) -> red becomes cyan (0, 255, 255).
    // Cancelling mid-flight skips the layer immediately even under Fill::Both.
    let clock_key = key!();
    let clock_curve =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(120)).fill(Fill::Both);
    let clock_layer = AnimLayer::clock(
        &motion,
        clock_key,
        &clock_curve,
        Keyframes::between(
            FilterList::new([Filter::Invert(0.25)]),
            FilterList::new([Filter::Invert(0.25)]),
        ),
        AnimationOptions::new().with_composite(CompositeOperation::Accumulate),
    );

    let filter = Anim::compose(
        FilterList::new([Filter::Invert(0.25)]),
        [scroll_layer, clock_layer],
    );
    let own_cache = TextureCache::new();
    let box_layer = layer(solid(pure_red, 40.0, 40.0))
        .cache(own_cache.clone())
        .filter(filter);
    let root: El<'static> = motion.host(at(box_layer, 30.0, 20.0)).into();

    let mut win = Window::new(make_renderer(), size, bg, start_now, root);

    // Frame 1 (active): invert(1.0) on pure red => cyan [0, 255, 255, 255].
    let (shot_full, req1) = win.frame();
    assert!(matches!(req1, window::RedrawRequest::NextFrame));
    assert_pixel_close(
        pixel(&shot_full, 100, 50, 40),
        [0, 255, 255, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} filter invert(1.0) red -> cyan"),
    );

    // Cancel the running clock layer -> transparently skipped even under
    // Fill::Both -> invert(0.75) on pure red => [64, 191, 191, 255] in
    // encoded-sRGB filter working space.
    assert!(
        motion.cancel(clock_key),
        "{label} running filter clock track should cancel"
    );
    let shot_cancelled = win.settle(&format!("{label} filter after cancel"));
    assert_pixel_close(
        pixel(&shot_cancelled, 100, 50, 40),
        [64, 191, 191, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} filter after cancel invert(0.75)"),
    );
    assert_eq!(
        own_cache.record_count(),
        1,
        "{label} filter stack must never re-record own_cache"
    );
}

fn assert_stacked_box_shadow_add_and_fill_none(make_renderer: fn() -> Renderer, label: &str) {
    let size = Size::new(140.0, 100.0);
    let bg = Color::WHITE;
    let red = Color::from_rgb8(255, 0, 0);
    let blue = Color::from_rgb8(0, 0, 255);
    let green = Color::from_rgb8(0, 180, 0);
    let start_now = Instant::now();

    let motion = Motion::new();
    iced_animate::testing::declare_at(&motion, Some(start_now));

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0)); // 100%

    // Layer 1 (ScrollTimeline, Add): blue shadow shifted +20 px right.
    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(
            BoxShadowList::from(BoxShadow::new(Vector::ZERO, Color::TRANSPARENT)),
            BoxShadowList::from(BoxShadow::new(Vector::new(20.0, 0.0), blue)),
        ),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Add),
    );

    // Layer 2 (Clock, Add, Fill::None): green shadow shifted -20 px left for
    // 64 ms, then transparently skipped.
    let clock_curve =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(64)).fill(Fill::None);
    let green_shadow = BoxShadowList::from(BoxShadow::new(Vector::new(-20.0, 0.0), green));
    let clock_layer = AnimLayer::clock(
        &motion,
        key!(),
        &clock_curve,
        Keyframes::between(green_shadow.clone(), green_shadow),
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );

    let shadows = Anim::compose(BoxShadowList::none(), [scroll_layer, clock_layer]);
    let own_cache = TextureCache::new();
    let box_layer = layer(solid(red, 40.0, 40.0))
        .cache(own_cache.clone())
        .box_shadow(shadows);
    let root: El<'static> = motion.host(at(box_layer, 50.0, 30.0)).into();

    let mut win = Window::new(make_renderer(), size, bg, start_now, root);

    // Frame 1 (t = 16 ms): both blue (right, x=90..110) and green (left, x=30..50)
    // shadows are visible simultaneously.
    let (shot_active, req1) = win.frame();
    assert!(matches!(req1, window::RedrawRequest::NextFrame));
    assert_pixel_close(
        pixel(&shot_active, 140, 100, 50),
        [0, 0, 255, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} box_shadow active right blue"),
    );
    assert_pixel_close(
        pixel(&shot_active, 140, 40, 50),
        [0, 180, 0, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} box_shadow active left green"),
    );

    // After clock settles (Fill::None -> Layer 2 skipped): blue shadow remains,
    // left side returns to white.
    let shot_settled = win.settle(&format!("{label} box_shadow after Fill::None"));
    assert_pixel_close(
        pixel(&shot_settled, 140, 100, 50),
        [0, 0, 255, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} box_shadow settled right blue persists"),
    );
    assert_pixel_close(
        pixel(&shot_settled, 140, 40, 50),
        [255, 255, 255, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} box_shadow settled left green cleared"),
    );
    assert_eq!(
        own_cache.record_count(),
        1,
        "{label} box_shadow stack must never re-record own_cache"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn transform_pose_compose_scroll_and_clock_with_hit_testing() {
    assert_transform_pose_compose(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn stacked_opacity_filter_and_box_shadow_compose() {
    assert_stacked_opacity_filter_shadow_compose(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn wgpu_transform_pose_and_anim_compose_parity() {
        let make = luminate_testkit::gpu::wgpu_default;
        assert_transform_pose_compose(make, "wgpu");
        assert_stacked_opacity_filter_shadow_compose(make, "wgpu");
    }
}
