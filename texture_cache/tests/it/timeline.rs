//! Rendered integration and real-GPU tests for CSS Scroll-Driven Animations
//! (`ScrollTimeline`, `ViewTimeline`, `TimelineRegistry`, `AnimationRange`,
//! `ViewInset`, `TransformPose::from_timeline`, and `Anim::driven_version`).
//!
//! Contracts checked:
//! - Scroll-driven `Layer` properties (`opacity`, `transform` via
//!   `TransformPose::from_timeline` with percentage translation + rotation,
//!   `filter`, `backdrop_filter`, `clip_path`, `box_shadow`) update rendered
//!   pixels as scroll offset advances without `Motion::tick` or view rebuild,
//!   and settle to 100% idle (`RedrawRequest::Wait`) when stationary — in both
//!   default cached mode and `live_at_rest(true)` + `supersample_in_motion(true)`;
//! - Forward-referenced named timelines on `TimelineRegistry` render exact
//!   `base` before registration, activate immediately on `update_scroll`,
//!   return to `base` when `scroll_range <= 0`, `deactivate`, or `remove`, and
//!   reactivate automatically on re-registration;
//! - `ViewTimeline` attached to a named scroller (`TimelineRegistry::attach_view`)
//!   with `ViewInset` drives rendered pixels across all six CSS named ranges
//!   (`Cover`, `Contain`, `Entry`, `Exit`, `EntryCrossing`, `ExitCrossing`) for
//!   both `S <= V` and `S > V`;
//! - Paint-tier timeline widgets (`GradientLayer`, `DecorationLayer`, `Shape`,
//!   and `Frosted`) inside a cached `Layer` (`auto_invalidate(true)`) re-record
//!   cleanly on scroll and return to `RedrawRequest::Wait` at rest;
//! - Member `Layer`s driving `backdrop_filter` and `perspective` from a
//!   `ScrollTimeline` inside an outer `Layer` invalidate the parent surface and
//!   update rendered pixels;
//! - Real-GPU (`wgpu`) render parity (`timeline::gpu::*`) against an
//!   independent `f64` CPU reference within
//!   [`luminate_testkit::tolerance::GPU_VS_REFERENCE`] (`<= 2/255`).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::time::Duration;

#[cfg(feature = "tiny-skia")]
use iced::Vector;
use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{container, row, space};
use iced::{Color, Degrees, Event, Padding, Point, Rectangle, Size, mouse, window};
#[cfg(feature = "tiny-skia")]
use iced_animate::Fill;
use iced_animate::compositing::{ClipPath, Inset};
#[cfg(feature = "tiny-skia")]
use iced_animate::decoration::DecorationLine;
#[cfg(feature = "tiny-skia")]
use iced_animate::filter::{Filter, FilterList};
#[cfg(feature = "tiny-skia")]
use iced_animate::gradient::{Gradient, GradientMix, Side};
#[cfg(feature = "tiny-skia")]
use iced_animate::shadow::{BoxShadow, BoxShadowList};
#[cfg(feature = "tiny-skia")]
use iced_animate::timeline::TimelineOptions;
use iced_animate::timeline::{
    AnimationRange, ScrollAxis, ScrollMetrics, ScrollTimeline, TimelineRegistry, ViewInset,
    ViewRangeName,
};
#[cfg(feature = "tiny-skia")]
use iced_animate::transform::scene::TransformStyle;
use iced_animate::transform::{Offset, TransformList, TransformPose};
use iced_animate::values::LengthPercentage;
#[cfg(feature = "tiny-skia")]
use iced_animate::widget::shape;
use iced_animate::{Anim, Keyframes};
use iced_test::runtime::user_interface::{self, UserInterface};
#[cfg(feature = "tiny-skia")]
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::{Renderer, layer};
#[cfg(feature = "tiny-skia")]
use iced_texture_cache::{TextureCache, decoration, frosted, gradient, stack};
use luminate_testkit::space::Space;
use luminate_testkit::tolerance::{EXACT, GPU_VS_REFERENCE, assert_close, pixel};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const FRAME: Duration = Duration::from_millis(16);
const MAX_SETTLE_FRAMES: usize = 8;

/// Persistent headless window that keeps one `UserInterface` alive across
/// frames — proving timeline updates require neither `Motion::tick` nor a view
/// rebuild, while exposing every frame's `RedrawRequest`.
struct Window {
    renderer: Renderer,
    ui: Option<UserInterface<'static, (), iced::Theme, Renderer>>,
    size: Size,
    bg: Color,
    now: Instant,
    messages: Vec<()>,
}

impl Window {
    fn new(renderer: Renderer, size: Size, bg: Color, root: El<'static>) -> Self {
        let mut window = Self {
            renderer,
            ui: None,
            size,
            bg,
            now: Instant::now(),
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

    /// Runs one `RedrawRequested` frame against the existing `UserInterface`
    /// (no view rebuild) and returns `(rgba8, redraw_request)`.
    fn frame(&mut self) -> (Vec<u8>, window::RedrawRequest) {
        self.now += FRAME;
        let ui = self.ui.as_mut().expect("window UI built");
        let events = [Event::Window(window::Event::RedrawRequested(self.now))];
        let mut passes = 0;
        let state = loop {
            let (state, _) = ui.update(
                &events,
                mouse::Cursor::Unavailable,
                &mut self.renderer,
                &mut clipboard::Null,
                &mut self.messages,
            );
            passes += 1;
            if !state.has_layout_changed() || passes == 3 {
                break state;
            }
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
            mouse::Cursor::Unavailable,
        );
        let physical = Size::new(
            self.size.width.round() as u32,
            self.size.height.round() as u32,
        );
        let shot = self.renderer.screenshot(physical, 1.0, self.bg);
        (shot, request)
    }

    /// Draws frames until the UI reports `RedrawRequest::Wait`, then confirms
    /// one extra stationary frame also returns `Wait` with identical pixels.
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
}

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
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

/// Core scroll-driven `Layer` opacity + `TransformPose::from_timeline` (%
/// translate + rotate, both matching and mismatched transform lists) checks,
/// parameterised by renderer factory and `live_at_rest` /
/// `supersample_in_motion` flags so both CPU and real GPU run the exact same
/// contract.
fn assert_scroll_layer_opacity_and_transform(
    make_renderer: fn() -> Renderer,
    live_and_supersample: bool,
    label: &str,
) {
    assert_scroll_layer_opacity(make_renderer, live_and_supersample, label);
    assert_scroll_layer_matching_transform(make_renderer, live_and_supersample, label);
    assert_scroll_layer_mismatched_transform(make_renderer, live_and_supersample, label);
}

fn assert_scroll_layer_opacity(
    make_renderer: fn() -> Renderer,
    live_and_supersample: bool,
    label: &str,
) {
    let size = Size::new(140.0, 100.0);
    let bg = Color::WHITE;
    let red = Color::from_rgb8(220, 40, 60);

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let opacity = Anim::from_timeline(&scroll, Keyframes::between(0.0_f32, 1.0));
    let box_layer = layer(solid(red, 40.0, 40.0))
        .opacity(opacity)
        .live_at_rest(live_and_supersample)
        .supersample_in_motion(live_and_supersample);
    let mut win = Window::new(make_renderer(), size, bg, at(box_layer, 20.0, 20.0));
    let space = win.space();

    for (offset, want_alpha) in [(0.0_f32, 0.0_f64), (100.0, 0.5), (200.0, 1.0)] {
        scroll.update(ScrollMetrics::vertical(offset, 300.0, 100.0));
        let shot = win.settle(&format!(
            "{label} opacity offset={offset} live={live_and_supersample}"
        ));
        let ref_img = reference_box_rgba(
            Size::new(140, 100),
            Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0)),
            red,
            want_alpha,
            bg,
            space,
        );
        assert_close(
            &shot,
            &ref_img,
            GPU_VS_REFERENCE,
            &format!("{label} opacity offset={offset} live={live_and_supersample}"),
        );
    }
}

/// 40×20 box at `(20, 40)`; `translate(0%, 0) rotate(0°)` ->
/// `translate(100%, 0) rotate(90°)`.
/// At `0%`: `[20..60, 40..60]`. At `100%`: `100%` resolves to 40 px -> centre
/// `(80, 50)`, rotated 90° -> `[70..90, 30..70]`.
fn assert_scroll_layer_matching_transform(
    make_renderer: fn() -> Renderer,
    live_and_supersample: bool,
    label: &str,
) {
    let size = Size::new(140.0, 100.0);
    let bg = Color::WHITE;
    let red = Color::from_rgb8(220, 40, 60);

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let pose = TransformPose::from_timeline(
        &scroll,
        Keyframes::between(
            TransformList::new()
                .translate(Offset::with_fraction(0.0), 0.0)
                .rotate(Degrees(0.0)),
            TransformList::new()
                .translate(Offset::with_fraction(1.0), 0.0)
                .rotate(Degrees(90.0)),
        ),
    );
    let box_layer = layer(solid(red, 40.0, 20.0))
        .transform(pose)
        .live_at_rest(live_and_supersample)
        .supersample_in_motion(live_and_supersample);
    let mut win = Window::new(make_renderer(), size, bg, at(box_layer, 20.0, 40.0));
    let space = win.space();

    let shot0 = win.settle(&format!("{label} transform 0% live={live_and_supersample}"));
    let ref0 = reference_box_rgba(
        Size::new(140, 100),
        Rectangle::new(Point::new(20.0, 40.0), Size::new(40.0, 20.0)),
        red,
        1.0,
        bg,
        space,
    );
    assert_close(
        &shot0,
        &ref0,
        GPU_VS_REFERENCE,
        &format!("{label} transform 0% live={live_and_supersample}"),
    );

    scroll.update(ScrollMetrics::vertical(100.0, 300.0, 100.0));
    let shot50 = win.settle(&format!(
        "{label} transform 50% live={live_and_supersample}"
    ));
    assert_pixel_close(
        pixel(&shot50, 140, 60, 50),
        expected_over(space, red, 1.0, bg),
        GPU_VS_REFERENCE.levels,
        &format!("{label} transform 50% centre"),
    );
    assert_pixel_close(
        pixel(&shot50, 140, 25, 50),
        [255, 255, 255, 255],
        GPU_VS_REFERENCE.levels,
        &format!("{label} transform 50% old left edge cleared"),
    );

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!(
        "{label} transform 100% live={live_and_supersample}"
    ));
    let ref100 = reference_box_rgba(
        Size::new(140, 100),
        Rectangle::new(Point::new(70.0, 30.0), Size::new(20.0, 40.0)),
        red,
        1.0,
        bg,
        space,
    );
    assert_close(
        &shot100,
        &ref100,
        GPU_VS_REFERENCE,
        &format!("{label} transform 100% live={live_and_supersample}"),
    );
}

/// Mismatched transform lists with percentage translation:
/// `translate(100%, 0)` -> `rotate(90°)` requires matrix decomposition against
/// the widget's real 40×20 layout box (`TransformPose::from_timeline` defers
/// evaluation to `resolve(bounds.size())`).
fn assert_scroll_layer_mismatched_transform(
    make_renderer: fn() -> Renderer,
    live_and_supersample: bool,
    label: &str,
) {
    let size = Size::new(140.0, 100.0);
    let bg = Color::WHITE;
    let red = Color::from_rgb8(220, 40, 60);

    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let pose = TransformPose::from_timeline(
        &scroll,
        Keyframes::between(
            TransformList::new().translate(Offset::with_fraction(1.0), 0.0),
            TransformList::new().rotate(Degrees(90.0)),
        ),
    );
    let box_layer = layer(solid(red, 40.0, 20.0))
        .transform(pose)
        .live_at_rest(live_and_supersample)
        .supersample_in_motion(live_and_supersample);
    let mut win = Window::new(make_renderer(), size, bg, at(box_layer, 20.0, 40.0));
    let space = win.space();

    let shot0 = win.settle(&format!(
        "{label} mismatched transform 0% live={live_and_supersample}"
    ));
    let ref0 = reference_box_rgba(
        Size::new(140, 100),
        Rectangle::new(Point::new(60.0, 40.0), Size::new(40.0, 20.0)),
        red,
        1.0,
        bg,
        space,
    );
    assert_close(
        &shot0,
        &ref0,
        GPU_VS_REFERENCE,
        &format!("{label} mismatched transform 0% live={live_and_supersample}"),
    );

    scroll.update(ScrollMetrics::vertical(100.0, 300.0, 100.0));
    let shot50 = win.settle(&format!(
        "{label} mismatched transform 50% live={live_and_supersample}"
    ));
    assert_pixel_close(
        pixel(&shot50, 140, 60, 50),
        expected_over(space, red, 1.0, bg),
        GPU_VS_REFERENCE.levels,
        &format!("{label} mismatched transform 50% centre"),
    );

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!(
        "{label} mismatched transform 100% live={live_and_supersample}"
    ));
    let ref100 = reference_box_rgba(
        Size::new(140, 100),
        Rectangle::new(Point::new(30.0, 30.0), Size::new(20.0, 40.0)),
        red,
        1.0,
        bg,
        space,
    );
    assert_close(
        &shot100,
        &ref100,
        GPU_VS_REFERENCE,
        &format!("{label} mismatched transform 100% live={live_and_supersample}"),
    );
}

struct ViewRangeSample {
    offset: f32,
    expected: [f64; 6],
}

struct ViewRangeCase {
    name: &'static str,
    subject_height: f32,
    samples: [ViewRangeSample; 5],
}

/// Tests `ViewTimeline` attached to a named scroller via
/// `TimelineRegistry::attach_view` with `ViewInset` across all 6 CSS named
/// ranges (`Cover`, `Contain`, `Entry`, `Exit`, `EntryCrossing`,
/// `ExitCrossing`) and both `S <= V` and `S > V`, verifying both opacity and
/// `clip_path` pixels against exact `f64` reference values.
fn assert_view_timeline_named_ranges_and_attach_view(make_renderer: fn() -> Renderer, label: &str) {
    // viewport = 200, inset = (start: 20, end: 40) => V = 140.
    // Case 1 (S = 100 <= V): subject = [400, 500], Cover=[240,480], Contain=[340,380],
    //   Entry=[240,340], Exit=[380,480], EntryCrossing=[240,340], ExitCrossing=[380,480].
    // Case 2 (S = 220 > V): subject = [400, 620], Cover=[240,600], Contain=[380,460],
    //   Entry=[240,380], Exit=[460,600], EntryCrossing=[240,460], ExitCrossing=[380,600].
    let cases = [
        ViewRangeCase {
            name: "S<=V",
            subject_height: 100.0,
            samples: [
                ViewRangeSample {
                    offset: 240.0,
                    expected: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
                ViewRangeSample {
                    offset: 290.0,
                    expected: [50.0 / 240.0, 0.0, 0.5, 0.0, 0.5, 0.0],
                },
                ViewRangeSample {
                    offset: 360.0,
                    expected: [0.5, 0.5, 1.0, 0.0, 1.0, 0.0],
                },
                ViewRangeSample {
                    offset: 430.0,
                    expected: [190.0 / 240.0, 1.0, 1.0, 0.5, 1.0, 0.5],
                },
                ViewRangeSample {
                    offset: 480.0,
                    expected: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                },
            ],
        },
        ViewRangeCase {
            name: "S>V",
            subject_height: 220.0,
            samples: [
                ViewRangeSample {
                    offset: 240.0,
                    expected: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
                ViewRangeSample {
                    offset: 310.0,
                    expected: [70.0 / 360.0, 0.0, 0.5, 0.0, 70.0 / 220.0, 0.0],
                },
                ViewRangeSample {
                    offset: 420.0,
                    expected: [0.5, 0.5, 1.0, 0.0, 180.0 / 220.0, 40.0 / 220.0],
                },
                ViewRangeSample {
                    offset: 530.0,
                    expected: [290.0 / 360.0, 1.0, 1.0, 0.5, 1.0, 150.0 / 220.0],
                },
                ViewRangeSample {
                    offset: 600.0,
                    expected: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                },
            ],
        },
    ];

    for case in &cases {
        run_view_range_case(make_renderer, label, case);
    }
}

fn run_view_range_case(make_renderer: fn() -> Renderer, label: &str, case: &ViewRangeCase) {
    let bg = Color::WHITE;
    let fg = Color::from_rgb8(30, 120, 220);
    let ranges = [
        ViewRangeName::Cover,
        ViewRangeName::Contain,
        ViewRangeName::Entry,
        ViewRangeName::Exit,
        ViewRangeName::EntryCrossing,
        ViewRangeName::ExitCrossing,
    ];

    let registry = TimelineRegistry::new();
    registry.update_scroll("--page", ScrollMetrics::vertical(240.0, 1200.0, 200.0));
    assert!(registry.attach_view(
        "--card",
        "--page",
        ScrollAxis::Y,
        Rectangle::new(
            Point::new(0.0, 400.0),
            Size::new(100.0, case.subject_height),
        ),
        ViewInset::new(LengthPercentage::px(20.0), LengthPercentage::px(40.0)),
    ));

    let mut children: Vec<El<'static>> = Vec::with_capacity(7);
    for range in ranges {
        let tl = registry
            .view("--card", ScrollAxis::Y)
            .with_range(AnimationRange::named(range));
        let opacity = Anim::from_timeline(&tl, Keyframes::between(0.0_f32, 1.0));
        children.push(layer(solid(fg, 20.0, 20.0)).opacity(opacity).into());
    }
    let contain_tl = registry
        .view("--card", ScrollAxis::Y)
        .with_range(AnimationRange::contain());
    let clip = Anim::from_timeline(
        &contain_tl,
        Keyframes::between(
            ClipPath::inset(Inset::uniform(LengthPercentage::px(15.0))),
            ClipPath::inset(Inset::uniform(LengthPercentage::px(0.0))),
        ),
    );
    children.push(layer(solid(fg, 40.0, 40.0)).clip_path(clip).into());

    let mut win = Window::new(
        make_renderer(),
        Size::new(160.0, 40.0),
        bg,
        row(children).into(),
    );
    let space = win.space();

    for sample in &case.samples {
        let offset = sample.offset;
        registry.update_scroll("--page", ScrollMetrics::vertical(offset, 1200.0, 200.0));
        let shot = win.settle(&format!("{label} {} offset={offset}", case.name));
        for (idx, &want_progress) in sample.expected.iter().enumerate() {
            let px = pixel(&shot, 160, (idx as u32) * 20 + 10, 10);
            let want = expected_over(space, fg, want_progress, bg);
            assert_pixel_close(
                px,
                want,
                GPU_VS_REFERENCE.levels,
                &format!(
                    "{label} {} offset={offset} range={:?}",
                    case.name, ranges[idx]
                ),
            );
        }
        let corner = pixel(&shot, 160, 125, 5);
        let contain_p = sample.expected[1];
        if contain_p <= 0.0 {
            assert_pixel_close(
                corner,
                [255, 255, 255, 255],
                GPU_VS_REFERENCE.levels,
                &format!("{label} {} offset={offset} clip_path clipped", case.name),
            );
        } else if contain_p >= 1.0 {
            assert_pixel_close(
                corner,
                expected_over(space, fg, 1.0, bg),
                GPU_VS_REFERENCE.levels,
                &format!("{label} {} offset={offset} clip_path unclipped", case.name),
            );
        }
        assert_pixel_close(
            pixel(&shot, 160, 140, 20),
            expected_over(space, fg, 1.0, bg),
            GPU_VS_REFERENCE.levels,
            &format!("{label} {} offset={offset} clip_path centre", case.name),
        );
    }
}

#[cfg(feature = "tiny-skia")]
fn assert_scroll_layer_filters(live: bool) {
    let make = luminate_testkit::gpu::tiny_skia;
    let bg = Color::WHITE;
    let size = Size::new(120.0, 100.0);

    // Layer::filter driven by ScrollTimeline (Invert 0 -> 1 on pure red).
    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let filter = Anim::from_timeline(
        &scroll,
        Keyframes::between(
            FilterList::new([Filter::Invert(0.0)]),
            FilterList::new([Filter::Invert(1.0)]),
        ),
    );
    let root = at(
        layer(solid(Color::from_rgb8(255, 0, 0), 40.0, 40.0))
            .filter(filter)
            .live_at_rest(live)
            .supersample_in_motion(live),
        20.0,
        20.0,
    );
    let mut win = Window::new(make(), size, bg, root);
    let shot0 = win.settle(&format!("filter 0% live={live}"));
    assert_pixel_close(pixel(&shot0, 120, 40, 40), [255, 0, 0, 255], 1, "filter 0%");

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!("filter 100% live={live}"));
    assert_pixel_close(
        pixel(&shot100, 120, 40, 40),
        [0, 255, 255, 255],
        1,
        "filter 100% inverted red -> cyan",
    );

    // Layer::backdrop_filter driven by ScrollTimeline (Invert 0 -> 1 over blue bg).
    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let bf = Anim::from_timeline(
        &scroll,
        Keyframes::between(
            FilterList::new([Filter::Invert(0.0)]),
            FilterList::new([Filter::Invert(1.0)]),
        ),
    );
    let glass = at(
        layer(space().width(40.0).height(40.0))
            .backdrop(Backdrop::root())
            .backdrop_filter(bf)
            .live_at_rest(live)
            .supersample_in_motion(live),
        20.0,
        20.0,
    );
    let root: El<'static> = stack![solid(Color::from_rgb8(0, 0, 255), 120.0, 100.0), glass]
        .width(120.0)
        .height(100.0)
        .into();
    let mut win = Window::new(make(), size, bg, root);
    let shot0 = win.settle(&format!("backdrop_filter 0% live={live}"));
    assert_pixel_close(
        pixel(&shot0, 120, 40, 40),
        [0, 0, 255, 255],
        1,
        "backdrop_filter 0% blue",
    );

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!("backdrop_filter 100% live={live}"));
    assert_pixel_close(
        pixel(&shot100, 120, 40, 40),
        [255, 255, 0, 255],
        1,
        "backdrop_filter 100% inverted blue -> yellow",
    );
}

#[cfg(feature = "tiny-skia")]
fn assert_scroll_layer_clip_and_shadow(live: bool) {
    let make = luminate_testkit::gpu::tiny_skia;
    let bg = Color::WHITE;
    let size = Size::new(120.0, 100.0);

    // Layer::clip_path driven by ScrollTimeline.
    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let clip = Anim::from_timeline(
        &scroll,
        Keyframes::between(
            ClipPath::inset(Inset::uniform(LengthPercentage::px(0.0))),
            ClipPath::inset(Inset::uniform(LengthPercentage::px(15.0))),
        ),
    );
    let root = at(
        layer(solid(Color::from_rgb8(0, 180, 0), 60.0, 60.0))
            .clip_path(clip)
            .live_at_rest(live)
            .supersample_in_motion(live),
        20.0,
        20.0,
    );
    let mut win = Window::new(make(), size, bg, root);
    let shot0 = win.settle(&format!("clip_path 0% live={live}"));
    assert_pixel_close(
        pixel(&shot0, 120, 25, 25),
        [0, 180, 0, 255],
        1,
        "clip_path 0% corner visible",
    );

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!("clip_path 100% live={live}"));
    assert_pixel_close(
        pixel(&shot100, 120, 25, 25),
        [255, 255, 255, 255],
        1,
        "clip_path 100% corner clipped",
    );
    assert_pixel_close(
        pixel(&shot100, 120, 50, 50),
        [0, 180, 0, 255],
        1,
        "clip_path 100% centre visible",
    );

    // Layer::box_shadow driven by ScrollTimeline.
    let scroll = ScrollTimeline::new(ScrollAxis::Y);
    scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
    let shadows = Anim::from_timeline(
        &scroll,
        Keyframes::between(
            BoxShadowList::new([BoxShadow::new(Vector::ZERO, Color::TRANSPARENT)]),
            BoxShadowList::new([BoxShadow::new(
                Vector::new(20.0, 0.0),
                Color::from_rgb8(0, 0, 255),
            )]),
        ),
    );
    let root = at(
        layer(solid(Color::from_rgb8(255, 0, 0), 40.0, 40.0))
            .box_shadow(shadows)
            .live_at_rest(live)
            .supersample_in_motion(live),
        20.0,
        20.0,
    );
    let mut win = Window::new(make(), size, bg, root);
    let shot0 = win.settle(&format!("box_shadow 0% live={live}"));
    assert_pixel_close(
        pixel(&shot0, 120, 70, 40),
        [255, 255, 255, 255],
        1,
        "box_shadow 0% no shadow",
    );

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!("box_shadow 100% live={live}"));
    assert_pixel_close(
        pixel(&shot100, 120, 70, 40),
        [0, 0, 255, 255],
        1,
        "box_shadow 100% blue shadow",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn scroll_timeline_layer_properties_and_idle_guarantee() {
    let make = luminate_testkit::gpu::tiny_skia;

    // opacity + TransformPose::from_timeline (% translate + rotate, matching &
    // mismatched) in both default cached mode and live_at_rest + supersample.
    assert_scroll_layer_opacity_and_transform(make, false, "tiny-skia cached");
    assert_scroll_layer_opacity_and_transform(make, true, "tiny-skia live+supersample");

    for live in [false, true] {
        assert_scroll_layer_filters(live);
        assert_scroll_layer_clip_and_shadow(live);
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn timeline_registry_forward_reference_and_inactive_lifecycle() {
    let bg = Color::WHITE;
    let red = Color::from_rgb8(240, 20, 40);
    let size = Size::new(80.0, 80.0);

    let registry = TimelineRegistry::new();
    // Forward reference before any producer registers "--hero".
    let hero = registry.scroll("--hero", ScrollAxis::Y);
    assert!(!registry.contains("--hero"));
    assert!(!hero.is_active());

    // Explicit base = 0.75 (distinct from keyframe ends 0.2 and 1.0) with
    // Fill::Both to prove inactive always returns base regardless of Fill.
    let opacity = Anim::from_timeline_with(
        &hero,
        Keyframes::between(0.2_f32, 1.0),
        0.75_f32,
        TimelineOptions::new().with_fill(Fill::Both),
    );
    let root = at(layer(solid(red, 40.0, 40.0)).opacity(opacity), 20.0, 20.0);
    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), size, bg, root);
    let space = win.space();

    let check_alpha = |win: &mut Window, want_alpha: f64, stage: &str| {
        let shot = win.settle(stage);
        let px = pixel(&shot, 80, 40, 40);
        let want = expected_over(space, red, want_alpha, bg);
        assert_pixel_close(px, want, 1, stage);
    };

    // 1. Before registration -> exact base (0.75).
    check_alpha(&mut win, 0.75, "before registration");

    // 2. Register and scroll to 50% -> 0.2 + 0.5 * 0.8 = 0.6.
    assert!(registry.update_scroll("--hero", ScrollMetrics::vertical(150.0, 400.0, 100.0)));
    assert!(registry.contains("--hero"));
    check_alpha(&mut win, 0.6, "registered 50%");

    // 3. scroll_range <= 0 -> inactive -> returns to exact base (0.75).
    assert!(registry.update_scroll("--hero", ScrollMetrics::vertical(0.0, 100.0, 100.0)));
    check_alpha(&mut win, 0.75, "scroll_range <= 0");

    // 4. Re-activate at 100% -> 1.0.
    assert!(registry.update_scroll("--hero", ScrollMetrics::vertical(300.0, 400.0, 100.0)));
    check_alpha(&mut win, 1.0, "reactivated 100%");

    // 5. deactivate("--hero") -> returns to exact base (0.75).
    assert!(registry.deactivate("--hero"));
    check_alpha(&mut win, 0.75, "deactivated");

    // 6. Re-activate at 0% -> 0.2, then remove("--hero") -> exact base (0.75).
    assert!(registry.update_scroll("--hero", ScrollMetrics::vertical(0.0, 400.0, 100.0)));
    check_alpha(&mut win, 0.2, "reactivated 0%");
    assert!(registry.remove("--hero"));
    assert!(!registry.contains("--hero"));
    check_alpha(&mut win, 0.75, "removed");

    // 7. Re-register "--hero" -> existing handle reconnects and renders 1.0!
    assert!(registry.update_scroll("--hero", ScrollMetrics::vertical(300.0, 400.0, 100.0)));
    assert!(registry.contains("--hero"));
    check_alpha(&mut win, 1.0, "re-registered 100%");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn view_timeline_named_ranges_with_attach_view_and_inset() {
    assert_view_timeline_named_ranges_and_attach_view(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
fn assert_paint_widget_re_records_and_idles(
    label: &str,
    scroll: &ScrollTimeline,
    cache: &TextureCache,
    root: El<'static>,
    want_0: [u8; 4],
    want_100: [u8; 4],
) {
    let mut win = Window::new(
        luminate_testkit::gpu::tiny_skia(),
        Size::new(100.0, 100.0),
        Color::WHITE,
        root,
    );
    let shot0 = win.settle(&format!("{label} 0%"));
    assert_pixel_close(
        pixel(&shot0, 100, 50, 50),
        want_0,
        2,
        &format!("{label} 0%"),
    );
    let gen0 = cache.generation();

    scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
    let shot100 = win.settle(&format!("{label} 100%"));
    assert!(
        cache.generation() > gen0,
        "{label} scroll change must invalidate enclosing Layer"
    );
    assert_pixel_close(
        pixel(&shot100, 100, 50, 50),
        want_100,
        2,
        &format!("{label} 100%"),
    );
    let gen100 = cache.generation();
    let (_, req) = win.frame();
    assert!(matches!(req, window::RedrawRequest::Wait));
    assert_eq!(cache.generation(), gen100, "{label} stays idle at rest");
}

#[cfg(feature = "tiny-skia")]
fn assert_gradient_and_decoration_inside_layer() {
    // 1. GradientLayer driven by ScrollTimeline inside cached Layer.
    {
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let red_grad = GradientMix::from(
            Gradient::linear(Side::Right)
                .stop(Color::from_rgb8(255, 0, 0))
                .stop(Color::from_rgb8(255, 0, 0)),
        );
        let blue_grad = GradientMix::from(
            Gradient::linear(Side::Right)
                .stop(Color::from_rgb8(0, 0, 255))
                .stop(Color::from_rgb8(0, 0, 255)),
        );
        let mix = Anim::from_timeline(&scroll, Keyframes::between(red_grad, blue_grad));
        let cache = TextureCache::new();
        let root = at(
            layer(gradient(mix).width(60.0).height(60.0))
                .cache(cache.clone())
                .auto_invalidate(true),
            20.0,
            20.0,
        );
        assert_paint_widget_re_records_and_idles(
            "GradientLayer",
            &scroll,
            &cache,
            root,
            [255, 0, 0, 255],
            [0, 0, 255, 255],
        );
    }

    // 2. DecorationLayer driven by ScrollTimeline inside cached Layer.
    {
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let line = Anim::from_timeline(
            &scroll,
            Keyframes::between(
                DecorationLine::solid(10.0, Color::from_rgb8(255, 0, 0)),
                DecorationLine::solid(10.0, Color::from_rgb8(0, 180, 0)),
            ),
        );
        let cache = TextureCache::new();
        let root = at(
            layer(decoration(line).width(60.0).height(20.0))
                .cache(cache.clone())
                .auto_invalidate(true),
            20.0,
            40.0,
        );
        assert_paint_widget_re_records_and_idles(
            "DecorationLayer",
            &scroll,
            &cache,
            root,
            [255, 0, 0, 255],
            [0, 180, 0, 255],
        );
    }
}

#[cfg(feature = "tiny-skia")]
fn assert_shape_and_frosted_inside_layer() {
    // 3. Shape driven by ScrollTimeline inside cached Layer.
    {
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let fill = Anim::from_timeline(
            &scroll,
            Keyframes::between(Color::from_rgb8(255, 0, 0), Color::from_rgb8(0, 200, 0)),
        );
        let cache = TextureCache::new();
        let root = at(
            layer(shape().width(60.0).height(60.0).fill(fill))
                .cache(cache.clone())
                .auto_invalidate(true),
            20.0,
            20.0,
        );
        assert_paint_widget_re_records_and_idles(
            "Shape",
            &scroll,
            &cache,
            root,
            [255, 0, 0, 255],
            [0, 200, 0, 255],
        );
    }

    // 4. Frosted driven by ScrollTimeline inside cached Layer.
    {
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let opacity = Anim::from_timeline(&scroll, Keyframes::between(0.0_f32, 1.0));
        let source_cache = TextureCache::new();
        let outer_cache = TextureCache::new();

        let source_layer =
            layer(solid(Color::from_rgb8(255, 0, 0), 100.0, 100.0)).cache(source_cache.clone());
        let cover = solid(Color::from_rgb8(0, 0, 255), 100.0, 100.0);
        let frosted_in_layer = at(
            layer(
                frosted(source_cache)
                    .width(60.0)
                    .height(60.0)
                    .radius(4.0)
                    .opacity(opacity),
            )
            .cache(outer_cache.clone())
            .auto_invalidate(true),
            20.0,
            20.0,
        );
        let root: El<'static> = stack![source_layer, cover, frosted_in_layer]
            .width(100.0)
            .height(100.0)
            .into();
        assert_paint_widget_re_records_and_idles(
            "Frosted",
            &scroll,
            &outer_cache,
            root,
            [0, 0, 255, 255],
            [255, 0, 0, 255],
        );
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn paint_tier_timeline_widgets_inside_cached_layer() {
    assert_gradient_and_decoration_inside_layer();
    assert_shape_and_frosted_inside_layer();
}

#[cfg(feature = "tiny-skia")]
#[test]
fn member_layer_backdrop_filter_and_perspective_invalidate_parent_surface() {
    let make = luminate_testkit::gpu::tiny_skia;
    let bg = Color::WHITE;
    let size = Size::new(120.0, 100.0);

    // 1. Member Layer with scroll-driven backdrop_filter inside an outer Layer
    //    composited through a surface (rounded corners).
    {
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let bf = Anim::from_timeline(
            &scroll,
            Keyframes::between(
                FilterList::new([Filter::Invert(0.0)]),
                FilterList::new([Filter::Invert(1.0)]),
            ),
        );
        let member = at(
            layer(space().width(40.0).height(40.0))
                .backdrop(Backdrop::root())
                .backdrop_filter(bf),
            20.0,
            20.0,
        );
        let outer = layer(
            stack![solid(Color::from_rgb8(0, 0, 255), 100.0, 80.0), member]
                .width(100.0)
                .height(80.0),
        )
        .border_radius(6.0);
        let mut win = Window::new(make(), size, bg, at(outer, 10.0, 10.0));

        let shot0 = win.settle("member backdrop_filter 0%");
        assert_pixel_close(
            pixel(&shot0, 120, 50, 50),
            [0, 0, 255, 255],
            1,
            "member backdrop_filter 0% blue",
        );

        scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
        let shot100 = win.settle("member backdrop_filter 100%");
        assert_pixel_close(
            pixel(&shot100, 120, 50, 50),
            [255, 255, 0, 255],
            1,
            "member backdrop_filter 100% inverted blue -> yellow",
        );
    }

    // 2. Member Layer with scroll-driven perspective inside an outer Layer
    //    composited through a surface (rounded corners).
    {
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let persp = Anim::from_timeline(&scroll, Keyframes::between(120.0_f32, 4000.0));

        let build_scene = |persp: Anim<f32>| -> El<'static> {
            let tilted_card = layer(solid(Color::from_rgb8(220, 40, 40), 60.0, 60.0))
                .transform(TransformList::new().rotate_y(Degrees(55.0)));
            let persp_member = layer(at(tilted_card, 20.0, 10.0))
                .transform_style(TransformStyle::Preserve3d)
                .perspective(persp);
            let outer = layer(container(persp_member).width(100.0).height(80.0)).border_radius(6.0);
            at(outer, 10.0, 10.0)
        };

        let mut win = Window::new(make(), size, bg, build_scene(persp));
        let shot_near = win.settle("member perspective near (120)");

        scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
        let shot_far = win.settle("member perspective far (4000)");

        // Compare against a fresh window built directly at perspective = 4000.
        let mut fresh = Window::new(make(), size, bg, build_scene(Anim::constant(4000.0)));
        let want_far = fresh.settle("fresh perspective far (4000)");

        assert_ne!(
            shot_near, shot_far,
            "changing member perspective must visibly update parent surface"
        );
        assert_close(
            &shot_far,
            &want_far,
            EXACT,
            "scroll-driven member perspective matches fresh reference",
        );
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn fractional_scroll_ranges_render_100_percent_keyframe_with_fill_none() {
    use iced_animate::TimingFunction;

    let bg = Color::WHITE;
    let red = Color::from_rgb8(240, 20, 40);
    let green = Color::from_rgb8(0, 200, 0);
    let blue = Color::from_rgb8(0, 0, 255);
    let size = Size::new(120.0, 60.0);

    let cases = [
        (500.3_f32, 200.0_f32, "500.3 - 200.0"),
        (500.7_f32, 200.0_f32, "500.7 - 200.0"),
        (1000.3_f32, 200.1_f32, "1000.3 - 200.1 (f32 round-down)"),
        (1000.0_f32, 0.1_f32, "1000.0 - 0.1 (f32 round-up)"),
    ];

    for (content, viewport, label) in cases {
        let max_scroll = content - viewport;
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, content, viewport));

        // CSS default `Fill::None` (`TimelineOptions::default()`) with distinct
        // `base = 0.35`: any `After`-phase overshoot reverts opacity to 0.35.
        let opacity = Anim::from_timeline_with(
            &scroll,
            Keyframes::between(0.0_f32, 1.0),
            0.35_f32,
            TimelineOptions::default(),
        );
        let opacity_box: El<'static> = layer(solid(red, 40.0, 40.0)).opacity(opacity).into();

        // `STEP_END` + `Fill::None` with distinct `base = blue`: any `< 1.0`
        // shortfall renders red, and any `After` overshoot renders blue.
        let step_fill = Anim::from_timeline_with(
            &scroll,
            Keyframes::between(red, green),
            blue,
            TimelineOptions::default().with_timing(TimingFunction::STEP_END),
        );
        let step_box: El<'static> = layer(shape().width(40.0).height(40.0).fill(step_fill))
            .auto_invalidate(true)
            .into();

        let root: El<'static> = at(row![opacity_box, space().width(10.0), step_box], 15.0, 10.0);
        let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), size, bg, root);
        let space = win.space();

        // At 0%: opacity box is invisible (white bg), STEP_END box is red.
        let shot0 = win.settle(&format!("{label} at 0%"));
        assert_pixel_close(
            pixel(&shot0, 120, 35, 30),
            expected_over(space, red, 0.0, bg),
            1,
            &format!("{label} 0% opacity"),
        );
        assert_pixel_close(
            pixel(&shot0, 120, 85, 30),
            [240, 20, 40, 255],
            1,
            &format!("{label} 0% STEP_END red"),
        );

        // At exact `max_scroll`: both reach 100% keyframe and settle to `Wait`.
        scroll.update(ScrollMetrics::vertical(max_scroll, content, viewport));
        let shot100 = win.settle(&format!("{label} at 100%"));
        assert_pixel_close(
            pixel(&shot100, 120, 35, 30),
            expected_over(space, red, 1.0, bg),
            1,
            &format!("{label} 100% opacity must be full red, not base 0.35"),
        );
        assert_pixel_close(
            pixel(&shot100, 120, 85, 30),
            [0, 200, 0, 255],
            1,
            &format!("{label} 100% STEP_END must be green, not red or base blue"),
        );
    }
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length as CssLength;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn wgpu_scroll_and_view_timeline_render_parity() {
        let make = luminate_testkit::gpu::wgpu_default;
        // 1. Layer scroll-driven opacity + TransformPose::from_timeline (%
        //    translate + rotate, matching & mismatched) in both default cached
        //    mode and live_at_rest + supersample_in_motion, matched against
        //    exact f64 CPU reference within GPU_VS_REFERENCE (<= 2/255).
        assert_scroll_layer_opacity_and_transform(make, false, "wgpu cached");
        assert_scroll_layer_opacity_and_transform(make, true, "wgpu live+supersample");

        // 2. ViewTimeline attached via TimelineRegistry::attach_view with
        //    ViewInset across all 6 CSS named ranges (S <= V and S > V),
        //    matched against exact f64 CPU reference within <= 2/255.
        assert_view_timeline_named_ranges_and_attach_view(make, "wgpu");

        // 3. Also verify Layer::filter (blur radius driven by ScrollTimeline)
        //    renders cleanly and settles to Wait on real GPU.
        let scroll = ScrollTimeline::new(ScrollAxis::Y);
        scroll.update(ScrollMetrics::vertical(0.0, 300.0, 100.0));
        let filter = Anim::from_timeline(
            &scroll,
            Keyframes::between(
                FilterList::new([Filter::Blur(CssLength::px(0.0))]),
                FilterList::new([Filter::Blur(CssLength::px(6.0))]),
            ),
        );
        let root = at(
            layer(solid(Color::from_rgb8(200, 40, 40), 40.0, 40.0)).filter(filter),
            30.0,
            30.0,
        );
        let mut win = Window::new(make(), Size::new(100.0, 100.0), Color::WHITE, root);
        let shot0 = win.settle("wgpu blur 0%");
        assert_pixel_close(
            pixel(&shot0, 100, 28, 50),
            [255, 255, 255, 255],
            GPU_VS_REFERENCE.levels,
            "wgpu blur 0% outside box stays white",
        );
        scroll.update(ScrollMetrics::vertical(200.0, 300.0, 100.0));
        let shot100 = win.settle("wgpu blur 100%");
        // 2 px outside the 40×40 red box, a σ=6 blur spills noticeable red
        // into the white background (green/blue channels drop well below 255).
        let spill = pixel(&shot100, 100, 28, 50);
        assert!(
            spill[1] < 230 && spill[2] < 230,
            "wgpu blur 100% expected red blur spill outside box, got {spill:?}"
        );
    }
}
