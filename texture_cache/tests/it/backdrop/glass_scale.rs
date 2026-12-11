//! Scaling and paint-order accuracy for grouped `Backdrop::root()` frosted
//! panes on both the software (`tiny-skia`) and GPU (`wgpu`) backends.
//!
//! Previously, grouped runs re-evaluated earlier root panes recursively when
//! building each later pane's backdrop, causing $O(2^N)$ filter work and
//! timeouts by $N \approx 20$. The paint-order streaming evaluator must execute
//! exactly one backdrop filter per pane ($O(N)$) while preserving exact
//! cascading paint-order compositing.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{Stack, column, container, row};
use iced::{Color, Event, Padding, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::{Layer, Renderer, layer};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const FRAME: Duration = Duration::from_millis(16);
const PANE_COUNT: usize = 20;

const OVERLAP_WINDOW: Size = Size::new(320.0, 240.0);
const GRID_COLS: usize = 5;
const GRID_ROWS: usize = 4;
const CELL_W: f32 = 60.0;
const CELL_H: f32 = 52.0;
const GRID_WINDOW: Size = Size::new(CELL_W * GRID_COLS as f32, CELL_H * GRID_ROWS as f32);

const RED: Color = Color::from_rgb(0.86, 0.14, 0.14);
const BLUE: Color = Color::from_rgb(0.14, 0.24, 0.86);
const PANE_TINT: Color = Color::from_rgba(0.10, 0.85, 0.10, 0.12);

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    window: Size,
}

impl Harness {
    fn new(window: Size, renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            window,
        }
    }

    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.window, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(self.window));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        self.renderer.screenshot(
            Size::new(self.window.width as u32, self.window.height as u32),
            1.0,
            Color::WHITE,
        )
    }
}

fn at(x: f32, y: f32, content: impl Into<El<'static>>) -> El<'static> {
    container(content)
        .padding(Padding {
            top: y,
            left: x,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

fn frosted_root_pane(width: f32, height: f32, blur_px: f32, tint: Color) -> El<'static> {
    Layer::new(shape().width(width).height(height).fill(tint))
        .backdrop_filter(FilterList::new([Filter::Blur(Length::px(blur_px))]))
        .backdrop(Backdrop::root())
        .into()
}

/// 20 overlapping/cascading `Backdrop::root()` panes inside a translucent
/// (`opacity(0.95)`) group over a high-contrast red/blue split background.
fn overlapping_grouped_scene(pane_count: usize) -> El<'static> {
    let half_w = OVERLAP_WINDOW.width / 2.0;
    let background: El<'static> = row![
        shape()
            .width(half_w)
            .height(OVERLAP_WINDOW.height)
            .fill(RED),
        shape()
            .width(half_w)
            .height(OVERLAP_WINDOW.height)
            .fill(BLUE),
    ]
    .into();

    let mut children = Vec::with_capacity(pane_count + 1);
    children.push(background);
    for i in 0..pane_count {
        let x = 24.0 + i as f32 * 9.0;
        let y = 16.0 + i as f32 * 6.0;
        children.push(at(x, y, frosted_root_pane(84.0, 84.0, 5.0, PANE_TINT)));
    }

    layer(Stack::with_children(children)).opacity(0.95).into()
}

/// A 5 × 4 grid of identical cells, each containing a sharp red/blue split and
/// one non-overlapping `Backdrop::root()` frosted pane, all inside an
/// `opacity(0.95)` group.
fn grid_grouped_scene(pane_count: usize) -> El<'static> {
    let bg_rows: Vec<El<'static>> = (0..GRID_ROWS)
        .map(|_| {
            let cells: Vec<El<'static>> = (0..GRID_COLS)
                .map(|_| {
                    row![
                        shape().width(CELL_W / 2.0).height(CELL_H).fill(RED),
                        shape().width(CELL_W / 2.0).height(CELL_H).fill(BLUE),
                    ]
                    .into()
                })
                .collect();
            row(cells).into()
        })
        .collect();
    let background: El<'static> = column(bg_rows).into();

    let mut children = Vec::with_capacity(pane_count + 1);
    children.push(background);
    for i in 0..pane_count {
        let col = i % GRID_COLS;
        let row_idx = i / GRID_COLS;
        let x = col as f32 * CELL_W + 10.0;
        let y = row_idx as f32 * CELL_H + 8.0;
        children.push(at(x, y, frosted_root_pane(40.0, 36.0, 4.0, PANE_TINT)));
    }

    layer(Stack::with_children(children)).opacity(0.95).into()
}

fn pixel(bytes: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let i = (y * width + x) * 4;
    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    (0..4)
        .map(|c| a[c].abs_diff(b[c]))
        .max()
        .expect("four RGBA channels")
}

/// Verifies paint-order accuracy on the 20-pane cascading scene:
/// - Uncovered corners match the grouped red and blue halves.
/// - First pane blurs and tints over the red background.
/// - Deeply cascaded overlap accumulates green tint monotonically across
///   overlapping panes and blends red/blue across the central seam.
fn assert_overlapping_accuracy(rgba: &[u8], label: &str) {
    let w = OVERLAP_WINDOW.width as usize;

    // Uncovered left (red over white at opacity 0.95) and right (blue over white).
    // Linear-light blending on wgpu lifts dark channels over white slightly more
    // than encoded-sRGB blending on tiny-skia (~73 vs ~47).
    let bg_left = pixel(rgba, w, 6, 6);
    let bg_right = pixel(rgba, w, w - 6, 6);
    assert!(
        bg_left[0] > 200 && bg_left[1] < 90 && bg_left[2] < 90,
        "{label}: uncovered left background should be red, got {bg_left:?}"
    );
    assert!(
        bg_right[2] > 200 && bg_right[0] < 90 && bg_right[1] < 100,
        "{label}: uncovered right background should be blue, got {bg_right:?}"
    );

    // Region covered ONLY by pane 0: x in [24, 33), y in [16, 22) -> sample (28, 19).
    let single_pane = pixel(rgba, w, 28, 19);
    // Region covered by panes 0..=4: pane 0 covers [24..108, 16..100],
    // pane 4 starts at (60, 40) -> sample (70, 50) is inside panes 0..=5 (6 panes).
    let mid_cascade = pixel(rgba, w, 70, 50);
    // Deep cascade straddling the red/blue seam (x = 160): panes with
    // 24 + 9*i <= 160 <= 108 + 9*i -> i in 6..=15 (10 panes!) and
    // y = 104 is inside 16 + 6*i <= 104 <= 100 + 6*i -> i in 1..=14 (9 panes: 6..=14).
    let seam_cascade = pixel(rgba, w, 160, 104);

    assert!(
        single_pane[1] > bg_left[1] + 10,
        "{label}: single frosted pane must add green tint over background: \
         bg={bg_left:?}, single={single_pane:?}"
    );
    assert!(
        mid_cascade[1] > single_pane[1] + 35,
        "{label}: cascading overlap must accumulate earlier panes' tints in paint order: \
         single={single_pane:?}, mid_cascade={mid_cascade:?}"
    );
    assert!(
        seam_cascade[1] > mid_cascade[1] + 8,
        "{label}: deeper cascade must accumulate even more green tint: \
         mid={mid_cascade:?}, seam={seam_cascade:?}"
    );
    // Across the x = 160 red/blue seam, repeated blurring mixes red and blue
    // roughly equally rather than leaving a hard pure-red or pure-blue half.
    assert!(
        seam_cascade[0] > 45
            && seam_cascade[2] > 45
            && seam_cascade[0].abs_diff(seam_cascade[2]) < 25,
        "{label}: blurred seam under cascading panes should mix red and blue: {seam_cascade:?}"
    );
}

/// Verifies that every pane in the 20-pane grid matches both the isolated
/// single-pane reference in cell `(0, 0)` and every other cell in the grid.
fn assert_grid_matches_single_pane_reference(grid_rgba: &[u8], single_rgba: &[u8], label: &str) {
    let w = GRID_WINDOW.width as usize;
    let cell_w = CELL_W as usize;
    let cell_h = CELL_H as usize;

    // First verify cell (0, 0) actually blurred the red/blue seam inside its pane.
    let seam_px = pixel(single_rgba, w, 30, 26);
    assert!(
        seam_px[0] > 70 && seam_px[2] > 70 && seam_px[1] > 40,
        "{label}: single-pane reference seam should show blurred red+blue+tint, got {seam_px:?}"
    );

    // Every one of the 20 panes must match the single-pane reference inside its
    // own cell interior (avoiding the outer canvas border where blur clamps).
    for idx in 0..PANE_COUNT {
        let col = idx % GRID_COLS;
        let row_idx = idx / GRID_COLS;
        let base_x = col * cell_w;
        let base_y = row_idx * cell_h;
        let mut worst = 0u8;
        for dy in 10..42 {
            for dx in 12..48 {
                let got = pixel(grid_rgba, w, base_x + dx, base_y + dy);
                let expected = pixel(single_rgba, w, dx, dy);
                worst = worst.max(max_channel_diff(got, expected));
            }
        }
        assert!(
            worst <= 2,
            "{label}: grid pane {idx} (col={col}, row={row_idx}) diverged from single-pane \
             reference by {worst} channel steps"
        );
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn grouped_20_overlapping_root_panes_scale_linearly_on_tiny_skia() {
    use iced_texture_cache::testing::{
        canonical_software_backdrop_filter_runs, headless_tiny_skia,
    };

    let mut harness = Harness::new(OVERLAP_WINDOW, headless_tiny_skia());

    let before_cold = canonical_software_backdrop_filter_runs();
    let cold = harness.frame(overlapping_grouped_scene(PANE_COUNT));
    let cold_filters = canonical_software_backdrop_filter_runs() - before_cold;
    assert_eq!(
        cold_filters, PANE_COUNT as u64,
        "cold frame must execute exactly {PANE_COUNT} backdrop filters (one per pane)"
    );
    assert_overlapping_accuracy(&cold, "tiny-skia overlapping cold");

    let before_steady = canonical_software_backdrop_filter_runs();
    let steady = harness.frame(overlapping_grouped_scene(PANE_COUNT));
    let steady_filters = canonical_software_backdrop_filter_runs() - before_steady;
    assert_eq!(
        steady_filters, PANE_COUNT as u64,
        "steady frame must execute exactly {PANE_COUNT} backdrop filters (one per pane)"
    );
    assert_eq!(
        cold, steady,
        "steady frame must match cold frame pixel-for-pixel"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn grouped_20_grid_root_panes_scale_linearly_on_tiny_skia() {
    use iced_texture_cache::testing::{
        canonical_software_backdrop_filter_runs, headless_tiny_skia,
    };

    let mut ref_harness = Harness::new(GRID_WINDOW, headless_tiny_skia());
    let single = ref_harness.frame(grid_grouped_scene(1));

    let mut harness = Harness::new(GRID_WINDOW, headless_tiny_skia());
    let before = canonical_software_backdrop_filter_runs();
    let grid = harness.frame(grid_grouped_scene(PANE_COUNT));
    let filters = canonical_software_backdrop_filter_runs() - before;

    assert_eq!(
        filters, PANE_COUNT as u64,
        "20-pane grid must execute exactly {PANE_COUNT} backdrop filters (one per pane)"
    );
    assert_grid_matches_single_pane_reference(&grid, &single, "tiny-skia grid");
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn grouped_20_overlapping_root_panes_scale_linearly_on_wgpu() {
    use iced_texture_cache::testing::{
        canonical_gpu_backdrop_filter_runs, context_segment_metrics,
    };

    let mut harness = Harness::new(OVERLAP_WINDOW, luminate_testkit::gpu::wgpu_default());

    let before_cold = canonical_gpu_backdrop_filter_runs();
    let cold = harness.frame(overlapping_grouped_scene(PANE_COUNT));
    let cold_filters = canonical_gpu_backdrop_filter_runs() - before_cold;
    assert_eq!(
        cold_filters, PANE_COUNT as u64,
        "GPU cold frame must execute exactly {PANE_COUNT} backdrop filters (one per pane)"
    );
    assert_overlapping_accuracy(&cold, "wgpu overlapping cold");

    let before_steady = canonical_gpu_backdrop_filter_runs();
    let (_, _, subs_before, readbacks_before, _) = context_segment_metrics();
    let steady = harness.frame(overlapping_grouped_scene(PANE_COUNT));
    let steady_filters = canonical_gpu_backdrop_filter_runs() - before_steady;
    let (_, _, subs_after, readbacks_after, _) = context_segment_metrics();

    assert_eq!(
        steady_filters, PANE_COUNT as u64,
        "GPU steady frame must execute exactly {PANE_COUNT} backdrop filters (one per pane)"
    );
    assert_eq!(
        readbacks_after - readbacks_before,
        0,
        "20-pane overlapping GPU frame must not perform host readbacks"
    );
    assert!(
        subs_after - subs_before <= 4 * PANE_COUNT as u64,
        "20-pane overlapping GPU frame must stay within O(N) queue submissions, got {}",
        subs_after - subs_before
    );
    assert_eq!(
        cold, steady,
        "GPU steady frame must match cold frame pixel-for-pixel"
    );
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn grouped_20_grid_root_panes_scale_linearly_on_wgpu() {
    use iced_texture_cache::testing::{
        canonical_gpu_backdrop_filter_runs, context_segment_metrics,
    };

    let mut ref_harness = Harness::new(GRID_WINDOW, luminate_testkit::gpu::wgpu_default());
    let single = ref_harness.frame(grid_grouped_scene(1));

    let mut harness = Harness::new(GRID_WINDOW, luminate_testkit::gpu::wgpu_default());
    let before = canonical_gpu_backdrop_filter_runs();
    let (_, _, subs_before, readbacks_before, _) = context_segment_metrics();
    let grid = harness.frame(grid_grouped_scene(PANE_COUNT));
    let filters = canonical_gpu_backdrop_filter_runs() - before;
    let (_, _, subs_after, readbacks_after, _) = context_segment_metrics();

    assert_eq!(
        filters, PANE_COUNT as u64,
        "GPU 20-pane grid must execute exactly {PANE_COUNT} backdrop filters (one per pane)"
    );
    assert_eq!(
        readbacks_after - readbacks_before,
        0,
        "GPU 20-pane grid must not perform host readbacks"
    );
    assert!(
        subs_after - subs_before <= 4 * PANE_COUNT as u64,
        "GPU 20-pane grid must stay within O(N) queue submissions, got {}",
        subs_after - subs_before
    );
    assert_grid_matches_single_pane_reference(&grid, &single, "wgpu grid");
}
