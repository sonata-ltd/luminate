//! Regression tests for off-screen layer texture and mask eviction, LRU
//! cache byte-budget enforcement, seamless scroll-back re-recording, and
//! single-plan-per-frame scene planning (Issue 11).

#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{column, container, scrollable, space};
use iced::{Color, Event, Point, Rectangle, Size, Theme, Vector, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{
    headless_tiny_skia, holds_texture, mask_count, retained_mask_bytes, retained_texture_bytes,
    scene_plans, simulate_max_cache_bytes, texture_count,
};
use iced_texture_cache::{ClipPath, Position, Renderer, ShapeRadius, TextureCache, layer, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

struct RestoreMaxCacheBytes;

impl Drop for RestoreMaxCacheBytes {
    fn drop(&mut self) {
        simulate_max_cache_bytes(None);
    }
}

struct Window {
    size: Size,
    renderer: Renderer,
    ui: Option<UserInterface<'static, (), Theme, Renderer>>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer, size: Size, root: El<'static>) -> Self {
        let mut window = Self {
            size,
            renderer,
            ui: None,
            now: Instant::now(),
        };
        window.build(root);
        window
    }

    fn build(&mut self, root: El<'static>) {
        let cache = self
            .ui
            .take()
            .map_or_else(user_interface::Cache::default, UserInterface::into_cache);
        self.ui = Some(UserInterface::build(
            root,
            self.size,
            cache,
            &mut self.renderer,
        ));
    }

    fn step(&mut self, events: &[Event], capture: bool) -> Option<Vec<u8>> {
        self.now += Duration::from_millis(16);
        let ui = self.ui.as_mut().expect("built");
        let mut frame_events = Vec::with_capacity(events.len() + 1);
        frame_events.extend_from_slice(events);
        frame_events.push(Event::Window(window::Event::RedrawRequested(self.now)));
        let _ = ui.update(
            &frame_events,
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
        );
        // Present every frame (just as a live window does) so `begin_frame()`
        // runs once per frame and trims idle/over-budget cache entries.
        // Intermediate scroll frames use a 1×1 readback to avoid redundant
        // multi-megabyte host readbacks while still exercising full frame
        // submission and `store.begin_frame()`.
        if capture {
            Some(self.renderer.screenshot(
                Size::new(self.size.width as u32, self.size.height as u32),
                1.0,
                Color::WHITE,
            ))
        } else {
            let _ = self.renderer.screenshot(Size::new(1, 1), 1.0, Color::WHITE);
            None
        }
    }
}

fn wheel(y: f32) -> Event {
    Event::Mouse(mouse::Event::WheelScrolled {
        delta: mouse::ScrollDelta::Pixels { x: 0.0, y },
    })
}

fn hidden_scrollbar() -> scrollable::Direction {
    scrollable::Direction::Vertical(scrollable::Scrollbar::new().width(0).scroller_width(0))
}

fn row_color(index: usize) -> Color {
    let r = ((index * 37 + 41) % 200) as f32 / 255.0;
    let g = ((index * 73 + 97) % 200) as f32 / 255.0;
    let b = ((index * 113 + 29) % 200) as f32 / 255.0;
    Color::from_rgb(r, g, b)
}

fn solid(color: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(color))
        .into()
}

fn differing_pixels(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "frame byte lengths match");
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(p, q)| p != q)
        .count()
}

/// Builds a scrollable column of `count` standalone `Layer` rows (`1200×250`,
/// ~1.145 MiB each), alternating uncached `layer(row)` and explicitly cached
/// `layer(row).cache(handle)` entries so both code paths are exercised.
fn large_rows_scene(count: usize, row0_cache: &TextureCache) -> El<'static> {
    let rows: Vec<El<'static>> = (0..count)
        .map(|i| {
            let content = solid(row_color(i), 1200.0, 250.0);
            if i == 0 {
                layer(content).cache(row0_cache.clone()).into()
            } else if i % 2 == 0 {
                layer(content).cache(TextureCache::new()).into()
            } else {
                layer(content).into()
            }
        })
        .collect();
    scrollable(column(rows))
        .direction(hidden_scrollbar())
        .width(1200.0)
        .height(1000.0)
        .into()
}

fn assert_scrolled_past_large_rows_evict(
    renderer: fn() -> Renderer,
    backend: &str,
    row_count: usize,
) {
    let size = Size::new(1200.0, 1000.0);
    let row0 = TextureCache::new();
    let mut window = Window::new(renderer(), size, large_rows_scene(row_count, &row0));

    // Render top and capture pixel reference.
    let top_before = window.step(&[], true).expect("captured");
    assert!(
        holds_texture(&window.renderer, row0.id()),
        "{backend}: row 0 should be cached while visible"
    );

    // Scroll all the way through every row in 1000 px increments (4 rows/step,
    // visiting 100% of all rows).
    let steps = (row_count * 250) / 1000;
    let mut peak_textures = texture_count(&window.renderer);
    let mut peak_bytes = retained_texture_bytes(&window.renderer);
    for step in 0..steps {
        let capture = step + 1 == steps;
        let _ = window.step(&[wheel(-1000.0)], capture);
        peak_textures = peak_textures.max(texture_count(&window.renderer));
        peak_bytes = peak_bytes.max(retained_texture_bytes(&window.renderer));
    }

    // Two idle frames at the bottom let recently scrolled-past rows evict.
    let _ = window.step(&[], false);
    let _ = window.step(&[], true);
    let final_textures = texture_count(&window.renderer);
    let final_bytes = retained_texture_bytes(&window.renderer);

    eprintln!(
        "[{backend}] {row_count} rows (1200x250): peak={peak_textures} textures ({:.2} MiB), \
         steady={final_textures} textures ({:.2} MiB)",
        peak_bytes as f64 / (1024.0 * 1024.0),
        final_bytes as f64 / (1024.0 * 1024.0),
    );

    assert!(
        !holds_texture(&window.renderer, row0.id()),
        "{backend}: row 0 must be evicted after scrolling past {row_count} rows"
    );
    assert!(
        peak_textures <= 16,
        "{backend}: peak retained textures ({peak_textures}) grew unbounded across {row_count} rows"
    );
    assert!(
        final_textures <= 8,
        "{backend}: steady retained textures ({final_textures}) should match visible rows only"
    );
    assert!(
        peak_bytes <= 20 * 1024 * 1024,
        "{backend}: peak retained bytes ({peak_bytes}) exceeded 20 MiB across {row_count} rows"
    );
    assert!(
        final_bytes <= 10 * 1024 * 1024,
        "{backend}: steady retained bytes ({final_bytes}) exceeded 10 MiB at bottom"
    );

    // Scroll all the way back to row 0 in one jump and confirm pixel-identical
    // on-demand re-recording.
    let jump_back = (row_count as f32) * 250.0 + 1000.0;
    let top_after = window.step(&[wheel(jump_back)], true).expect("captured");
    assert!(
        holds_texture(&window.renderer, row0.id()),
        "{backend}: row 0 must re-record on scroll-back"
    );
    assert_eq!(
        differing_pixels(&top_after, &top_before),
        0,
        "{backend}: scroll-back to row 0 after {row_count} rows must be pixel-identical"
    );
}

fn assert_clipped_and_filtered_rows_evict_masks_and_textures(
    renderer: fn() -> Renderer,
    backend: &str,
) {
    let size = Size::new(200.0, 200.0);
    let row_count = 80;
    let rows: Vec<El<'static>> = (0..row_count)
        .map(|i| {
            let content = solid(row_color(i), 200.0, 80.0);
            layer(content)
                .clip_path(ClipPath::circle(ShapeRadius::px(30.0), Position::center()))
                .filter(FilterList::new([Filter::Opacity(0.9)]))
                .into()
        })
        .collect();
    let root: El<'static> = scrollable(column(rows))
        .direction(hidden_scrollbar())
        .width(200.0)
        .height(200.0)
        .into();

    let mut window = Window::new(renderer(), size, root);
    let top_before = window.step(&[], true).expect("captured");

    let mut peak_textures = texture_count(&window.renderer);
    let mut peak_masks = mask_count(&window.renderer);
    for _ in 0..40 {
        let _ = window.step(&[wheel(-160.0)], false);
        peak_textures = peak_textures.max(texture_count(&window.renderer));
        peak_masks = peak_masks.max(mask_count(&window.renderer));
    }
    let _ = window.step(&[], false);
    let _ = window.step(&[], true);

    let final_textures = texture_count(&window.renderer);
    let final_masks = mask_count(&window.renderer);
    let final_mask_bytes = retained_mask_bytes(&window.renderer);

    eprintln!(
        "[{backend}] 80 clipped+filtered rows: peak_tex={peak_textures}, final_tex={final_textures}, \
         peak_masks={peak_masks}, final_masks={final_masks} ({final_mask_bytes} B)"
    );

    assert!(
        final_textures <= 16,
        "{backend}: clipped/filtered rows retained {final_textures} textures"
    );
    assert!(
        final_masks <= 8,
        "{backend}: clipped rows leaked alpha masks ({final_masks} retained)"
    );
    assert!(
        final_mask_bytes <= 512 * 1024,
        "{backend}: retained mask bytes ({final_mask_bytes}) exceeded 512 KiB"
    );

    let top_after = window.step(&[wheel(8000.0)], true).expect("captured");
    assert_eq!(
        differing_pixels(&top_after, &top_before),
        0,
        "{backend}: clipped+filtered row 0 must re-record pixel-identically on scroll-back"
    );
}

fn assert_lru_byte_budget_caps_retained_bytes(renderer: fn() -> Renderer, backend: &str) {
    let _restore = RestoreMaxCacheBytes;
    // Cap the cache to 1 MiB while scrolling through 12 rows of 300×200
    // (~240 KiB each, ~2.88 MiB total).
    let budget: u64 = 1024 * 1024;
    simulate_max_cache_bytes(Some(budget));

    let size = Size::new(300.0, 200.0);
    let rows: Vec<El<'static>> = (0..12)
        .map(|i| layer(solid(row_color(i), 300.0, 200.0)).into())
        .collect();
    let root: El<'static> = scrollable(column(rows))
        .direction(hidden_scrollbar())
        .width(300.0)
        .height(200.0)
        .into();

    let mut window = Window::new(renderer(), size, root);
    let top_before = window.step(&[], true).expect("captured");

    // Step through every row; on each frame, the newly visible row is kept
    // while prior-frame entries above the 1 MiB budget are evicted LRU.
    for _ in 0..11 {
        let _ = window.step(&[wheel(-200.0)], false);
        let retained = retained_texture_bytes(&window.renderer);
        assert!(
            retained <= budget,
            "{backend}: retained bytes ({retained}) exceeded 1 MiB budget ({budget})"
        );
    }

    let top_after = window.step(&[wheel(4000.0)], true).expect("captured");
    assert_eq!(
        differing_pixels(&top_after, &top_before),
        0,
        "{backend}: scroll-back under tight LRU byte budget must be pixel-identical"
    );
}

fn assert_steady_state_planning_runs_at_most_once_per_frame(
    renderer: fn() -> Renderer,
    backend: &str,
) {
    let size = Size::new(200.0, 120.0);

    // 1. Plain leaf `Strategy::Texture` layer: zero full scene plans at rest.
    let leaf_cache = TextureCache::new();
    let mut leaf_window = Window::new(
        renderer(),
        size,
        layer(solid(Color::from_rgb(0.2, 0.5, 0.8), 160.0, 80.0))
            .cache(leaf_cache)
            .into(),
    );
    let _ = leaf_window.step(&[], true);
    let _ = leaf_window.step(&[], true);
    let before_leaf = scene_plans();
    for _ in 0..5 {
        let _ = leaf_window.step(&[], true);
    }
    let leaf_plans = scene_plans() - before_leaf;
    assert_eq!(
        leaf_plans, 0,
        "{backend}: plain leaf Strategy::Texture layer ran {leaf_plans} scene plans across 5 steady-state frames"
    );
    drop(leaf_window);

    // 2. Parent layer with a member layer: at most one plan per steady-state frame
    //    (never two).
    let parent_cache = TextureCache::new();
    let member_cache = TextureCache::new();
    let parent_scene: El<'static> = layer(stack![
        solid(Color::from_rgb(0.9, 0.9, 0.9), 180.0, 100.0),
        layer(solid(Color::from_rgb(0.8, 0.2, 0.2), 60.0, 40.0))
            .cache(member_cache)
            .translate(Vector::new(20.0, 15.0)),
    ])
    .cache(parent_cache)
    .into();
    let mut parent_window = Window::new(renderer(), size, parent_scene);
    let _ = parent_window.step(&[], true);
    let _ = parent_window.step(&[], true);
    let before_parent = scene_plans();
    for _ in 0..5 {
        let _ = parent_window.step(&[], true);
    }
    let parent_plans = scene_plans() - before_parent;
    assert!(
        parent_plans <= 5,
        "{backend}: parent+member scene ran {parent_plans} plans across 5 steady-state frames (expected <= 5)"
    );
}

#[test]
fn scrolled_past_200_large_rows_evict_and_re_record_on_scroll_back() {
    assert_scrolled_past_large_rows_evict(headless_tiny_skia, "tiny-skia", 200);
}

#[test]
fn scrolled_past_2000_large_rows_stay_bounded_in_textures_and_bytes() {
    assert_scrolled_past_large_rows_evict(headless_tiny_skia, "tiny-skia", 2_000);
}

#[test]
fn scrolled_past_clipped_and_filtered_rows_evict_masks_and_textures() {
    assert_clipped_and_filtered_rows_evict_masks_and_textures(headless_tiny_skia, "tiny-skia");
}

#[test]
fn lru_byte_budget_caps_retained_bytes_and_re_records_seamlessly() {
    assert_lru_byte_budget_caps_retained_bytes(headless_tiny_skia, "tiny-skia");
}

#[test]
fn steady_state_scene_planning_runs_at_most_once_per_frame() {
    assert_steady_state_planning_runs_at_most_once_per_frame(headless_tiny_skia, "tiny-skia");
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 128)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn scrolled_past_200_large_rows_evict_and_re_record_on_scroll_back() {
        assert_scrolled_past_large_rows_evict(headless_wgpu, "wgpu", 200);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn scrolled_past_2000_large_rows_stay_bounded_in_textures_and_bytes() {
        assert_scrolled_past_large_rows_evict(headless_wgpu, "wgpu", 2_000);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn scrolled_past_clipped_and_filtered_rows_evict_masks_and_textures() {
        assert_clipped_and_filtered_rows_evict_masks_and_textures(headless_wgpu, "wgpu");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn lru_byte_budget_caps_retained_bytes_and_re_records_seamlessly() {
        assert_lru_byte_budget_caps_retained_bytes(headless_wgpu, "wgpu");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn steady_state_scene_planning_runs_at_most_once_per_frame() {
        assert_steady_state_planning_runs_at_most_once_per_frame(headless_wgpu, "wgpu");
    }
}
