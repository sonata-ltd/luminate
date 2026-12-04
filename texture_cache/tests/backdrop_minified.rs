//! D103: a pane's backdrop filter drawn minified is drawn from a reduced
//! level of its filtered backdrop (`draw_backdrop`, `filtered_mip`). The
//! full-resolution filtered backdrop is then not composited, so the store
//! lets it go at the frame boundary; it used to be recorded and filtered
//! again on the next frame just because it was gone, every frame at rest
//! (the D88 pattern, for backdrops). An unchanged backdrop must not run its
//! filter again: once on the first frames, then never while nothing
//! changes, with every frame's bytes unchanged. Grouped panes (rounded, or
//! with a member) read the full resolution through their group surface or
//! surface tiles: `prepare_backdrop` keeps it while the pane lives. Seen
//! failing without that keep (review round GLASS, `rvg/ff3-min-nokeep.log`:
//! rounded and member panes filtered every frame), green with it.
#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{
    backdrop_filter_runs, canonical_gpu_backdrop_filter_runs,
    canonical_software_backdrop_filter_runs, headless_tiny_skia,
};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, container, layer, row, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const WINDOW: Size = Size::new(160.0, 120.0);

/// The legacy and canonical evaluators are disjoint execution paths.
/// Named GPU executions are already a subset of the canonical GPU total.
fn actual_backdrop_filter_runs() -> u64 {
    backdrop_filter_runs()
        + canonical_software_backdrop_filter_runs()
        + canonical_gpu_backdrop_filter_runs()
}

/// How the pane is made: ungrouped with no members (`Plain`), a group by
/// its corners (`Rounded`), or with a member layer of its own (`Member`).
/// A grouped pane, or one with members, draws its backdrop into its group
/// surface (or surface tiles when minified), which reads the
/// full-resolution picture.
#[derive(Debug, Clone, Copy)]
enum Pane {
    Plain,
    Rounded,
    Member,
    /// Plain, with a CSS filter on the pane too (`draw_filtered` reads the
    /// full-resolution backdrop).
    Filtered,
}

/// Stripes, and over them a pane with a blurring backdrop filter, scaled by
/// `scale` (a quarter: drawn from a reduced level).
fn scene(scale: f32, kind: Pane) -> El<'static> {
    let stripes = row((0..16).map(|i| {
        shape()
            .width(10.0)
            .height(WINDOW.height)
            .fill(if i % 2 == 0 {
                Color::from_rgb(0.9, 0.2, 0.1)
            } else {
                Color::from_rgb(0.1, 0.3, 0.8)
            })
            .into()
    }));
    let content: El<'static> = match kind {
        Pane::Member => layer(
            container(
                shape()
                    .width(30.0)
                    .height(20.0)
                    .fill(Color::from_rgb(0.2, 0.8, 0.3)),
            )
            .width(120.0)
            .height(80.0),
        )
        .into(),
        _ => shape()
            .width(120.0)
            .height(80.0)
            .fill(Color::TRANSPARENT)
            .into(),
    };
    let radius = if matches!(kind, Pane::Rounded) {
        12.0
    } else {
        0.0
    };
    let css = if matches!(kind, Pane::Filtered) {
        FilterList::new([Filter::Blur(Length::px(1.0))])
    } else {
        FilterList::none()
    };
    let pane = layer(content)
        .border_radius(radius)
        .filter(css)
        .filter_quality(FilterQuality::Bilinear)
        .backdrop_filter(FilterList::new([Filter::Blur(Length::px(3.0))]))
        .transform(TransformList::new().scale(scale, scale))
        .transform_origin(TransformOrigin::TOP_LEFT);
    // The outer layer is the pane's backdrop root: its own plane (the
    // stripes) is what the pane reads.
    layer(stack![stripes, container(pane).padding(10.0)]).into()
}

/// `count` frames of `scene(scale)`: per frame, the backdrop filter runs
/// and the bytes drawn.
fn frames(renderer: fn() -> Renderer, scale: f32, kind: Pane, count: usize) -> Vec<(u64, Vec<u8>)> {
    frames_of(renderer, scale, &vec![kind; count])
}

/// One frame of `scene(scale, kind)` per entry of `kinds`, on one renderer.
fn frames_of(renderer: fn() -> Renderer, scale: f32, kinds: &[Pane]) -> Vec<(u64, Vec<u8>)> {
    let mut renderer = renderer();
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    for (frame, &kind) in kinds.iter().enumerate() {
        let before = actual_backdrop_filter_runs();
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(scene(scale, kind), WINDOW, cache, &mut renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame as u64 + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        let shot = renderer.screenshot(
            Size::new(WINDOW.width as u32, WINDOW.height as u32),
            1.0,
            Color::WHITE,
        );
        out.push((actual_backdrop_filter_runs() - before, shot));
    }
    out
}

fn assert_an_unchanged_backdrop_is_filtered_once(renderer: fn() -> Renderer) {
    let mut red = Vec::new();
    for kind in [Pane::Plain, Pane::Rounded, Pane::Member] {
        for scale in [0.25, 1.0] {
            check(renderer, scale, kind, &mut red);
        }
    }
    assert!(
        red.is_empty(),
        "an unchanged backdrop is filtered again at rest: {red:?}"
    );
}

fn check(renderer: fn() -> Renderer, scale: f32, kind: Pane, red: &mut Vec<String>) {
    {
        let frames = frames(renderer, scale, kind, 10);
        let runs: Vec<u64> = frames.iter().map(|(runs, _)| *runs).collect();
        println!("D103 {kind:?} scale {scale}: backdrop filter runs per frame {runs:?}");
        let total: u64 = runs.iter().sum();
        assert!(
            total >= 1,
            "{kind:?} scale {scale}: the backdrop was filtered: {runs:?}"
        );
        if !runs[3..].iter().all(|runs| *runs == 0) {
            red.push(format!("{kind:?} scale {scale}: {runs:?}"));
        }
        let settled = &frames[3].1;
        for (frame, (_, shot)) in frames.iter().enumerate().skip(3) {
            assert_eq!(
                shot, settled,
                "{kind:?} scale {scale}: frame {frame} draws what frame 3 did"
            );
        }
        // The pane drew something: the minified pane's bytes differ from
        // the stripes alone.
        assert!(
            settled
                .chunks(4)
                .zip(frames[0].1.chunks(4))
                .any(|(a, b)| a != b)
                || runs[0] > 0,
            "{kind:?} scale {scale}: the pane shows"
        );
    }
}

/// GATE's GL-R2: a minified pane at rest lets its full-resolution backdrop
/// go once a reduced level is kept (D103); a CSS filter turned on then
/// (`draw_filtered` reads the full resolution) must find it remade, not
/// gone: its frames equal the filtered pane drawn from the start. A guard:
/// green before any change, as a filter makes the pane a group
/// (`Cached::grouped`) and `level_kept` requires an ungrouped pane.
fn assert_a_filter_turned_on_at_rest_keeps_the_backdrop(renderer: fn() -> Renderer) {
    let mut kinds = vec![Pane::Plain; 6];
    kinds.extend([Pane::Filtered; 4]);
    let switched = frames_of(renderer, 0.25, &kinds);
    let fresh = frames(renderer, 0.25, Pane::Filtered, 4);
    assert_eq!(
        switched.last().map(|(_, shot)| shot),
        fresh.last().map(|(_, shot)| shot),
        "the pane filtered after a rest draws as filtered from the start"
    );
}

#[test]
fn an_unchanged_backdrop_is_filtered_once() {
    assert_an_unchanged_backdrop_is_filtered_once(headless_tiny_skia);
}

#[test]
fn a_filter_turned_on_at_rest_keeps_the_backdrop() {
    assert_a_filter_turned_on_at_rest_keeps_the_backdrop(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_filter_turned_on_at_rest_keeps_the_backdrop() {
    assert_a_filter_turned_on_at_rest_keeps_the_backdrop(|| {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    });
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_an_unchanged_backdrop_is_filtered_once() {
    assert_an_unchanged_backdrop_is_filtered_once(|| {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    });
}
