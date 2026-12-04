//! Build round PERF (D103 follow-up): a pane whose backdrop filter is drawn
//! under content of its own, not minified, at rest. Its full-resolution
//! filtered backdrop is read only when the pane's surface is recorded; once
//! that surface is reused nothing composites the backdrop, and the store
//! used to let it go at every frame boundary, so `prepare_backdrop` recorded
//! and filtered the unchanged backdrop again every frame (the overview's
//! Filters page: 5 filter passes a frame at rest). An unchanged backdrop
//! must be filtered once, then never while nothing changes, with every
//! frame's bytes unchanged.
//!
//! The overview's case is the rounded (grouped) pane, scenes 4 and 5: seen
//! failing with the keep off (`[1, 0, 1, 1, 1, …]` filter runs, review
//! round GLASS, `rvg/ff1-off.log`), green with it. Scenes 0–3 (ungrouped:
//! `draw_backdrop` composites the picture every frame) were green either
//! way and stay as guards.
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
    canonical_software_backdrop_filter_runs, headless_tiny_skia, texture_count,
};
use iced_texture_cache::{Renderer, container, layer, row, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const WINDOW: Size = Size::new(160.0, 120.0);

/// The legacy and canonical evaluators are disjoint execution paths.
/// Named GPU executions are already a subset of the canonical GPU total.
fn actual_backdrop_filter_runs() -> u64 {
    backdrop_filter_runs()
        + canonical_software_backdrop_filter_runs()
        + canonical_gpu_backdrop_filter_runs()
}

/// The scene, as is (`0`), inside one more layer (`1`), inside one more
/// layer that is itself filtered (`2`: a whole-page layer, as the
/// overview's fading scrollable is), or with the pane below the window's
/// bottom (`3`: out of view, as the overview's Filters pane is in a
/// 1024×768 window). `4` and `5`: `0` and `3` with a rounded pane, which
/// makes it a group (the overview's pane has `border_radius(16)`): its
/// backdrop is then read only when its group surface is recorded.
fn scene(wrap: u8) -> El<'static> {
    match wrap {
        0 => inner(10.0, 0.0),
        1 => layer(inner(10.0, 0.0)).into(),
        2 => layer(inner(10.0, 0.0))
            .filter(FilterList::new([Filter::Opacity(0.99)]))
            .into(),
        3 => inner(WINDOW.height + 20.0, 0.0),
        4 => inner(10.0, 16.0),
        _ => inner(WINDOW.height + 20.0, 16.0),
    }
}

/// Stripes, and over them (`top` down) a pane with content of its own (a
/// small opaque square), corners of `radius` and a backdrop filter chain,
/// as the overview's Filters page has.
fn inner(top: f32, radius: f32) -> El<'static> {
    let stripes = row((0..16).map(|i| {
        shape()
            .width(10.0)
            .height(top + 100.0)
            .fill(if i % 2 == 0 {
                Color::from_rgb(0.9, 0.2, 0.1)
            } else {
                Color::from_rgb(0.1, 0.3, 0.8)
            })
            .into()
    }));
    let content = container(
        shape()
            .width(30.0)
            .height(20.0)
            .fill(Color::from_rgb(0.2, 0.8, 0.3)),
    )
    .padding(12.0);
    let pane = layer(container(content).width(120.0).height(80.0))
        .border_radius(radius)
        .backdrop_filter(FilterList::new([
            Filter::Blur(Length::px(3.0)),
            Filter::Saturate(1.8),
            Filter::Brightness(1.2),
        ]));
    // The outer layer is the pane's backdrop root.
    layer(stack![
        stripes,
        container(pane).padding(iced::Padding {
            top,
            right: 10.0,
            bottom: 10.0,
            left: 10.0,
        })
    ])
    .into()
}

/// One frame of `element`: the cache to carry and the bytes drawn.
fn draw(
    renderer: &mut Renderer,
    cache: user_interface::Cache,
    element: El<'static>,
    frame: usize,
) -> (user_interface::Cache, Vec<u8>) {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(element, WINDOW, cache, renderer);
    let now = Instant::now() + Duration::from_millis(16 * (frame as u64 + 1));
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    renderer.reset(Rectangle::with_size(WINDOW));
    ui.draw(
        renderer,
        &iced::Theme::Light,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let cache = ui.into_cache();
    let shot = renderer.screenshot(
        Size::new(WINDOW.width as u32, WINDOW.height as u32),
        1.0,
        Color::WHITE,
    );
    (cache, shot)
}

/// `count` frames: per frame, the backdrop filter runs and the bytes drawn.
fn frames(renderer: fn() -> Renderer, wrap: u8, count: usize) -> Vec<(u64, Vec<u8>)> {
    let mut renderer = renderer();
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    for frame in 0..count {
        let before = actual_backdrop_filter_runs();
        let (next, shot) = draw(&mut renderer, cache, scene(wrap), frame);
        cache = next;
        out.push((actual_backdrop_filter_runs() - before, shot));
    }
    out
}

/// D88's reclamation: the kept picture goes with its pane. A rounded pane
/// drawn for a while, then a scene without it, holds as many textures as
/// that scene drawn from the start. A guard, not fail-first: with
/// `release_all` leaving the picture unevictable it stays green, as the
/// dropped layer's handles free their textures themselves.
fn assert_a_dropped_pane_lets_its_backdrop_go(renderer: fn() -> Renderer) {
    let bare = || -> El<'static> {
        layer(
            shape()
                .width(160.0)
                .height(110.0)
                .fill(Color::from_rgb(0.9, 0.2, 0.1)),
        )
        .into()
    };
    let mut after = renderer();
    let mut cache = user_interface::Cache::default();
    for frame in 0..5 {
        cache = draw(&mut after, cache, scene(4), frame).0;
    }
    for frame in 5..12 {
        cache = draw(&mut after, cache, bare(), frame).0;
    }
    let mut fresh = renderer();
    let mut cache = user_interface::Cache::default();
    for frame in 0..7 {
        cache = draw(&mut fresh, cache, bare(), frame).0;
    }
    let (after, fresh) = (texture_count(&after), texture_count(&fresh));
    println!("textures after the pane went: {after}, drawn bare from the start: {fresh}");
    assert_eq!(after, fresh, "the dropped pane's textures are let go");
}

fn assert_a_backdrop_at_rest_is_filtered_once(renderer: fn() -> Renderer) {
    let mut red = Vec::new();
    for wrap in [0, 1, 2, 3, 4, 5] {
        let frames = frames(renderer, wrap, 10);
        let runs: Vec<u64> = frames.iter().map(|(runs, _)| *runs).collect();
        println!("backdrop at rest, wrap {wrap}: backdrop filter runs per frame {runs:?}");
        // Wraps 3/5 put the entire Reader at y=140..220, below the
        // 120-pixel window. They have no named consumer or enclosing CSS
        // filter: clipping the Root reader can legitimately avoid F.
        // The other wraps require visible F (including wrap 2's group).
        if matches!(wrap, 0 | 1 | 2 | 4) {
            assert!(
                runs.iter().sum::<u64>() >= 1,
                "wrap {wrap}: the demanded backdrop was filtered: {runs:?}"
            );
        }
        if !runs[3..].iter().all(|runs| *runs == 0) {
            red.push(format!("wrap {wrap}: filtered again at rest: {runs:?}"));
        }
        let settled = &frames[3].1;
        for (frame, (_, shot)) in frames.iter().enumerate().skip(3) {
            assert_eq!(
                shot, settled,
                "wrap {wrap}: frame {frame} draws what frame 3 did"
            );
        }
    }
    assert!(
        red.is_empty(),
        "an unchanged backdrop is filtered again: {red:?}"
    );
}

#[test]
fn a_backdrop_at_rest_is_filtered_once() {
    assert_a_backdrop_at_rest_is_filtered_once(headless_tiny_skia);
}

#[test]
fn a_dropped_pane_lets_its_backdrop_go() {
    assert_a_dropped_pane_lets_its_backdrop_go(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
fn gpu() -> Renderer {
    iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
    })
    .expect("a GPU adapter is available")
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_backdrop_at_rest_is_filtered_once() {
    assert_a_backdrop_at_rest_is_filtered_once(gpu);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_dropped_pane_lets_its_backdrop_go() {
    assert_a_dropped_pane_lets_its_backdrop_go(gpu);
}
