//! Representative wgpu workloads timed two ways — whole frames by
//! the wall clock (screenshot included: what a frame costs end to end), and
//! the crate's own passes by GPU timestamps (`testing::gpu_timestamps`,
//! collected asynchronously by `testing::take_gpu_timings`). Measurements
//! only: every test is `#[ignore]`d and asserts nothing but that timings
//! arrive. The nightly tier runs them; one adapter at a time by hand:
//! `cargo nextest run -p iced_texture_cache --run-ignored all --no-capture
//! -E 'test(/^nightly::perf::/)'`.
//!
//! Each workload is measured on a renderer WITHOUT timestamps (the wall
//! clock, no instrumentation) and on one WITH them (the per-pass GPU times,
//! and the wall clock again: the difference is the instrumentation's cost).
//! Rounds are repeated; medians and the spread (min..max of the rounds'
//! medians) are printed, as other work may share the machine.
#![cfg(feature = "wgpu")]
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::collections::BTreeMap;
use std::sync::Arc;

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Rectangle, Size};
use iced_texture_cache::iced_animate::gradient::{Gradient, LineOffset, Side};
use iced_texture_cache::iced_animate::transform::Matrix3d;
use iced_texture_cache::testing::{GpuTiming, gpu_timestamps, take_gpu_timings, times_passes};
use iced_texture_cache::{
    Composite, ContextPlane, FilterQuality, GradientCache, GradientPaint, GradientRenderer as _,
    Renderer, TextureCache, TextureRenderer as _,
};

const W: u32 = 1024;
const H: u32 = 768;

fn headless(timestamps: bool) -> Renderer {
    gpu_timestamps(timestamps);
    let renderer = luminate_testkit::gpu::wgpu(64);
    gpu_timestamps(false);
    renderer
}

/// Timing pairs are process-global (`take_gpu_timings` takes every
/// test's): the tests that read them run one at a time.
static TIMINGS: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn whole() -> Rectangle {
    Rectangle::with_size(Size::new(W as f32, H as f32))
}

/// `n` full-frame layers, each one colour with a darker band (so a read
/// is not of one constant texel), recorded once.
fn layers(renderer: &mut Renderer, n: usize) -> Vec<TextureCache> {
    let target = whole();
    (0..n)
        .map(|i| {
            let cache = TextureCache::new();
            let _ = renderer.record(&cache, Size::new(W, H), 1.0, |r| {
                r.fill_quad(
                    Quad {
                        bounds: target,
                        ..Quad::default()
                    },
                    Color::from_rgb8((i * 29 % 256) as u8, (i * 71 % 256) as u8, 200),
                );
                for k in 0..16 {
                    r.fill_quad(
                        Quad {
                            bounds: Rectangle::new(
                                iced_core::Point::new(k as f32 * 64.0 + 7.0, 0.0),
                                Size::new(23.0, H as f32),
                            ),
                            ..Quad::default()
                        },
                        Color::from_rgba8(20, (k * 13 % 256) as u8, 90, 0.7),
                    );
                }
            });
            cache
        })
        .collect()
}

/// A workload: what one frame draws (the screenshot is the measurement's).
type Frame<'a> = Box<dyn FnMut(&mut Renderer) + 'a>;

fn flat_layers(caches: &[TextureCache], quality: FilterQuality, at: (f32, f32)) -> Frame<'_> {
    Box::new(move |renderer: &mut Renderer| {
        let target = whole();
        let bounds = Rectangle::new(iced_core::Point::new(at.0, at.1), target.size());
        for (i, cache) in caches.iter().enumerate() {
            let opacity = if i == 0 { 1.0 } else { 0.5 };
            renderer.draw_cached(
                cache,
                bounds,
                bounds,
                target,
                Composite::new(quality).opacity(opacity),
            );
        }
    })
}

fn context_layers(caches: &[TextureCache]) -> Frame<'_> {
    let target = whole();
    let planes: Vec<ContextPlane> = caches
        .iter()
        .enumerate()
        .map(|(i, cache)| {
            let mut plane = ContextPlane::new(cache.clone(), target, target, Matrix3d::IDENTITY);
            plane.opacity = if i == 0 { 1.0 } else { 0.5 };
            plane
        })
        .collect();
    Box::new(move |renderer: &mut Renderer| {
        renderer.draw_context(&planes, whole());
    })
}

fn gradients(n: usize) -> Frame<'static> {
    let colours = [
        Color::from_rgba(0.9, 0.2, 0.1, 0.3),
        Color::from_rgba(0.1, 0.8, 0.3, 0.4),
        Color::from_rgba(0.2, 0.3, 0.9, 0.5),
        Color::from_rgba(0.7, 0.7, 0.1, 0.35),
        Color::from_rgba(0.5, 0.1, 0.6, 0.45),
        Color::from_rgba(0.1, 0.6, 0.6, 0.3),
        Color::from_rgba(0.8, 0.4, 0.2, 0.55),
        Color::from_rgba(0.3, 0.3, 0.3, 0.25),
    ];
    Box::new(move |renderer: &mut Renderer| {
        let rect = whole();
        for (i, colour) in colours.iter().take(n).enumerate() {
            let g = Gradient::linear(Side::Right)
                .stop_at(*colour, LineOffset::px(0.0))
                .stop_at(
                    Color::from_rgba(0.1, 0.2, (i as f32) / 8.0, 0.8),
                    LineOffset::px(1.0),
                );
            let resolved = Arc::new(g.resolve(rect.size()).expect("valid"));
            let paint = GradientPaint::new(resolved, rect)
                .with_gradient_box(rect)
                .with_dither(false);
            renderer.draw_gradient(&paint, &GradientCache::default());
        }
    })
}

/// A pane of frosted glass (blur radius 12) of 600×400 over a cached
/// 1024×768 source of coloured bands; `moving`: a new source every frame
/// (one band's colour changed), so it records again and the glass filters
/// again.
fn glass(moving: bool) -> Frame<'static> {
    use iced::advanced::renderer::Style;
    use iced::{Event, Length, Theme, mouse, window};
    use iced_animate::widget::shape;
    use iced_test::runtime::user_interface::{self, UserInterface};
    use iced_texture_cache::{Layer, frosted, stack};

    let mut source = TextureCache::new();
    let mut cache = Some(user_interface::Cache::default());
    let mut tick = 0_u32;
    let mut now = iced::time::Instant::now();
    Box::new(move |renderer: &mut Renderer| {
        tick += 1;
        now += std::time::Duration::from_millis(16);
        if moving {
            source = TextureCache::new();
        }
        let bands: Vec<iced_texture_cache::Element<'_, ()>> = (0..16_u32)
            .map(|k| {
                let shift = if moving && k == 3 { tick % 200 } else { 0 };
                shape()
                    .width(64.0)
                    .height(Length::Fill)
                    .fill(Color::from_rgb8(
                        (k * 37 % 256) as u8,
                        ((k * 91 + shift) % 256) as u8,
                        (255 - k * 11) as u8,
                    ))
                    .into()
            })
            .collect();
        let content = iced::widget::Row::with_children(bands);
        let element: iced_texture_cache::Element<'_, ()> = stack![
            Layer::with_cache(source.clone(), content),
            frosted(source.clone())
                .radius(12.0)
                .width(600.0)
                .height(400.0),
        ]
        .into();
        let mut ui: UserInterface<'_, (), Theme, Renderer> = UserInterface::build(
            element,
            Size::new(W as f32, H as f32),
            cache.take().expect("returned every frame"),
            renderer,
        );
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut iced::advanced::clipboard::Null,
            &mut Vec::new(),
        );
        ui.draw(
            renderer,
            &Theme::Light,
            &Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = Some(ui.into_cache());
    })
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// `rounds` rounds of `frames` frames after a warm-up: per round the median
/// wall clock of a frame (ms), and, with timestamps, the GPU time per frame
/// of each pass kind (ms, summed over the frame's passes of that kind) and
/// the passes per frame.
/// Per pass kind: its GPU milliseconds per round, and passes per frame.
type PassTimes = BTreeMap<&'static str, (Vec<f64>, usize)>;

fn run(
    renderer: &mut Renderer,
    frame: &mut Frame<'_>,
    rounds: usize,
    frames: usize,
) -> (Vec<f64>, PassTimes) {
    let shot = |renderer: &mut Renderer, frame: &mut Frame<'_>| {
        renderer.reset(whole());
        frame(renderer);
        let _ = Headless::screenshot(renderer, Size::new(W, H), 1.0, Color::WHITE);
    };
    for _ in 0..3 {
        shot(renderer, frame);
    }
    let _ = drain();
    let mut walls = Vec::new();
    let mut passes: BTreeMap<&'static str, (Vec<f64>, usize)> = BTreeMap::new();
    for _ in 0..rounds {
        let mut times = Vec::new();
        for _ in 0..frames {
            let start = std::time::Instant::now();
            shot(renderer, frame);
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        walls.push(median(&mut times));
        let mut sums: BTreeMap<&'static str, (f64, usize)> = BTreeMap::new();
        for timing in drain() {
            let entry = sums.entry(timing.pass).or_default();
            entry.0 += timing.nanoseconds;
            entry.1 += 1;
        }
        for (pass, (ns, count)) in sums {
            let entry = passes.entry(pass).or_default();
            entry.0.push(ns / 1e6 / frames as f64);
            entry.1 = count / frames;
        }
    }
    (walls, passes)
}

/// Every timing recorded so far (the frames were submitted and waited for
/// by their screenshots): asks, then polls until none is pending.
fn drain() -> Vec<GpuTiming> {
    let mut all = Vec::new();
    for _ in 0..1000 {
        let (taken, pending, failed) = take_gpu_timings();
        assert_eq!(failed, 0, "a timestamp readback failed");
        all.extend(taken);
        if pending == 0 {
            return all;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("timestamps still pending after a second");
}

fn spread(values: &[f64]) -> String {
    let mut sorted = values.to_vec();
    let m = median(&mut sorted);
    format!(
        "{m:.3} [{:.3}..{:.3}]",
        sorted.first().copied().unwrap_or(f64::NAN),
        sorted.last().copied().unwrap_or(f64::NAN)
    )
}

fn measure(
    name: &str,
    plain: &mut Renderer,
    timed: &mut Renderer,
    make: &dyn Fn(&mut Renderer) -> Frame<'static>,
) {
    let rounds = std::env::var("PERF_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let frames = 10;
    let mut frame = make(plain);
    let (walls, _) = run(plain, &mut frame, rounds, frames);
    drop(frame);
    let mut frame = make(timed);
    let (timed_walls, passes) = run(timed, &mut frame, rounds, frames);
    println!(
        "{name}: wall ms/frame {} (with timestamps {})",
        spread(&walls),
        spread(&timed_walls)
    );
    let mut total = vec![0.0; rounds];
    for (pass, (per_frame, count)) in &passes {
        for (sum, ms) in total.iter_mut().zip(per_frame) {
            *sum += ms;
        }
        println!(
            "    {pass:<24} {count:>3} passes/frame  gpu ms/frame {}",
            spread(per_frame)
        );
    }
    if !passes.is_empty() {
        println!(
            "    {:<24}                    gpu ms/frame {}",
            "all timed passes",
            spread(&total)
        );
    }
}

mod gpu {
    use super::*;

    /// The workloads: BLEND's 9-layer scene flat and as one 3D context,
    /// one full-window layer at a fractional place by each kernel (fractional placement),
    /// eight full-frame gradients.
    #[test]
    #[ignore = "nightly: a measurement; needs a GPU adapter"]
    fn measure_workloads() {
        let _timings = TIMINGS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut plain = headless(false);
        let mut timed = headless(true);
        assert!(!times_passes(&plain), "no timestamps without the hook");
        println!("timestamps: {}", times_passes(&timed));

        // Caches are per renderer (each records its own).
        let only = std::env::var("PERF_ONLY").ok();
        let wanted = |name: &str| only.as_deref().is_none_or(|only| name.contains(only));
        let leak = |caches: Vec<TextureCache>| -> &'static [TextureCache] {
            Box::leak(caches.into_boxed_slice())
        };

        if wanted("flat9-bilinear-whole") {
            measure("flat9-bilinear-whole", &mut plain, &mut timed, &|r| {
                flat_layers(leak(layers(r, 9)), FilterQuality::Bilinear, (0.0, 0.0))
            });
        }
        if wanted("flat9-catmull-fraction") {
            measure("flat9-catmull-fraction", &mut plain, &mut timed, &|r| {
                flat_layers(leak(layers(r, 9)), FilterQuality::CatmullRom, (0.37, 0.61))
            });
        }
        if wanted("flat9-bilinear-fraction") {
            measure("flat9-bilinear-fraction", &mut plain, &mut timed, &|r| {
                flat_layers(leak(layers(r, 9)), FilterQuality::Bilinear, (0.37, 0.61))
            });
        }
        if wanted("context9") {
            measure("context9", &mut plain, &mut timed, &|r| {
                context_layers(leak(layers(r, 9)))
            });
        }
        if wanted("one-catmull-fraction") {
            measure("one-catmull-fraction", &mut plain, &mut timed, &|r| {
                flat_layers(leak(layers(r, 1)), FilterQuality::CatmullRom, (0.37, 0.61))
            });
        }
        if wanted("one-bilinear-fraction") {
            measure("one-bilinear-fraction", &mut plain, &mut timed, &|r| {
                flat_layers(leak(layers(r, 1)), FilterQuality::Bilinear, (0.37, 0.61))
            });
        }
        if wanted("gradients8") {
            measure("gradients8", &mut plain, &mut timed, &|_| gradients(8));
        }
        if wanted("glass-static") {
            measure("glass-static", &mut plain, &mut timed, &|_| glass(false));
        }
        if wanted("glass-moving") {
            measure("glass-moving", &mut plain, &mut timed, &|_| glass(true));
        }
        if wanted("empty") {
            measure("empty", &mut plain, &mut timed, &|_| {
                Box::new(|_: &mut Renderer| {})
            });
        }
    }

    /// With the hook, the passes the crate records itself (the filter
    /// executor's, here a glass's blur) come back timed, asynchronously and
    /// positive; without it, none. Composites, 3D contexts and gradients are
    /// primitives drawn inside iced's own render pass, which stock iced creates
    /// without `timestamp_writes`: they are not timed, and a frame of only them
    /// yields no timings.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn timed_passes_come_back_asynchronously() {
        let _timings = TIMINGS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut timed = headless(true);
        if !times_passes(&timed) {
            println!("the adapter has no timestamp queries: nothing to check");
            return;
        }
        let caches = layers(&mut timed, 2);
        let _ = drain();
        let frame = |renderer: &mut Renderer| {
            renderer.reset(whole());
            flat_layers(&caches, FilterQuality::CatmullRom, (0.5, 0.25))(renderer);
            context_layers(&caches)(renderer);
            gradients(1)(renderer);
            let _ = Headless::screenshot(renderer, Size::new(W, H), 1.0, Color::WHITE);
        };
        frame(&mut timed);
        let timings = drain();
        assert!(
            timings.is_empty(),
            "passes inside iced's render pass are not timed: {timings:?}"
        );

        // The glass's first frames run its filter (the pane reads its source
        // once that is published, a frame after it is first recorded).
        let mut glass = glass(false);
        let mut timings = Vec::new();
        for _ in 0..3 {
            timed.reset(whole());
            glass(&mut timed);
            let _ = Headless::screenshot(&mut timed, Size::new(W, H), 1.0, Color::WHITE);
            timings.extend(drain());
        }
        assert!(
            timings.iter().any(|t| t.pass.starts_with("filter ")),
            "the glass's filter passes are timed: {timings:?}"
        );
        assert!(timings.iter().all(|t| t.nanoseconds > 0.0), "{timings:?}");

        let mut plain = headless(false);
        assert!(!times_passes(&plain));
        let caches = layers(&mut plain, 2);
        plain.reset(whole());
        flat_layers(&caches, FilterQuality::CatmullRom, (0.5, 0.25))(&mut plain);
        let _ = Headless::screenshot(&mut plain, Size::new(W, H), 1.0, Color::WHITE);
        assert!(
            drain().is_empty(),
            "a renderer without the hook times nothing"
        );
    }
}
