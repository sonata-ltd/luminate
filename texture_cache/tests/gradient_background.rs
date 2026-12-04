//! Gradient pipelines built in the background (decision 4, 2026-12-01): a
//! window's renderer draws a gradient whose pipeline is not built yet from
//! the CPU's raster while a thread builds it, and the build wakes the
//! application (`wake_on_pipelines`, `pipeline_wakes`), whose redraw draws
//! it through the pipeline. A headless renderer builds at once.
//!
//! Headless renderers here build in the background through
//! `testing::build_gradient_pipelines_in_background`, as a window's does.
//! The whole path, step by step: the first frame is the CPU's raster (the
//! bytes of the CPU fallback, a store of no vectors) and a build started;
//! `wake_on_pipelines`' task yields `RedrawAll` when it is over (iced
//! redraws every window on it: `iced_winit` 0.14.1 `lib.rs:1682-1686`);
//! the next frame — `RedrawRequested`, then draw, as iced runs it — takes
//! the pipeline and starts the draw's CPU share (`edges.rs`) on a thread of
//! its own, drawing the same raster again; the share wakes the application
//! in turn, and the frame after is the shader's, byte for byte the frame of
//! a renderer that built the pipeline at once. Drawn directly, and inside a
//! cached layer (which must record again: its texture held the raster).
#![cfg(feature = "wgpu")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::futures::futures::{StreamExt as _, executor::block_on};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, Extent, Gradient, HueMethod, Interpolation, PolarSpace, Position, RadialShape,
    RectangularSpace,
};
use iced_texture_cache::{Renderer, TextureCache, cached, gradient, testing};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory: none.
const GPU_MIB: &[(&str, u64)] = &[];

fn headless_wgpu() -> Renderer {
    testing::gpu_permit::weighted(GPU_MIB, 160, || {
        block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
    })
    .expect("a GPU adapter is available")
}

const SIZE: Size = Size::new(80.0, 48.0);

/// The fills tried, until one whose CPU raster and shader differ in bytes
/// on this adapter (most agree to the byte: the step is a few pixels).
fn fill(which: usize) -> El<'static> {
    let space = match which % 3 {
        0 => Interpolation::Polar(PolarSpace::Hsl, HueMethod::Longer),
        1 => Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer),
        _ => Interpolation::Rectangular(RectangularSpace::Oklab),
    };
    let g = match which / 3 {
        0 => Gradient::conic(Degrees(20.0), Position::center()),
        1 => Gradient::radial(RadialShape::circle(CircleSize::Extent(
            Extent::FarthestCorner,
        ))),
        _ => Gradient::linear(Degrees(30.0)),
    }
    .stop(Color::from_rgba(0.9, 0.3, 0.1, 0.8))
    .stop(Color::from_rgb(0.1, 0.3, 0.9))
    .stop(Color::from_rgba(0.2, 0.9, 0.4, 0.6))
    .with_interpolation(space);
    gradient(g)
        .border_radius(9.5)
        .width(79.5)
        .height(47.25)
        .into()
}

const FILLS: usize = 9;

/// Fill `which`, directly or inside a cached layer (one texture cache
/// across frames, as a window's view keeps it).
fn root(which: usize, layer: Option<&TextureCache>) -> El<'static> {
    match layer {
        Some(cache) => cached(cache.clone(), fill(which)).into(),
        None => fill(which),
    }
}

/// One frame of `root` as iced draws a window's: `RedrawRequested`, then
/// draw, read back over black. `cache` keeps the widget state from frame to
/// frame.
fn frame(
    renderer: &mut Renderer,
    cache: &mut Option<user_interface::Cache>,
    root: El<'_>,
) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, SIZE, cache.take().unwrap_or_default(), renderer);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(
            Instant::now() + Duration::from_millis(16),
        ))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    // One draw (at 1×, the scale a new renderer draws at): a second could
    // find the build over already (Mesa's disk cache makes a pipeline built
    // before nearly instant), which is not the frame the build started in.
    renderer.reset(Rectangle::with_size(SIZE));
    ui.draw(
        renderer,
        &iced::Theme::Light,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let shot = renderer.screenshot(
        Size::new(SIZE.width as u32, SIZE.height as u32),
        1.0,
        Color::BLACK,
    );
    *cache = Some(ui.into_cache());
    shot
}

/// The next item of `stream`, or a panic after two minutes (no build may
/// ever end: the test must fail, not hang).
fn next_within<S>(stream: S) -> S::Item
where
    S: iced_test::futures::futures::Stream + Unpin + Send + 'static,
    S::Item: Send + 'static,
{
    let (send, receive) = std::sync::mpsc::channel();
    let _ = std::thread::spawn(move || {
        let mut stream = stream;
        let _ = send.send(block_on(stream.next()));
    });
    receive
        .recv_timeout(Duration::from_secs(120))
        .expect("woken within two minutes")
        .expect("an item")
}

/// Resets the hooks however the test ends.
struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        testing::build_gradient_pipelines_in_background(false);
        testing::simulate_gradient_store_limit(None);
    }
}

/// The path, drawn directly and inside a cached layer.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_pipeline_built_in_the_background_replaces_the_cpu_raster_when_it_wakes_the_app() {
    let _reset = Reset;
    // What the shader draws (built at once, headless) and what the CPU's
    // raster draws (the store holds nothing), for the first fill whose
    // bytes tell them apart.
    let mut renderer = headless_wgpu();
    let (which, shader, raster) = (0..FILLS)
        .find_map(|which| {
            let shader = frame(&mut renderer, &mut None, root(which, None));
            testing::simulate_gradient_store_limit(Some(0));
            let raster = frame(&mut renderer, &mut None, root(which, None));
            testing::simulate_gradient_store_limit(None);
            (shader != raster).then_some((which, shader, raster))
        })
        .expect("a fill whose CPU raster differs from its shader");
    eprintln!(
        "fill {which}: {} of {} bytes differ between the raster and the shader",
        shader.iter().zip(&raster).filter(|(a, b)| a != b).count(),
        shader.len()
    );
    drop(renderer);
    let built_at_once = testing::gradient_background_builds();
    assert_eq!(built_at_once.0, 0, "a headless renderer builds at once");
    let layer = TextureCache::new();

    testing::build_gradient_pipelines_in_background(true);
    for layered in [false, true] {
        let layer = layered.then_some(&layer);
        let mut gpu = headless_wgpu();
        let mut ui = None;
        // Started with the application, as `iced_luminate`'s entry points
        // start it.
        let wakes =
            iced_test::runtime::task::into_stream(iced_texture_cache::wake_on_pipelines::<()>())
                .expect("a task that runs");
        let (builds, waits) = testing::gradient_background_builds();
        let first = frame(&mut gpu, &mut ui, root(which, layer));
        let (builds_after, waits_after) = testing::gradient_background_builds();
        assert_eq!(
            builds_after,
            builds + 1,
            "layered {layered}: one build started"
        );
        assert!(
            waits_after > waits,
            "layered {layered}: drawn while it builds"
        );
        assert_eq!(
            first, raster,
            "layered {layered}: the first frame is the CPU's raster"
        );
        if layered {
            // Real frame advances without preparing the recorded gradient.
            // Its widget tree and recorded source version remain live.
            for _ in 0..12 {
                gpu.reset(Rectangle::with_size(SIZE));
                let _ = gpu.screenshot(Size::new(80, 48), 1., Color::BLACK);
            }
        }
        // The build wakes the application: every window redraws.
        let action = next_within(wakes);
        assert!(
            matches!(
                action,
                iced_test::runtime::Action::Window(iced_test::runtime::window::Action::RedrawAll)
            ),
            "layered {layered}: the wake redraws every window"
        );
        // Direct and recorded draws retain the fallback until the exact
        // CPU share completes. Intermediate and final images deliberately
        // have separate exact references: their bytes can differ.
        let share_wakes =
            iced_test::runtime::task::into_stream(iced_texture_cache::wake_on_pipelines::<()>())
                .expect("a task that runs");
        let second = frame(&mut gpu, &mut ui, root(which, layer));
        assert_eq!(
            second, raster,
            "layered {layered}: the share's first frame still draws the CPU raster"
        );
        {
            // The share wakes the application in turn; the redraw draws it
            // through its pipeline.
            let action = next_within(share_wakes);
            assert!(
                matches!(
                    action,
                    iced_test::runtime::Action::Window(
                        iced_test::runtime::window::Action::RedrawAll
                    )
                ),
                "layered {layered}: the share's wake redraws every window"
            );
            let third = frame(&mut gpu, &mut ui, root(which, layer));
            assert_eq!(
                third, shader,
                "layered {layered}: the frame after the share's wake is the shader's"
            );
        }
        let (builds_end, waits_end) = testing::gradient_background_builds();
        assert_eq!(builds_end, builds_after, "layered {layered}: built once");
        assert_eq!(waits_end, waits_after, "layered {layered}: no more waits");
    }
}

/// The subscription an application adds by hand yields once per build.
#[test]
#[ignore = "needs a GPU adapter"]
fn the_subscription_yields_when_a_background_build_is_over() {
    let _reset = Reset;
    testing::build_gradient_pipelines_in_background(true);
    let mut gpu = headless_wgpu();
    let subscription = iced_texture_cache::pipeline_wakes();
    let mut recipes = iced_test::runtime::futures::subscription::into_recipes(subscription);
    assert_eq!(recipes.len(), 1);
    let recipe = recipes.remove(0);
    let items = recipe.stream(Box::pin(iced_test::futures::futures::stream::empty()));
    let _ = frame(&mut gpu, &mut None, root(0, None));
    next_within(items);
}
