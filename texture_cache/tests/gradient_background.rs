//! Synchronous first-frame GPU gradient rendering: with CPU-baked linear-sRGB
//! ramps and a single static WGSL shader, every gradient compiles synchronously
//! on first draw with zero background compiler threads, zero CPU raster
//! handoff, and deterministic pixels from frame 1 — directly and inside cached
//! layers.
#![cfg(feature = "wgpu")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::futures::futures::executor::block_on;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, Extent, Gradient, HueMethod, Interpolation, PolarSpace, Position, RadialShape,
    RectangularSpace,
};
use iced_texture_cache::{Layer, Renderer, TextureCache, gradient, testing};

type El<'a> = iced_texture_cache::Element<'a, ()>;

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

/// Every gradient shape and colour space draws identically from its very first
/// frame — no background pipeline build or second-frame handoff — both directly
/// and inside a cached layer.
#[test]
#[ignore = "needs a GPU adapter"]
fn static_gradient_pipeline_renders_immediately_on_first_frame() {
    let before_raster_pixels = testing::gradient_raster_pixels();
    for layered in [false, true] {
        let mut gpu = headless_wgpu();
        let layer = TextureCache::new();
        let mut ui = None;
        for which in 0..9 {
            let root = |w| {
                if layered {
                    Layer::with_cache(layer.clone(), fill(w)).into()
                } else {
                    fill(w)
                }
            };
            let first = frame(&mut gpu, &mut ui, root(which));
            let second = frame(&mut gpu, &mut ui, root(which));
            assert_eq!(
                first, second,
                "layered {layered} fill {which}: first and second frame must match identically"
            );
            assert!(
                first.chunks(4).any(|p| p[..3] != [0, 0, 0]),
                "layered {layered} fill {which}: painted non-empty pixels"
            );
        }
    }
    assert_eq!(
        testing::gradient_raster_pixels(),
        before_raster_pixels,
        "GPU gradients must not fall back to CPU rasterisation"
    );
}
