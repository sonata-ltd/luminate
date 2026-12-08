//! Capture and replay of display lists on the stock renderers.
//!
//! `TextureRenderer` is sealed (see its docs: a `compile_fail` example shows
//! an outside implementation is refused), so only the crate's own backends
//! capture and replay; each replays only what it captured itself.
#![cfg(feature = "tiny-skia")]

use iced_core::{Color, Rectangle, Renderer, Size, renderer::Quad};
use iced_texture_cache::TextureRenderer;

#[test]
fn the_software_backend_replays_its_own_complete_lists() {
    let mut stock = iced_texture_cache::testing::headless_tiny_skia();
    let bounds = Rectangle::with_size(Size::new(21.0, 10.0));
    let quad = Quad {
        bounds,
        ..Quad::default()
    };
    let list = stock.capture(|r| {
        r.with_layer(bounds, |r| {
            let inner = r.capture(|r| r.fill_quad(quad, Color::BLACK));
            assert!(r.replay(&inner));
        });
    });
    assert!(list.is_replayable());
    assert!(stock.replay(&list.clone()));
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn stock_backends_reject_each_others_recordings() {
    use iced_core::renderer::Headless;
    use iced_texture_cache::{Backend, Renderer as StockRenderer};

    let mut gpu = iced_test::futures::futures::executor::block_on(StockRenderer::new(
        iced_core::Font::DEFAULT,
        iced_core::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available");
    let mut cpu = iced_texture_cache::testing::headless_tiny_skia();
    assert_eq!(gpu.backend(), Backend::Wgpu);
    let gpu_list = gpu.capture(|r| r.fill_quad(Quad::default(), Color::WHITE));
    let cpu_list = cpu.capture(|r| r.fill_quad(Quad::default(), Color::WHITE));
    assert!(!gpu.replay(&cpu_list));
    assert!(!cpu.replay(&gpu_list));
    assert!(gpu.replay(&gpu_list));
    assert!(cpu.replay(&cpu_list));
}
