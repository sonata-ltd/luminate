//! Many threads building headless renderers at once, each probing wgpu:
//! the probe is serialised, so the Vulkan loader, which crashes on
//! concurrent `vkCreateInstance`, is never entered twice at once.
#![cfg(feature = "wgpu")]

use iced::advanced::renderer::Headless;
use iced::{Font, Pixels};
use iced_texture_cache::Renderer;

#[test]
#[ignore = "probes the GPU driver"]
fn parallel_headless_renderers_probe_wgpu_one_at_a_time() {
    let threads: Vec<_> = (0..16)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..4 {
                    let renderer = iced_test::futures::futures::executor::block_on(
                        <Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), None),
                    );
                    assert!(renderer.is_some());
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().expect("no thread crashed");
    }
}
