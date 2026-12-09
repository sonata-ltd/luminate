//! Headless renderers for tests.
//!
//! A `wgpu` renderer takes its share of the cross-process GPU budget
//! (`iced_texture_cache::testing::gpu_permit`, opted into with
//! `LUMINATE_GPU_PERMITS`) when it is built and holds it until it is
//! dropped. The adapter is whatever wgpu picks under the environment: set
//! `VK_ICD_FILENAMES` (Vulkan: lavapipe, Intel, …) or `WGPU_BACKEND=gl`.
//! Every GPU test is `#[ignore]`d (needs an adapter) and runs in the GPU
//! tier.

use iced_core::renderer::Headless;
use iced_texture_cache::Renderer;
use iced_texture_cache::testing::gpu_permit;

/// Video memory a test's device is expected to use when it does not say,
/// in MiB.
pub const DEFAULT_MIB: u64 = 160;

/// A headless `wgpu` renderer, expected to use `mib` MiB of video memory.
///
/// # Panics
/// If no adapter is available.
pub fn wgpu(mib: u64) -> Renderer {
    gpu_permit::with_device_mib(mib, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
    })
}

/// A headless `wgpu` renderer for the running test: `table` gives the video
/// memory of the tests that need more than `default` MiB, keyed by the end
/// of the test's path (`gpu::levels_meet_without_a_seam`), so a test keeps
/// its entry when the module it sits in moves.
pub fn wgpu_for(table: &[(&str, u64)], default: u64) -> Renderer {
    wgpu(mib_for(table, default))
}

/// What `table` gives the test running on this thread (libtest and nextest
/// name a test's thread after its path), or `default`.
pub fn mib_for(table: &[(&str, u64)], default: u64) -> u64 {
    let thread = std::thread::current();
    let name = thread.name().unwrap_or_default();
    table
        .iter()
        .find(|(test, _)| name == *test || name.ends_with(&format!("::{test}")))
        .map_or(default, |(_, mib)| *mib)
}

/// A headless `wgpu` renderer expected to use the budget's default video
/// memory (`LUMINATE_GPU_DEVICE_MIB`, else
/// [`gpu_permit::DEFAULT_DEVICE_MIB`]): for tests that draw only small
/// textures.
///
/// # Panics
/// If no adapter is available.
pub fn wgpu_default() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

/// A headless `tiny-skia` renderer.
pub fn tiny_skia() -> Renderer {
    iced_texture_cache::testing::headless_tiny_skia()
}
