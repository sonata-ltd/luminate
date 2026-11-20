#![doc = include_str!("../README.md")]

mod ancestors;
mod blur;
mod cached;
#[cfg(feature = "wgpu")]
mod composite;
mod compositor;
mod content_stack;
mod filter;
mod frosted;
mod geometry;
mod morph;
mod pager;
mod radial;
mod reaction;
mod record;
mod renderer;
#[cfg(any(feature = "tiny-skia", test))]
mod resample;
#[cfg(all(test, feature = "tiny-skia"))]
mod test_support;
mod texture_cache;
mod warp;

#[cfg(not(any(feature = "wgpu", feature = "tiny-skia")))]
compile_error!(
    "iced_texture_cache needs at least one backend: enable the `wgpu` or the `tiny-skia` \
     feature (or both)"
);

pub use iced_animate;
/// 2D transforms: `iced_animate::transform`, re-exported, so a host
/// compositing through this crate names the same types it places and
/// hit-tests with.
pub use iced_animate::transform;

pub use cached::{Cached, PixelSnap, cached};
pub use compositor::Compositor;
pub use content_stack::{ContentStack, content_stack};
pub use filter::{FilterQuality, filter_quality, set_filter_quality};
pub use frosted::{Frosted, frosted};
pub use morph::{Morph, MorphFrame, MorphPath};
pub use pager::{Pager, pager};
pub use radial::{Radial, RadialCache, RadialGradient, RadialRenderer, radial_gradient};
pub use record::{Composite, Frost, Record, TextureRenderer};
pub use renderer::{Backend, Renderer};
pub use texture_cache::{TextureCache, TextureCacheId};
pub use warp::{Corner, Genie, GenieShape, MAX_STRETCH_POWER, Warp};

// The halves are nameable because the aliases mention them, but they have
// no public constructors: use `Renderer`/`Compositor`.
#[doc(hidden)]
#[cfg(feature = "tiny-skia")]
pub use compositor::TinySkiaCompositor;
#[doc(hidden)]
#[cfg(feature = "wgpu")]
pub use compositor::WgpuCompositor;
#[doc(hidden)]
#[cfg(feature = "tiny-skia")]
pub use renderer::TinySkiaRenderer;
#[doc(hidden)]
#[cfg(feature = "wgpu")]
pub use renderer::WgpuRenderer;

/// An iced element rendered by this crate's [`Renderer`].
pub type Element<'a, Message, Theme = iced_core::Theme> =
    iced_core::Element<'a, Message, Theme, Renderer>;

/// Test scaffolding shared with downstream crates' tests. Not part of the
/// stable API.
#[doc(hidden)]
pub mod testing {
    /// A software [`Renderer`](crate::Renderer) with cache storage that
    /// needs neither a GPU nor an async executor: record, composite and
    /// `iced_core::renderer::Headless::screenshot` all work on it.
    #[must_use]
    #[cfg(feature = "tiny-skia")]
    pub fn headless_tiny_skia() -> crate::Renderer {
        crate::renderer::headless_tiny_skia()
    }

    /// The page placement a [`Pager`](crate::Pager) computes for one sliding
    /// frame, so tests can measure a policy without driving a whole widget.
    #[must_use]
    pub fn pager_page_bounds(
        filter: crate::FilterQuality,
        mode: crate::PixelSnap,
        page: iced_core::Rectangle,
        pager: iced_core::Rectangle,
        scale: f32,
    ) -> iced_core::Rectangle {
        crate::geometry::pager_page_bounds(filter, mode, page, pager, scale)
    }

    /// Blurs the renderer's store has run since it was created. Diagnostics
    /// only, for tests that assert a settled frame re-blurs nothing.
    #[must_use]
    pub fn blur_count(renderer: &crate::Renderer) -> u64 {
        crate::renderer::blur_count(renderer)
    }

    /// Derived blur textures the renderer's store is holding. Diagnostics
    /// only.
    #[must_use]
    pub fn derived_len(renderer: &crate::Renderer) -> usize {
        crate::renderer::derived_len(renderer)
    }

    /// Composites the software renderer's store has resampled since it was
    /// created; `0` on wgpu, which resamples on the GPU. Diagnostics only,
    /// for tests that assert a resting composite is not resampled again.
    #[must_use]
    pub fn resample_count(renderer: &crate::Renderer) -> u64 {
        crate::renderer::resample_count(renderer)
    }
}
