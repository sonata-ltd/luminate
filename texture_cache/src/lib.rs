#![doc = include_str!("../README.md")]

mod ancestors;
mod blur;
mod cached;
mod clip;
#[cfg(feature = "wgpu")]
mod composite;
mod compositor;
mod content_stack;
mod context;
#[cfg(feature = "wgpu")]
mod context_gpu;
mod discovery;
mod display_list;
mod filter;
mod frosted;
mod geometry;
#[cfg(any(feature = "tiny-skia", test))]
mod hash;
#[cfg(feature = "wgpu")]
mod hash_gpu;
mod layer_context;
mod morph;
mod node;
mod pager;
mod radial;
mod reaction;
mod record;
mod reduce;
#[cfg(feature = "wgpu")]
mod reduce_gpu;
mod renderer;
pub mod report;
#[cfg(any(feature = "tiny-skia", test))]
mod resample;
mod stack;
#[cfg(all(test, feature = "tiny-skia"))]
mod test_support;
mod texture_cache;
mod warp;
mod widgets;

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

pub use cached::{Cached, Layer, PixelSnap, cached, layer};
pub use compositor::Compositor;
pub use content_stack::{ContentStack, content_stack};
pub use context::ContextPlane;
pub use display_list::DisplayList;
pub use filter::{FilterQuality, filter_quality, set_filter_quality};
pub use frosted::{Frosted, frosted};
pub use morph::{Morph, MorphFrame, MorphPath};
pub use pager::{Pager, pager};
pub use stack::{Stack, stack};
pub use widgets::button::{self, Button, button};
pub use widgets::column::{self, Column, column};
pub use widgets::container::{
    self, Container, bottom, bottom_center, bottom_right, center, center_x, center_y, container,
    right, right_center,
};
pub use widgets::grid::{self, Grid, grid};
pub use widgets::row::{self, Row, row};
pub use widgets::scrollable::{self, Scrollable, scrollable};
/// Keyed widgets: luminate's [`keyed::Column`], which reports how it draws
/// (see [`report`]).
pub mod keyed {
    pub use crate::widgets::keyed_column::{Column, column};
}

#[doc(hidden)]
pub mod __private {
    pub use iced_core::Element;
}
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
    /// What member discovery did, process-wide, since the last
    /// [`reset_discovery_counts`]: see `crate::report`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct DiscoveryCounts {
        /// Walks of a layer's content (`operate`, nothing drawn).
        pub walks: u64,
        /// Passes of a layer's content drawn for a culled viewport.
        pub culled_passes: u64,
        /// Passes drawn for the layer's whole box that a culled pass could
        /// have replaced (captures, reaches, tiles' membership, live roots).
        pub full_passes: u64,
        /// Passes recording a layer's texture: its whole content, which no
        /// culled pass replaces (the texture holds all of it).
        pub texture_records: u64,
        /// Of the full passes, those whose layer was wholly in view (or on
        /// the way to a member in view): a culled viewport would have been
        /// its whole box, saving nothing.
        pub whole_in_view: u64,
        /// Culled passes found unsound, then drawn in full: the fallback
        /// taken.
        pub fallbacks: u64,
        /// Times a culled pass was refused because a container in the
        /// content did not report: the content is unknown.
        pub unknown: u64,
        /// Text drawing calls (`fill_text`, `fill_paragraph`,
        /// `fill_editor`) the renderer received.
        pub text_draws: u64,
    }

    /// The counters: see [`DiscoveryCounts`].
    #[must_use]
    pub fn discovery_counts() -> DiscoveryCounts {
        let [
            walks,
            culled_passes,
            full_passes,
            fallbacks,
            unknown,
            text_draws,
            texture_records,
            whole_in_view,
        ] = crate::discovery::counts();
        DiscoveryCounts {
            walks,
            culled_passes,
            full_passes,
            texture_records,
            whole_in_view,
            fallbacks,
            unknown,
            text_draws,
        }
    }

    /// Zeroes the [`DiscoveryCounts`].
    pub fn reset_discovery_counts() {
        crate::discovery::reset_counts();
    }

    /// Whether layers may draw their content culled (`true`, the default)
    /// or always traverse it in full: the mechanism switched off, for
    /// comparisons. Process-wide.
    pub fn cull_members(on: bool) {
        crate::discovery::set_enabled(on);
    }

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

    /// What one ancestor was told: see [`take_received_regions`].
    pub type ReceivedRegions = (
        crate::TextureCacheId,
        Option<Vec<iced_core::Rectangle>>,
        f32,
    );

    /// Logs, from now on, what each ancestor of a layer is told when the
    /// layer's texture is invalidated (on this thread); `false` stops and
    /// clears the log. Diagnostics only.
    pub fn log_received_regions(on: bool) {
        crate::ancestors::LOG.store(on, std::sync::atomic::Ordering::Relaxed);
        let _ = crate::ancestors::take_received();
    }

    /// What ancestors were told since the last call, in order, innermost
    /// first per invalidation: each one's texture id, the regions of its
    /// layout space that changed (or `None` for everything), and its own
    /// sampling reach there (how far a change of its pixels reaches once
    /// they are resampled; `0` for a widget that is not a layer). Logged
    /// only while [`log_received_regions`] is on.
    #[must_use]
    pub fn take_received_regions() -> Vec<ReceivedRegions> {
        crate::ancestors::take_received()
    }

    /// Texels of the glass inputs recorded over tiled layers in the process
    /// so far. Diagnostics only; process-wide.
    #[must_use]
    pub fn glass_texels() -> u64 {
        crate::node::GLASS_TEXELS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Makes glass over tiled layers record every input it uses, every
    /// frame, choosing the same cells as with its cache: the uncached
    /// picture. Diagnostics only; process-wide.
    pub fn glass_uncached(on: bool) {
        crate::node::GLASS_UNCACHED.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Makes glass over tiled layers cut every pane at cells of `side`
    /// texels (a power of two from 64), or choose again with `None`.
    /// Diagnostics only; process-wide.
    pub fn force_glass_level(side: Option<f32>) {
        *crate::node::GLASS_FORCE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = side;
    }

    /// The last glass draw over a tiled layer: its cell side, the pane's
    /// footprint (gutter included) and the gutter, in texels, and how many
    /// cells it read. Diagnostics only; process-wide.
    #[must_use]
    pub fn last_glass_plan() -> (f32, f32, f32, usize) {
        *crate::node::GLASS_PLAN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Glass inputs recorded over tiled layers in the process so far: each
    /// is blurred afresh; one kept is not. Diagnostics only; process-wide.
    #[must_use]
    pub fn glass_records() -> u64 {
        crate::node::GLASS_RECORDS.load(std::sync::atomic::Ordering::Relaxed)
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

    /// Textures the renderer's store is holding: layers', tiles', surfaces'.
    /// Diagnostics only, for tests that assert resources stay bounded.
    #[must_use]
    pub fn texture_count(renderer: &crate::Renderer) -> usize {
        crate::renderer::texture_count(renderer)
    }

    /// Whether the renderer's store holds a texture for `id`: the liveness
    /// of one cache's texture, which a total count can hide. Diagnostics
    /// only.
    #[must_use]
    pub fn holds_texture(renderer: &crate::Renderer, id: crate::TextureCacheId) -> bool {
        crate::renderer::holds_texture(renderer, id)
    }

    /// Makes every texture larger than one tile count as too large for the
    /// backend's [`fits`](crate::TextureRenderer::fits), process-wide, so
    /// that tiled content can be compared with the same content drawn from
    /// one texture. It exercises the tiled path only: a texture that does
    /// not ask `fits` first is still recorded (see
    /// [`simulate_max_texture_size`] for a limit that refuses it). Diagnostics only; a test that
    /// sets it must run alone (it is global).
    pub fn force_tiles(on: bool) {
        crate::renderer::FORCE_TILES.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Of the derived textures (prefiltered levels, glass inputs, tiles)
    /// the tiled layer drawing into `cache` keeps handles to: how many there
    /// are, and how many the store holds a texture for. Diagnostics only.
    #[must_use]
    pub fn derived_textures(
        renderer: &crate::Renderer,
        cache: &crate::TextureCache,
    ) -> (usize, usize) {
        crate::node::derived_held(renderer, cache.id())
    }

    /// Simulates a device whose largest texture side is `max` texels
    /// (`None`: the backend's own limit), process-wide, on both backends:
    /// [`fits`](crate::TextureRenderer::fits) says no past it, and a
    /// [`record`](crate::TextureRenderer::record) past it is refused
    /// ([`Record::Uncacheable`](crate::Record::Uncacheable)), as the device
    /// would refuse the allocation — so that the paths that fall back when
    /// a texture is too large can be tested at small sizes. Below a tile
    /// with its gutters (1 032 texels) tiled content cannot be recorded
    /// either, as on a device that small. Diagnostics only; a test that
    /// sets it must run alone.
    pub fn simulate_max_texture_size(max: Option<u32>) {
        crate::renderer::SIMULATED_MAX_TEXTURE_SIZE
            .store(max.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    }

    /// The levels of detail layers' tiles were recorded at since the last
    /// call, one bit per level (bit 0: full resolution, bit 1: half, …).
    /// Diagnostics only; process-wide.
    #[must_use]
    pub fn recorded_tile_levels() -> u32 {
        crate::node::TILE_LEVELS.swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    /// Reads every texture texel by texel on wgpu (`true`), never through
    /// the hardware's filtering, process-wide: the reference the hardware
    /// path is compared with. Diagnostics only; a test that sets it must
    /// run alone.
    ///
    /// By default wgpu reads a texture that is all of its layer (not a
    /// tile, not a surface of part of a layer) through the hardware's
    /// bilinear filtering, and every other one texel by texel. The two
    /// differ by the hardware's rounding of its filter weights (8 bits of
    /// sub-texel precision on the adapters measured): every channel of
    /// every pixel stays within **2/255** of the texel-by-texel read —
    /// measured by `tests/sampling.rs` (fractional positions, scaling,
    /// rotation, perspective, edges, transparency; Bilinear and
    /// Catmull-Rom) at a maximum of 2 on NVIDIA RTX 3050, Intel Iris Xe
    /// and llvmpipe. Tiles never take that path, so the tiles of one layer
    /// never round apart.
    pub fn exact_sampling(on: bool) {
        #[cfg(feature = "wgpu")]
        crate::composite::EXACT_SAMPLING.store(on, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "wgpu"))]
        let _ = on;
    }

    /// Content draws into tiles and full-resolution areas, areas drawn,
    /// reduction passes issued (on wgpu, gated ones included), and areas
    /// found changed (on wgpu, once their readings arrive: see
    /// [`settle_hashes`]), in the process so far. Diagnostics only;
    /// process-wide.
    #[must_use]
    pub fn content_draws() -> (u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            crate::node::CONTENT_DRAWS.load(Relaxed),
            crate::node::AREA_DRAWS.load(Relaxed),
            crate::node::AREA_REDUCTIONS.load(Relaxed),
            crate::node::AREA_CHANGES.load(Relaxed),
        )
    }

    /// Waits for the GPU's area-hash readings in flight, so that
    /// [`content_draws`] counts them. Tests only: drawing never waits.
    pub fn settle_hashes(renderer: &crate::Renderer) {
        crate::renderer::settle_hashes(renderer);
    }

    /// Blocking waits on the GPU made while drawing, in the process so far:
    /// none is expected (area hashes are read back asynchronously).
    /// Diagnostics only.
    #[must_use]
    pub fn synchronous_readbacks() -> u64 {
        crate::node::SYNC_READBACKS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The bytes and textures every tiled layer's reduction pyramid holds
    /// now, and the budget of bytes each is kept within. Diagnostics only.
    #[must_use]
    pub fn pyramid() -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            crate::node::PYRAMID_BYTES.load(Relaxed),
            crate::node::PYRAMID_TEXTURES.load(Relaxed),
            crate::node::PYRAMID_BUDGET,
        )
    }

    /// Tiles of layers' group surfaces recorded in the process so far.
    /// Diagnostics only, for tests that assert a scroll records only what
    /// comes into view; process-wide, so read it alone.
    #[must_use]
    pub fn surface_tile_records() -> u64 {
        crate::node::SURFACE_TILE_RECORDS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Clips allocated to be carried since the process started: a layer
    /// keeps the clip it is drawn under while it is unchanged, so an
    /// unchanged clip allocates nothing frame after frame. Diagnostics only;
    /// process-wide, so read it alone.
    #[must_use]
    pub fn clip_allocations() -> u64 {
        crate::clip::ALLOCATIONS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Clip polygons alive now, wherever they are held: nothing keeps one
    /// past the composites, display lists and layers that carry it.
    /// Diagnostics only; process-wide, so read it alone.
    #[must_use]
    pub fn live_clips() -> i64 {
        crate::clip::LIVE.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Makes `wgpu` renderers created from now on keep their clips' planes
    /// in a texture, as a device without storage buffers (WebGL2) does,
    /// rather than in a storage buffer: so a test can compare the two on one
    /// adapter. Process-wide; reset it after.
    #[cfg(feature = "wgpu")]
    pub fn force_clip_texture(force: bool) {
        crate::composite::FORCE_CLIP_TEXTURE.store(force, std::sync::atomic::Ordering::Relaxed);
    }

    /// Clip storages the `wgpu` composite pipelines allocated (created, or
    /// grown for more planes than they held) since the process started.
    /// Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn clip_storage_allocations() -> u64 {
        crate::composite::CLIP_STORAGE_ALLOCATIONS.load(std::sync::atomic::Ordering::Relaxed)
    }
}
