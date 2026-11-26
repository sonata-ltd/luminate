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
mod diagnostics;
mod discovery;
mod display_list;
mod filter;
mod frame;
mod frosted;
mod geometry;
#[cfg(feature = "wgpu")]
mod gpu_permit;
mod gradient;
#[cfg(any(feature = "tiny-skia", test))]
mod hash;
#[cfg(feature = "wgpu")]
mod hash_gpu;
mod layer_context;
mod morph;
mod node;
mod pager;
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
pub use frame::{FrameError, FrameTarget};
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
pub use gradient::{
    Corners, GradientCache, GradientLayer, GradientPaint, GradientRenderer, gradient,
};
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
///
/// Every setting and counter here is **scoped to the thread that draws**:
/// a setting applies to what is drawn on the thread that set it, and a
/// counter counts what was drawn on the thread that reads it — including
/// what happens later in the GPU pipelines or in a read-back's callback,
/// which carry the drawing thread's settings and counters with them. A
/// test (libtest runs each on a thread of its own) therefore sees only its
/// own, and tests run in parallel. The exceptions are named:
/// `snapshot_tiles` is a renderer's, and `set_filter_quality`
/// (an application's preference, not a test hook) is process-wide.
#[doc(hidden)]
pub mod testing {
    /// What member discovery did on this thread since the last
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

    /// Zeroes this thread's [`DiscoveryCounts`].
    pub fn reset_discovery_counts() {
        crate::discovery::reset_counts();
    }

    /// Whether layers drawn on this thread may draw their content culled
    /// (`true`, the default) or always traverse it in full: the mechanism
    /// switched off, for comparisons.
    pub fn cull_members(on: bool) {
        crate::diagnostics::configure(|settings| settings.cull_members = on);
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
        crate::diagnostics::configure(|settings| settings.log_received_regions = on);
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

    /// Texels of the glass inputs recorded over tiled layers on this
    /// thread so far. Diagnostics only.
    #[must_use]
    pub fn glass_texels() -> u64 {
        crate::diagnostics::get(|local| &local.glass_texels)
    }

    /// Makes glass over tiled layers drawn on this thread record every
    /// input it uses, every frame, choosing the same cells as with its
    /// cache: the uncached picture. Diagnostics only.
    pub fn glass_uncached(on: bool) {
        crate::diagnostics::configure(|settings| settings.glass_uncached = on);
    }

    /// Makes glass over tiled layers drawn on this thread cut every pane at
    /// cells of `side` texels (a power of two from 64), or choose again
    /// with `None`. Diagnostics only.
    pub fn force_glass_level(side: Option<f32>) {
        crate::diagnostics::configure(|settings| settings.glass_level = side);
    }

    /// The last glass draw over a tiled layer on this thread: its cell
    /// side, the pane's footprint (gutter included) and the gutter, in
    /// texels, and how many cells it read. Diagnostics only.
    #[must_use]
    pub fn last_glass_plan() -> (f32, f32, f32, usize) {
        crate::diagnostics::get(|local| &local.glass_plan)
    }

    /// Glass inputs recorded over tiled layers on this thread so far: each
    /// is blurred afresh; one kept is not. Diagnostics only.
    #[must_use]
    pub fn glass_records() -> u64 {
        crate::diagnostics::get(|local| &local.glass_records)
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

    /// Frames ended on this thread for a target they were not drawn for
    /// (see [`FrameError`](crate::FrameError)'s mismatches), and so
    /// neither presented nor captured. Diagnostics only.
    #[must_use]
    pub fn frame_mismatches() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().frame_mismatches)
    }

    /// Texture versions the renderer's store kept for a draw of the frame
    /// they were replaced in — a cache recorded again after a draw that
    /// reads it at the present — as `(ever kept, still alive)`. A kept
    /// version is released once the frame's draws are gone: after the
    /// renderer's next reset and the present after it. Only `wgpu` keeps
    /// any (`(0, 0)` on `tiny_skia`, whose composites read the texture when
    /// drawn). Diagnostics only.
    #[must_use]
    pub fn retained_versions(renderer: &crate::Renderer) -> (u64, usize) {
        crate::renderer::retained_versions(renderer)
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
    /// backend's [`fits`](crate::TextureRenderer::fits), for what is drawn
    /// on this thread, so that tiled content can be compared with the same
    /// content drawn from one texture. It exercises the tiled path only: a
    /// texture that does not ask `fits` first is still recorded (see
    /// [`simulate_max_texture_size`] for a limit that refuses it).
    /// Diagnostics only.
    pub fn force_tiles(on: bool) {
        crate::diagnostics::configure(|settings| settings.force_tiles = on);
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
    /// (`None` or `Some(0)`: the backend's own limit), for what is drawn on
    /// this thread, on both backends:
    /// [`fits`](crate::TextureRenderer::fits) says no past it, and a
    /// [`record`](crate::TextureRenderer::record) past it is refused
    /// ([`Record::Uncacheable`](crate::Record::Uncacheable)), as the device
    /// would refuse the allocation — so that the paths that fall back when
    /// a texture is too large can be tested at small sizes. Below a tile
    /// with its gutters (1 032 texels) tiled content cannot be recorded
    /// either, as on a device that small. Diagnostics only.
    pub fn simulate_max_texture_size(max: Option<u32>) {
        crate::diagnostics::configure(|settings| {
            settings.max_texture_size = max.filter(|max| *max != 0);
        });
    }

    /// The levels of detail layers' tiles were recorded at on this thread
    /// since the last call, one bit per level (bit 0: full resolution, bit
    /// 1: half, …). Diagnostics only.
    #[must_use]
    pub fn recorded_tile_levels() -> u32 {
        crate::diagnostics::local(|local| local.tile_levels.replace(0))
    }

    /// Reads every texture drawn on this thread texel by texel on wgpu
    /// (`true`), never through the hardware's filtering: the reference the
    /// hardware path is compared with. Diagnostics only.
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
        crate::diagnostics::configure(|settings| {
            settings.exact_sampling = on;
            settings.gpu.exact_sampling = on;
        });
    }

    /// Content draws into tiles and full-resolution areas, areas drawn,
    /// reduction passes issued (on wgpu, gated ones included), and areas
    /// found changed (on wgpu, once their readings arrive: see
    /// [`settle_hashes`]), on this thread so far. Diagnostics only.
    #[must_use]
    pub fn content_draws() -> (u64, u64, u64, u64) {
        (
            crate::diagnostics::get(|local| &local.content_draws),
            crate::diagnostics::get(|local| &local.area_draws),
            crate::diagnostics::get(|local| &local.area_reductions),
            crate::diagnostics::read(&crate::diagnostics::gpu().area_changes),
        )
    }

    /// Cells of tile grids looked at, and own tiles of tiled layers
    /// recorded, on this thread so far: the work tiling does per frame,
    /// bounded whatever a layer's extent. Diagnostics only.
    #[must_use]
    pub fn tile_work() -> (u64, u64) {
        (
            crate::diagnostics::get(|local| &local.tile_visits),
            crate::diagnostics::get(|local| &local.tile_records),
        )
    }

    /// Waits for the GPU's area-hash readings in flight, so that
    /// [`content_draws`] counts them. Tests only: drawing never waits.
    pub fn settle_hashes(renderer: &crate::Renderer) {
        crate::renderer::settle_hashes(renderer);
    }

    /// Blocking waits on the GPU made while drawing on this thread so far:
    /// none is expected (area hashes are read back asynchronously).
    /// Diagnostics only.
    #[must_use]
    pub fn synchronous_readbacks() -> u64 {
        crate::diagnostics::get(|local| &local.sync_readbacks)
    }

    /// The bytes and textures the reduction pyramids of every tiled layer
    /// of this thread hold now, and the budget of bytes each is kept
    /// within. Diagnostics only.
    #[must_use]
    pub fn pyramid() -> (u64, u64, u64) {
        (
            crate::diagnostics::get(|local| &local.pyramid_bytes),
            crate::diagnostics::get(|local| &local.pyramid_textures),
            crate::node::PYRAMID_BUDGET,
        )
    }

    /// Tiles of layers' group surfaces recorded on this thread so far.
    /// Diagnostics only, for tests that assert a scroll records only what
    /// comes into view.
    #[must_use]
    pub fn surface_tile_records() -> u64 {
        crate::diagnostics::get(|local| &local.surface_tile_records)
    }

    /// Clips allocated to be carried on this thread so far: a layer keeps
    /// the clip it is drawn under while it is unchanged, so an unchanged
    /// clip allocates nothing frame after frame. Diagnostics only.
    #[must_use]
    pub fn clip_allocations() -> u64 {
        crate::diagnostics::get(|local| &local.clip_allocations)
    }

    /// Clip polygons this thread made that are alive now, wherever they
    /// are held (a polygon dropped on another thread is still counted
    /// here): nothing keeps one past the composites, display lists and
    /// layers that carry it. Diagnostics only.
    #[must_use]
    pub fn live_clips() -> i64 {
        crate::diagnostics::gpu()
            .live_clips
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Makes what is drawn on this thread keep its clips' planes in a
    /// texture on `wgpu`, as a device without storage buffers (WebGL2) does,
    /// rather than in a storage buffer: so a test can compare the two on
    /// one adapter. A pipeline follows from its next frame. Reset it after.
    #[cfg(feature = "wgpu")]
    pub fn force_clip_texture(force: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.clip_texture = force);
    }

    /// Simulates, for what is drawn on this thread, a device whose clip
    /// storage holds at most `planes` planes (`None`: the device's own
    /// limit; a texture holds at least one row of 1 024), so a test reaches
    /// the limit without millions of clips. A storage past the simulated
    /// limit fails as `wgpu`'s validation would. Reset it after.
    #[cfg(feature = "wgpu")]
    pub fn simulate_clip_plane_limit(planes: Option<u32>) {
        crate::diagnostics::configure(|settings| settings.gpu.clip_plane_limit = planes);
    }

    /// Simulates, for what is drawn on this thread, a device whose
    /// textures hold at most `side` texels a side for a clip's coverage
    /// mask (`None`: 2 048, or the device's limit if lower), so a test
    /// reaches several mask tiles. Reset it after.
    #[cfg(feature = "wgpu")]
    pub fn simulate_clip_mask_tile(side: Option<u32>) {
        crate::diagnostics::configure(|settings| settings.gpu.clip_mask_tile = side);
    }

    /// Clip coverage-mask tiles rasterised for what was drawn on this
    /// thread (the fallback for a clip with more planes than a store
    /// holds). Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn clip_masks_made() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().clip_masks_made)
    }

    /// Clip storage pages past each pipeline's first made for what was
    /// drawn on this thread (see `simulate_clip_plane_limit`). Diagnostics
    /// only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn clip_pages() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().clip_pages)
    }

    /// Makes `wgpu` gradient pipelines keep the segments of what is drawn
    /// on this thread in a texture (the WebGL2 path) rather than a storage
    /// buffer, so a test can compare the two on one adapter. A pipeline
    /// follows from its next frame. Reset it after.
    #[cfg(feature = "wgpu")]
    pub fn force_gradient_texture(force: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.gradient_texture = force);
    }

    /// Simulates, for what is drawn on this thread, a device whose gradient
    /// segment store holds at most `vectors` vectors a frame (`None`: the
    /// device's own limit), so a test can reach the CPU fallback. Reset it
    /// after.
    #[cfg(feature = "wgpu")]
    pub fn simulate_gradient_store_limit(vectors: Option<u64>) {
        crate::diagnostics::configure(|settings| settings.gpu.gradient_store_limit = vectors);
    }

    /// Gradient draws made on this thread that the `wgpu` pipeline gave to
    /// the CPU's raster because their geometry is past the shader's `f32`
    /// range: diagnostics.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_range_fallbacks() -> usize {
        usize::try_from(crate::diagnostics::read(
            &crate::diagnostics::gpu().gradient_range_fallbacks,
        ))
        .unwrap_or(usize::MAX)
    }

    /// Device pixels the CPU's gradient raster has computed for what was
    /// drawn on this thread (the software path's strips and the `wgpu`
    /// pipeline's CPU fallback): diagnostics, to bound its work.
    #[must_use]
    pub fn gradient_raster_pixels() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().gradient_raster_pixels)
    }

    /// Rasters (a gradient, composite, pane of glass or 3D context, on
    /// either backend) drawn on this thread with no target to bound them —
    /// by a renderer neither reset nor begun
    /// ([`TextureRenderer::begin_frame`](crate::TextureRenderer::begin_frame)),
    /// and not recording: each is an error (logged) and draws nothing.
    /// Diagnostics.
    #[must_use]
    pub fn unbounded_rasters() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().unbounded_rasters)
    }

    /// Software rasters (a composite, pane of glass or 3D context) refused
    /// on this thread because what the target shows of them exceeds the
    /// software texture limit: each is an error (logged) and draws
    /// nothing. Diagnostics.
    #[must_use]
    pub fn oversized_rasters() -> u64 {
        crate::diagnostics::local(|local| local.oversized_rasters.get())
    }

    /// The widest side, in device pixels, of the `wgpu` composite, pane of
    /// glass and 3D context primitives drawn on this thread since this was
    /// last called (0 for none); resets it. Diagnostics: a primitive's
    /// bounds are the render pass's viewport, which a device limits.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn take_widest_primitive() -> f32 {
        crate::diagnostics::local(|local| local.widest_primitive.replace(0.0))
    }

    /// Gradient snapshot tiles held by the live snapshots `renderer`'s
    /// store drew (see `GradientMix::frozen`); unused ones go at its frame
    /// boundaries. Diagnostics only.
    #[must_use]
    pub fn snapshot_tiles(renderer: &crate::Renderer) -> usize {
        crate::renderer::snapshot_tiles(renderer)
    }

    /// Makes the CPU fallback of gradients drawn on this thread tile at
    /// most `side` texels a side (`None`: the device's limit, at most
    /// 4 096), so a test reaches several tiles. Reset it after.
    #[cfg(feature = "wgpu")]
    pub fn simulate_gradient_fallback_tile(side: Option<u32>) {
        crate::diagnostics::configure(|settings| settings.gpu.gradient_fallback_tile = side);
    }

    /// Simulates, for what is drawn on this thread, a device whose textures
    /// hold at most `side` texels a side for a gradient snapshot (`None`:
    /// the device's own limit), so a test reaches the CPU fallback without
    /// a 100 000 px box. Reset it after.
    #[cfg(feature = "wgpu")]
    pub fn simulate_gradient_snapshot_side(side: Option<u32>) {
        crate::diagnostics::configure(|settings| settings.gpu.gradient_snapshot_side = side);
    }

    /// Gradient segment stores the `wgpu` pipelines allocated for what was
    /// drawn on this thread, as storage buffers and as textures.
    /// Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_store_allocations() -> (usize, usize) {
        let gpu = crate::diagnostics::gpu();
        let read =
            |counter| usize::try_from(crate::diagnostics::read(counter)).unwrap_or(usize::MAX);
        (
            read(&gpu.gradient_buffer_stores),
            read(&gpu.gradient_texture_stores),
        )
    }

    /// Clip storages the `wgpu` composite pipelines allocated (created, or
    /// grown for more planes than they held) for what was drawn on this
    /// thread. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn clip_storage_allocations() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().clip_storage_allocations)
    }

    /// Runs `f` while no headless `wgpu` renderer is being created in this
    /// process: for a test that makes its own `wgpu::Instance`, since the
    /// Vulkan loader crashes on concurrent instance creation (see
    /// `compositor::ProbeLock`). The one thing kept serial.
    #[cfg(feature = "wgpu")]
    pub fn probing_wgpu<T>(f: impl FnOnce() -> T) -> T {
        let _probe = crate::compositor::ProbeLock::acquire();
        f()
    }

    /// The cross-process budget of `wgpu` devices, and of the video memory
    /// they use, that headless renderers keep to: pools of `flock`ed lock
    /// files, which the kernel releases when a holder exits. On by default
    /// for every headless renderer (downstream `iced_test` runs included);
    /// `LUMINATE_GPU_PERMITS=off` opts out.
    ///
    /// A test whose renderer draws large textures builds it inside
    /// [`gpu_permit::with_device_mib`], or its file's renderer helper inside
    /// [`gpu_permit::weighted`] (MiB by test name); a test that requests its
    /// own device
    /// holds a [`GpuPermit`](gpu_permit::GpuPermit) from
    /// [`gpu_permit::acquire`] (or [`gpu_permit::acquire_mib`]) until the
    /// device has dropped.
    ///
    /// Set by `LUMINATE_GPU_PERMITS` (device slots, default
    /// [`DEFAULT_PERMITS`](gpu_permit::DEFAULT_PERMITS), or `off`),
    /// `LUMINATE_GPU_VRAM_MIB` (default
    /// [`DEFAULT_VRAM_MIB`](gpu_permit::DEFAULT_VRAM_MIB), or `off`),
    /// `LUMINATE_GPU_DEVICE_MIB` (default
    /// [`DEFAULT_DEVICE_MIB`](gpu_permit::DEFAULT_DEVICE_MIB)),
    /// `LUMINATE_GPU_PERMIT_DIR` (default
    /// `$XDG_RUNTIME_DIR/luminate-gpu-permits`),
    /// `LUMINATE_GPU_PERMIT_TIMEOUT` (seconds, default 1 800) and
    /// `LUMINATE_GPU_PERMIT_LOG` (a file each acquisition and release is
    /// appended to).
    #[cfg(feature = "wgpu")]
    pub mod gpu_permit {
        pub use crate::gpu_permit::*;
    }
}
