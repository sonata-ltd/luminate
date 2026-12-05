#![doc = include_str!("../README.md")]

mod ancestors;
#[cfg(feature = "wgpu")]
mod blend;
mod cached;
#[cfg(feature = "wgpu")]
mod change_gpu;
mod clip;
#[cfg(feature = "wgpu")]
mod composite;
mod compositor;
mod content_stack;
mod context;
#[cfg(feature = "wgpu")]
mod context_gpu;
// D71: exact coverage, visibility and composition runs.
pub(crate) mod coverage;
mod diagnostics;
mod discovery;
mod display_list;
pub mod effect;
mod filter;
mod frame;
mod frosted;
mod geometry;
mod glass_graph;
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
#[cfg(all(test, feature = "wgpu"))]
mod perf_tests;
mod pointer;
mod publication;
mod reaction;
mod read;
mod record;
mod reduce;
#[cfg(feature = "wgpu")]
mod reduce_gpu;
mod renderer;
pub mod report;
#[cfg(any(feature = "tiny-skia", test))]
mod resample;
mod runs;
mod sampling;
#[cfg(feature = "wgpu")]
mod snapshot_area_gpu;
#[cfg(all(test, feature = "wgpu"))]
mod snapshot_area_gpu_tests;
#[cfg(feature = "wgpu")]
mod snapshot_footprint_gpu;
mod snapshot_mip;
#[cfg(all(test, workspace_reference_tests))]
mod snapshot_quality_tests;
#[cfg(all(test, feature = "wgpu"))]
mod snapshot_raster_tests;
#[cfg(feature = "wgpu")]
mod snapshot_replay_gpu;
mod snapshot_stencil;
#[cfg(all(test, feature = "wgpu"))]
mod snapshot_stencil_gpu;
#[cfg(test)]
mod snapshot_stencil_tests;
pub use node::{NamedGlassSource as ResolvedFrostedSource, SnapshotVersion};
/// Opaque immutable reader-lattice capability used by custom texture renderers.
/// Built-in renderers construct it at a semantic reader-store boundary.
pub use snapshot_mip::Sampling as ReaderSampling;
#[cfg(feature = "wgpu")]
mod snapshot_mip_gpu;
#[cfg(all(test, feature = "wgpu"))]
mod snapshot_mip_gpu_tests;
mod snapshot_policy;
#[cfg(feature = "tiny-skia")]
mod soft_present;
mod stack;
#[cfg(feature = "wgpu")]
mod stored_view;
#[cfg(feature = "tiny-skia")]
mod tape;
#[cfg(all(test, feature = "tiny-skia"))]
mod test_support;
mod texture_cache;
#[cfg(feature = "wgpu")]
mod timing;
mod wake;
mod warp;
mod widgets;

#[cfg(not(any(feature = "wgpu", feature = "tiny-skia")))]
compile_error!(
    "iced_texture_cache needs at least one backend: enable the `wgpu` or the `tiny-skia` \
     feature (or both)"
);

// D63: colour is gamma-correct only (D60). iced's `web-colors` (one of
// iced's default features) makes iced write sRGB-encoded values, which the
// sRGB cache textures would encode a second time; it reaches this build
// exactly when `GAMMA_CORRECTION` is false, so such a build is refused.
const _: () = assert!(
    iced_graphics::color::GAMMA_CORRECTION,
    "iced's `web-colors` feature is on, but iced_texture_cache needs gamma-correct colour. \
     It is one of iced's default features: in your Cargo.toml write \
     `iced = {{ version = \"0.14\", default-features = false, features = [...] }}`, \
     listing the features you use without `web-colors`."
);

/// The one format of every cache texture on wgpu (D58, D60): recorded
/// layers, group surfaces, snapshots, filtered pictures, reductions and a 3D
/// context's samples. 8-bit, premultiplied, sRGB-encoded storage of
/// gamma-correct linear colour, whatever the window presents to: a
/// `Bgra8UnormSrgb`, `Rgb10a2Unorm` or float swapchain changes only the
/// last composite onto it, never a cache's bytes.
#[cfg(feature = "wgpu")]
pub const CACHE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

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
#[doc(hidden)]
pub use publication::{
    PublicationDemand, PublicationInterest, ResolvedTransfer, TransferEncoding, TransferImage,
    TransferSnapshot,
};
pub use publication::{PublicationScope, Publishing, publishing};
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
    pub use crate::pointer::translate_pointer_event;
    pub use iced_core::Element;
}
pub use gradient::{
    Corners, GradientCache, GradientLayer, GradientPaint, GradientRenderer, gradient,
    pipeline_wakes, wake_on_pipelines,
};
pub use node::SnapshotStore;
pub use record::{Composite, Frost, Record, SnapshotRenderer, TextureRenderer};
#[doc(hidden)]
pub use record::{FrostedSnapshotInput, FrostedSnapshotWindow, GroupedGlassInput};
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
    /// D80: caps a 3D context's sample atlas on wgpu at `texels` (`0`: the
    /// default), so that a test forces spatial streaming in bands of rows.
    /// Bands never change a byte. On this thread; tests only.
    #[cfg(feature = "wgpu")]
    pub fn context_atlas_budget(texels: u64) {
        crate::diagnostics::configure(|settings| settings.gpu.context_atlas_budget = texels);
    }

    /// Forces wgpu contexts and composition runs drawn on this thread to
    /// route every candidate pixel through the exact CPU correction path.
    /// The stored result is unchanged; strict integration tests use this to
    /// cover the fallback independently of the shader's enclosure.
    #[cfg(feature = "wgpu")]
    pub fn force_context_cpu_decisions(on: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.force_context_cpu = on);
    }

    /// Finish pass GPUK: a pixel of a 3D context or composition run on
    /// wgpu whose stored bytes the GPU's enclosure does not decide is
    /// stored as opaque magenta while on, so that a test counts them. On
    /// this thread; tests only.
    #[cfg(feature = "wgpu")]
    pub fn mark_undecided_context_pixels(on: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.mark_undecided = on);
    }

    /// Finish pass GPUK: the pixels of 3D contexts and composition runs
    /// drawn on this thread on wgpu whose bytes the GPU did not decide.
    /// Reports are consumed before the next semantic segment is rendered.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn undecided_context_pixels() -> u64 {
        crate::diagnostics::read(&crate::diagnostics::gpu().context_undecided)
    }

    /// Authored companion histories, bounded companions, native stock
    /// replays, and raw region copies on this thread. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn authored_scope_history_metrics() -> (u64, u64, u64, u64) {
        let stats = crate::context_gpu::segment_metrics();
        (
            stats.scope_companions,
            stats.scope_bounded_companions,
            stats.scope_native_replays,
            stats.scope_native_tile_copies,
        )
    }

    /// Sample vertex buffer uploads and vertices prepared on this thread.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn context_sample_preparation_metrics() -> (u64, u64) {
        let stats = crate::context_gpu::segment_metrics();
        (stats.sample_preparations, stats.sample_vertices)
    }

    /// Cumulative semantic segments, public presents, queue submissions,
    /// blocking readbacks and readback elapsed nanoseconds on this thread.
    /// Includes synchronization performed for exact CPU pixel decisions.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn context_segment_metrics() -> (u64, u64, u64, u64, u64) {
        let s = crate::context_gpu::segment_metrics();
        (
            s.segments,
            s.presents,
            s.submissions,
            s.readbacks,
            s.wait_ns,
        )
    }

    /// D71 phase 2: the software composite's coverage is the exact pixel
    /// area (one quantisation of the exact value) on this thread while on.
    #[cfg(feature = "tiny-skia")]
    pub fn exact_coverage(on: bool) {
        crate::resample::set_exact_coverage(on);
    }

    /// Current exact-area coverage diagnostic setting on this thread.
    #[cfg(feature = "tiny-skia")]
    #[must_use]
    pub fn exact_coverage_enabled() -> bool {
        crate::resample::exact_coverage_enabled()
    }

    /// D93: whether flat composites are assembled into composition runs
    /// (one visibility evaluation and one store per run) on this thread.
    /// Enabled by default. Passing false explicitly draws each composite
    /// as its own store through the legacy composite paths.
    pub fn composition_runs(on: bool) {
        crate::runs::set_enabled(on);
    }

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

    /// Whether frames drawn on this thread reach the software backend as
    /// stock `iced_tiny_skia` draws them (`true`): quad shadows inside their
    /// quads (unclipped, culled by the quad, outside the quad's damage) and
    /// `iced_tiny_skia`'s own damage (text pairs mapped with the previous
    /// item's transformation). `false`, the default, is luminate's software
    /// frame: the mechanism switched off, for comparisons. The
    /// `LUMINATE_STOCK_SOFTWARE` environment variable turns it on for every
    /// thread.
    #[cfg(feature = "tiny-skia")]
    pub fn stock_software_frames(on: bool) {
        crate::tape::set_stock(on);
    }

    /// A software window's present, short of the window: each
    /// [`present`](Self::present) ends the frame a
    /// [`headless_tiny_skia`] renderer drew and draws it as the software
    /// compositor presents it, over the pixels presented last (a buffer of
    /// age 1, as an X11 window's), redrawing only what changed.
    #[cfg(feature = "tiny-skia")]
    #[derive(Debug)]
    pub struct SoftwarePresent {
        history: crate::soft_present::History,
        pixels: Vec<u32>,
        clip_mask: tiny_skia::Mask,
        viewport: iced_graphics::Viewport,
        age: u8,
    }

    #[cfg(feature = "tiny-skia")]
    impl SoftwarePresent {
        /// A window of `physical` pixels at `scale_factor`, nothing
        /// presented yet.
        ///
        /// # Panics
        ///
        /// If `physical` is empty.
        #[must_use]
        pub fn new(physical: iced_core::Size<u32>, scale_factor: f32) -> Self {
            Self {
                history: crate::soft_present::History::default(),
                pixels: vec![0; physical.width as usize * physical.height as usize],
                clip_mask: tiny_skia::Mask::new(physical.width, physical.height)
                    .expect("a non-empty window"),
                viewport: iced_graphics::Viewport::with_physical_size(physical, scale_factor),
                age: 0,
            }
        }

        /// Presents the frame `renderer` drew; returns the window's pixels
        /// (`0xAARRGGBB`, as the software surface holds them).
        ///
        /// # Errors
        ///
        /// The frame's error when it is not to be shown (drawn for another
        /// target); nothing is drawn then.
        pub fn present(
            &mut self,
            renderer: &mut crate::Renderer,
            background: iced_core::Color,
        ) -> Result<&[u32], crate::FrameError> {
            crate::renderer::present_software(
                renderer,
                &mut self.history,
                &mut self.pixels,
                &mut self.clip_mask,
                self.age,
                &self.viewport,
                background,
            )?;
            self.age = 1;
            Ok(&self.pixels)
        }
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

    /// The bytes the wgpu store's CSS filter pools (intermediates and
    /// buffers) hold between filter runs; `0` on tiny-skia. Diagnostics
    /// only, for tests that assert the pools stay bounded.
    #[must_use]
    pub fn filter_pool_bytes(renderer: &crate::Renderer) -> u64 {
        crate::renderer::filter_pool_bytes(renderer)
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

    /// The texture of the last backdrop drawn reduced (minified) on this
    /// thread, if any. Diagnostics only.
    #[must_use]
    pub fn last_backdrop_reduction() -> Option<crate::TextureCacheId> {
        crate::diagnostics::local(|local| local.backdrop_reduction.get())
    }

    /// A filtered picture drawn minified: where it lies, the reduced level
    /// composited in its place, and the halvings between them.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct FilteredReduction {
        /// Where the filtered picture lies, layout units.
        pub bounds: iced_core::Rectangle,
        /// The filtered picture's texels per layout unit.
        pub scale: f32,
        /// The full-resolution filtered texture it is reduced from (let go
        /// while only the reduced level is needed, D88).
        pub filtered: crate::TextureCacheId,
        /// The reduced texture composited.
        pub reduced: crate::TextureCacheId,
        /// The halvings from the filtered picture to it.
        pub level: u32,
    }

    /// The last filtered picture drawn minified on this thread, if any.
    /// Diagnostics only.
    #[must_use]
    pub fn last_filtered_reduction() -> Option<FilteredReduction> {
        crate::diagnostics::local(|local| local.filtered_reduction.get())
    }

    /// Layer filters run into a layer's whole filtered texture on this
    /// thread so far (chunks of a tiled one not counted). Diagnostics only.
    #[must_use]
    pub fn filter_runs() -> u64 {
        crate::diagnostics::get(|local| &local.filter_runs)
    }

    /// Backdrop filters run into a pane's filtered backdrop on this thread
    /// so far (D103). Diagnostics only.
    #[must_use]
    pub fn backdrop_filter_runs() -> u64 {
        crate::diagnostics::get(|local| &local.backdrop_filter_runs)
    }

    /// Completed canonical GPU F evaluations on this thread. Includes root
    /// and named sources; excludes prepared/shared reuse and post-C filters.
    /// Named executions are also counted by `named_gpu_filter_runs`, so that
    /// subset must not be added to this total.
    #[must_use]
    pub fn canonical_gpu_backdrop_filter_runs() -> u64 {
        crate::diagnostics::get(|local| &local.canonical_gpu_backdrop_filter_runs)
    }

    /// Actual named GPU backdrop constructions on this thread, excluding reuse.
    #[must_use]
    pub fn named_gpu_backdrop_builds() -> u64 {
        crate::diagnostics::get(|local| &local.named_gpu_backdrop_builds)
    }

    /// Actual named GPU F filter executions, excluding post-C filters and reuse.
    #[must_use]
    pub fn named_gpu_filter_runs() -> u64 {
        crate::diagnostics::get(|local| &local.named_gpu_filter_runs)
    }

    /// Native output windows actually stored by named GPU F filters.
    #[must_use]
    pub fn named_gpu_filter_stores() -> u64 {
        crate::diagnostics::get(|local| &local.named_gpu_filter_stores)
    }

    /// Actual software canonical-graph F filter executions on this thread.
    /// Excludes retained cache hits, capture replay and post-C CSS filters.
    #[cfg(feature = "tiny-skia")]
    #[must_use]
    pub fn canonical_software_backdrop_filter_runs() -> u64 {
        crate::glass_graph::soft::backdrop_filter_executions()
    }

    /// Bounded post-C filter parts planned with a finite C input wider than
    /// the backend texture limit. Diagnostics only.
    #[must_use]
    pub fn streamed_group_filter_parts() -> u64 {
        crate::diagnostics::get(|local| &local.streamed_group_filter_parts)
    }

    /// Ordinary filtered output windows whose finite source was consumed
    /// through bounded recorded windows instead of one source texture.
    #[must_use]
    pub fn streamed_filter_chunks() -> u64 {
        crate::diagnostics::get(|local| &local.streamed_filter_chunks)
    }

    /// Bounded source windows exported by ordinary streamed filters. This
    /// counts the actual working-set loads, not output samples. Diagnostics
    /// only.
    #[must_use]
    pub fn streamed_filter_windows() -> u64 {
        crate::diagnostics::get(|local| &local.streamed_filter_windows)
    }

    /// WGPU post-C filter parts that actually consumed C through bounded
    /// rendered/read-back windows. This is distinct from the backend-neutral
    /// planner counter above: a permanent GPU test uses it to prove the
    /// adapter branch itself ran.
    #[must_use]
    pub fn streamed_gpu_filter_parts() -> u64 {
        crate::diagnostics::get(|local| &local.streamed_gpu_filter_parts)
    }

    /// WGPU post-C results retained in multiple bounded G windows. This is
    /// the output-side counterpart of [`streamed_gpu_filter_parts`].
    /// Diagnostics only.
    #[must_use]
    pub fn multipart_gpu_filter_outputs() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_outputs)
    }

    /// Production WGPU graph reads expanded from one logical F/G store into
    /// multiple bounded immutable storage windows. Diagnostics only.
    #[must_use]
    pub fn multipart_gpu_filter_inputs() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_inputs)
    }

    /// Bounded native source assemblies performed by multipart GPU filters.
    #[must_use]
    pub fn multipart_gpu_filter_input_assemblies() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_input_assemblies)
    }

    /// Physical source windows placed into multipart GPU filter assemblies.
    #[must_use]
    pub fn multipart_gpu_filter_input_source_parts() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_input_source_parts)
    }

    /// Multipart windows that required the exact streamed fallback because
    /// their one-texel source support exceeded the device side.
    #[must_use]
    pub fn multipart_gpu_filter_input_fallbacks() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_input_fallbacks)
    }

    /// Host read-backs from the legacy streamed multipart sampler.
    #[must_use]
    pub fn multipart_gpu_filter_input_host_readbacks() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_input_host_readbacks)
    }

    /// Hits in the bounded per-filter-evaluation streamed-part readback cache.
    #[must_use]
    pub fn multipart_gpu_filter_input_readback_cache_hits() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_input_readback_cache_hits)
    }

    /// Evictions from the bounded per-filter-evaluation streamed-part readback
    /// cache. Diagnostics only.
    #[must_use]
    pub fn multipart_gpu_filter_input_readback_cache_evictions() -> u64 {
        crate::diagnostics::get(|local| &local.multipart_gpu_filter_input_readback_cache_evictions)
    }

    /// GPU filter runs that used the bounded host executor after an
    /// intermediate exceeded the configured texture side.
    #[must_use]
    pub fn gpu_filter_executor_fallbacks() -> u64 {
        crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks)
    }

    /// Destination samples integrated from immutable native snapshot mip
    /// windows (D44 R2-F) on this thread so far. Diagnostics only.
    #[must_use]
    pub fn snapshot_footprint_samples() -> u64 {
        crate::diagnostics::get(|local| &local.snapshot_footprint_samples)
    }

    /// Final retained Reader/G roles whose actual WGPU composite consumed
    /// an R4 area raster. Internal filtered-store resampling is excluded.
    #[must_use]
    pub fn final_reader_footprint_samples() -> u64 {
        crate::diagnostics::get(|local| &local.final_reader_footprint_samples)
    }

    /// Exact shader-generated warped pixel polygons, excluding cache hits.
    #[must_use]
    pub fn snapshot_warp_footprints() -> u64 {
        crate::diagnostics::get(|local| &local.snapshot_warp_footprints)
    }

    /// Physical GPU transfers of immutable warped footprint vertices.
    #[must_use]
    pub fn snapshot_warp_readbacks() -> u64 {
        crate::diagnostics::get(|local| &local.snapshot_warp_readbacks)
    }

    /// Current composition-runs override, for scoped test restoration.
    #[must_use]
    pub fn composition_runs_enabled() -> bool {
        crate::runs::enabled()
    }

    /// Physical native mip windows consumed by WGPU R2-F on this thread.
    /// Diagnostics only.
    #[must_use]
    pub fn snapshot_area_windows() -> u64 {
        crate::diagnostics::get(|local| &local.snapshot_area_windows)
    }
    /// AREA geometry plans, exact refinements, translated templates, replay
    /// terms and retained raster hits, respectively. Counts expose changing
    /// map work separately from idle reuse.
    #[must_use]
    pub fn snapshot_area_work() -> [u64; 5] {
        [
            crate::diagnostics::get(|l| &l.snapshot_area_geometry),
            crate::diagnostics::get(|l| &l.snapshot_area_exact),
            crate::diagnostics::get(|l| &l.snapshot_area_templates),
            crate::diagnostics::get(|l| &l.snapshot_area_terms),
            crate::diagnostics::get(|l| &l.snapshot_area_reused),
        ]
    }

    /// Configured grouped named reads emitted as logical transparent glass
    /// because their immutable source was unavailable. Diagnostics only.
    #[must_use]
    pub fn transparent_grouped_reads() -> u64 {
        crate::diagnostics::get(|local| &local.transparent_grouped_reads)
    }

    /// Foreign publication images uploaded into reader stores on this
    /// thread so far. Diagnostics only.
    #[must_use]
    pub fn transport_imports() -> u64 {
        crate::diagnostics::get(|local| &local.transport_imports)
    }

    /// Coherent source versions submitted for foreign pixel transport on
    /// this thread so far. Local readers use their store's immutable views
    /// and metadata and do not increment this counter.
    #[must_use]
    pub fn transport_exports() -> u64 {
        crate::diagnostics::get(|local| &local.transport_exports)
    }

    /// The stored texels of `id`'s texture, premultiplied, in RGBA order,
    /// and its size: read back from the device on wgpu (blocking). `None`
    /// when the store holds no texture for it. Diagnostics only.
    #[must_use]
    pub fn texture_bytes(
        renderer: &crate::Renderer,
        id: crate::TextureCacheId,
    ) -> Option<(iced_core::Size<u32>, Vec<u8>)> {
        crate::renderer::texture_bytes(renderer, id)
    }

    /// Makes the wgpu headless renderers this thread builds from now on
    /// present to `format` (their window engine's target), as a windowed
    /// compositor would on a swapchain of that format; `None` restores the
    /// default ([`CACHE_FORMAT`](crate::CACHE_FORMAT)). Cache textures keep
    /// their own fixed format whatever this is (D58, D60). Tests only.
    #[cfg(feature = "wgpu")]
    pub fn force_target_format(format: Option<wgpu::TextureFormat>) {
        crate::compositor::force_target_format(format);
    }

    /// Builds subsequent GPU renderers with the independent legacy
    /// presentation-format frame policy. `false` restores the canonical
    /// policy. Diagnostic reference only; existing renderers are unchanged.
    #[cfg(feature = "wgpu")]
    pub fn legacy_frame_format(on: bool) {
        crate::diagnostics::configure(|settings| settings.legacy_frame_format = on);
    }

    /// Current legacy frame-format diagnostic setting on this thread.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn legacy_frame_format_enabled() -> bool {
        crate::diagnostics::settings().legacy_frame_format
    }

    /// Stock GPU engines actually constructed on this thread so far.
    /// Cloning an engine or constructing a renderer does not increment it.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gpu_engine_builds() -> u64 {
        crate::diagnostics::get(|local| &local.gpu_engine_builds)
    }

    /// The format of `id`'s texture on wgpu; `None` when the store holds
    /// none for it or the renderer is the software one. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn texture_format(
        renderer: &crate::Renderer,
        id: crate::TextureCacheId,
    ) -> Option<wgpu::TextureFormat> {
        crate::renderer::texture_format(renderer, id)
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

    /// Idle frames before an unused glass graph entry expires.
    pub const GLASS_CACHE_IDLE_FRAMES: u64 = crate::glass_graph::KEEP;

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

    /// Current forced surface-tile diagnostic setting on this thread.
    #[must_use]
    pub fn force_tiles_setting() -> bool {
        crate::diagnostics::settings().force_tiles
    }

    /// Reads every named source's backdrop (`Backdrop::of`) on this thread
    /// in the pane's own grid, as a backdrop root's is, never as glass is:
    /// so that the glass read can be compared with the grid read of the
    /// same pane (D44 T1-c). Diagnostics only.
    pub fn force_grid_reads(on: bool) {
        crate::diagnostics::configure(|settings| settings.grid_reads = on);
    }

    /// D91's hook: reads a named source's backdrop as glass, never routed to
    /// the pane's grid. Since D56 (canonical glass) there is no routing
    /// left: a named read the grid does not need is always read as glass,
    /// in the canonical order, so this changes nothing; it is kept for the
    /// tests that name the path they exercise. Diagnostics only.
    pub fn unrouted_glass(on: bool) {
        let _ = on;
    }

    /// With `on`, every pane of glass on this thread takes D56's canonical
    /// branch (the source sampled into the pane's lattice, stored, then
    /// filtered there), even where the store's derivative is canonical
    /// already (the source's texels on the device's), so that the two can
    /// be compared. Diagnostics only.
    pub fn canonical_glass_everywhere(on: bool) {
        crate::diagnostics::configure(|settings| settings.canonical_glass_everywhere = on);
    }

    /// Canonical glass derivatives (D56) made on this thread so far: each a
    /// record of the source into the pane's lattice and one filter run.
    /// Diagnostics only.
    #[must_use]
    pub fn canonical_glass_builds() -> u64 {
        crate::node::canonical_glass_builds()
    }

    /// With `on`, glass over a tiled layer on this thread is read in cells
    /// of the layer's grid (as for a layer with a CSS filter), never in the
    /// canonical order cut to the pane, so that the cells can be tested.
    /// Diagnostics only.
    pub fn glass_in_cells(on: bool) {
        crate::diagnostics::configure(|settings| settings.glass_in_cells = on);
    }

    /// Canonical glass derivative builds (D56) tried on this thread so far,
    /// failed or not. Diagnostics only.
    #[must_use]
    pub fn canonical_glass_attempts() -> u64 {
        crate::node::canonical_glass_attempts()
    }

    /// With `on`, every canonical glass derivative's filter run on this
    /// thread fails, as a store refusing it would. Diagnostics only.
    pub fn canonical_glass_fail_filter(on: bool) {
        crate::node::canonical_glass_fail_filter(on);
    }

    /// Records on this thread so far that drew a pane of glass into the
    /// texture recorded (G5: glass inside a recording, recorded again once
    /// what it read changes). Diagnostics only.
    #[must_use]
    pub fn glass_holding_records() -> u64 {
        crate::node::glass_holding_records()
    }

    /// Canonical glass derivatives (D56) held on this thread now.
    /// Diagnostics only.
    #[must_use]
    pub fn canonical_glass_held() -> usize {
        crate::node::canonical_glass_held()
    }

    /// Draws every group surface on this thread in surface tiles of `side`
    /// texels (gutter excluded; `None`: the crate's choice), as a group too
    /// large for one texture is drawn, so that a group's surface in tiles
    /// of several sides can be compared with the same group in one texture
    /// (D44 R1': the partition changes no pixel). A layer's own tiles keep
    /// their side. Diagnostics only.
    pub fn force_surface_tiles(side: Option<u32>) {
        crate::diagnostics::configure(|settings| {
            settings.surface_tiles = side.filter(|side| *side != 0);
        });
    }

    /// Current forced group-surface tile side on this thread. Diagnostics only.
    #[must_use]
    pub fn force_surface_tiles_setting() -> Option<u32> {
        crate::diagnostics::settings().surface_tiles
    }

    /// Forces the retained glass graph's physical storage-window side for a
    /// test. `side` must be at least 5: the planner needs a complete two-texel
    /// reconstruction halo around a positive owned core. This does not
    /// change device allocation limits or production planning when unset.
    pub fn force_glass_tiles(side: Option<u32>) {
        if let Some(side) = side {
            assert!(
                side >= 5,
                "forced glass tile side must include the 2px halo"
            );
        }
        crate::diagnostics::configure(|settings| {
            settings.glass_tiles = side;
        });
    }

    /// Current test-only retained glass graph storage-window side.
    #[must_use]
    pub fn force_glass_tiles_setting() -> Option<u32> {
        crate::diagnostics::settings().glass_tiles
    }

    /// The source snapshots (D19) kept for `renderer`, and the snapshot
    /// textures this thread has recorded so far (one per part taken at a
    /// frame boundary): every reader of one source shares its snapshot.
    /// Diagnostics only.
    #[must_use]
    pub fn snapshot_counts(renderer: &crate::Renderer) -> (usize, u64) {
        crate::node::snapshot_counts(renderer)
    }

    /// How source snapshots (D19) are laid out and taken on this thread
    /// (D23): see [`SnapshotTiling`]. Diagnostics only, to compare
    /// copy-on-write tiles with a full copy and to measure them.
    pub fn snapshot_tiling(tiling: SnapshotTiling) {
        let tiling = match tiling {
            SnapshotTiling::Auto => crate::diagnostics::SnapshotTiling::Auto,
            SnapshotTiling::Whole => crate::diagnostics::SnapshotTiling::Whole,
            SnapshotTiling::Tiles { side, reuse } => {
                crate::diagnostics::SnapshotTiling::Tiles { side, reuse }
            }
        };
        crate::diagnostics::configure(|settings| settings.snapshot_tiling = tiling);
    }

    /// Current source-snapshot layout setting on this thread. Diagnostics only.
    #[must_use]
    pub fn snapshot_tiling_setting() -> SnapshotTiling {
        match crate::diagnostics::settings().snapshot_tiling {
            crate::diagnostics::SnapshotTiling::Auto => SnapshotTiling::Auto,
            crate::diagnostics::SnapshotTiling::Whole => SnapshotTiling::Whole,
            crate::diagnostics::SnapshotTiling::Tiles { side, reuse } => {
                SnapshotTiling::Tiles { side, reuse }
            }
        }
    }

    /// Reverses the retained storage-window order of a source snapshot.
    /// Diagnostics only: canonical sampling must be independent of it.
    pub fn reverse_snapshot_windows(on: bool) {
        crate::diagnostics::configure(|settings| settings.reverse_snapshot_windows = on);
    }

    /// See [`snapshot_tiling`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SnapshotTiling {
        /// The crate's choice.
        Auto,
        /// One texture when it fits, else the largest parts that fit.
        Whole,
        /// Tiles of `side` texels (with their gutter); `reuse`: only the
        /// tiles a change damaged are taken again (copy-on-write), else
        /// every tile at every boundary that takes the source.
        Tiles {
            /// The tiles' side in texels, gutter excluded.
            side: u32,
            /// Copy-on-write.
            reuse: bool,
        },
    }

    /// What `renderer`'s frame boundaries did with snapshots (D23):
    /// textures recorded, tiles kept from the version before, boundaries
    /// that took any snapshot, and the time spent in them. Diagnostics
    /// only.
    #[must_use]
    pub fn snapshot_stats(renderer: &crate::Renderer) -> SnapshotStats {
        let (recorded, reused, boundaries, nanos) = crate::node::snapshot_stats(renderer);
        SnapshotStats {
            recorded,
            reused,
            boundaries,
            boundary_time: std::time::Duration::from_nanos(nanos),
        }
    }

    /// Retained member subtrees actually traversed while snapshot parts were
    /// recorded on this thread. D24's spatial culling reduces this without
    /// changing the snapshot's bytes. Diagnostics only.
    #[must_use]
    pub fn snapshot_member_draws() -> u64 {
        crate::diagnostics::local(|local| local.snapshot_member_draws.get())
    }

    /// The coherent local publication version of `source`: renderer/store
    /// generation, content version, placement version and the source frame
    /// that produced that placement. `None` before a complete publication
    /// or after closure. Diagnostics only.
    #[must_use]
    pub fn snapshot_version(
        renderer: &crate::Renderer,
        source: &crate::TextureCache,
    ) -> Option<(u64, u64, u64, u64)> {
        crate::node::snapshot_version(renderer, source.id())
    }

    /// Handles to the textures of `source`'s published snapshot version on
    /// `renderer` (one per part or tile, in order; empty when none is
    /// published), held as a reader or a transfer holds a version: until
    /// they are dropped, those textures keep what they hold (D23), whatever
    /// later boundaries publish. Diagnostics only.
    #[must_use]
    pub fn hold_snapshot(
        renderer: &crate::Renderer,
        source: &crate::TextureCache,
    ) -> Vec<crate::TextureCache> {
        crate::node::hold_snapshot(renderer, source)
    }

    /// One exact published snapshot version retained across later frame
    /// boundaries. Tests demand bytes through the production mip assembler
    /// when the logical level fits; under a device cap, level zero is stitched
    /// from its exact owned native parts in bounded CPU memory.
    #[derive(Debug)]
    pub struct HeldSnapshotVersion {
        pixels: std::sync::Arc<crate::snapshot_mip::Pixels>,
        geometry: crate::node::SourceHeld,
    }

    /// Retains the publication's native level zero and lazy mip owner.
    #[must_use]
    pub fn hold_snapshot_version(
        renderer: &crate::Renderer,
        source: &crate::TextureCache,
    ) -> Option<HeldSnapshotVersion> {
        crate::node::hold_snapshot_state(renderer, source)
            .map(|(pixels, geometry)| HeldSnapshotVersion { pixels, geometry })
    }

    /// Exact source placement and logical/physical layout of two held versions.
    /// Version counters and the boundary frame are deliberately separate from
    /// geometry: an asynchronous comparison may provisionally republish equal
    /// bytes with the same geometry under a newer version. Diagnostics only.
    #[must_use]
    pub fn held_snapshot_geometry_equal(a: &HeldSnapshotVersion, b: &HeldSnapshotVersion) -> bool {
        let (a, b) = (&a.geometry, &b.geometry);
        a.extent == b.extent
            && a.layout_origin == b.layout_origin
            && a.scale.to_bits() == b.scale.to_bits()
            && a.parts == b.parts
            && a.to_root == b.to_root
    }

    /// Native bytes of one whole logical level of a held publication. The
    /// level may first be materialised after newer versions were published.
    #[must_use]
    pub fn held_snapshot_level_bytes(
        renderer: &mut crate::Renderer,
        held: &HeldSnapshotVersion,
        level: u32,
    ) -> Option<(iced_core::Size<u32>, Vec<u8>)> {
        let size = held.pixels.level_size(level);
        if let Some(window) = held.pixels.read_window(renderer, level, (0, 0), size) {
            return crate::renderer::texture_bytes(renderer, window.cache.id());
        }
        // A simulated device cap can reject the whole logical level even
        // though its immutable level-zero parts are all present. Stitch only
        // those native parts in CPU memory; this never allocates an oversized
        // GPU texture or resamples the pixels. Signed origins intentionally
        // crop gutters and any exterior to the exact logical rectangle.
        if level != 0 || size.width == 0 || size.height == 0 {
            return None;
        }
        let row_bytes = usize::try_from(size.width).ok()?.checked_mul(4)?;
        let height = usize::try_from(size.height).ok()?;
        let texels = usize::try_from(size.width).ok()?.checked_mul(height)?;
        let total_bytes = row_bytes.checked_mul(height)?;
        let mut stitched = vec![0; total_bytes];
        let mut covered = vec![false; texels];
        let logical_width = i64::from(size.width);
        let logical_height = i64::from(size.height);
        for (cache, origin, part_size, owned) in held.pixels.level0_windows_for_testing() {
            let (actual_size, part_bytes) = crate::renderer::texture_bytes(renderer, cache.id())?;
            if actual_size != part_size {
                return None;
            }
            let part_width = usize::try_from(part_size.width).ok()?;
            let part_height = usize::try_from(part_size.height).ok()?;
            let expected_part_bytes = part_width.checked_mul(part_height)?.checked_mul(4)?;
            if part_bytes.len() != expected_part_bytes {
                return None;
            }
            let origin_x = i64::from(origin.0);
            let origin_y = i64::from(origin.1);
            let owned_x0 = i64::from(owned[0]);
            let owned_y0 = i64::from(owned[1]);
            let owned_x1 = i64::from(owned[2]);
            let owned_y1 = i64::from(owned[3]);
            if owned_x0 < origin_x
                || owned_y0 < origin_y
                || owned_x1 > origin_x + i64::try_from(part_width).ok()?
                || owned_y1 > origin_y + i64::try_from(part_height).ok()?
            {
                return None;
            }
            let x0 = i64::from(owned[0]).max(0).min(logical_width);
            let y0 = i64::from(owned[1]).max(0).min(logical_height);
            let x1 = i64::from(owned[2]).max(x0).min(logical_width);
            let y1 = i64::from(owned[3]).max(y0).min(logical_height);
            if owned[2] < owned[0]
                || owned[3] < owned[1]
                || i64::from(owned[2]) > logical_width
                || i64::from(owned[3]) > logical_height
            {
                return None;
            }
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            for y in y0..y1 {
                let source_y = usize::try_from(y - i64::from(origin.1)).ok()?;
                let source_x = usize::try_from(x0 - i64::from(origin.0)).ok()?;
                let width = usize::try_from(x1 - x0).ok()?;
                if source_y >= part_height
                    || source_x > part_width
                    || width > part_width.saturating_sub(source_x)
                {
                    return None;
                }
                let source_start = source_y
                    .checked_mul(part_width)?
                    .checked_add(source_x)?
                    .checked_mul(4)?;
                let source_end = source_start.checked_add(width.checked_mul(4)?)?;
                if source_end > part_bytes.len() {
                    return None;
                }
                let target_y = usize::try_from(y).ok()?;
                let target_start = target_y
                    .checked_mul(row_bytes)?
                    .checked_add(usize::try_from(x0).ok()?.checked_mul(4)?)?;
                let target_end = target_start.checked_add(width.checked_mul(4)?)?;
                if target_end > stitched.len() {
                    return None;
                }
                let coverage_start = target_y
                    .checked_mul(usize::try_from(size.width).ok()?)?
                    .checked_add(usize::try_from(x0).ok()?)?;
                let coverage_end = coverage_start.checked_add(width)?;
                if covered[coverage_start..coverage_end]
                    .iter()
                    .any(|seen| *seen)
                {
                    return None;
                }
                covered[coverage_start..coverage_end].fill(true);
                stitched[target_start..target_end]
                    .copy_from_slice(&part_bytes[source_start..source_end]);
            }
        }
        if covered.iter().any(|covered| !covered) {
            return None;
        }
        Some((size, stitched))
    }

    /// Number of nonzero-level tiles materialised for this publication.
    #[must_use]
    pub fn held_snapshot_mip_tiles(held: &HeldSnapshotVersion) -> usize {
        held.pixels.built_mip_tiles()
    }

    /// Native level-zero storage parts of this exact publication. Unlike
    /// [`hold_snapshot`]'s compatibility views, these are the immutable
    /// multipart windows owned by the mip/sampling representation itself.
    /// Diagnostics only.
    #[must_use]
    pub fn held_snapshot_level0_parts(held: &HeldSnapshotVersion) -> Vec<crate::TextureCache> {
        held.pixels.level0.clone()
    }

    /// Native part origins, sizes, and exact logical owned rectangles for a
    /// held publication. Diagnostics only: this exposes layout identity so a
    /// partition mismatch can be distinguished from a byte reconstruction
    /// error without relaxing the native equality assertion.
    #[must_use]
    #[allow(
        clippy::type_complexity,
        reason = "preserve the diagnostic tuple signature"
    )]
    pub fn held_snapshot_level0_layout(
        held: &HeldSnapshotVersion,
    ) -> Vec<((i32, i32), iced_core::Size<u32>, [u32; 4])> {
        held.pixels
            .level0_windows_for_testing()
            .into_iter()
            .map(|(_, origin, size, owned)| (origin, size, owned))
            .collect()
    }

    /// Content version carried by this exact immutable publication. Diagnostics only.
    #[must_use]
    pub fn held_snapshot_content_version(held: &HeldSnapshotVersion) -> u64 {
        held.pixels.content_version
    }

    /// The own textures of the members `source`'s published snapshot version
    /// on `renderer` was taken with, in paint order (D26: a snapshot holds
    /// the source as the frame before completed it, members included);
    /// `None` when none is published, or it was not taken from a layer's
    /// members (a texture no layer draws, a 3D context). Diagnostics only.
    #[must_use]
    pub fn snapshot_members(
        renderer: &crate::Renderer,
        source: &crate::TextureCache,
    ) -> Option<Vec<crate::TextureCacheId>> {
        crate::node::snapshot_members(renderer, source)
    }

    /// How many notings of what the renderer of store `store` (its
    /// [`frames_of`](crate::TextureRenderer::frames_of)) drew stand on this
    /// thread: the layers, flattened pictures, tiled layers, 3D contexts and
    /// texture sources glass and snapshot reads look up (D27). A dropped
    /// renderer's go at the next boundary of any renderer on the thread.
    /// Diagnostics only.
    #[must_use]
    pub fn glass_registrations(store: usize) -> usize {
        crate::node::glass_registrations(store)
    }

    /// How many snapshot sources the renderer of store `store` drew whose
    /// widget state left the tree since that renderer's last frame boundary
    /// stand on this thread, kept until that boundary has taken them as the
    /// frame before completed them (D31). Zero after every boundary.
    /// Diagnostics only.
    #[must_use]
    pub fn closing_sources(store: usize) -> usize {
        crate::node::closing_sources(store)
    }

    /// See [`snapshot_stats`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SnapshotStats {
        /// Snapshot textures recorded.
        pub recorded: u64,
        /// Tiles kept, unrecorded, from the version before.
        pub reused: u64,
        /// Boundaries that took a snapshot.
        pub boundaries: u64,
        /// The time spent taking snapshots at boundaries (CPU time: on
        /// `wgpu`, encoding, not the GPU's work).
        pub boundary_time: std::time::Duration,
    }

    /// A handle on `renderer`'s snapshot store (D22) that does not keep it:
    /// [`SnapshotProbe::alive`] tells whether the store's snapshots are
    /// still held anywhere, and how many. Diagnostics only, for tests that
    /// assert a dropped renderer frees its snapshots.
    #[must_use]
    pub fn snapshot_probe(renderer: &crate::Renderer) -> SnapshotProbe {
        SnapshotProbe(crate::node::snapshot_probe(renderer))
    }

    /// See [`snapshot_probe`].
    #[derive(Debug, Clone)]
    pub struct SnapshotProbe(crate::node::Probe);

    impl SnapshotProbe {
        /// How many snapshots the store holds; `None` once it is freed.
        #[must_use]
        pub fn alive(&self) -> Option<usize> {
            self.0.alive()
        }
    }

    /// How many reads of a named source drawn only by another renderer
    /// (another window's, D21 review Q10) were reported on this thread: each
    /// such source is reported once per reading renderer, and reads
    /// transparent. Diagnostics only.
    #[must_use]
    pub fn foreign_source_reads() -> u64 {
        crate::node::foreign_source_reads()
    }

    /// Where `renderer`'s texture store lives in memory: what a renderer at
    /// a reused address shares with a dropped one, and what must not serve
    /// as its identity (D22; the identity is
    /// [`frames_of`](crate::TextureRenderer::frames_of)). Diagnostics only.
    #[must_use]
    pub fn store_address(renderer: &crate::Renderer) -> usize {
        crate::renderer::store_address(renderer)
    }

    /// Makes every feedback read (D8) on this thread publish each new
    /// capture and count it as changed, whatever its comparison would say:
    /// feedback that never stops, independent of the change detection
    /// (D12), as a reference for where it should stop. Diagnostics only.
    pub fn feedback_never_same(on: bool) {
        crate::diagnostics::configure(|settings| settings.feedback_never_same = on);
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
    /// would refuse the allocation — so that the paths that partition when
    /// a texture is too large can be tested at small sizes. Below a tile
    /// with its gutters (1 032 texels) tiled content cannot be recorded
    /// either, as on a device that small. Values below 5 cannot hold even
    /// one exact filtered output texel and its two-texel gutters; they are
    /// an intentionally unsupported diagnostic configuration, not a model
    /// of a supported backend. Diagnostics only.
    pub fn simulate_max_texture_size(max: Option<u32>) {
        crate::diagnostics::configure(|settings| {
            settings.max_texture_size = max.filter(|max| *max != 0);
        });
    }

    /// Current simulated frame texture limit on this thread. Diagnostics only.
    #[must_use]
    pub fn simulated_max_texture_size() -> Option<u32> {
        crate::diagnostics::settings().max_texture_size
    }

    /// Simulates only the maximum texture side of a foreign snapshot's
    /// receiving device. Unlike [`simulate_max_texture_size`], this does not
    /// constrain the rest of the frame; it isolates receiver-side transport
    /// repartition when publisher and reader devices have different limits.
    pub fn simulate_transfer_texture_size(max: Option<u32>) {
        crate::diagnostics::configure(|settings| {
            settings.transfer_texture_size = max.filter(|max| *max != 0);
        });
    }

    /// The levels of detail layers' tiles were recorded at on this thread
    /// since the last call, one bit per level (bit 0: full resolution, bit
    /// 1: half, …). Diagnostics only.
    #[must_use]
    pub fn recorded_tile_levels() -> u32 {
        crate::diagnostics::local(|local| local.tile_levels.replace(0))
    }

    /// Composites drawn on this thread on wgpu blend by the hardware's
    /// fixed-function blending (`true`), as before D67, in place of the one
    /// exact shader blend: flat composites in their own pass, a 3D context
    /// in one multisampled pass resolved by the hardware. The reference
    /// the exact blend's fail-first tests and cost measurements compare
    /// with. Diagnostics only.
    pub fn fixed_function_blend(on: bool) {
        crate::diagnostics::configure(|settings| {
            settings.gpu.fixed_function_blend = on;
        });
    }

    /// The exact blend's work on wgpu so far, in this process (D67):
    /// `(passes, destination copies, bytes copied, refused draws)`. A
    /// refused draw is one onto a target the exact blend cannot take, which
    /// is not drawn (D70: no fixed-function fallback; unreachable by
    /// construction, so always 0). Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn blend_counts() -> (u64, u64, u64, u64) {
        crate::blend::counts::read()
    }

    /// D70's presentation work on wgpu so far: `(conversions of an
    /// offscreen frame onto a presentation target, on this thread;
    /// offscreen frame bytes allocated, in this process)`. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn presentation_counts() -> (u64, u64) {
        crate::blend::counts::presentation()
    }

    /// D72: `false` turns the identity copy off for composites drawn on this
    /// thread (an identity then blends as any composite does, its source
    /// held to a premultiplied colour); `true` (the default) restores it.
    /// The reference of D72's fail-first runs. Diagnostics only.
    pub fn identity_copies(on: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.identity_copy_off = !on);
    }

    /// D70: makes presentation on this thread treat every target as one
    /// without `COPY_SRC` (a swapchain that cannot be copied from): the
    /// frame is drawn offscreen and converted onto it. Tests only.
    pub fn force_uncopyable_surface(on: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.uncopyable_surface = on);
    }

    /// Current uncopyable-surface diagnostic setting on this thread.
    #[must_use]
    pub fn force_uncopyable_surface_enabled() -> bool {
        crate::diagnostics::settings().gpu.uncopyable_surface
    }

    /// D46: wgpu devices requested on this thread from now on ask for
    /// timestamp queries when their adapter has them, and then time the
    /// crate's composite, 3D-context, filter and gradient passes; the
    /// timings are collected asynchronously by [`take_gpu_timings`].
    /// Devices requested without it time nothing. Diagnostics only.
    #[cfg(feature = "wgpu")]
    pub fn gpu_timestamps(on: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.timestamps = on);
    }

    /// Pauses or resumes new diagnostic timestamp pairs, without changing
    /// rendering or discarding pending pairs. Pause on the drawing thread
    /// after submission before draining with [`take_gpu_timings`].
    #[cfg(feature = "wgpu")]
    pub fn gpu_timestamp_capture(on: bool) {
        crate::timing::set_capture(on);
    }

    /// Signed microseconds on the diagnostic host-span clock. This is a host
    /// event timestamp, never a GPU completion or presentation timestamp.
    /// Events before the first call retain their negative offset.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn host_timestamp_us(at: std::time::Instant) -> i128 {
        crate::timing::host_timestamp_us(at)
    }

    /// Whether `renderer` times its passes (see [`gpu_timestamps`]):
    /// `false` on the software renderer, for a device requested without
    /// the hook, or on an adapter without timestamp queries.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn times_passes(renderer: &crate::Renderer) -> bool {
        crate::renderer::times_passes(renderer)
    }

    /// D76: `false` makes composites drawn on this thread read their source
    /// through its sRGB view, each texel's decode snapped to its byte by
    /// search (the read before D76); `true` (the default) lets a composite
    /// read a GPU-local copy of the source's stored bytes, each decoded by
    /// one table lookup. The two give the same bytes (`tests/read_bytes.rs`);
    /// the reference of that comparison and of cost measurements.
    /// Diagnostics only.
    #[cfg(feature = "wgpu")]
    pub fn source_byte_reads(on: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.source_bytes_off = !on);
    }

    /// D76: `(composites that read their source's stored bytes, bytes
    /// copied for them)` so far, in this process. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn source_byte_copies() -> (u64, u64) {
        crate::composite::source_bytes::counts()
    }

    /// One pass's GPU time (see [`take_gpu_timings`]).
    #[cfg(feature = "wgpu")]
    pub use crate::timing::GpuTiming;

    /// D89: what the gradient CPU rasters' refinement did on this thread.
    pub use crate::gradient::{
        Refinement as GradientRefinement, refinement as gradient_refinement,
        reset_refinement as reset_gradient_refinement,
    };

    /// D46: the GPU times of the timed passes whose results have come back
    /// since the last call, in recording order, plus how many are still on
    /// their way and how many failed to map. Never waits: it asks for the
    /// readings of every pass recorded so far (call it after the frames
    /// that recorded them were submitted, e.g. after a screenshot) and polls
    /// each device once without blocking; call again for the rest.
    /// Process-wide: measure one renderer at a time. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn take_gpu_timings() -> (Vec<GpuTiming>, usize, usize) {
        crate::timing::take()
    }

    /// Writes `bytes` (premultiplied RGBA, `size` texels, rows packed) as the
    /// stored texels of `cache`'s texture on wgpu, recording it first (empty)
    /// at `size`: any texel, valid or not, as storage. `false` on the
    /// software renderer or when nothing was recorded. Tests only.
    #[cfg(feature = "wgpu")]
    pub fn write_texture_bytes(
        renderer: &mut crate::Renderer,
        cache: &crate::TextureCache,
        size: iced_core::Size<u32>,
        bytes: &[u8],
    ) -> bool {
        crate::renderer::write_texture_bytes(renderer, cache, size, bytes)
    }

    /// D70: ends the frame `renderer` drew (as a screenshot does) and
    /// presents it, as the window's compositor presents a frame, onto a
    /// new presentation target of `format` and `size` (with `COPY_SRC`, so
    /// it can be read back; [`force_uncopyable_surface`] makes presentation
    /// treat it as without): its texels as stored, rows packed (4 bytes a
    /// texel; 8 for `Rgba16Float`), channel order as the format's. `None` on
    /// the software renderer, or for a frame drawn for another target.
    /// Tests only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn present_to(
        renderer: &mut crate::Renderer,
        size: iced_core::Size<u32>,
        scale_factor: f32,
        background: iced_core::Color,
        format: wgpu::TextureFormat,
    ) -> Option<Vec<u8>> {
        crate::renderer::present_to(renderer, size, scale_factor, background, format)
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

    /// D107: one composite drawn onto a frame (not into a recording) on
    /// this thread while [`log_composites`] is on, as `draw_cached` was
    /// handed it: what a test needs to hold the frame's pixels to a model
    /// over the texels the backend recorded ([`texture_bytes`] of
    /// `texture`).
    #[derive(Debug, Clone, PartialEq)]
    pub struct LoggedComposite {
        /// The texture read: a layer's own, one of its tiles or levels.
        pub texture: crate::TextureCacheId,
        /// Where the texture is laid out, in the composite's space.
        pub bounds: iced_core::Rectangle,
        /// The content rectangle inside `bounds`.
        pub content: iced_core::Rectangle,
        /// The clip, in the renderer's current space.
        pub clip: iced_core::Rectangle,
        /// The composite's space to device pixels, by rows (`x`, `y`, `w`):
        /// the device scale, the renderer's current transformation and the
        /// composite's transform, each `f32`, composed in `f64`.
        pub to_device: [f64; 9],
        /// The reconstruction kernel.
        pub quality: crate::FilterQuality,
        /// The group opacity, as handed over.
        pub opacity: f32,
        /// Rounded corners of the content (`top_left`, `top_right`,
        /// `bottom_right`, `bottom_left`).
        pub corners: [f32; 4],
        /// For a tile: the part of `bounds` it owns (`[x0, y0, x1, y1]`,
        /// half-open), the whole layer's rectangle, and the layer's texels
        /// per unit.
        pub owned: Option<([f32; 4], iced_core::Rectangle, f32)>,
        /// For a group's surface: the rectangles (`[x0, y0, x1, y1]`) whose
        /// union is the shape the group paints.
        pub cut: Option<Vec<[f64; 4]>>,
        /// Whether a warp, an extra clip polygon or a cut to the content
        /// applies (a model of the plain composite does not cover them).
        pub other: bool,
    }

    /// D107: logs every composite drawn onto a frame on this thread while
    /// `on` (see [`LoggedComposite`]); off drops the log. Tests only.
    pub fn log_composites(on: bool) {
        crate::diagnostics::local(|local| {
            *local.composite_log.borrow_mut() = on.then(Vec::new);
        });
    }

    /// D107: the composites logged on this thread since the last take.
    #[must_use]
    pub fn take_composites() -> Vec<LoggedComposite> {
        crate::diagnostics::local(|local| {
            local
                .composite_log
                .borrow_mut()
                .as_mut()
                .map(std::mem::take)
                .unwrap_or_default()
        })
    }

    /// Notes one composite for [`log_composites`].
    pub(crate) fn log_composite(
        texture: crate::TextureCacheId,
        bounds: iced_core::Rectangle,
        content: iced_core::Rectangle,
        clip: iced_core::Rectangle,
        composite: &crate::Composite,
        current: iced_animate::transform::Homography,
        scale: f32,
    ) {
        let _ = crate::diagnostics::local(|local| {
            let mut log = local.composite_log.borrow_mut();
            let log = log.as_mut()?;
            let rows = |h: iced_animate::transform::Homography| h.to_array().map(f64::from);
            let mul = |a: [f64; 9], b: [f64; 9]| -> [f64; 9] {
                std::array::from_fn(|i| {
                    let (r, c) = (i / 3, i % 3);
                    (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum()
                })
            };
            let device = [
                f64::from(scale),
                0.0,
                0.0,
                0.0,
                f64::from(scale),
                0.0,
                0.0,
                0.0,
                1.0,
            ];
            let to_device = mul(
                mul(device, rows(current)),
                rows(composite.transform.flatten()),
            );
            let corners = composite.corners;
            log.push(LoggedComposite {
                texture,
                bounds,
                content,
                clip,
                to_device,
                quality: composite.quality,
                opacity: composite.opacity,
                corners: [
                    corners.top_left,
                    corners.top_right,
                    corners.bottom_right,
                    corners.bottom_left,
                ],
                owned: composite.owned,
                cut: composite.cut.as_ref().map(|cut| cut.rects().to_vec()),
                other: composite.warp.is_live() || composite.clip.is_some() || composite.to_content,
            });
            Some(())
        });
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

    /// F-R11: pixels drawn on this thread so far that the exact coverage
    /// evaluator could not decide (D111's explicit errors: an unproven
    /// multi-arc tie, the refinement guard, an allocation failure). Each
    /// is logged with `log::error!` and stored by an explicit stand-in
    /// (its enclosure's upper store, D99's tie direction), never left
    /// transparent. Expected 0; tests assert it.
    #[must_use]
    pub fn undecided_pixels() -> u64 {
        crate::diagnostics::get(|local| &local.undecided_pixels)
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

    /// Layers' group surfaces (one texture each, not tiles) recorded on this
    /// thread so far. Diagnostics only, for tests that assert an unchanged
    /// group records nothing at rest.
    #[must_use]
    pub fn group_surface_records() -> u64 {
        crate::diagnostics::get(|local| &local.group_surface_records)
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

    /// The `wgpu` gradient draws' CPU share on this thread (build round:
    /// the pixels the shader's fast path does not draw, `gradient/edges.rs`):
    /// `(pixels computed, shares computed)`; a share drawn again unchanged
    /// is reused, not counted. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_edge_work() -> (u64, u64) {
        let gpu = crate::diagnostics::gpu();
        (
            crate::diagnostics::read(&gpu.gradient_edge_pixels),
            crate::diagnostics::read(&gpu.gradient_edge_sets),
        )
    }

    /// The gradient pipelines built at once (a headless renderer's) for
    /// what was drawn on this thread: each variant (`features/colour`) and
    /// the driver's compile time. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_pipeline_builds() -> Vec<(String, std::time::Duration)> {
        crate::diagnostics::gpu()
            .gradient_builds
            .lock()
            .map(|builds| builds.iter().map(|(v, d)| (v.to_string(), *d)).collect())
            .unwrap_or_default()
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

    /// Draws every gradient drawn on this thread with `source` in place of
    /// the specialised shaders (`None`: those): one pipeline for every draw,
    /// from WGSL with `gradient.wgsl`'s substitution markers (its `divide`
    /// included), so a test can compare the split shader with the shader
    /// as one ([`gradient_shader_whole`]) or with an older one. Reset it
    /// after.
    #[cfg(feature = "wgpu")]
    pub fn override_gradient_shader(source: Option<&'static str>) {
        crate::diagnostics::configure(|settings| settings.gpu.gradient_shader = source);
    }

    /// Builds the gradient pipelines of what is drawn on this thread in the
    /// background, as a window's renderer does, even in a headless renderer
    /// (which otherwise builds them at once): until a pipeline is ready its
    /// gradients are drawn from the CPU's raster, and the build wakes
    /// [`crate::pipeline_wakes`] and [`crate::wake_on_pipelines`]. Reset
    /// it after.
    #[cfg(feature = "wgpu")]
    pub fn build_gradient_pipelines_in_background(background: bool) {
        crate::diagnostics::configure(|settings| settings.gpu.gradient_background = background);
    }

    /// Gradient pipelines built in the background for what was drawn on
    /// this thread, and gradient draws drawn from the CPU's raster while
    /// they were built. Diagnostics only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_background_builds() -> (u64, u64) {
        let gpu = crate::diagnostics::gpu();
        (
            crate::diagnostics::read(&gpu.gradient_background_builds),
            crate::diagnostics::read(&gpu.gradient_pipeline_waits),
        )
    }

    /// The gradient shader variants (`features/colour`, as
    /// `src/gradient/shader_budgets.txt` names them) the `wgpu` pipelines
    /// drew with for what was drawn on this thread, sorted. Diagnostics
    /// only.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_variants_drawn() -> Vec<String> {
        let gpu = crate::diagnostics::gpu();
        gpu.gradient_variants
            .lock()
            .map(|drawn| drawn.iter().map(ToString::to_string).collect())
            .unwrap_or_default()
    }

    /// Number of distinct gradient variants drawn by the GPU. Unlike the
    /// named diagnostic, this reads the count without allocating strings.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_variant_count() -> usize {
        crate::diagnostics::gpu()
            .gradient_variants
            .lock()
            .map(|drawn| drawn.len())
            .unwrap_or_default()
    }

    /// `gradient.wgsl` with every feature on, without the `divide` put
    /// before it: the shader as one pipeline, as it was before the split.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gradient_shader_whole() -> String {
        crate::gradient::gpu::specialise(include_str!("shader/gradient.wgsl"), |_| true)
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

    /// The wgpu filter shader's passes of `plan` on `input`, read back as
    /// `f32` over `output` before any store (mirrored at `mirror`, as a
    /// backdrop filter, when given), on the adapter `WGPU_BACKEND` and
    /// `VK_ICD_FILENAMES` select: the adapter's name and the texels. What
    /// [`Plan::run`](iced_animate::filter::Plan::run) (or `run_mirrored`)
    /// computes on the CPU, for bit-for-bit comparisons. `None` without an
    /// adapter.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn gpu_filter_f32(
        plan: &iced_animate::filter::Plan,
        input: &iced_animate::filter::Image,
        output: iced_animate::filter::TexelRect,
        mirror: Option<iced_animate::filter::TexelRect>,
    ) -> Option<(String, iced_animate::filter::Image)> {
        let filters = GpuFilters::new()?;
        let out = filters.run_f32(plan, input, output, mirror);
        Some((filters.adapter().to_owned(), out))
    }

    /// D64: a wgpu cache texel's (RGBA8, [`CACHE_FORMAT`](crate::CACHE_FORMAT))
    /// filter working value, as every wgpu filter path loads it: the
    /// executor's premultiplied encoded `f32` RGBA. The definitions are in
    /// `effect/boundary.rs`.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn filter_load_from_cache(texel: [u8; 4]) -> [f32; 4] {
        crate::effect::boundary::load(texel)
    }

    /// D64: a filter working value as every wgpu filter path stores it into
    /// a cache texel (RGBA8, [`CACHE_FORMAT`](crate::CACHE_FORMAT)): the
    /// software backend's bytes carried into wgpu's storage.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn filter_store_into_cache(texel: [f32; 4]) -> [u8; 4] {
        crate::effect::boundary::store(texel)
    }

    /// The most bytes the wgpu filter pipelines' pools keep between runs.
    #[cfg(feature = "wgpu")]
    pub const FILTER_POOL_BUDGET: u64 = crate::effect::gpu::POOL_BUDGET;

    /// Frame boundaries a pooled filter intermediate survives unused.
    #[cfg(feature = "wgpu")]
    pub const FILTER_POOL_IDLE_FRAMES: u32 = crate::effect::gpu::POOL_IDLE_FRAMES;

    /// A future polled to completion on this thread (no executor here).
    #[cfg(feature = "wgpu")]
    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        struct Unpark(std::thread::Thread);
        impl std::task::Wake for Unpark {
            fn wake(self: std::sync::Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = std::sync::Arc::new(Unpark(std::thread::current())).into();
        let mut context = std::task::Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            if let std::task::Poll::Ready(out) = future.as_mut().poll(&mut context) {
                return out;
            }
            std::thread::park();
        }
    }

    /// The wgpu filter pipelines on a device of their own (the adapter
    /// `WGPU_BACKEND` and `VK_ICD_FILENAMES` select, wgpu's default limits:
    /// a largest texture side of 8 192), kept across runs as a store keeps
    /// them, so that tests can watch their pools and intermediates.
    /// Diagnostics only.
    #[cfg(feature = "wgpu")]
    pub struct GpuFilters {
        pipelines: crate::effect::gpu::FilterPipelines,
        queue: wgpu::Queue,
        device: wgpu::Device,
        adapter: String,
        _permit: gpu_permit::GpuPermit,
    }

    #[cfg(feature = "wgpu")]
    impl std::fmt::Debug for GpuFilters {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("GpuFilters")
                .field("adapter", &self.adapter)
                .finish_non_exhaustive()
        }
    }

    #[cfg(feature = "wgpu")]
    impl GpuFilters {
        /// The pipelines on a new device, storing into `Rgba8Unorm` (the
        /// executor's encoded bytes, unconverted); `None` without an
        /// adapter.
        #[must_use]
        pub fn new() -> Option<Self> {
            Self::with_format(wgpu::TextureFormat::Rgba8Unorm)
        }

        /// The pipelines on a new device, storing into the caches' format
        /// ([`CACHE_FORMAT`](crate::CACHE_FORMAT)), as a renderer's store
        /// does; `None` without an adapter.
        #[must_use]
        pub fn for_caches() -> Option<Self> {
            Self::with_format(crate::CACHE_FORMAT)
        }

        fn with_format(format: wgpu::TextureFormat) -> Option<Self> {
            let permit = gpu_permit::for_headless()?;
            let instance = probing_wgpu(|| {
                wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                    ..Default::default()
                })
            });
            let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
            .ok()?;
            let name = format!(
                "{} ({:?})",
                adapter.get_info().name,
                adapter.get_info().backend
            );
            let (device, queue) =
                block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
            let pipelines = crate::effect::gpu::FilterPipelines::new(&device, &queue, format);
            Some(Self {
                pipelines,
                queue,
                device,
                adapter: name,
                _permit: permit,
            })
        }

        /// The adapter's name and backend.
        #[must_use]
        pub fn adapter(&self) -> &str {
            &self.adapter
        }

        /// The device's largest texture side.
        #[must_use]
        pub fn max_texture_side(&self) -> u32 {
            self.device.limits().max_texture_dimension_2d
        }

        /// See [`gpu_filter_f32`].
        #[must_use]
        pub fn run_f32(
            &self,
            plan: &iced_animate::filter::Plan,
            input: &iced_animate::filter::Image,
            output: iced_animate::filter::TexelRect,
            mirror: Option<iced_animate::filter::TexelRect>,
        ) -> iced_animate::filter::Image {
            self.pipelines
                .run_f32(&self.device, &self.queue, plan, input, output, mirror)
        }

        /// The store's path: `source` (RGBA8 bytes, `width` × `height`,
        /// uploaded to a texture of the store's format: `Rgba8Unorm` from
        /// [`new`](Self::new), the caches' from
        /// [`for_caches`](Self::for_caches)) filtered by `plan`
        /// into a new target of `size` whose first texel is source texel
        /// `offset` (mirrored at `mirror` when given), the target read back
        /// as RGBA8 bytes, row by row.
        #[must_use]
        pub fn run_bytes(
            &self,
            plan: &iced_animate::filter::Plan,
            source: &[u8],
            source_size: iced_core::Size<u32>,
            offset: (i64, i64),
            size: iced_core::Size<u32>,
            mirror: Option<iced_animate::filter::TexelRect>,
        ) -> Vec<u8> {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache testing filter source"),
                size: wgpu::Extent3d {
                    width: source_size.width,
                    height: source_size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.pipelines.format(),
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.queue.write_texture(
                texture.as_image_copy(),
                source,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(source_size.width * 4),
                    rows_per_image: Some(source_size.height),
                },
                texture.size(),
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let mut job = crate::effect::FilterJob::new(
                std::sync::Arc::new(plan.clone()),
                offset,
                size,
                1.0,
                None,
            );
            if let Some(mirror) = mirror {
                job = job.with_mirror(mirror);
            }
            let target =
                self.pipelines
                    .run(&self.device, &self.queue, &view, source_size, &job, None);
            let target = target.texture();
            let (w, h) = (target.width(), target.height());
            let row = (w * 4).div_ceil(256) * 256;
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache testing filter readback"),
                size: u64::from(row) * u64::from(h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(h),
                    },
                },
                target.size(),
            );
            let _ = self.queue.submit(Some(encoder.finish()));
            readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let bytes = readback.slice(..).get_mapped_range().to_vec();
            let mut out = Vec::with_capacity(size.width as usize * size.height as usize * 4);
            for y in 0..size.height.min(h) as usize {
                let start = y * row as usize;
                out.extend_from_slice(&bytes[start..start + size.width.min(w) as usize * 4]);
            }
            out
        }

        /// A frame boundary, as a store marks one: the pools age.
        pub fn frame_boundary(&self) {
            self.pipelines.frame_boundary();
        }

        /// The bytes the pools hold between runs.
        #[must_use]
        pub fn pool_bytes(&self) -> u64 {
            self.pipelines.pool_bytes()
        }

        /// The longest side of any intermediate the runs asked for.
        #[must_use]
        pub fn largest_intermediate(&self) -> u32 {
            self.pipelines.largest_intermediate()
        }
    }

    /// Waits until `publisher` has completed every immutable image of
    /// `source`. Tests use this to prove GPU transfer makes progress while
    /// publisher and reader windows are otherwise idle.
    pub async fn wait_for_publication(
        scope: &crate::PublicationScope,
        publisher: crate::effect::Publisher,
        source: crate::TextureCacheId,
    ) {
        scope.wait_for_complete(publisher, source).await;
    }

    /// The cross-process budget of `wgpu` devices, and of the video memory
    /// they use, that headless renderers keep to: pools of `flock`ed lock
    /// files, which the kernel releases when a holder exits. Enabled by
    /// `LUMINATE_GPU_PERMITS=on` or a positive slot count, including
    /// for downstream `iced_test` runs. Unset or `off` disables the budget.
    ///
    /// A test whose renderer draws large textures builds it inside
    /// [`gpu_permit::with_device_mib`], or its file's renderer helper inside
    /// [`gpu_permit::weighted`] (MiB by test name); a test that requests its
    /// own device
    /// holds a [`GpuPermit`](gpu_permit::GpuPermit) from
    /// [`gpu_permit::acquire`] (or [`gpu_permit::acquire_mib`]) until the
    /// device has dropped.
    ///
    /// Set by `LUMINATE_GPU_PERMITS` (device slots, `on` selects
    /// [`DEFAULT_PERMITS`](gpu_permit::DEFAULT_PERMITS), or `off`),
    /// `LUMINATE_GPU_VRAM_MIB` (default
    /// [`DEFAULT_VRAM_MIB`](gpu_permit::DEFAULT_VRAM_MIB), or `off`),
    /// `LUMINATE_GPU_DEVICE_MIB` (default
    /// [`DEFAULT_DEVICE_MIB`](gpu_permit::DEFAULT_DEVICE_MIB)),
    /// `LUMINATE_GPU_PERMIT_DIR` (default
    /// `$XDG_RUNTIME_DIR/luminate-gpu-permits`, falling back to
    /// `~/.cache/luminate-gpu-permits`),
    /// `LUMINATE_GPU_PERMIT_TIMEOUT` (seconds, default 1 800) and
    /// `LUMINATE_GPU_PERMIT_LOG` (a file each acquisition and release is
    /// appended to).
    #[cfg(feature = "wgpu")]
    pub mod gpu_permit {
        pub use crate::gpu_permit::*;
    }
}
