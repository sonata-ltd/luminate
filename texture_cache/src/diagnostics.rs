//! The test hooks' settings and counters (see `testing`), scoped to the
//! thread that draws, so that tests running in parallel — each on its own
//! thread — never see each other's.
//!
//! When neither `test` nor the `internal-testing` feature is enabled,
//! [`settings`] and [`gpu_settings`] compile to zero-cost `const` defaults,
//! no thread-local state is allocated, and all diagnostic counters compile away.

use std::cell::Cell;
#[cfg(any(test, feature = "internal-testing"))]
use std::sync::Arc;
#[cfg(any(test, feature = "internal-testing"))]
use std::sync::atomic::AtomicU64;

/// What the test hooks set: see the functions of `testing`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Settings {
    /// Independent pre-canonical presentation-format reference.
    pub(crate) legacy_frame_format: bool,
    /// `testing::force_tiles`.
    pub(crate) force_tiles: bool,
    /// `testing::simulate_max_texture_size` (`None`: the backend's own).
    pub(crate) max_texture_size: Option<u32>,
    /// `testing::simulate_max_snapshot_bytes` (`None`: [`crate::node::MAX_SNAPSHOT_BYTES`]).
    pub(crate) max_snapshot_bytes: Option<u64>,
    /// `testing::simulate_transfer_texture_size` (`None`: the receiver's
    /// ordinary texture limit).
    pub(crate) transfer_texture_size: Option<u32>,
    /// `testing::cull_members`.
    pub(crate) cull_members: bool,
    /// `testing::log_received_regions`.
    pub(crate) log_received_regions: bool,
    /// `testing::feedback_never_same`.
    pub(crate) feedback_never_same: bool,
    /// `testing::snapshot_tiling`.
    pub(crate) snapshot_tiling: SnapshotTiling,
    /// Test-only permutation of immutable snapshot window storage order.
    pub(crate) reverse_snapshot_windows: bool,
    /// `testing::force_surface_tiles`: every group surface in tiles of this
    /// side (texels).
    pub(crate) surface_tiles: Option<u32>,
    /// Test-only graph storage windows used to exercise multipart retained
    /// pictures independently of the physical/simulated allocation cap.
    pub(crate) glass_tiles: Option<u32>,
    /// The GPU pipelines' settings.
    pub(crate) gpu: GpuSettings,
}

/// How a source snapshot (D19) is laid out and taken (D23):
/// `testing::snapshot_tiling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum SnapshotTiling {
    /// The crate's choice (`node::snapshot_layout`).
    #[default]
    Auto,
    /// One texture when it fits, else the largest parts that fit.
    #[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
    Whole,
    /// Tiles of `side` texels; `reuse`: copy-on-write (only damaged tiles
    /// taken again), else every tile taken at every boundary that takes the
    /// source (the full copy in the same tiles).
    #[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
    Tiles { side: u32, reuse: bool },
}

impl Settings {
    pub(crate) const DEFAULT: Self = Self {
        legacy_frame_format: false,
        force_tiles: false,
        max_texture_size: None,
        max_snapshot_bytes: None,
        transfer_texture_size: None,
        cull_members: true,
        log_received_regions: false,
        feedback_never_same: false,
        snapshot_tiling: SnapshotTiling::Auto,
        reverse_snapshot_windows: false,
        surface_tiles: None,
        glass_tiles: None,
        gpu: GpuSettings::DEFAULT,
    };
}

impl Default for Settings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What the test hooks set for the GPU pipelines: carried by every
/// primitive, so a pipeline follows the settings its primitives were drawn
/// under (rebuilding what it chose when it was built when they change).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GpuSettings {
    /// `testing::force_clip_texture`.
    pub(crate) clip_texture: bool,
    /// `testing::simulate_clip_plane_limit`.
    pub(crate) clip_plane_limit: Option<u32>,
    /// `testing::simulate_clip_mask_tile`.
    pub(crate) clip_mask_tile: Option<u32>,
    /// `testing::force_gradient_texture`.
    pub(crate) gradient_texture: bool,
    /// `testing::simulate_gradient_store_limit`.
    pub(crate) gradient_store_limit: Option<u64>,
    /// `testing::simulate_gradient_snapshot_side`.
    pub(crate) gradient_snapshot_side: Option<u32>,
    /// `testing::fixed_function_blend`.
    pub(crate) fixed_function_blend: bool,
    /// `testing::identity_copies(false)` (D72).
    pub(crate) identity_copy_off: bool,
    /// `testing::force_uncopyable_surface` (D70).
    pub(crate) uncopyable_surface: bool,
    /// `testing::gpu_timestamps` (D46): devices requested while it is on
    /// ask for timestamp queries (`timing.rs`).
    pub(crate) timestamps: bool,
    /// `testing::source_byte_reads(false)` (D76): composites read their
    /// source through its sRGB view, decoded by search, as before.
    pub(crate) source_bytes_off: bool,
}

impl GpuSettings {
    pub(crate) const DEFAULT: Self = Self {
        clip_texture: false,
        clip_plane_limit: None,
        clip_mask_tile: None,
        gradient_texture: false,
        gradient_store_limit: None,
        gradient_snapshot_side: None,
        fixed_function_blend: false,
        identity_copy_off: false,
        uncopyable_surface: false,
        timestamps: false,
        source_bytes_off: false,
    };
}

impl Default for GpuSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Zero-sized counter placeholder used when `internal-testing` is disabled.
#[cfg(not(any(test, feature = "internal-testing")))]
#[derive(Debug, Default)]
pub(crate) struct Counter;

/// Counter storage type: `AtomicU64` under testing, zero-sized in production.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) type Counter = AtomicU64;

/// Counters of what happens after the drawing, wherever it happens: in the
/// GPU pipelines and in area hashes' map callbacks. Shared (an `Arc`) by
/// the thread that drew and by what it handed over when testing is enabled;
/// zero-sized in production builds.
#[derive(Debug, Default)]
pub(crate) struct Gpu {
    /// Clip polygons alive that this thread made (`clip::ClipPolygon`).
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) live_clips: std::sync::atomic::AtomicI64,
    /// Areas found changed when drawn again: at once on the CPU, when the
    /// GPU's reading arrives on wgpu.
    pub(crate) area_changes: Counter,
    /// Clip coverage-mask tiles rasterised.
    #[cfg(feature = "wgpu")]
    pub(crate) clip_masks_made: Counter,
    /// Clip storage pages past each pipeline's first.
    #[cfg(feature = "wgpu")]
    pub(crate) clip_pages: Counter,
    /// Clip storages allocated (created or grown).
    #[cfg(feature = "wgpu")]
    pub(crate) clip_storage_allocations: Counter,
    /// Gradient segment stores allocated (created or grown) as buffers.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_buffer_stores: Counter,
    /// Gradient segment stores allocated (created or grown) as textures.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_texture_stores: Counter,
    /// Device pixels the CPU's gradient raster computed (the software path's
    /// strips).
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) gradient_raster_pixels: Counter,
    /// Rasters drawn with no target to bound them (a renderer neither
    /// reset nor begun, and not recording): reported as errors, never
    /// drawn.
    pub(crate) unbounded_rasters: Counter,
    /// Frames ended for a target they were not drawn for: see
    /// `FrameError::TargetMismatch` and `FrameError::ScaleMismatch`.
    pub(crate) frame_mismatches: Counter,
}

/// Handle to [`Gpu`] counters carried by GPU primitives and callbacks:
/// an `Arc<Gpu>` under testing, and a zero-sized `Copy` handle in production.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) type GpuCounters = Arc<Gpu>;

/// Zero-sized handle to [`Gpu`] counters in production builds.
#[cfg(not(any(test, feature = "internal-testing")))]
#[derive(Debug, Clone, Default)]
pub(crate) struct GpuCounters;

#[cfg(not(any(test, feature = "internal-testing")))]
static NOOP_GPU: Gpu = Gpu {
    area_changes: Counter,
    #[cfg(feature = "wgpu")]
    clip_masks_made: Counter,
    #[cfg(feature = "wgpu")]
    clip_pages: Counter,
    #[cfg(feature = "wgpu")]
    clip_storage_allocations: Counter,
    #[cfg(feature = "wgpu")]
    gradient_buffer_stores: Counter,
    #[cfg(feature = "wgpu")]
    gradient_texture_stores: Counter,
    gradient_raster_pixels: Counter,
    unbounded_rasters: Counter,
    frame_mismatches: Counter,
};

#[cfg(not(any(test, feature = "internal-testing")))]
impl std::ops::Deref for GpuCounters {
    type Target = Gpu;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &NOOP_GPU
    }
}

/// Adds one to `counter`.
#[inline]
pub(crate) fn count(counter: &Counter) {
    count_by(counter, 1);
}

/// Adds `by` to `counter`.
#[cfg(any(test, feature = "internal-testing"))]
#[inline]
pub(crate) fn count_by(counter: &Counter, by: u64) {
    let _ = counter.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
}

/// No-op in production builds.
#[cfg(not(any(test, feature = "internal-testing")))]
#[inline]
pub(crate) fn count_by(_counter: &Counter, _by: u64) {}

/// Reads `counter`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn read(counter: &Counter) -> u64 {
    counter.load(std::sync::atomic::Ordering::Relaxed)
}

/// The settings and counters of one thread.
#[derive(Debug)]
#[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
pub(crate) struct Local {
    /// Stock GPU engines actually constructed on this thread.
    #[cfg(feature = "wgpu")]
    pub(crate) gpu_engine_builds: Cell<u64>,
    #[cfg(any(test, feature = "internal-testing"))]
    settings: Cell<Settings>,
    /// This thread's counters of what happens after the drawing.
    #[cfg(any(test, feature = "internal-testing"))]
    gpu: Arc<Gpu>,
    /// Content drawn into tiles and full-resolution areas.
    pub(crate) content_draws: Cell<u64>,
    /// Full-resolution areas drawn.
    pub(crate) area_draws: Cell<u64>,
    /// Reduction passes issued (on wgpu, gated ones included).
    pub(crate) area_reductions: Cell<u64>,
    /// Cells of tile grids looked at (`node::tile_of`).
    pub(crate) tile_visits: Cell<u64>,
    /// Own tiles of tiled layers recorded.
    pub(crate) tile_records: Cell<u64>,
    /// The levels of detail tiles were recorded at, one bit per level,
    /// since they were last taken.
    pub(crate) tile_levels: Cell<u32>,
    /// Tiles of layers' group surfaces recorded.
    pub(crate) surface_tile_records: Cell<u64>,
    pub(crate) group_surface_records: Cell<u64>,
    /// The bytes the reduction pyramids of this thread's layers hold now.
    pub(crate) pyramid_bytes: Cell<u64>,
    /// The textures the reduction pyramids of this thread's layers hold
    /// now.
    pub(crate) pyramid_textures: Cell<u64>,
    /// The last filtered picture drawn minified (`filtered_mip`): where it
    /// lies (layout units) and its texels per unit, the reduced texture and
    /// the halvings between them.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) filtered_reduction: Cell<Option<crate::testing::FilteredReduction>>,
    /// Layer filters run into a layer's filtered texture (`filter_picture`).
    pub(crate) filter_runs: Cell<u64>,
    /// Completed canonical GPU F evaluations, including root and named sources.
    /// Excludes prepared/shared reuse and post-C filters.
    pub(crate) canonical_gpu_backdrop_filter_runs: Cell<u64>,
    pub(crate) named_gpu_backdrop_builds: Cell<u64>,
    pub(crate) named_gpu_filter_runs: Cell<u64>,
    pub(crate) named_gpu_filter_stores: Cell<u64>,
    /// Bounded post-C filter parts planned across visible disconnected regions.
    pub(crate) planned_group_filter_parts: Cell<u64>,
    /// Bounded post-C filter parts whose finite C input was wider than the
    /// backend texture limit and therefore used the streamed executor.
    pub(crate) streamed_group_filter_parts: Cell<u64>,
    /// Windowed filter chunks planned across visible disconnected regions.
    pub(crate) planned_filter_chunks: Cell<u64>,
    pub(crate) streamed_filter_chunks: Cell<u64>,
    /// Bounded source windows exported for ordinary streamed filters. A
    /// permanent public GPU fixture uses this to distinguish one working
    /// set from per-sample readback thrashing.
    pub(crate) streamed_filter_windows: Cell<u64>,
    /// WGPU post-C parts whose logical C was consumed through bounded
    /// rendered/read-back windows instead of one input texture.
    pub(crate) streamed_gpu_filter_parts: Cell<u64>,
    /// WGPU post-C filter outputs retained as more than one bounded G
    /// storage window instead of one texture.
    pub(crate) multipart_gpu_filter_outputs: Cell<u64>,
    /// Logical F/G reads expanded into more than one bounded immutable
    /// storage window by the production WGPU graph adapter.
    pub(crate) multipart_gpu_filter_inputs: Cell<u64>,
    /// Bounded native GPU source assemblies used by multipart filters.
    pub(crate) multipart_gpu_filter_input_assemblies: Cell<u64>,
    /// Source storage windows placed into those bounded assemblies.
    pub(crate) multipart_gpu_filter_input_source_parts: Cell<u64>,
    /// Host read-backs performed by the legacy streamed multipart input
    /// sampler. Normal native assembly should leave this unchanged.
    pub(crate) multipart_gpu_filter_input_host_readbacks: Cell<u64>,
    /// Hits in the per-filter-evaluation immutable streamed-part cache.
    pub(crate) multipart_gpu_filter_input_readback_cache_hits: Cell<u64>,
    /// Part evictions from the bounded per-filter-evaluation readback cache.
    pub(crate) multipart_gpu_filter_input_readback_cache_evictions: Cell<u64>,
    /// GPU filter runs that fell back to the bounded host executor after an
    /// intermediate allocation exceeded the side limit.
    pub(crate) gpu_filter_executor_fallbacks: Cell<u64>,
    /// Multipart windows whose exact source support could not fit even at
    /// one owned output texel and therefore used the exact streamed path.
    pub(crate) multipart_gpu_filter_input_fallbacks: Cell<u64>,
    /// Destination pixels integrated from version-owned native snapshot mip
    /// windows (D44 R2-F), on either backend.
    pub(crate) snapshot_footprint_samples: Cell<u64>,
    /// Final retained Reader/G roles for which the WGPU graph prepared an
    /// R4 area raster. This excludes internal F-to-C gutter resampling.
    pub(crate) final_reader_footprint_samples: Cell<u64>,
    pub(crate) snapshot_warp_footprints: Cell<u64>,
    pub(crate) snapshot_warp_readbacks: Cell<u64>,
    /// Native mip windows streamed into the WGPU R2-F area integrator.
    /// D80 capacity controls require this to exceed the shader binding
    /// count without changing the result or imposing a hidden cap.
    pub(crate) snapshot_area_windows: Cell<u64>,
    pub(crate) snapshot_area_geometry: Cell<u64>,
    pub(crate) snapshot_area_exact: Cell<u64>,
    pub(crate) snapshot_area_templates: Cell<u64>,
    pub(crate) snapshot_area_terms: Cell<u64>,
    pub(crate) snapshot_area_reused: Cell<u64>,
    /// Configured grouped named reads whose source was unavailable and were
    /// therefore emitted as logical transparent glass instead of falling
    /// back to the legacy/unfiltered path.
    pub(crate) transparent_grouped_reads: Cell<u64>,
    /// Blocking read-backs from the GPU (`renderer::read_back_for_tests`).
    pub(crate) sync_readbacks: Cell<u64>,
    /// Foreign publication images uploaded into a reader store.
    pub(crate) transport_imports: Cell<u64>,
    /// Coherent source versions submitted for foreign pixel transport.
    pub(crate) transport_exports: Cell<u64>,
    /// Retained member subtrees actually traversed while snapshot parts are
    /// recorded. D24 compares this with the full member×part product.
    pub(crate) snapshot_member_draws: Cell<u64>,
    /// Cumulative RGBA8 bytes allocated for temporary/cached textures during
    /// snapshot mip reduction on this thread.
    pub(crate) snapshot_mip_alloc_bytes: Cell<u64>,
    /// Largest single RGBA8 texture allocation made during snapshot mip
    /// reduction on this thread.
    pub(crate) snapshot_mip_peak_bytes: Cell<u64>,
    /// Clips allocated to be carried (`clip.rs`).
    pub(crate) clip_allocations: Cell<u64>,
    /// Software rasters refused by the software texture limit
    /// (`record::fits_cpu`): reported as errors, never drawn.
    pub(crate) oversized_rasters: Cell<u64>,
    /// The widest side, in device pixels, of a `wgpu` composite, pane of
    /// glass or 3D context primitive drawn since it was last taken.
    #[cfg(feature = "wgpu")]
    pub(crate) widest_primitive: Cell<f32>,
    /// D107: the composites drawn onto a frame (not into a recording) while
    /// `testing::log_composites` is on; `None` while it is off.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) composite_log: std::cell::RefCell<Option<Vec<crate::testing::LoggedComposite>>>,
}

#[cfg(any(test, feature = "internal-testing"))]
impl Local {
    fn new() -> Self {
        Self {
            #[cfg(feature = "wgpu")]
            gpu_engine_builds: Cell::new(0),
            settings: Cell::new(Settings::DEFAULT),
            gpu: Arc::default(),
            content_draws: Cell::new(0),
            area_draws: Cell::new(0),
            area_reductions: Cell::new(0),
            tile_visits: Cell::new(0),
            tile_records: Cell::new(0),
            tile_levels: Cell::new(0),
            surface_tile_records: Cell::new(0),
            group_surface_records: Cell::new(0),
            pyramid_bytes: Cell::new(0),
            pyramid_textures: Cell::new(0),
            filtered_reduction: Cell::new(None),
            filter_runs: Cell::new(0),
            canonical_gpu_backdrop_filter_runs: Cell::new(0),
            named_gpu_backdrop_builds: Cell::new(0),
            named_gpu_filter_runs: Cell::new(0),
            named_gpu_filter_stores: Cell::new(0),
            planned_group_filter_parts: Cell::new(0),
            streamed_group_filter_parts: Cell::new(0),
            planned_filter_chunks: Cell::new(0),
            streamed_filter_chunks: Cell::new(0),
            streamed_filter_windows: Cell::new(0),
            streamed_gpu_filter_parts: Cell::new(0),
            multipart_gpu_filter_outputs: Cell::new(0),
            multipart_gpu_filter_inputs: Cell::new(0),
            multipart_gpu_filter_input_assemblies: Cell::new(0),
            multipart_gpu_filter_input_source_parts: Cell::new(0),
            multipart_gpu_filter_input_host_readbacks: Cell::new(0),
            multipart_gpu_filter_input_readback_cache_hits: Cell::new(0),
            multipart_gpu_filter_input_readback_cache_evictions: Cell::new(0),
            gpu_filter_executor_fallbacks: Cell::new(0),
            multipart_gpu_filter_input_fallbacks: Cell::new(0),
            snapshot_footprint_samples: Cell::new(0),
            final_reader_footprint_samples: Cell::new(0),
            snapshot_warp_footprints: Cell::new(0),
            snapshot_warp_readbacks: Cell::new(0),
            snapshot_area_windows: Cell::new(0),
            snapshot_area_geometry: Cell::new(0),
            snapshot_area_exact: Cell::new(0),
            snapshot_area_templates: Cell::new(0),
            snapshot_area_terms: Cell::new(0),
            snapshot_area_reused: Cell::new(0),
            transparent_grouped_reads: Cell::new(0),
            sync_readbacks: Cell::new(0),
            transport_imports: Cell::new(0),
            transport_exports: Cell::new(0),
            snapshot_member_draws: Cell::new(0),
            snapshot_mip_alloc_bytes: Cell::new(0),
            snapshot_mip_peak_bytes: Cell::new(0),
            clip_allocations: Cell::new(0),
            oversized_rasters: Cell::new(0),
            #[cfg(feature = "wgpu")]
            widest_primitive: Cell::new(0.0),
            composite_log: std::cell::RefCell::new(None),
        }
    }
}

#[cfg(any(test, feature = "internal-testing"))]
thread_local! {
    static LOCAL: Local = Local::new();
}

/// Runs `f` on this thread's settings and counters.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn local<T>(f: impl FnOnce(&Local) -> T) -> T {
    LOCAL.with(f)
}

/// The settings in force on this thread.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn settings() -> Settings {
    LOCAL
        .try_with(|local| local.settings.get())
        .unwrap_or_default()
}

/// Zero-cost constant default settings in production builds (no TLS read).
#[cfg(not(any(test, feature = "internal-testing")))]
#[inline]
pub(crate) const fn settings() -> Settings {
    Settings::DEFAULT
}

/// The GPU pipeline settings in force on this thread.
#[cfg(any(test, feature = "internal-testing"))]
#[allow(dead_code)]
pub(crate) fn gpu_settings() -> GpuSettings {
    settings().gpu
}

/// Zero-cost constant default GPU settings in production builds (no TLS read).
#[cfg(not(any(test, feature = "internal-testing")))]
#[inline]
#[allow(dead_code)]
pub(crate) const fn gpu_settings() -> GpuSettings {
    GpuSettings::DEFAULT
}

/// Changes the settings in force on this thread.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn configure(f: impl FnOnce(&mut Settings)) {
    LOCAL.with(|local| {
        let mut settings = local.settings.get();
        f(&mut settings);
        local.settings.set(settings);
    });
}

/// This thread's counters of what happens after the drawing, to hand over
/// with it.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn gpu() -> GpuCounters {
    // While the thread's locals are torn down, counters nobody reads.
    LOCAL
        .try_with(|local| Arc::clone(&local.gpu))
        .unwrap_or_default()
}

/// Zero-cost counter handle in production builds (no TLS read or allocation).
#[cfg(not(any(test, feature = "internal-testing")))]
#[inline]
pub(crate) const fn gpu() -> GpuCounters {
    GpuCounters
}

/// Adopts `next` into `slot` when they differ.
#[cfg(any(test, feature = "internal-testing"))]
#[cfg(feature = "wgpu")]
pub(crate) fn adopt_gpu(slot: &mut GpuCounters, next: &GpuCounters) {
    if !Arc::ptr_eq(slot, next) {
        *slot = Arc::clone(next);
    }
}

/// No-op in production builds.
#[cfg(not(any(test, feature = "internal-testing")))]
#[cfg(feature = "wgpu")]
#[inline]
pub(crate) fn adopt_gpu(_slot: &mut GpuCounters, _next: &GpuCounters) {}

/// Adds `by` to one of this thread's counters (wrapping, as the atomics
/// they replace did).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn add(counter: impl FnOnce(&Local) -> &Cell<u64>, by: u64) {
    // `try_with`: a layer dropped while the thread's locals are torn down
    // (one held by another thread local) counts nothing.
    let _ = LOCAL.try_with(|local| {
        let cell = counter(local);
        cell.set(cell.get().wrapping_add(by));
    });
}

/// No-op in production builds.
#[cfg(not(any(test, feature = "internal-testing")))]
#[inline]
pub(crate) fn add(_counter: impl FnOnce(&Local) -> &Cell<u64>, _by: u64) {}

/// Subtracts `by` from one of this thread's counters (wrapping).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn sub(counter: impl FnOnce(&Local) -> &Cell<u64>, by: u64) {
    let _ = LOCAL.try_with(|local| {
        let cell = counter(local);
        cell.set(cell.get().wrapping_sub(by));
    });
}

/// No-op in production builds.
#[cfg(not(any(test, feature = "internal-testing")))]
#[inline]
pub(crate) fn sub(_counter: impl FnOnce(&Local) -> &Cell<u64>, _by: u64) {}

/// Reads one of this thread's counters.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn get<T: Copy>(counter: impl FnOnce(&Local) -> &Cell<T>) -> T {
    LOCAL.with(|local| counter(local).get())
}
