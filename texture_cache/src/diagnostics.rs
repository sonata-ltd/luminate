//! The test hooks' settings and counters (see `testing`), scoped to the
//! thread that draws, so that tests running in parallel — each on its own
//! thread — never see each other's.
//!
//! A layer's state (`node::Node`) is `Rc`-bound, so an interface is drawn
//! on the thread that owns it, and everything a frame does is decided
//! there: the settings are read there, and the work is counted there.
//! What happens later and possibly elsewhere is tied to the drawing thread
//! by what it carries: a GPU primitive carries the settings it was drawn
//! under and that thread's [`Gpu`] counters, because `iced_wgpu` builds a
//! pipeline with nothing but the device and reaches it only through
//! primitives; an area hash's map callback carries the counters too.
//!
//! The crate's other diagnostics follow the same rule
//! (`ancestors::take_received`, `discovery`'s counters).

use std::cell::Cell;
use std::sync::Arc;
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
    /// `testing::simulate_transfer_texture_size` (`None`: the receiver's
    /// ordinary texture limit).
    pub(crate) transfer_texture_size: Option<u32>,
    /// `testing::cull_members`.
    pub(crate) cull_members: bool,
    /// `testing::glass_uncached`.
    pub(crate) glass_uncached: bool,
    /// `testing::force_glass_level`.
    pub(crate) glass_level: Option<f32>,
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
    /// `testing::force_grid_reads`.
    pub(crate) grid_reads: bool,
    /// D56: glass takes its canonical branch (`node::draw_canonical_glass`)
    /// even where the store's derivative is canonical already:
    /// `testing::canonical_glass_everywhere`.
    pub(crate) canonical_glass_everywhere: bool,
    /// Glass over a tiled layer read in cells of the layer's grid, as for a
    /// layer with a CSS filter, never cut to the pane in the canonical
    /// order: `testing::glass_in_cells`.
    pub(crate) glass_in_cells: bool,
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
    Whole,
    /// Tiles of `side` texels; `reuse`: copy-on-write (only damaged tiles
    /// taken again), else every tile taken at every boundary that takes the
    /// source (the full copy in the same tiles).
    Tiles { side: u32, reuse: bool },
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            legacy_frame_format: false,
            force_tiles: false,
            max_texture_size: None,
            transfer_texture_size: None,
            cull_members: true,
            glass_uncached: false,
            glass_level: None,
            log_received_regions: false,
            feedback_never_same: false,
            snapshot_tiling: SnapshotTiling::Auto,
            reverse_snapshot_windows: false,
            surface_tiles: None,
            glass_tiles: None,
            grid_reads: false,
            canonical_glass_everywhere: false,
            glass_in_cells: false,
            gpu: GpuSettings::default(),
        }
    }
}

/// What the test hooks set for the GPU pipelines: carried by every
/// primitive, so a pipeline follows the settings its primitives were drawn
/// under (rebuilding what it chose when it was built when they change).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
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
    /// `testing::simulate_gradient_fallback_tile`.
    pub(crate) gradient_fallback_tile: Option<u32>,
    /// `testing::simulate_gradient_snapshot_side`.
    pub(crate) gradient_snapshot_side: Option<u32>,
    /// `testing::override_gradient_shader`.
    pub(crate) gradient_shader: Option<&'static str>,
    /// `testing::build_gradient_pipelines_in_background`.
    pub(crate) gradient_background: bool,
    /// `testing::fixed_function_blend`.
    pub(crate) fixed_function_blend: bool,
    /// `testing::context_atlas_budget` (`0`: the default budget).
    pub(crate) context_atlas_budget: u64,
    /// `testing::mark_undecided_context_pixels` (finish pass GPUK).
    pub(crate) mark_undecided: bool,
    /// `testing::force_context_cpu_decisions`: every context/group pixel is
    /// sent through the exact correction path after the shader candidate.
    pub(crate) force_context_cpu: bool,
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

/// Counters of what happens after the drawing, wherever it happens: in the
/// GPU pipelines and in area hashes' map callbacks. Shared (an `Arc`) by
/// the thread that drew and by what it handed over.
#[derive(Debug, Default)]
pub(crate) struct Gpu {
    /// Clip polygons alive that this thread made (`clip::ClipPolygon`).
    pub(crate) live_clips: std::sync::atomic::AtomicI64,
    /// Areas found changed when drawn again: at once on the CPU, when the
    /// GPU's reading arrives on wgpu.
    pub(crate) area_changes: AtomicU64,
    /// Clip coverage-mask tiles rasterised.
    #[cfg(feature = "wgpu")]
    pub(crate) clip_masks_made: AtomicU64,
    /// Finish pass GPUK: pixels of 3D contexts and composition runs whose
    /// bytes the GPU's enclosure did not decide (each also logged as an
    /// error), counted when the GPU's report arrives.
    #[cfg(feature = "wgpu")]
    pub(crate) context_undecided: AtomicU64,
    /// Clip storage pages past each pipeline's first.
    #[cfg(feature = "wgpu")]
    pub(crate) clip_pages: AtomicU64,
    /// Clip storages allocated (created or grown).
    #[cfg(feature = "wgpu")]
    pub(crate) clip_storage_allocations: AtomicU64,
    /// Gradient segment stores allocated (created or grown) as buffers.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_buffer_stores: AtomicU64,
    /// Gradient segment stores allocated (created or grown) as textures.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_texture_stores: AtomicU64,
    /// Gradient draws given to the CPU's raster because their geometry is
    /// past the shader's `f32` range.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_range_fallbacks: AtomicU64,
    /// Gradient pipelines built in the background (decision 4).
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_background_builds: AtomicU64,
    /// Gradient draws drawn from the CPU's raster while their pipeline was
    /// built in the background.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_pipeline_waits: AtomicU64,
    /// The gradient shader variants drawn with.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_variants:
        std::sync::Mutex<std::collections::BTreeSet<crate::gradient::gpu::Variant>>,
    /// Device pixels the CPU's gradient raster computed: the software
    /// path's strips and the `wgpu` pipeline's CPU fallback.
    pub(crate) gradient_raster_pixels: AtomicU64,
    /// Device pixels a `wgpu` gradient draw's CPU share computed (its
    /// listed pixels, `gradient/edges.rs`), and the shares computed.
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_edge_pixels: AtomicU64,
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_edge_sets: AtomicU64,
    /// Each gradient pipeline built (at once or in the background): its
    /// variant and how long the driver took (`create_shader_module` and
    /// `create_render_pipeline`).
    #[cfg(feature = "wgpu")]
    pub(crate) gradient_builds:
        std::sync::Mutex<Vec<(crate::gradient::gpu::Variant, std::time::Duration)>>,
    /// Rasters drawn with no target to bound them (a renderer neither
    /// reset nor begun, and not recording): reported as errors, never
    /// drawn.
    pub(crate) unbounded_rasters: AtomicU64,
    /// Frames ended for a target they were not drawn for: see
    /// `FrameError::TargetMismatch` and `FrameError::ScaleMismatch`.
    pub(crate) frame_mismatches: AtomicU64,
}

/// Adds one to `counter`.
pub(crate) fn count(counter: &AtomicU64) {
    count_by(counter, 1);
}

/// Adds `by` to `counter`.
pub(crate) fn count_by(counter: &AtomicU64, by: u64) {
    let _ = counter.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
}

/// Reads `counter`.
pub(crate) fn read(counter: &AtomicU64) -> u64 {
    counter.load(std::sync::atomic::Ordering::Relaxed)
}

/// The settings and counters of one thread.
#[derive(Debug)]
pub(crate) struct Local {
    /// Stock GPU engines actually constructed on this thread.
    #[cfg(feature = "wgpu")]
    pub(crate) gpu_engine_builds: Cell<u64>,
    settings: Cell<Settings>,
    /// This thread's counters of what happens after the drawing.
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
    /// Glass inputs recorded over tiled layers.
    pub(crate) glass_records: Cell<u64>,
    /// Texels of the glass inputs recorded over tiled layers.
    pub(crate) glass_texels: Cell<u64>,
    /// The last glass draw over a tiled layer: its cell side, footprint
    /// and gutter (texels) and the number of cells it read.
    pub(crate) glass_plan: Cell<(f32, f32, f32, usize)>,
    /// The texture of the last reduced backdrop drawn (`draw_backdrop`).
    pub(crate) backdrop_reduction: Cell<Option<crate::TextureCacheId>>,
    /// The last filtered picture drawn minified (`filtered_mip`): where it
    /// lies (layout units) and its texels per unit, the reduced texture and
    /// the halvings between them.
    pub(crate) filtered_reduction: Cell<Option<crate::testing::FilteredReduction>>,
    /// Layer filters run into a layer's filtered texture (`filter_picture`).
    pub(crate) filter_runs: Cell<u64>,
    /// Backdrop filters run into a pane's filtered backdrop
    /// (`prepare_backdrop`, D103).
    pub(crate) backdrop_filter_runs: Cell<u64>,
    /// Completed canonical GPU F evaluations, including root and named sources.
    /// Excludes prepared/shared reuse and post-C filters.
    pub(crate) canonical_gpu_backdrop_filter_runs: Cell<u64>,
    pub(crate) named_gpu_backdrop_builds: Cell<u64>,
    pub(crate) named_gpu_filter_runs: Cell<u64>,
    pub(crate) named_gpu_filter_stores: Cell<u64>,
    /// Bounded post-C filter parts whose finite C input was wider than the
    /// backend texture limit and therefore used the streamed executor.
    pub(crate) streamed_group_filter_parts: Cell<u64>,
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
    /// F-R11 (finish pass RUNSON): pixels the exact evaluator could not
    /// decide (D111's explicit errors), each stored by its recorded
    /// stand-in (`coverage::undecided`), never left transparent.
    pub(crate) undecided_pixels: Cell<u64>,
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
    pub(crate) composite_log: std::cell::RefCell<Option<Vec<crate::testing::LoggedComposite>>>,
}

impl Local {
    fn new() -> Self {
        Self {
            #[cfg(feature = "wgpu")]
            gpu_engine_builds: Cell::new(0),
            settings: Cell::new(Settings::default()),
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
            glass_records: Cell::new(0),
            glass_texels: Cell::new(0),
            glass_plan: Cell::new((0.0, 0.0, 0.0, 0)),
            backdrop_reduction: Cell::new(None),
            filtered_reduction: Cell::new(None),
            filter_runs: Cell::new(0),
            backdrop_filter_runs: Cell::new(0),
            canonical_gpu_backdrop_filter_runs: Cell::new(0),
            named_gpu_backdrop_builds: Cell::new(0),
            named_gpu_filter_runs: Cell::new(0),
            named_gpu_filter_stores: Cell::new(0),
            streamed_group_filter_parts: Cell::new(0),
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
            undecided_pixels: Cell::new(0),
            clip_allocations: Cell::new(0),
            oversized_rasters: Cell::new(0),
            #[cfg(feature = "wgpu")]
            widest_primitive: Cell::new(0.0),
            composite_log: std::cell::RefCell::new(None),
        }
    }
}

thread_local! {
    static LOCAL: Local = Local::new();
}

/// Runs `f` on this thread's settings and counters.
pub(crate) fn local<T>(f: impl FnOnce(&Local) -> T) -> T {
    LOCAL.with(f)
}

/// The settings in force on this thread.
pub(crate) fn settings() -> Settings {
    LOCAL
        .try_with(|local| local.settings.get())
        .unwrap_or_default()
}

/// Changes the settings in force on this thread.
pub(crate) fn configure(f: impl FnOnce(&mut Settings)) {
    LOCAL.with(|local| {
        let mut settings = local.settings.get();
        f(&mut settings);
        local.settings.set(settings);
    });
}

/// This thread's counters of what happens after the drawing, to hand over
/// with it.
pub(crate) fn gpu() -> Arc<Gpu> {
    // While the thread's locals are torn down, counters nobody reads.
    LOCAL
        .try_with(|local| Arc::clone(&local.gpu))
        .unwrap_or_default()
}

/// Adds `by` to one of this thread's counters (wrapping, as the atomics
/// they replace did).
pub(crate) fn add(counter: impl FnOnce(&Local) -> &Cell<u64>, by: u64) {
    // `try_with`: a layer dropped while the thread's locals are torn down
    // (one held by another thread local) counts nothing.
    let _ = LOCAL.try_with(|local| {
        let cell = counter(local);
        cell.set(cell.get().wrapping_add(by));
    });
}

/// Subtracts `by` from one of this thread's counters (wrapping).
pub(crate) fn sub(counter: impl FnOnce(&Local) -> &Cell<u64>, by: u64) {
    let _ = LOCAL.try_with(|local| {
        let cell = counter(local);
        cell.set(cell.get().wrapping_sub(by));
    });
}

/// Reads one of this thread's counters.
pub(crate) fn get<T: Copy>(counter: impl FnOnce(&Local) -> &Cell<T>) -> T {
    LOCAL.with(|local| counter(local).get())
}
