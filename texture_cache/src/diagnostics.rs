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
    /// `testing::force_tiles`.
    pub(crate) force_tiles: bool,
    /// `testing::simulate_max_texture_size` (`None`: the backend's own).
    pub(crate) max_texture_size: Option<u32>,
    /// `testing::exact_sampling`.
    pub(crate) exact_sampling: bool,
    /// `testing::cull_members`.
    pub(crate) cull_members: bool,
    /// `testing::glass_uncached`.
    pub(crate) glass_uncached: bool,
    /// `testing::force_glass_level`.
    pub(crate) glass_level: Option<f32>,
    /// `testing::log_received_regions`.
    pub(crate) log_received_regions: bool,
    /// The GPU pipelines' settings.
    pub(crate) gpu: GpuSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            force_tiles: false,
            max_texture_size: None,
            exact_sampling: false,
            cull_members: true,
            glass_uncached: false,
            glass_level: None,
            log_received_regions: false,
            gpu: GpuSettings::default(),
        }
    }
}

/// What the test hooks set for the GPU pipelines: carried by every
/// primitive, so a pipeline follows the settings its primitives were drawn
/// under (rebuilding what it chose when it was built when they change).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct GpuSettings {
    /// `testing::exact_sampling`.
    pub(crate) exact_sampling: bool,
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
    /// Device pixels the CPU's gradient raster computed: the software
    /// path's strips and the `wgpu` pipeline's CPU fallback.
    pub(crate) gradient_raster_pixels: AtomicU64,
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
    /// Blocking read-backs from the GPU (`renderer::read_back_for_tests`).
    pub(crate) sync_readbacks: Cell<u64>,
    /// Clips allocated to be carried (`clip.rs`).
    pub(crate) clip_allocations: Cell<u64>,
    /// Software rasters refused by the software texture limit
    /// (`record::fits_cpu`): reported as errors, never drawn.
    pub(crate) oversized_rasters: Cell<u64>,
    /// The widest side, in device pixels, of a `wgpu` composite, pane of
    /// glass or 3D context primitive drawn since it was last taken.
    #[cfg(feature = "wgpu")]
    pub(crate) widest_primitive: Cell<f32>,
}

impl Local {
    fn new() -> Self {
        Self {
            settings: Cell::new(Settings::default()),
            gpu: Arc::default(),
            content_draws: Cell::new(0),
            area_draws: Cell::new(0),
            area_reductions: Cell::new(0),
            tile_visits: Cell::new(0),
            tile_records: Cell::new(0),
            tile_levels: Cell::new(0),
            surface_tile_records: Cell::new(0),
            pyramid_bytes: Cell::new(0),
            pyramid_textures: Cell::new(0),
            glass_records: Cell::new(0),
            glass_texels: Cell::new(0),
            glass_plan: Cell::new((0.0, 0.0, 0.0, 0)),
            sync_readbacks: Cell::new(0),
            clip_allocations: Cell::new(0),
            oversized_rasters: Cell::new(0),
            #[cfg(feature = "wgpu")]
            widest_primitive: Cell::new(0.0),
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
