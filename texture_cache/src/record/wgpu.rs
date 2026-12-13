//! GPU cache store (`WgpuCacheStore`), shared device context (`GpuContext`) and
//! `StoredView` lifecycle management for the wgpu backend.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use iced_animate::transform::Homography;
use iced_core::{Font, Pixels, Rectangle, Size};
use iced_graphics::Viewport;

use super::Record;
use super::entries::{
    Entries, Entry, GlassRead, PlacedTexture, Pool, Source, Texture, UNPLACED, Window, clamp_size,
    fits, needs_record, next_epoch,
};
use super::transfer::{ReadbackPart, ReadbackReservations, TransferPump, release_readback};
use crate::filter::FilterQuality;
use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};

/// GPU objects shared by the compositor and every renderer it creates.
#[derive(Clone)]
pub(crate) struct GpuContext {
    /// Monotonic process-unique identity of [`device`](Self::device).
    /// Sibling windows forked from this context share the same ID; distinct
    /// `request_gpu` calls receive distinct IDs even if `wgpu::Device::eq`
    /// would collide across separate `wgpu::Instance`s.
    pub device_id: crate::publication::GpuDeviceId,
    /// The window's engine: pipelines for the window's frame,
    /// [`frame_format`](Self::frame_format).
    pub engine: iced_wgpu::Engine,
    /// The engine recordings render with: pipelines for
    /// [`CACHE_FORMAT`](crate::CACHE_FORMAT). A clone of `engine` when
    /// the window presents to that format.
    pub cache_engine: iced_wgpu::Engine,
    pub device: wgpu::Device,
    /// The device's queue. `iced_wgpu::Engine` owns its own clone; the
    /// blur chain submits its passes on this one, during the draw pass,
    /// so they land in the queue before the frame that samples them.
    pub queue: wgpu::Queue,
    /// The presentation target's format. Caches never take it: they
    /// are [`CACHE_FORMAT`](crate::CACHE_FORMAT).
    pub format: wgpu::TextureFormat,
    /// The format the window's frame is drawn in: the presentation format
    /// itself (composites blend in hardware, so any format takes them).
    pub frame_format: wgpu::TextureFormat,
    /// `max_texture_dimension_2d` of `device`; bounds cache sizes.
    pub max_texture_dimension: u32,
    /// Software adapter (`wgpu::DeviceType::Cpu`: lavapipe, llvmpipe, `SwiftShader`, …).
    #[cfg(any(test, feature = "internal-testing"))]
    pub is_software_adapter: bool,
    /// Software Vulkan adapter with LLVM rasterization.
    pub is_lavapipe: bool,
    /// Software OpenGL adapter (`llvmpipe` on `Backend::Gl`).
    pub is_llvmpipe_gl: bool,
    /// The tier this adapter gets when the app sets no override.
    pub filter_quality: FilterQuality,
    /// Per-device compiled pipelines and layouts for `context_gpu`.
    /// Owned by the device context so resources are never shared across
    /// distinct `wgpu::Device` instances and are released on drop.
    pub context_resources: Arc<OnceLock<Mutex<crate::context_gpu::ContextResources>>>,
    /// Per-device parked-when-idle GPU readback pump and staging buffer
    /// pool shared by every window on this device.
    pub transfer_pump: Arc<TransferPump>,
    /// Whether the device runs compute shaders (`DownlevelFlags::
    /// COMPUTE_SHADERS`; GLES 3.0 does not). Without them the area hash
    /// and texture comparison report "changed", and nothing is skipped.
    pub compute: bool,
    /// Reusable scratch textures, shared by every window on the device.
    pub scratch: Arc<crate::stored_view::ScratchPool>,
    /// The halving pipeline for cache textures, built on first use and
    /// shared by every window on the device.
    pub reduce: Arc<OnceLock<crate::reduce_gpu::ReducePipeline>>,
    /// The area-hash pipelines, likewise.
    pub hash: Arc<OnceLock<crate::hash_gpu::HashPipeline>>,
    /// The texture-comparison pipeline, likewise.
    pub change: Arc<OnceLock<crate::change_gpu::ChangePipeline>>,
    /// The whole-texture copy by draw, likewise.
    pub blitter: Arc<OnceLock<crate::stored_view::Blitter>>,
}

impl GpuContext {
    /// The shared whole-texture copy by draw.
    pub(crate) fn blitter(&self) -> &crate::stored_view::Blitter {
        self.blitter
            .get_or_init(|| crate::stored_view::Blitter::new(&self.device))
    }

    /// The shared halving pipeline for [`CACHE_FORMAT`](crate::CACHE_FORMAT).
    pub(crate) fn reduce(&self) -> &crate::reduce_gpu::ReducePipeline {
        self.reduce.get_or_init(|| {
            crate::reduce_gpu::ReducePipeline::new(
                &self.device,
                crate::CACHE_FORMAT,
                self.is_llvmpipe_gl,
            )
        })
    }

    /// Returns this device's lazily-initialised `context_gpu` pipeline cache.
    pub(crate) fn context_resources(&self) -> &Mutex<crate::context_gpu::ContextResources> {
        self.context_resources
            .get_or_init(|| Mutex::new(crate::context_gpu::ContextResources::new(&self.device)))
    }
}

/// A cache recorded on wgpu.
struct WgpuTexture {
    /// Cache generation captured before native recording, zero for other producers.
    recorded_generation: u64,
    /// The view keeps its texture alive; the composite pipeline keys its
    /// bindings by this `Arc`'s identity.
    stored: crate::stored_view::StoredView,
    size: Size<u32>,
    scale_factor: f32,
    liveness: Weak<Inner>,
    /// Epoch of the last rasterisation, from [`next_epoch`]: a
    /// derived blur texture compares it against its own to decide
    /// whether it is still current.
    epoch: u64,
    /// Where this texture was last composited: see
    /// [`Source::placement`]. [`UNPLACED`], which no
    /// pane of glass can read through, until the first composite.
    placement: Homography,
    /// The frame (`Entries::frame`) in which `view` was last handed to
    /// a draw that reads it at the present: such a draw keeps this
    /// version, so a record later in that frame writes a new texture
    /// rather than this one (see [`WgpuCacheStore::reusable`]).
    read_in: Option<u64>,
}

impl Texture for WgpuTexture {
    fn liveness(&self) -> &Weak<Inner> {
        &self.liveness
    }

    fn recorded(&self) -> (Size<u32>, f32) {
        (self.size, self.scale_factor)
    }

    fn source(&self) -> Source {
        Source {
            epoch: self.epoch,
            placement: self.placement,
            size: self.size,
            scale: self.scale_factor,
        }
    }

    fn note_composited(&mut self, placement: Homography) {
        self.placement = placement;
    }
}

/// An area's hash slot, alive while its `TextureCache` is.
type Slot = (Weak<Inner>, Arc<wgpu::Buffer>);

/// An uploaded single-channel `R8Unorm` alpha mask (`clip-path` and/or `mask`)
/// owned by a `MaskHandle`.
struct WgpuMaskEntry {
    stored: crate::stored_view::StoredView,
    size: Size<u32>,
    liveness: Weak<()>,
    read_in: Option<u64>,
    used: u64,
}

#[cfg(any(test, feature = "internal-testing"))]
impl WgpuMaskEntry {
    fn bytes(&self) -> u64 {
        u64::from(self.size.width) * u64::from(self.size.height)
    }
}

/// Cache storage of the wgpu backend: the device, one texture per live
/// cache and a pool of nested renderers.
pub(crate) struct WgpuCacheStore {
    gpu: GpuContext,
    /// Application publication namespace shared by sibling windows.
    /// Their cache entries are deliberately not shared.
    publication: Arc<crate::publication::Domain>,
    /// Installed only when this store belongs to a top-level renderer;
    /// compositor factory stores never register as publishers.
    registration: OnceLock<crate::publication::StoreRegistration>,
    default_font: Font,
    default_text_size: Pixels,
    entries: Entries<WgpuTexture>,
    pub(crate) pool: Pool<iced_wgpu::Renderer>,
    /// Immutable named F shared by nested capture renderers in this store.
    pub(crate) named_f: Mutex<crate::glass_graph::gpu::named_cache::Cache>,
    /// Built on the first CSS filter.
    filters: OnceLock<crate::effect::gpu::FilterPipelines>,
    /// Built on the first GPU `clip-path` or `mask` render.
    mask_pipeline: OnceLock<Mutex<crate::mask::gpu::MaskPipeline>>,
    /// Single-channel `R8Unorm` alpha masks (`clip-path` and/or `mask`),
    /// pruned at `begin_frame()` when their handle drops.
    masks: Mutex<HashMap<crate::mask::MaskId, WgpuMaskEntry>>,
    /// Bounded 64 MiB LRU cache of decoded premultiplied-sRGB mask images.
    mask_images: Mutex<crate::mask::MaskImageCache>,
    /// Bounded 64 MiB LRU cache of GPU-resident `Rgba8Unorm` mask image
    /// textures uploaded once at intrinsic size.
    gpu_mask_images: Mutex<crate::mask::gpu::GpuMaskImageCache>,
    /// The GPU slot of each hashed area: its kept hash and changed flag.
    slots: Mutex<HashMap<Id, Slot>>,
    /// Readings of slots, as the GPU delivers them.
    pub(crate) readings: Arc<Mutex<Vec<crate::hash_gpu::Reading>>>,
    /// Texture comparisons decided, by tag, as the GPU delivers them.
    changes: Arc<Mutex<Vec<(u64, bool)>>>,
    /// Glass inputs that are windows of a grid: see `note_window`.
    windows: Mutex<HashMap<Id, Window>>,
    /// The gradient snapshots drawn, for the frame boundary.
    pub(crate) grids: crate::gradient::mix::Grids,
    /// Texture versions kept for a draw of the frame they were replaced
    /// in, ever: see [`WgpuCacheStore::reusable`].
    versions: AtomicU64,
    /// The versions so kept, watched until released.
    retained: Mutex<Vec<crate::stored_view::WeakStoredView>>,
    /// Latest in-flight readback per source. Completion releases its
    /// reservation. Completed versions are owned by the publication
    /// domain for as long as readers need them.
    transfer_versions: ReadbackReservations,
    /// A test renderer's share of the cross-process device budget
    /// (see `crate::gpu_permit`, test builds only). Last, so it is
    /// released after every field above that holds the device has dropped.
    #[cfg(any(test, feature = "internal-testing"))]
    permit: Option<crate::gpu_permit::GpuPermit>,
}

impl crate::node::GlassPlaces for WgpuCacheStore {
    fn placed_within(&self, id: Id) -> Option<PlacedTexture> {
        self.placed(id)
    }

    fn glass_read(&self, id: Id) -> Option<GlassRead> {
        WgpuCacheStore::glass_read(self, id)
    }
}

impl WgpuCacheStore {
    /// Whether a texture of `size` fits the device.
    pub(crate) fn fits(&self, size: Size<u32>) -> bool {
        fits(clamp_size(size), self.gpu.max_texture_dimension)
    }

    pub(crate) fn new(gpu: GpuContext, default_font: Font, default_text_size: Pixels) -> Self {
        Self::in_domain(
            gpu,
            default_font,
            default_text_size,
            crate::publication::Domain::new(),
        )
    }

    fn in_domain(
        gpu: GpuContext,
        default_font: Font,
        default_text_size: Pixels,
        publication: Arc<crate::publication::Domain>,
    ) -> Self {
        Self {
            gpu,
            publication,
            registration: OnceLock::new(),
            default_font,
            default_text_size,
            entries: Entries::new(),
            pool: Pool::new(),
            named_f: Mutex::new(crate::glass_graph::gpu::named_cache::Cache::default()),
            filters: OnceLock::new(),
            mask_pipeline: OnceLock::new(),
            masks: Mutex::new(HashMap::new()),
            mask_images: Mutex::new(crate::mask::MaskImageCache::default()),
            gpu_mask_images: Mutex::new(crate::mask::gpu::GpuMaskImageCache::default()),
            slots: Mutex::new(HashMap::new()),
            readings: Arc::new(Mutex::new(Vec::new())),
            changes: Arc::new(Mutex::new(Vec::new())),
            windows: Mutex::new(HashMap::new()),
            grids: crate::gradient::mix::Grids::default(),
            versions: AtomicU64::new(0),
            retained: Mutex::new(Vec::new()),
            transfer_versions: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(any(test, feature = "internal-testing"))]
            permit: None,
        }
    }

    /// Makes a top-level window's private content namespace. The GPU
    /// objects and publication domain stay shared with the compositor;
    /// entries, snapshots, frame clock, derivatives and nested pools do
    /// not. Nested renderers clone the returned store's `Arc`.
    pub(crate) fn fork_window(&self) -> Self {
        let _span = crate::timing::cpu_span("GPU store fork_window");
        Self::in_domain(
            self.gpu.clone(),
            self.default_font,
            self.default_text_size,
            Arc::clone(&self.publication),
        )
    }

    pub(crate) fn publication_domain(&self) -> &Arc<crate::publication::Domain> {
        &self.publication
    }

    pub(crate) fn ensure_publication_registration(&self) {
        let _ = self.registration.get_or_init(|| {
            self.publication
                .register_store_with_device(self.entries.snapshots.id(), Some(self.gpu.device_id))
        });
    }

    /// Keeps `permit` until the store, and with it the device, is gone.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn holding(mut self, permit: crate::gpu_permit::GpuPermit) -> Self {
        self.permit = Some(permit);
        self
    }

    pub(crate) fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    /// Marks a frame boundary: drops the state of caches whose last
    /// handle died. Called once per `present`/`screenshot`.
    pub(crate) fn begin_frame(&self) {
        self.entries.trim();
        self.windows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (liveness, _)| liveness.strong_count() > 0);
        // Every command of the frame was submitted by now.
        self.gpu.scratch.frame_boundary();
        let _ = crate::composite::FRAMES.fetch_add(1, Ordering::Relaxed);
        // Snapshot tiles follow the same rule as textures.
        self.grids.frame_boundary();
        // Canonical glass derivatives not drawn lately.
        crate::node::canonical_glass_frame_boundary(self.snapshots(), self);
        // An area's hash slot dies with the area; readings nobody takes
        // (only tests do) do not pile up.
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (liveness, _)| liveness.strong_count() > 0);
        {
            let mut readings = self.readings.lock().unwrap_or_else(PoisonError::into_inner);
            let excess = readings.len().saturating_sub(1024);
            let _ = readings.drain(..excess);
        }
        {
            let mut changes = self.changes.lock().unwrap_or_else(PoisonError::into_inner);
            let excess = changes.len().saturating_sub(1024);
            let _ = changes.drain(..excess);
        }
        self.windows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (liveness, _)| liveness.strong_count() > 0);
        self.retained
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(crate::stored_view::WeakStoredView::is_alive);
        #[cfg(any(test, feature = "internal-testing"))]
        crate::timing::prune_stale();

        self.named_f
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .frame_boundary();
        // The filters' intermediates age as derivatives do.
        if let Some(filters) = self.filters.get() {
            filters.frame_boundary();
        }
        // Shrink oversized temporary GPU mask buffers after idle frames.
        if let Some(mask_pipeline) = self.mask_pipeline.get() {
            mask_pipeline
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .trim(&self.gpu.device);
        }
        // Alpha masks go once their handle drops or after a full frame unused.
        let ended_frame = self.frame().saturating_sub(1);
        self.masks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, entry| entry.liveness.strong_count() > 0 && entry.used >= ended_frame);
    }

    /// The bytes the CSS filters' pools hold between runs. Diagnostics
    /// only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn filter_pool_bytes(&self) -> u64 {
        self.filters
            .get()
            .map_or(0, crate::effect::gpu::FilterPipelines::pool_bytes)
    }

    /// A renderer for recordings, on this store's cache engine (shares
    /// the glyph atlas and pipelines; owns its own staging belt).
    pub(crate) fn new_renderer(&self) -> iced_wgpu::Renderer {
        iced_wgpu::Renderer::new(
            self.gpu.cache_engine.clone(),
            self.default_font,
            self.default_text_size,
        )
    }

    /// A renderer for a window (or a headless target), on the engine
    /// of the presentation format.
    pub(crate) fn new_window_renderer(&self) -> iced_wgpu::Renderer {
        iced_wgpu::Renderer::new(
            self.gpu.engine.clone(),
            self.default_font,
            self.default_text_size,
        )
    }

    fn create_view(&self, size: Size<u32>) -> crate::stored_view::StoredView {
        crate::stored_view::StoredView::create(
            &self.gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("iced_texture_cache cache"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::CACHE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        )
    }

    /// See [`TextureRenderer::hash_area`](super::TextureRenderer::hash_area):
    /// left on the GPU.
    pub(crate) fn hash_area(&self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
        if !self.gpu.compute {
            return Some(true);
        }
        let (view, size) = {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return Some(true);
            };
            (texture.stored.render().clone(), texture.size)
        };
        let buffer = Arc::clone(
            &self
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(slot.id())
                .or_insert_with(|| {
                    (
                        slot.liveness(),
                        Arc::new(crate::hash_gpu::HashPipeline::slot(&self.gpu.device)),
                    )
                })
                .1,
        );
        let pipeline = self.gpu.hash.get_or_init(|| {
            crate::hash_gpu::HashPipeline::new(&self.gpu.device, self.gpu.is_llvmpipe_gl)
        });
        pipeline.run(
            &self.gpu.device,
            &self.gpu.queue,
            &view,
            size,
            view.texture().format().is_srgb(),
            slot.id(),
            &buffer,
            Arc::clone(&self.readings),
        );
        // Deliver whatever readings are ready; never wait.
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        None
    }

    /// See [`TextureRenderer::compare_textures`](super::TextureRenderer::compare_textures):
    /// left on the GPU, unless a texture is missing or the sizes or scales
    /// differ (one store, one format).
    pub(crate) fn compare(&self, a: &TextureCache, b: &TextureCache, tag: u64) -> Option<bool> {
        let (va, vb, size) = {
            let entries = self.entries.lock();
            let (Some(Entry::Recorded(a)), Some(Entry::Recorded(b))) =
                (entries.get(&a.id()), entries.get(&b.id()))
            else {
                return Some(true);
            };
            if a.size != b.size || a.scale_factor.to_bits() != b.scale_factor.to_bits() {
                return Some(true);
            }
            (a.stored.render().clone(), b.stored.render().clone(), a.size)
        };
        if va.texture().format() != vb.texture().format() {
            return Some(true);
        }
        if !self.gpu.compute {
            return Some(true);
        }
        let pipeline = self
            .gpu
            .change
            .get_or_init(|| crate::change_gpu::ChangePipeline::new(&self.gpu.device));
        pipeline.run(
            &self.gpu.device,
            &self.gpu.queue,
            &va,
            &vb,
            size,
            tag,
            Arc::clone(&self.changes),
        );
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        None
    }

    /// See [`TextureRenderer::take_changes`](super::TextureRenderer::take_changes):
    /// delivers what is ready, never waits.
    pub(crate) fn take_changes(&self) -> Vec<(u64, bool)> {
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        std::mem::take(&mut *self.changes.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The slot buffer of `slot`, if it was ever hashed.
    pub(crate) fn slot(&self, slot: &TextureCache) -> Option<Arc<wgpu::Buffer>> {
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&slot.id())
            .map(|(_, buffer)| Arc::clone(buffer))
    }

    /// Waits for every reading in flight. Tests only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn settle(&self) {
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// The CPU store's `TinySkiaCacheStore::reduce` on the GPU:
    /// `shader/reduce.wgsl`, the same bytes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce(
        &self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        gate: Option<&TextureCache>,
    ) -> bool {
        let size = clamp_size(size);
        if !self.fits(size) {
            log::warn!(
                "skipping GPU reduce: target size {}x{} exceeds max texture dimension {}",
                size.width,
                size.height,
                self.gpu.max_texture_dimension
            );
            return false;
        }
        self.entries.touch(source.id());
        let (source_view, source_size, existing) = {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return false;
            };
            let existing = match entries.get(&target.id()) {
                Some(Entry::Recorded(target)) if target.size == size => self.reusable(target),
                _ => None,
            };
            (texture.stored.clone(), texture.size, existing)
        };
        let pipeline = self.gpu.reduce();
        let gate = gate.and_then(|gate| self.slot(gate));
        let view = pipeline.run_stored(
            &self.gpu.device,
            &self.gpu.queue,
            &self.gpu.scratch,
            &source_view,
            source_size,
            levels,
            existing,
            size,
            offset,
            gate.as_deref(),
        );
        let mut entries = self.entries.lock();
        let placement = match entries.get(&target.id()) {
            Some(Entry::Recorded(texture)) => texture.placement,
            _ => UNPLACED,
        };
        let _ = entries.insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored: view,
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement,
                read_in: None,
            }),
        );
        drop(entries);
        self.entries.touch(target.id());
        target.note_record();
        true
    }

    /// Standard mip reduction / level-0 copy for snapshots and multipart
    /// filter inputs, reusing the batched `reduce_gpu` pipeline.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn snapshot_reduce(
        &self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
    ) -> bool {
        self.snapshot_reduce_clipped(source, target, levels, offset, size, scale_factor, None)
    }

    /// Level-0 placement (or multi-level mip halving) with an optional
    /// destination clip rectangle (`[x, y, width, height]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn snapshot_reduce_clipped(
        &self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        clip: Option<[u32; 4]>,
    ) -> bool {
        let size = clamp_size(size);
        if !self.fits(size) {
            log::warn!(
                "skipping GPU snapshot_reduce_clipped: target size {}x{} exceeds max texture dimension {}",
                size.width,
                size.height,
                self.gpu.max_texture_dimension
            );
            return false;
        }
        self.entries.touch(source.id());
        let (source_view, source_size, existing) = {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return false;
            };
            let existing = match entries.get(&target.id()) {
                Some(Entry::Recorded(target)) if target.size == size => self.reusable(target),
                _ => None,
            };
            (texture.stored.clone(), texture.size, existing)
        };
        let pipeline = self.gpu.reduce();
        let stored = pipeline.run_stored_clipped(
            &self.gpu.device,
            &self.gpu.queue,
            &self.gpu.scratch,
            &source_view,
            source_size,
            levels,
            existing,
            size,
            offset,
            None,
            clip,
        );
        let mut entries = self.entries.lock();
        let placement = match entries.get(&target.id()) {
            Some(Entry::Recorded(texture)) => texture.placement,
            _ => UNPLACED,
        };
        let _ = entries.insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored,
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement,
                read_in: None,
            }),
        );
        drop(entries);
        self.entries.touch(target.id());
        target.note_record();
        true
    }

    /// Records into the texture of `cache` (see
    /// [`TextureRenderer::record`](super::TextureRenderer::record)).
    /// `run` receives a nested renderer and the texture's viewport, draws
    /// with it and hands it back.
    pub(crate) fn record<R: crate::renderer::GpuRecording>(
        &self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        run: impl FnOnce(iced_wgpu::Renderer, &Viewport) -> R,
    ) -> Record {
        let _span = crate::timing::cpu_span("GPU native store record");
        let size = clamp_size(size);
        let (generation, invalidated) = cache.take_generation();

        if !fits(size, self.gpu.max_texture_dimension) {
            self.entries.mark_uncacheable(
                cache,
                size,
                format_args!("{} px device texture limit", self.gpu.max_texture_dimension),
            );
            return Record::Uncacheable;
        }

        // The texture is chosen (or created) before the closure runs but
        // registered only after `present`, like the CPU path: a panicking
        // closure must not leave a blank texture recorded as valid.
        let view = {
            let _span = crate::timing::cpu_span("GPU record choose or create target");
            let entries = self.entries.lock();
            let existing = match entries.get(&cache.id()) {
                Some(Entry::Recorded(texture)) if texture.recorded_generation == generation => {
                    Some(texture.recorded())
                }
                _ => None,
            };
            if !needs_record(existing, size, scale_factor, invalidated) {
                drop(entries);
                self.entries.touch(cache.id());
                return Record::Reused;
            }

            match entries.get(&cache.id()) {
                Some(Entry::Recorded(texture))
                    if texture.size == size && texture.scale_factor == scale_factor =>
                {
                    self.reusable(texture)
                        .unwrap_or_else(|| self.create_view(size))
                }
                _ => self.create_view(size),
            }
        };

        let viewport = Viewport::with_physical_size(size, scale_factor);
        let recording = self.entries.begin_record(cache.id());
        log::trace!(
            "GPU record: cache={:?} size={size:?} scale={scale_factor}",
            cache.id()
        );
        let renderer = {
            let _span = crate::timing::cpu_span("GPU record pool take or new renderer");
            self.pool.take(|| self.new_renderer())
        };
        let renderer = {
            let _span = crate::timing::cpu_span("GPU record run closure");
            run(renderer, &viewport)
        };
        // `iced_wgpu::Renderer::present` submits and then trims the
        // shared engine (its API offers no way to skip the trim), so a
        // nested record trims mid-frame. That only evicts atlas/cache
        // entries unused since the last trim, which costs re-uploads
        // solely for apps that re-record every frame.
        let renderer = {
            let _span = crate::timing::cpu_span("GPU record finish render");
            renderer.finish_record(view.render(), &viewport)
        };
        if self.gpu.is_llvmpipe_gl {
            // `iced_wgpu::Renderer::present` reuses its internal uniform and
            // vertex buffers via `queue.write_buffer`; drain before another
            // record overwrites them on Mesa llvmpipe OpenGL.
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }
        {
            let _span = crate::timing::cpu_span("GPU record pool return");
            self.pool.return_renderer(renderer);
        }

        let _commit_span = crate::timing::cpu_span("GPU record publish version");
        let mut entries = self.entries.lock();
        let placement = match entries.get(&cache.id()) {
            Some(Entry::Recorded(texture)) => texture.placement,
            _ => UNPLACED,
        };
        let _ = entries.insert(
            cache.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: generation,
                stored: view,
                size,
                scale_factor,
                liveness: cache.liveness(),
                epoch: next_epoch(),
                placement,
                read_in: None,
            }),
        );
        drop(entries);
        recording.finish();
        cache.note_record();

        Record::Fresh
    }

    /// The stored texels of `id`, premultiplied RGBA, read back
    /// (blocking): `testing::texture_bytes`.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn texture_bytes(&self, id: Id) -> Option<(Size<u32>, Vec<u8>)> {
        self.transfer_bytes(id)
            .map(|(size, _, bytes)| (size, bytes))
    }

    /// Canonical bytes and scale captured from one immutable entry.
    pub(crate) fn transfer_bytes(&self, id: Id) -> Option<(Size<u32>, f32, Vec<u8>)> {
        let (view, size, scale) = {
            match self.entries.lock().get(&id)? {
                Entry::Recorded(texture) => (
                    texture.stored.render().clone(),
                    texture.size,
                    texture.scale_factor,
                ),
                Entry::Uncacheable { .. } => return None,
            }
        };
        let mut bytes = crate::renderer::read_back(&self.gpu, &view, size);
        if bytes.is_empty() && size.width > 0 && size.height > 0 {
            return None;
        }
        if matches!(
            view.texture().format(),
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for texel in bytes.chunks_mut(4) {
                texel.swap(0, 2);
            }
        }
        Some((size, scale, bytes))
    }

    /// Stages every part of one coherent source version without waiting
    /// on the UI thread. A shared per-device parked-when-idle pump drives
    /// map callbacks; only the last callback publishes the complete payload.
    pub(crate) fn complete_transfer(
        &self,
        transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        if textures.is_empty() {
            return crate::publication::publish(&self.publication, self.snapshots().id(), transfer);
        }
        // Bind this readback to each domain that announced these pixels and
        // still has a foreign reader, before any GPU callbacks can run.
        let _ =
            crate::publication::publish(&self.publication, self.snapshots().id(), transfer.clone());
        let Some(job) = crate::publication::Readback::begin(
            &self.publication,
            self.snapshots().id(),
            &transfer,
        ) else {
            return false;
        };
        {
            let mut versions = self
                .transfer_versions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if versions
                .get(&transfer.source)
                .is_some_and(|current| current.covers(&job))
            {
                return false;
            }
            let _ = versions.insert(transfer.source, Arc::clone(&job));
        }
        let recorded: Vec<_> = {
            let entries = self.entries.lock();
            let Some(recorded) = textures
                .iter()
                .map(|texture| match entries.get(&texture.id()) {
                    Some(Entry::Recorded(texture)) => Some(ReadbackPart {
                        view: texture.stored.render().clone(),
                        size: texture.size,
                        scale: texture.scale_factor,
                        format: texture.stored.render().texture().format(),
                    }),
                    Some(Entry::Uncacheable { .. }) | None => None,
                })
                .collect::<Option<Vec<_>>>()
            else {
                release_readback(&self.transfer_versions, transfer.source, &job);
                return false;
            };
            recorded
        };
        self.gpu.transfer_pump.submit_readback(
            &self.gpu.device,
            &self.gpu.queue,
            transfer,
            job,
            Arc::clone(&self.transfer_versions),
            recorded,
        )
    }

    /// Publishes immutable GPU texture views synchronously for sibling windows
    /// sharing this [`GpuContext::device_id`], with zero CPU readback or staging.
    pub(crate) fn complete_gpu_transfer(
        &self,
        mut transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        if textures.is_empty() {
            return crate::publication::publish(&self.publication, self.snapshots().id(), transfer);
        }
        let parts = {
            let entries = self.entries.lock();
            let Some(parts) = textures
                .iter()
                .map(|texture| match entries.get(&texture.id()) {
                    Some(Entry::Recorded(texture)) => {
                        let format = texture.stored.render().texture().format();
                        if format != crate::CACHE_FORMAT {
                            return None;
                        }
                        Some(crate::publication::GpuTransferPart {
                            view: texture.stored.clone(),
                            size: texture.size,
                            scale: texture.scale_factor,
                            format,
                        })
                    }
                    Some(Entry::Uncacheable { .. }) | None => None,
                })
                .collect::<Option<Vec<_>>>()
            else {
                return false;
            };
            parts
        };
        transfer.gpu_images = Some(crate::publication::GpuTransferImages {
            device_id: self.gpu.device_id,
            parts: Arc::from(parts),
        });
        crate::publication::publish(&self.publication, self.snapshots().id(), transfer)
    }

    /// Adopts one immutable same-device GPU texture part into this store's
    /// private cache namespace without CPU readback or upload.
    pub(crate) fn adopt_gpu_transfer_part(
        &self,
        part: &crate::publication::GpuTransferPart,
    ) -> Option<TextureCache> {
        if part.size.width == 0
            || part.size.height == 0
            || !part.scale.is_finite()
            || part.scale <= 0.0
            || !self.fits(part.size)
            || part.format != crate::CACHE_FORMAT
        {
            return None;
        }
        let texture = part.view.render().texture();
        if texture.format() != crate::CACHE_FORMAT
            || texture.width() != part.size.width
            || texture.height() != part.size.height
        {
            return None;
        }
        let target = crate::node::quietly(TextureCache::new);
        let old = self.entries.lock().insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored: part.view.clone(),
                size: part.size,
                scale_factor: part.scale,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
                read_in: None,
            }),
        );
        debug_assert!(old.is_none());
        self.entries.touch(target.id());
        crate::node::quietly(|| target.note_record());
        Some(target)
    }

    /// Copies a sub-rectangle `(x0, y0, x1, y1)` of a same-device GPU transfer
    /// part into a fresh texture in this store strictly on the GPU (used when
    /// a simulated receiver transfer limit forces repartitioning).
    pub(crate) fn adopt_gpu_transfer_subrect(
        &self,
        part: &crate::publication::GpuTransferPart,
        crop: (u32, u32, u32, u32),
    ) -> Option<TextureCache> {
        let width = crop.2.checked_sub(crop.0)?;
        let height = crop.3.checked_sub(crop.1)?;
        let size = Size::new(width, height);
        if width == 0
            || height == 0
            || crop.2 > part.size.width
            || crop.3 > part.size.height
            || !part.scale.is_finite()
            || part.scale <= 0.0
            || !self.fits(size)
            || part.format != crate::CACHE_FORMAT
        {
            return None;
        }
        let src_texture = part.view.render().texture();
        if src_texture.format() != crate::CACHE_FORMAT
            || src_texture.width() != part.size.width
            || src_texture.height() != part.size.height
        {
            return None;
        }
        let view = self.create_view(size);
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iced_texture_cache same-device transfer subrect"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: crop.0,
                    y: crop.1,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: view.render().texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let _ = self.gpu.queue.submit([encoder.finish()]);
        let target = crate::node::quietly(TextureCache::new);
        let old = self.entries.lock().insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored: view,
                size,
                scale_factor: part.scale,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
                read_in: None,
            }),
        );
        debug_assert!(old.is_none());
        self.entries.touch(target.id());
        crate::node::quietly(|| target.note_record());
        Some(target)
    }

    /// Imports tagged canonical RGBA bytes into this store's private
    /// texture namespace, converting between the GPU and software
    /// premultiplication spaces at this receiver boundary.
    pub(crate) fn import_transfer_image(
        &self,
        image: &crate::TransferImage,
    ) -> Option<TextureCache> {
        if image.size.width == 0
            || image.size.height == 0
            || !image.scale.is_finite()
            || image.scale <= 0.0
            || !self.fits(image.size)
            || image.bytes.len() != image.size.width as usize * image.size.height as usize * 4
        {
            return None;
        }
        let target = TextureCache::new();
        let view = self.create_view(image.size);
        let bytes = image.bytes_for(crate::WGPU_TRANSFER_ENCODING);
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: view.render().texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(image.size.width * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: image.size.width,
                height: image.size.height,
                depth_or_array_layers: 1,
            },
        );
        let old = self.entries.lock().insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored: view,
                size: image.size,
                scale_factor: image.scale,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
                read_in: None,
            }),
        );
        debug_assert!(old.is_none());
        self.entries.touch(target.id());
        target.note_record();
        Some(target)
    }

    /// Writes `bytes` (RGBA, rows packed) as the stored texels of `id`'s
    /// texture: `testing::write_texture_bytes`. `false` when `id` holds
    /// no texture, or the bytes do not fill it.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn write_texture_bytes(&self, id: Id, bytes: &[u8]) -> bool {
        let held = match self.entries.lock().get(&id) {
            Some(Entry::Recorded(texture)) => Some((texture.stored.render().clone(), texture.size)),
            _ => None,
        };
        let Some((view, size)) = held else {
            return false;
        };
        if bytes.len() != size.width as usize * size.height as usize * 4 {
            return false;
        }
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: view.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        true
    }

    /// The format of `id`'s texture: `testing::texture_format`.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn texture_format(&self, id: Id) -> Option<wgpu::TextureFormat> {
        match self.entries.lock().get(&id)? {
            Entry::Recorded(texture) => Some(texture.stored.render().texture().format()),
            Entry::Uncacheable { .. } => None,
        }
    }

    pub(crate) fn view_and_size(&self, id: Id) -> Option<(Arc<wgpu::TextureView>, Size<u32>)> {
        self.stored_view_and_size(id)
            .map(|(stored, size)| (stored.render().clone(), size))
    }

    pub(crate) fn stored_view_and_size(
        &self,
        id: Id,
    ) -> Option<(crate::stored_view::StoredView, Size<u32>)> {
        self.entries.touch(id);
        let frame = self.frame();
        match self.entries.lock().get_mut(&id)? {
            Entry::Recorded(texture) => {
                texture.read_in = Some(frame);
                Some((texture.stored.clone(), texture.size))
            }
            Entry::Uncacheable { .. } => None,
        }
    }

    pub(crate) fn read_view_and_size(
        &self,
        id: Id,
    ) -> Option<(crate::stored_view::ReadView, Size<u32>)> {
        self.stored_view_and_size(id)
            .map(|(stored, size)| (stored.read(), size))
    }

    /// Registers an already evaluated immutable glass lattice under a
    /// node-owned cache token. The view itself is retained (not copied
    /// or rounded through a store), so a recursive/capturing reader sees
    /// exactly the F that the graph produced with its published map.
    pub(crate) fn store_glass_view(
        &self,
        target: &TextureCache,
        view: crate::stored_view::StoredView,
        size: Size<u32>,
    ) -> bool {
        if size.width == 0
            || size.height == 0
            || !fits(size, self.gpu.max_texture_dimension)
            || view.render().texture().format() != crate::CACHE_FORMAT
        {
            return false;
        }
        let mut entries = self.entries.lock();
        let _ = entries.insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored: view,
                size,
                scale_factor: 1.0,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
                read_in: None,
            }),
        );
        drop(entries);
        self.entries.touch(target.id());
        crate::node::quietly(|| target.note_record());
        true
    }

    /// Freezes one recorded GPU texture handle under a private cache identity
    /// (zero-copy: clones the `StoredView` and marks the source read in the
    /// current frame so any subsequent record allocates a fresh texture).
    pub(crate) fn freeze_texture(&self, source: &TextureCache) -> Option<TextureCache> {
        self.entries.touch(source.id());
        let frame = self.frame();
        let (stored, size, scale_factor) = {
            let mut entries = self.entries.lock();
            match entries.get_mut(&source.id())? {
                Entry::Recorded(texture) => {
                    texture.read_in = Some(frame);
                    (texture.stored.clone(), texture.size, texture.scale_factor)
                }
                Entry::Uncacheable { .. } => return None,
            }
        };
        let target = crate::node::quietly(TextureCache::new);
        let mut entries = self.entries.lock();
        let _ = entries.insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored,
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
                read_in: None,
            }),
        );
        drop(entries);
        self.entries.touch(target.id());
        crate::node::quietly(|| target.note_record());
        Some(target)
    }

    /// The texture of `id`, if recorded, for a draw that reads it at
    /// the present: this version is kept for it (see
    /// [`Self::reusable`]).
    #[cfg(test)]
    pub(crate) fn view(&self, id: Id) -> Option<Arc<wgpu::TextureView>> {
        self.view_and_size(id).map(|(view, _)| view)
    }

    /// The view of `texture` to record into again in place, unless a
    /// draw of this frame still reads it at the present, a native reader
    /// sampling owns it, or a cloned [`StoredView`](crate::stored_view::StoredView)
    /// is still held elsewhere (for example a same-device publication payload
    /// or sibling window): those holders keep their immutable version, and the
    /// record writes a new texture (`None`), counted and watched until released
    /// (see [`Self::retained_versions`]).
    fn reusable(&self, texture: &WgpuTexture) -> Option<crate::stored_view::StoredView> {
        let native_owner = self
            .entries
            .reader()
            .sampling
            .values()
            .any(|(epoch, _)| *epoch == texture.epoch);
        if texture.read_in != Some(self.frame()) && !native_owner && texture.stored.is_unshared() {
            return Some(texture.stored.clone());
        }
        let _ = self.versions.fetch_add(1, Ordering::Relaxed);
        self.retained
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(texture.stored.downgrade());
        None
    }

    pub(crate) fn mark_reader(&self) {
        self.entries.mark_reader();
    }

    pub(crate) fn inherit_reader_provenance(&self, source: &TextureCache, target: &TextureCache) {
        self.entries
            .set_reader(target.id(), self.reader_derived(source));
    }

    pub(crate) fn reader_derived(&self, cache: &TextureCache) -> bool {
        self.entries.reader_derived(cache.id())
    }

    pub(crate) fn reader_sampling(&self, cache: &TextureCache) -> Option<crate::ReaderSampling> {
        if let Some(sampling) = self.entries.reader_sampling(cache.id()) {
            return Some(sampling);
        }
        let (view, size) = self.stored_view_and_size(cache.id())?;
        let held = TextureCache::new();
        if !self.store_glass_view(&held, view, size) {
            return None;
        }
        let sampling = crate::snapshot::Sampling::filtered(size, vec![(held, (0, 0), size)])?;
        self.entries
            .keep_reader_sampling(cache.id(), sampling.clone());
        Some(sampling)
    }

    /// Texture versions kept for a draw of the frame they were replaced
    /// in: how many were ever kept, and how many are still alive. A
    /// kept version lives until the draws holding it are gone: the
    /// frame's primitives, dropped when the renderer is next reset,
    /// and the composite pipeline's binding, trimmed at the next
    /// present after that.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn retained_versions(&self) -> (u64, usize) {
        let mut retained = self.retained.lock().unwrap_or_else(PoisonError::into_inner);
        retained.retain(crate::stored_view::WeakStoredView::is_alive);
        (self.versions.load(Ordering::Relaxed), retained.len())
    }

    /// Records where the texture of `id` was just composited, so a pane
    /// of glass over it can work out which part of it lies underneath.
    /// `bounds` is in the drawing renderer's coordinates and `transform`
    /// maps them to its target; see `Entries::note_composited`.
    pub(crate) fn note_composited(
        &self,
        id: Id,
        bounds: Rectangle,
        transform: impl Into<Homography>,
    ) {
        self.entries.note_composited(id, bounds, transform.into());
    }

    /// See [`TextureRenderer::note_flattened`](super::TextureRenderer::note_flattened).
    pub(crate) fn note_flattened(&self, id: Id, surface: Option<Id>) -> bool {
        self.entries.note_flattened(id, surface)
    }

    /// See [`TextureRenderer::placement_of`](super::TextureRenderer::placement_of).
    pub(crate) fn placement_of(&self, id: Id) -> Option<Homography> {
        let placement = self.entries.source(id)?.placement;
        (placement != UNPLACED).then_some(placement)
    }

    /// See `GlassPlaces::placed_within`.
    pub(crate) fn placed(&self, id: Id) -> Option<PlacedTexture> {
        self.entries.placed(id)
    }

    pub(crate) fn records_precede(&self, epoch: u64) -> bool {
        self.entries.lock().values().all(|entry| match entry {
            Entry::Recorded(texture) => texture.source().epoch < epoch,
            Entry::Uncacheable { .. } => true,
        })
    }

    /// See [`TextureRenderer::recorded_of`](super::TextureRenderer::recorded_of).
    pub(crate) fn recorded_of(&self, id: Id) -> Option<(Size<u32>, f32)> {
        Entries::recorded(&self.entries.lock(), id)
    }

    /// Named glass source scale captured at the original run boundary.
    pub(crate) fn glass_source_scale(&self, id: Id) -> Option<f32> {
        self.entries.source(id).map(|source| source.scale)
    }

    fn create_mask_view(&self, size: Size<u32>) -> crate::stored_view::StoredView {
        crate::stored_view::StoredView::create(
            &self.gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("iced_texture_cache alpha mask"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        )
    }

    fn acquire_mask_target(
        &self,
        handle: &crate::mask::MaskHandle,
        size: Size<u32>,
        frame: u64,
    ) -> crate::stored_view::StoredView {
        let masks = self.masks.lock().unwrap_or_else(PoisonError::into_inner);
        match masks.get(&handle.id()) {
            Some(entry)
                if entry.size == size
                    && entry.read_in != Some(frame)
                    && entry.stored.is_unshared() =>
            {
                entry.stored.clone()
            }
            _ => self.create_mask_view(size),
        }
    }

    /// Renders a combined CSS `clip-path` and `mask` single-channel `R8Unorm`
    /// alpha mask directly on the GPU under `handle`, falling back to CPU
    /// rasterisation and upload only for pathological inputs exceeding `f32`
    /// precision or device buffer limits.
    pub(crate) fn prepare_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        spec: &crate::mask::AlphaMaskSpec<'_>,
    ) -> bool {
        let size = spec.size;
        if size.width == 0 || size.height == 0 || !fits(size, self.gpu.max_texture_dimension) {
            return false;
        }
        let frame = self.frame();
        let stored = self.acquire_mask_target(handle, size, frame);
        let pipeline_lock = self.mask_pipeline.get_or_init(|| {
            Mutex::new(crate::mask::gpu::MaskPipeline::new(
                &self.gpu.device,
                self.gpu.is_llvmpipe_gl,
            ))
        });
        let outcome = {
            let mut pipeline = pipeline_lock.lock().unwrap_or_else(PoisonError::into_inner);
            let mut gpu_images = self
                .gpu_mask_images
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut cpu_images = self
                .mask_images
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            pipeline.render_combined_mask(
                &self.gpu.device,
                &self.gpu.queue,
                &self.gpu.scratch,
                &mut gpu_images,
                &mut cpu_images,
                stored.render(),
                spec,
            )
        };
        match outcome {
            crate::mask::gpu::GpuMaskOutcome::Rendered => {
                let mut masks = self.masks.lock().unwrap_or_else(PoisonError::into_inner);
                let _ = masks.insert(
                    handle.id(),
                    WgpuMaskEntry {
                        stored,
                        size,
                        liveness: handle.liveness(),
                        read_in: None,
                        used: frame,
                    },
                );
                crate::diagnostics::add(|local| &local.alpha_mask_gpu_renders, 1);
                true
            }
            crate::mask::gpu::GpuMaskOutcome::FallbackCpu => {
                let bytes = crate::mask::rasterise_combined_mask(
                    spec.clip_path,
                    spec.mask_list,
                    spec.content_bounds,
                    spec.grid_origin,
                    spec.target_rect,
                    spec.scale,
                    &|img| self.resolve_mask_image(img),
                );
                self.upload_alpha_mask(handle, size, &bytes)
            }
        }
    }

    /// Uploads a single-channel `R8Unorm` alpha mask (`size.width × size.height`)
    /// under `handle`, reusing the GPU allocation via `queue.write_texture` when
    /// `size` matches and the texture was not already read in the current frame.
    pub(crate) fn upload_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        size: Size<u32>,
        bytes: &[u8],
    ) -> bool {
        let Some(expected) = (size.width as usize).checked_mul(size.height as usize) else {
            return false;
        };
        if size.width == 0
            || size.height == 0
            || !fits(size, self.gpu.max_texture_dimension)
            || bytes.len() != expected
        {
            return false;
        }
        let frame = self.frame();
        let stored = self.acquire_mask_target(handle, size, frame);
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: stored.render().texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width),
                rows_per_image: Some(size.height),
            },
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        let mut masks = self.masks.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = masks.insert(
            handle.id(),
            WgpuMaskEntry {
                stored,
                size,
                liveness: handle.liveness(),
                read_in: None,
                used: frame,
            },
        );
        crate::diagnostics::add(|local| &local.alpha_mask_cpu_uploads, 1);
        true
    }

    /// Whether the store holds an uploaded `R8Unorm` alpha mask for `handle`.
    pub(crate) fn holds_alpha_mask(&self, handle: &crate::mask::MaskHandle) -> bool {
        self.masks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&handle.id())
    }

    /// Marks the uploaded alpha mask of `id` as used in the current frame.
    pub(crate) fn touch_alpha_mask(&self, id: crate::mask::MaskId) {
        let frame = self.frame();
        if let Some(entry) = self
            .masks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(&id)
        {
            entry.used = frame;
        }
    }

    /// Returns the stored `R8Unorm` mask view and size for `id`, marking it
    /// read in the current frame so an in-frame re-upload allocates a fresh
    /// texture rather than clobbering an in-flight draw.
    pub(crate) fn alpha_mask_stored(
        &self,
        id: crate::mask::MaskId,
    ) -> Option<(crate::stored_view::StoredView, Size<u32>)> {
        let frame = self.frame();
        let mut masks = self.masks.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = masks.get_mut(&id)?;
        entry.read_in = Some(frame);
        entry.used = frame;
        Some((entry.stored.clone(), entry.size))
    }

    /// Resolves and caches a CSS `mask-image` source into premultiplied
    /// encoded-sRGB RGBA8 texels.
    pub(crate) fn resolve_mask_image(
        &self,
        handle: &iced_core::image::Handle,
    ) -> Option<Arc<crate::mask::DecodedMaskImage>> {
        self.mask_images
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .resolve(handle)
    }

    /// Filters one graph-owned coherent glass picture without registering
    /// it as an application cache. The returned view is retained by the
    /// exclusion-keyed graph cache; no root/source readback is involved.
    pub(crate) fn filter_glass_picture(
        &self,
        source: &crate::stored_view::ReadView,
        source_size: Size<u32>,
        job: &crate::effect::FilterJob,
    ) -> Option<crate::stored_view::StoredView> {
        self.filter_glass_picture_masked(source, source_size, job, None)
    }

    /// [`filter_glass_picture`](Self::filter_glass_picture) with an optional
    /// fused GPU `R8Unorm` alpha mask.
    pub(crate) fn filter_glass_picture_masked(
        &self,
        source: &crate::stored_view::ReadView,
        source_size: Size<u32>,
        job: &crate::effect::FilterJob,
        alpha_mask: Option<crate::effect::gpu::GpuAlphaMask<'_>>,
    ) -> Option<crate::stored_view::StoredView> {
        let pipelines = self.filters.get_or_init(|| {
            crate::effect::gpu::FilterPipelines::new(
                &self.gpu.device,
                &self.gpu.queue,
                crate::CACHE_FORMAT,
                self.gpu.is_llvmpipe_gl,
            )
        });
        pipelines.run_stored_read_masked(
            &self.gpu.device,
            &self.gpu.queue,
            source,
            source_size,
            job,
            alpha_mask,
            None,
        )
    }

    /// Filters one bounded native input window whose texels occupy an
    /// explicit rectangle in the job's global lattice. The explicit
    /// rectangle keeps reductions anchored to the complete picture when
    /// a multipart backdrop is assembled from several GPU views.
    pub(crate) fn filter_glass_picture_window(
        &self,
        source: &crate::stored_view::ReadView,
        source_rect: crate::effect::TexelRect,
        job: &crate::effect::FilterJob,
    ) -> Option<crate::stored_view::StoredView> {
        self.filter_glass_picture_window_masked(source, source_rect, job, None)
    }

    /// [`filter_glass_picture_window`](Self::filter_glass_picture_window) with
    /// an optional fused GPU `R8Unorm` alpha mask.
    pub(crate) fn filter_glass_picture_window_masked(
        &self,
        source: &crate::stored_view::ReadView,
        source_rect: crate::effect::TexelRect,
        job: &crate::effect::FilterJob,
        alpha_mask: Option<crate::effect::gpu::GpuAlphaMask<'_>>,
    ) -> Option<crate::stored_view::StoredView> {
        let pipelines = self.filters.get_or_init(|| {
            crate::effect::gpu::FilterPipelines::new(
                &self.gpu.device,
                &self.gpu.queue,
                crate::CACHE_FORMAT,
                self.gpu.is_llvmpipe_gl,
            )
        });
        pipelines.run_stored_read_rect_masked(
            &self.gpu.device,
            &self.gpu.queue,
            source,
            source_rect,
            job,
            alpha_mask,
            None,
        )
    }

    /// Filters a GPU-resident [`GpuSource`](crate::effect::gpu::GpuSource)
    /// (multipart GPU views or an on-demand GPU tile provider) strictly on the
    /// GPU with zero CPU readbacks.
    pub(crate) fn filter_glass_picture_source(
        &self,
        source: crate::effect::gpu::GpuSource<'_>,
        job: &crate::effect::FilterJob,
    ) -> Option<crate::stored_view::StoredView> {
        self.filter_glass_picture_source_masked(source, job, None)
    }

    /// [`filter_glass_picture_source`](Self::filter_glass_picture_source) with
    /// an optional fused GPU `R8Unorm` alpha mask.
    pub(crate) fn filter_glass_picture_source_masked(
        &self,
        source: crate::effect::gpu::GpuSource<'_>,
        job: &crate::effect::FilterJob,
        alpha_mask: Option<crate::effect::gpu::GpuAlphaMask<'_>>,
    ) -> Option<crate::stored_view::StoredView> {
        let pipelines = self.filters.get_or_init(|| {
            crate::effect::gpu::FilterPipelines::new(
                &self.gpu.device,
                &self.gpu.queue,
                crate::CACHE_FORMAT,
                self.gpu.is_llvmpipe_gl,
            )
        });
        pipelines.run_source_stored_masked(
            &self.gpu.device,
            &self.gpu.queue,
            source,
            job,
            alpha_mask,
            None,
        )
    }

    /// See [`TextureRenderer::note_window`](super::TextureRenderer::note_window).
    pub(crate) fn note_window(&self, cache: &TextureCache, window: Option<[f32; 4]>) {
        // Dead entries go at the frame boundary (`begin_frame`).
        let mut windows = self.windows.lock().unwrap_or_else(PoisonError::into_inner);
        match window {
            Some(window) => {
                let _ = windows.insert(cache.id(), (cache.liveness(), window));
            }
            None => {
                let _ = windows.remove(&cache.id());
            }
        }
    }

    /// Notes where the texture of `id` is composited, as a composite of
    /// it would: see [`TextureRenderer::note_placed`](super::TextureRenderer::note_placed).
    pub(crate) fn note_placed(&self, id: Id, bounds: Rectangle, to_root: Homography) {
        self.note_composited(id, bounds, to_root);
    }

    /// What a pane of glass over `id` reads from the live store: see
    /// [`GlassRead`].
    pub(crate) fn glass_read(&self, id: Id) -> Option<GlassRead> {
        self.entries.glass_read(id, &self.windows)
    }

    /// See [`TextureRenderer::filter_texture`](super::TextureRenderer::filter_texture):
    /// `shader/effect.wgsl`, the software store's arithmetic (`effect::gpu`).
    pub(crate) fn filter(
        &self,
        source: &TextureCache,
        target: &TextureCache,
        job: &crate::effect::FilterJob,
    ) -> bool {
        let reader = self.reader_derived(source);
        let size = clamp_size(job.size());
        if size != job.size() {
            return false;
        }
        if !self.fits(size) {
            log::warn!(
                "skipping GPU filter: target size {}x{} exceeds max texture dimension {}",
                size.width,
                size.height,
                self.gpu.max_texture_dimension
            );
            return false;
        }
        self.entries.touch(source.id());
        let (source_view, source_size, existing) = {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return false;
            };
            let existing = match entries.get(&target.id()) {
                Some(Entry::Recorded(target)) if target.size == size => self.reusable(target),
                _ => None,
            };
            (texture.stored.read(), texture.size, existing)
        };
        let held_mask = match job.alpha_mask() {
            Some(mask_job) => {
                let Some((stored, mask_size)) = self.alpha_mask_stored(mask_job.handle.id()) else {
                    return false;
                };
                Some((stored, mask_size, mask_job.origin))
            }
            None => None,
        };
        let gpu_mask = held_mask.as_ref().map(|(stored, mask_size, origin)| {
            crate::effect::gpu::GpuAlphaMask {
                view: stored.render(),
                size: *mask_size,
                origin: *origin,
            }
        });
        let pipelines = self.filters.get_or_init(|| {
            crate::effect::gpu::FilterPipelines::new(
                &self.gpu.device,
                &self.gpu.queue,
                crate::CACHE_FORMAT,
                self.gpu.is_llvmpipe_gl,
            )
        });
        let Some(view) = pipelines.run_stored_read_masked(
            &self.gpu.device,
            &self.gpu.queue,
            &source_view,
            source_size,
            job,
            gpu_mask,
            existing,
        ) else {
            return false;
        };
        self.install_filtered_target(target, view, size, job.scale(), reader);
        true
    }

    fn install_filtered_target(
        &self,
        target: &TextureCache,
        view: crate::stored_view::StoredView,
        size: Size<u32>,
        scale_factor: f32,
        reader: bool,
    ) {
        let mut entries = self.entries.lock();
        let placement = match entries.get(&target.id()) {
            Some(Entry::Recorded(texture)) => texture.placement,
            _ => UNPLACED,
        };
        let _ = entries.insert(
            target.id(),
            Entry::Recorded(WgpuTexture {
                recorded_generation: 0,
                stored: view,
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement,
                read_in: None,
            }),
        );
        drop(entries);
        self.entries.touch(target.id());
        self.entries.set_reader(target.id(), reader);
        target.note_record();
    }

    /// Filters an oversized logical source into `target` strictly on the GPU
    /// by invoking `record_tile` for each bounded lattice tile needed by the
    /// filter, with zero CPU readbacks.
    pub(crate) fn filter_tiled_source(
        &self,
        scratch: &TextureCache,
        target: &TextureCache,
        source_bounds: crate::effect::TexelRect,
        job: &crate::effect::FilterJob,
        mut record_tile: impl FnMut(crate::effect::TexelRect) -> bool,
    ) -> bool {
        let size = clamp_size(job.size());
        if size != job.size() {
            return false;
        }
        if !self.fits(size) {
            log::warn!(
                "skipping tiled GPU filter: target size {}x{} exceeds max texture dimension {}",
                size.width,
                size.height,
                self.gpu.max_texture_dimension
            );
            return false;
        }
        let existing = {
            let entries = self.entries.lock();
            match entries.get(&target.id()) {
                Some(Entry::Recorded(target)) if target.size == size => self.reusable(target),
                _ => None,
            }
        };
        let held_mask = match job.alpha_mask() {
            Some(mask_job) => {
                let Some((stored, mask_size)) = self.alpha_mask_stored(mask_job.handle.id()) else {
                    return false;
                };
                Some((stored, mask_size, mask_job.origin))
            }
            None => None,
        };
        let gpu_mask = held_mask.as_ref().map(|(stored, mask_size, origin)| {
            crate::effect::gpu::GpuAlphaMask {
                view: stored.render(),
                size: *mask_size,
                origin: *origin,
            }
        });
        let pipelines = self.filters.get_or_init(|| {
            crate::effect::gpu::FilterPipelines::new(
                &self.gpu.device,
                &self.gpu.queue,
                crate::CACHE_FORMAT,
                self.gpu.is_llvmpipe_gl,
            )
        });
        let mut tile_failed = false;
        let mut reader = false;
        let mut provider = |tile: crate::effect::TexelRect| -> Option<(Arc<wgpu::TextureView>, crate::effect::TexelRect)> {
            if tile_failed || !record_tile(tile) {
                tile_failed = true;
                return None;
            }
            reader |= self.reader_derived(scratch);
            let view = {
                let entries = self.entries.lock();
                match entries.get(&scratch.id()) {
                    Some(Entry::Recorded(texture)) => Some(texture.stored.render().clone()),
                    _ => None,
                }
            };
            let Some(view) = view else {
                tile_failed = true;
                return None;
            };
            Some((view, tile))
        };
        let Some(view) = pipelines.run_source_stored_masked(
            &self.gpu.device,
            &self.gpu.queue,
            crate::effect::gpu::GpuSource::Tiled {
                bounds: source_bounds,
                provider: &mut provider,
            },
            job,
            gpu_mask,
            existing,
        ) else {
            return false;
        };
        if tile_failed {
            return false;
        }
        self.install_filtered_target(target, view, size, job.scale(), reader);
        true
    }

    /// Notes that the texture of `id` is actively retained this frame.
    pub(crate) fn touch(&self, id: Id) {
        self.entries.touch(id);
    }

    /// Whether the texture of `id` is freed once a frame passes
    /// unused: see `Entries::set_evictable`.
    pub(crate) fn set_evictable(&self, id: Id, evictable: bool) {
        self.entries.set_evictable(id, evictable);
    }

    /// Frame boundaries so far.
    pub(crate) fn frame(&self) -> u64 {
        self.entries.frame.load(Ordering::Relaxed)
    }

    /// The store's source snapshots.
    pub(crate) fn snapshots(&self) -> &crate::SnapshotStore {
        &self.entries.snapshots
    }

    /// Whether the store holds a texture of `id`. Diagnostics only.
    pub(crate) fn holds(&self, id: Id) -> bool {
        self.entries.lock().contains_key(&id)
    }

    /// Textures the store is holding. Diagnostics only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn texture_count(&self) -> usize {
        self.entries.lock().len()
    }

    /// Total RGBA8 bytes retained across live textures in this store.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn retained_texture_bytes(&self) -> u64 {
        self.entries.retained_bytes()
    }

    /// Uploaded alpha masks retained in this store. Diagnostics only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn mask_count(&self) -> usize {
        self.masks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Total `R8Unorm` bytes retained across uploaded alpha masks in this store.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn retained_mask_bytes(&self) -> u64 {
        self.masks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .map(WgpuMaskEntry::bytes)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn begin_frame_prunes_dead_retained_versions_and_caps_changes() {
        let gpu = iced_test::futures::futures::executor::block_on(async {
            let instance = {
                let _probe = crate::compositor::ProbeLock::acquire();
                wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                    flags: crate::compositor::instance_flags(),
                    ..Default::default()
                })
            };
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .ok()?;
            crate::compositor::request_gpu(
                &adapter,
                crate::compositor::headless_format(),
                None,
                iced_graphics::Shell::headless(),
                "retained prune test",
            )
            .await
            .ok()
        });
        let Some(gpu) = gpu else {
            return;
        };
        let store = WgpuCacheStore::new(gpu, Font::DEFAULT, Pixels(16.0));
        let cache = TextureCache::new();
        let size = Size::new(4, 4);
        let record_once = || {
            let _ = store.record(&cache, size, 1.0, |mut r, viewport| {
                iced_core::Renderer::reset(&mut r, Rectangle::with_size(viewport.logical_size()));
                r
            });
        };
        record_once();
        // Simulate a draw reading this version in the current frame, then
        // re-recording in the same frame so `reusable()` pushes a weak into `retained`.
        let kept = store.view(cache.id()).expect("recorded view");
        cache.invalidate();
        record_once();
        assert_eq!(store.retained.lock().unwrap().len(), 1);
        drop(kept);

        // Push > 1024 entries into `changes` and a dead entry into `windows`.
        {
            let mut changes = store.changes.lock().unwrap();
            for i in 0..1500_u64 {
                changes.push((i, true));
            }
        }
        {
            let ephemeral = TextureCache::new();
            store.note_window(&ephemeral, Some([0.0, 0.0, 1.0, 1.0]));
            assert_eq!(store.windows.lock().unwrap().len(), 1);
        }

        // `begin_frame()` must prune dead weaks from `retained` & `windows`
        // and cap `changes` at 1024 without waiting for `retained_versions()`.
        store.begin_frame();
        assert_eq!(
            store.retained.lock().unwrap().len(),
            0,
            "begin_frame must prune dead retained weak views"
        );
        assert_eq!(store.changes.lock().unwrap().len(), 1024);
        assert_eq!(store.windows.lock().unwrap().len(), 0);
    }
}
