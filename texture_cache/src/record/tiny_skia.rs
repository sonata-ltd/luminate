//! Software cache store (`TinySkiaCacheStore`), pixmap management, resample
//! caching and BGRA-to-RGBA conversion for the `tiny_skia` backend.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use iced_animate::transform::Homography;
use iced_core::{Color, Font, Pixels, Rectangle, Size, image};
use iced_graphics::Viewport;

use super::Record;
use super::entries::{
    CPU_MAX_BYTES, CPU_MAX_DIMENSION, Entries, Entry, GlassRead, PlacedTexture, Pool, Source,
    Texture, UNPLACED, Window, clamp_size, fits_cpu, needs_record, next_epoch,
};
use crate::resample::{Resample, Texels};
use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};

/// A cache recorded on `tiny_skia`.
struct TinySkiaTexture {
    /// Cache generation captured before native recording, zero for other producers.
    recorded_generation: u64,
    /// The last resample of this texture into a device raster (see
    /// [`TinySkiaCacheStore::handle_resampled`]) and what it was made
    /// from. One slot: a resting composite is resampled once and then
    /// reused, a moving one once per frame.
    resampled: Option<(ResampleKey, image::Handle)>,
    /// Scratch pixmap and optional clip mask, reused while the size is
    /// unchanged. Derived textures (reduced, filtered, frozen, glass
    /// pictures, imported transfers) never allocate a clip mask. `None`
    /// while a record is in progress.
    scratch: Option<(tiny_skia::Pixmap, Option<tiny_skia::Mask>)>,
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
}

impl TinySkiaTexture {
    /// Straight-alpha RGBA handle computed lazily from the scratch pixmap.
    /// Production composites resample directly from the pixmap and never
    /// allocate this copy.
    #[cfg(test)]
    fn handle(&self) -> Option<image::Handle> {
        let (pixmap, _) = self.scratch.as_ref()?;
        Some(image::Handle::from_rgba(
            self.size.width,
            self.size.height,
            pixmap_to_rgba(pixmap.data()),
        ))
    }
}

fn soft_entries_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LUMINATE_TRACE_SOFT_ENTRIES").is_some())
}

fn overflow_taps_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LUMINATE_TRACE_OVERFLOW_TAPS").is_some())
}

// Opt-in receipt for the unchanged overflow-cut native-tap oracle.
#[allow(clippy::too_many_arguments)]
fn trace_overflow_reduction(
    source: Id,
    target: Id,
    levels: u32,
    offset: (i32, i32),
    target_size: Size<u32>,
    scale: f32,
    pixmap: &tiny_skia::Pixmap,
    reduced: (&[u8], Size<u32>),
) {
    eprintln!(
        "overflow-reduce source={source:?} target={target:?} levels={levels} source_size={:?} reduced_size={:?} offset={offset:?} target_size={target_size:?} scale={scale:?}",
        (pixmap.width(), pixmap.height()),
        reduced.1
    );
    let Some(side) = 1_u32.checked_shl(levels).filter(|side| *side <= 16) else {
        return;
    };
    for y in 39..=41_u32 {
        for x in 0..=1_u32 {
            if x >= reduced.1.width || y >= reduced.1.height {
                continue;
            }
            let at = (y as usize * reduced.1.width as usize + x as usize) * 4;
            let mut alpha_rows = Vec::new();
            let mut colour_zero = true;
            for dy in 0..side {
                let mut row = Vec::new();
                for dx in 0..side {
                    let (sx, sy) = (x * side + dx, y * side + dy);
                    if sx < pixmap.width() && sy < pixmap.height() {
                        let i = (sy as usize * pixmap.width() as usize + sx as usize) * 4;
                        let tap = &pixmap.data()[i..i + 4];
                        colour_zero &= tap[..3] == [0; 3];
                        row.push(tap[3]);
                    } else {
                        row.push(0);
                    }
                }
                alpha_rows.push(row);
            }
            eprintln!(
                "overflow-reduce-tap source={source:?} target={target:?} output=({x},{y}) raw_bgra={:?} source_origin=({},{}) source_colour_zero={colour_zero} source_alpha_rows={alpha_rows:?}",
                &reduced.0[at..at + 4],
                x * side,
                y * side
            );
        }
    }
}

impl Texture for TinySkiaTexture {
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

/// Cache storage of the software backend: one pixmap per live cache and
/// a pool of nested renderers.
pub(crate) struct TinySkiaCacheStore {
    default_font: Font,
    default_text_size: Pixels,
    /// Application publication namespace shared by sibling windows.
    /// Their content entries and frame clocks are deliberately private.
    publication: Arc<crate::publication::Domain>,
    /// Installed only for an actual top-level renderer, not the
    /// compositor's factory store.
    registration: OnceLock<crate::publication::StoreRegistration>,
    entries: Entries<TinySkiaTexture>,
    // Only private immutable copies; weak metadata cannot extend their lifetime.
    frozen: Mutex<Vec<(Id, Weak<Inner>)>>,
    pub(crate) pool: Pool<iced_tiny_skia::Renderer>,
    /// Resamples run so far, for
    /// [`TinySkiaCacheStore::resample_count`].
    resamples: AtomicU64,
    /// The hash last kept per slot, alive while the slot is: see
    /// `hash_area`.
    hashes: Mutex<HashMap<Id, KeptHash>>,
    /// Glass inputs that are windows of a grid: see `note_window`.
    windows: Mutex<HashMap<Id, Window>>,
    /// The gradient snapshots drawn, for the frame boundary.
    pub(crate) grids: crate::gradient::mix::Grids,
}

/// An area's kept hash, alive while its slot is.
type KeptHash = (Weak<Inner>, [u32; 4]);

/// Everything that decides the pixels of one resample, compared
/// exactly: a resample is reused only when it would come out the same.
#[derive(Debug, Clone, PartialEq)]
struct ResampleKey {
    epoch: u64,
    kernel: crate::resample::Kernel,
    origin: (i32, i32),
    size: Size<u32>,
    numbers: [f32; 38],
    clip: crate::clip::Planes,
    owned: Option<[f32; 4]>,
    edges: Rectangle,
    window: Option<[f32; 4]>,
    cut: Option<crate::geometry::Cut>,
    /// The `f64` map the read object is built from.
    to_device: crate::read::Map64,
}

impl ResampleKey {
    fn new(epoch: u64, resample: &Resample, origin: (i32, i32), size: Size<u32>) -> Self {
        let m = resample.to_local.to_array();
        let bounds = resample.edges;
        let (shape, radii) = resample
            .corners
            .map_or((Rectangle::default(), [0.0; 4]), |corners| {
                (corners.shape, corners.radii)
            });
        let (to_pane, pane, pane_radii) = resample
            .pane
            .map_or(([0.0; 9], Rectangle::default(), [0.0; 4]), |pane| {
                (pane.to_shape.to_array(), pane.shape, pane.radii)
            });
        Self {
            epoch,
            kernel: resample.kernel,
            origin,
            size,
            numbers: [
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                m[5],
                m[6],
                m[7],
                m[8],
                bounds.x,
                bounds.y,
                bounds.width,
                bounds.height,
                shape.x,
                shape.y,
                shape.width,
                shape.height,
                radii[0],
                radii[1],
                radii[2],
                radii[3],
                to_pane[0],
                to_pane[1],
                to_pane[2],
                to_pane[3],
                to_pane[4],
                to_pane[5],
                to_pane[6],
                to_pane[7],
                to_pane[8],
                pane.x,
                pane.y,
                pane.width,
                pane.height,
                pane_radii[0],
                pane_radii[1],
                pane_radii[2],
                pane_radii[3],
            ],
            clip: resample.clip.clone(),
            owned: resample.owned,
            edges: resample.edges,
            window: resample.window,
            cut: resample.cut.clone(),
            to_device: resample.to_device,
        }
    }
}

impl crate::node::GlassPlaces for TinySkiaCacheStore {
    fn placed_within(&self, id: Id) -> Option<PlacedTexture> {
        self.placed(id)
    }

    fn glass_read(&self, id: Id) -> Option<GlassRead> {
        TinySkiaCacheStore::glass_read(self, id)
    }
}

/// Restores a taken scratch buffer back into its cache entry if a record
/// closure or draw unwinds before committing.
struct ScratchGuard<'a> {
    entries: &'a Entries<TinySkiaTexture>,
    id: Id,
    size: Size<u32>,
    scratch: Option<(tiny_skia::Pixmap, Option<tiny_skia::Mask>)>,
    restore_on_drop: bool,
}

impl<'a> ScratchGuard<'a> {
    fn new(
        entries: &'a Entries<TinySkiaTexture>,
        id: Id,
        size: Size<u32>,
        scratch: Option<(tiny_skia::Pixmap, Option<tiny_skia::Mask>)>,
        restore_on_drop: bool,
    ) -> Self {
        let (pixmap, existing_mask) = scratch.unwrap_or_else(|| {
            let pixmap = tiny_skia::Pixmap::new(size.width, size.height)
                .expect("size fits the software texture limit");
            (pixmap, None)
        });
        let mask = existing_mask.unwrap_or_else(|| {
            tiny_skia::Mask::new(size.width, size.height)
                .expect("size fits the software texture limit")
        });
        Self {
            entries,
            id,
            size,
            scratch: Some((pixmap, Some(mask))),
            restore_on_drop,
        }
    }
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        if !self.restore_on_drop {
            return;
        }
        let Some(scratch) = self.scratch.take() else {
            return;
        };
        let mut entries = self.entries.lock();
        if let Some(Entry::Recorded(texture)) = entries.get_mut(&self.id)
            && texture.size == self.size
            && texture.scratch.is_none()
        {
            texture.scratch = Some(scratch);
        }
    }
}

impl TinySkiaCacheStore {
    pub(crate) fn new(default_font: Font, default_text_size: Pixels) -> Self {
        Self::in_domain(
            default_font,
            default_text_size,
            crate::publication::Domain::new(),
        )
    }

    fn in_domain(
        default_font: Font,
        default_text_size: Pixels,
        publication: Arc<crate::publication::Domain>,
    ) -> Self {
        Self {
            default_font,
            default_text_size,
            publication,
            registration: OnceLock::new(),
            entries: Entries::new(),
            frozen: Mutex::new(Vec::new()),
            pool: Pool::new(),
            resamples: AtomicU64::new(0),
            hashes: Mutex::new(HashMap::new()),
            windows: Mutex::new(HashMap::new()),
            grids: crate::gradient::mix::Grids::default(),
        }
    }

    /// Makes a top-level window's private content namespace while
    /// retaining the compositor-owned publication domain. Recordings in
    /// that window share the returned store.
    pub(crate) fn fork_window(&self) -> Self {
        Self::in_domain(
            self.default_font,
            self.default_text_size,
            Arc::clone(&self.publication),
        )
    }

    pub(crate) fn publication_domain(&self) -> &Arc<crate::publication::Domain> {
        &self.publication
    }

    pub(crate) fn ensure_publication_registration(&self) {
        let _ = self
            .registration
            .get_or_init(|| self.publication.register_store(self.entries.snapshots.id()));
    }

    /// Marks a frame boundary: drops the state of caches whose last
    /// handle died. Called once per `present`/`screenshot`.
    pub(crate) fn begin_frame(&self) {
        self.entries.trim();
        self.retire_frozen();
        // Snapshot tiles follow the same rule as textures.
        self.grids.frame_boundary();
        // Recordings holding glass invalidate when their source changes.
        crate::node::canonical_glass_frame_boundary(self.snapshots(), self);
        // An area's hash goes with its slot.
        self.hashes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (liveness, _)| liveness.strong_count() > 0);
        self.windows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, (liveness, _)| liveness.strong_count() > 0);
    }

    pub(crate) fn new_renderer(&self) -> iced_tiny_skia::Renderer {
        iced_tiny_skia::Renderer::new(self.default_font, self.default_text_size)
    }

    /// Records into the pixmap of `cache` (see
    /// [`TextureRenderer::record`](super::TextureRenderer::record)).
    /// `run` receives a nested renderer and the texture's viewport, draws
    /// with it and hands it back.
    pub(crate) fn record(
        &self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        run: impl FnOnce(iced_tiny_skia::Renderer, &Viewport) -> iced_tiny_skia::Renderer,
    ) -> Record {
        let size = clamp_size(size);
        let (generation, invalidated) = cache.take_generation();

        if !fits_cpu(size) {
            self.entries.mark_uncacheable(
                cache,
                size,
                format_args!(
                    "software texture limit ({CPU_MAX_DIMENSION} px per side, {} MiB)",
                    CPU_MAX_BYTES >> 20
                ),
            );
            return Record::Uncacheable;
        }

        let (scratch, took_existing) = {
            let mut entries = self.entries.lock();
            let existing = match entries.get(&cache.id()) {
                Some(Entry::Recorded(texture)) if texture.recorded_generation == generation => {
                    Some(texture.recorded())
                }
                _ => None,
            };
            if !needs_record(existing, size, scale_factor, invalidated) {
                return Record::Reused;
            }

            match entries.get_mut(&cache.id()) {
                Some(Entry::Recorded(texture)) if texture.size == size => {
                    let taken = texture.scratch.take();
                    let had = taken.is_some();
                    (taken, had)
                }
                _ => (None, false),
            }
        };

        let mut guard = ScratchGuard::new(&self.entries, cache.id(), size, scratch, took_existing);

        let viewport = Viewport::with_physical_size(size, scale_factor);
        let recording = self.entries.begin_record(cache.id());
        let mut renderer = run(self.pool.take(|| self.new_renderer()), &viewport);
        // Physical pixmap bounds limit writes. Damage must also contain
        // primitive support: an allocation edge is not an authored clip.
        let damage = crate::tape::raster_damage(&mut renderer, &viewport);
        {
            let (pixmap, mask) = guard
                .scratch
                .as_mut()
                .expect("scratch is held for the recording");
            let mask = mask.as_mut().expect("recording holds a clip mask");
            renderer.draw(
                &mut pixmap.as_mut(),
                mask,
                &viewport,
                &[damage],
                Color::TRANSPARENT,
            );
        }
        self.pool.return_renderer(renderer);
        guard.restore_on_drop = false;
        let (pixmap, mask) = guard.scratch.take().expect("scratch was kept");

        let mut entries = self.entries.lock();
        let entry = entries
            .entry(cache.id())
            .or_insert_with(|| Entry::Uncacheable {
                liveness: cache.liveness(),
            });

        match entry {
            Entry::Recorded(texture) => {
                texture.recorded_generation = generation;
                texture.resampled = None;
                texture.scratch = Some((pixmap, mask));
                texture.size = size;
                texture.scale_factor = scale_factor;
                texture.epoch = next_epoch();
                // `placement` is left as-is: the texture is updated
                // in place, so its last composited placement still
                // applies until the next composite moves it.
            }
            Entry::Uncacheable { .. } => {
                *entry = Entry::Recorded(TinySkiaTexture {
                    recorded_generation: generation,
                    resampled: None,
                    scratch: Some((pixmap, mask)),
                    size,
                    scale_factor,
                    liveness: cache.liveness(),
                    epoch: next_epoch(),
                    placement: UNPLACED,
                });
            }
        }
        drop(entries);
        recording.finish();
        cache.note_record();

        Record::Fresh
    }

    /// `source` halved `levels` times (`reduce::halve`) into `target` at
    /// texel `offset`, `target` made `size` texels at `scale_factor`,
    /// transparent, first if it is not that already. `false` if
    /// `source` has no texture.
    #[allow(clippy::cast_possible_wrap)] // texture sizes are at most 16 384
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
        self.reduce_clipped(
            source,
            target,
            levels,
            offset,
            size,
            scale_factor,
            gate,
            None,
        )
    }

    #[allow(clippy::cast_possible_wrap)] // texture sizes are at most 16 384
    fn copy_clipped_rows(
        src_data: &[u8],
        src_size: Size<u32>,
        dst_pixels: &mut [u8],
        dst_size: Size<u32>,
        offset: (i32, i32),
        clip: Option<[u32; 4]>,
    ) {
        let width = dst_size.width as usize;
        // Clipped to the target and optional destination clip on every side.
        let mut x0 = offset.0.max(0);
        let mut y0 = offset.1.max(0);
        let mut x1 = (offset.0 + src_size.width as i32).min(dst_size.width as i32);
        let mut y1 = (offset.1 + src_size.height as i32).min(dst_size.height as i32);
        if let Some([cx, cy, cw, ch]) = clip {
            x0 = x0.max(cx as i32);
            y0 = y0.max(cy as i32);
            x1 = x1.min(cx.saturating_add(cw) as i32);
            y1 = y1.min(cy.saturating_add(ch) as i32);
        }
        if x1 > x0 && y1 > y0 {
            for y in y0..y1 {
                let row = (y - offset.1) as usize;
                let from = (row * src_size.width as usize + (x0 - offset.0) as usize) * 4;
                let to = (y as usize * width + x0 as usize) * 4;
                let len = (x1 - x0) as usize * 4;
                dst_pixels[to..to + len].copy_from_slice(&src_data[from..from + len]);
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn reduce_clipped(
        &self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        gate: Option<&TextureCache>,
        clip: Option<[u32; 4]>,
    ) -> bool {
        let _ = gate; // decided before: see `hash_area`
        let size = clamp_size(size);
        if !fits_cpu(size) {
            log::warn!(
                "skipping software reduce: target size {}x{} exceeds software texture limit",
                size.width,
                size.height,
            );
            return false;
        }

        self.entries.touch(source.id());
        let mut entries = self.entries.lock();
        let reduced = if levels == 0 && source.id() != target.id() {
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return false;
            };
            if texture.scratch.is_none() {
                return false;
            }
            None
        } else {
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return false;
            };
            let Some((pixmap, _)) = &texture.scratch else {
                return false;
            };
            let reduced = crate::reduce::halve(pixmap.data(), texture.size, levels);
            if overflow_taps_trace_enabled() {
                trace_overflow_reduction(
                    source.id(),
                    target.id(),
                    levels,
                    offset,
                    size,
                    scale_factor,
                    pixmap,
                    (&reduced.0, reduced.1),
                );
            }
            Some(reduced)
        };
        let entry = entries
            .entry(target.id())
            .or_insert_with(|| Entry::Uncacheable {
                liveness: target.liveness(),
            });
        let fresh = !matches!(entry, Entry::Recorded(texture)
            if texture.size == size && texture.scratch.is_some());
        if fresh {
            let Some(pixmap) = tiny_skia::Pixmap::new(size.width, size.height) else {
                log::warn!(
                    "skipping software reduce: failed to allocate {}x{} buffer",
                    size.width,
                    size.height,
                );
                return false;
            };
            *entry = Entry::Recorded(TinySkiaTexture {
                recorded_generation: 0,
                resampled: None,
                scratch: Some((pixmap, None)),
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
            });
        }
        if let Some((data, reduced_size)) = reduced {
            let Entry::Recorded(texture) = entry else {
                return false;
            };
            if let Some((pixmap, _)) = texture.scratch.as_mut() {
                Self::copy_clipped_rows(&data, reduced_size, pixmap.data_mut(), size, offset, clip);
            }
            texture.resampled = None;
            texture.scale_factor = scale_factor;
            texture.recorded_generation = 0;
            texture.epoch = next_epoch();
        } else {
            // `levels == 0 && source.id() != target.id()`: move the target
            // pixmap out momentarily so we copy directly from `source` with
            // zero intermediate `Vec` clone.
            let Entry::Recorded(texture) = entry else {
                return false;
            };
            let Some(mut target_scratch) = texture.scratch.take() else {
                return false;
            };
            if let Some(Entry::Recorded(src_tex)) = entries.get(&source.id())
                && let Some((src_pixmap, _)) = &src_tex.scratch
            {
                if overflow_taps_trace_enabled() {
                    trace_overflow_reduction(
                        source.id(),
                        target.id(),
                        0,
                        offset,
                        size,
                        scale_factor,
                        src_pixmap,
                        (src_pixmap.data(), src_tex.size),
                    );
                }
                Self::copy_clipped_rows(
                    src_pixmap.data(),
                    src_tex.size,
                    target_scratch.0.data_mut(),
                    size,
                    offset,
                    clip,
                );
            }
            if let Some(Entry::Recorded(texture)) = entries.get_mut(&target.id()) {
                texture.scratch = Some(target_scratch);
                texture.resampled = None;
                texture.scale_factor = scale_factor;
                texture.recorded_generation = 0;
                texture.epoch = next_epoch();
            }
        }
        drop(entries);
        target.note_record();
        true
    }

    /// Standard mip reduction / level-0 copy for snapshots on tiny-skia.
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
        self.reduce_clipped(
            source,
            target,
            levels,
            offset,
            size,
            scale_factor,
            None,
            None,
        )
    }

    /// Standard mip reduction / level-0 copy for snapshots on tiny-skia with
    /// an optional destination clip rectangle (`[x, y, width, height]`).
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
        self.reduce_clipped(
            source,
            target,
            levels,
            offset,
            size,
            scale_factor,
            None,
            clip,
        )
    }

    /// See [`TextureRenderer::filter_texture`](super::TextureRenderer::filter_texture):
    /// the plan run on the source's pixmap (`effect::run_software`), written as `target`.
    pub(crate) fn filter(
        &self,
        source: &TextureCache,
        target: &TextureCache,
        job: &crate::effect::FilterJob,
    ) -> bool {
        let reader = self.reader_derived(source);
        let size = clamp_size(job.size());
        if size != job.size() || !fits_cpu(size) {
            return false;
        }
        self.entries.touch(source.id());
        let filtered = {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return false;
            };
            let Some((pixmap, _)) = &texture.scratch else {
                return false;
            };
            (
                pixmap.data().to_vec(),
                Size::new(pixmap.width(), pixmap.height()),
            )
        };
        // The filter itself runs without the lock held.
        let bytes = crate::effect::run_software(&filtered.0, filtered.1, job);
        let mut entries = self.entries.lock();
        let entry = entries
            .entry(target.id())
            .or_insert_with(|| Entry::Uncacheable {
                liveness: target.liveness(),
            });
        let fresh = !matches!(entry, Entry::Recorded(texture)
            if texture.size == size && texture.scratch.is_some());
        if fresh {
            let pixmap = tiny_skia::Pixmap::new(size.width, size.height)
                .expect("size fits the software texture limit");
            *entry = Entry::Recorded(TinySkiaTexture {
                recorded_generation: 0,
                resampled: None,
                scratch: Some((pixmap, None)),
                size,
                scale_factor: job.scale(),
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
            });
        }
        let Entry::Recorded(texture) = entry else {
            return false;
        };
        if let Some((pixmap, _)) = texture.scratch.as_mut() {
            pixmap.data_mut().copy_from_slice(&bytes);
        }
        texture.resampled = None;
        texture.scale_factor = job.scale();
        texture.recorded_generation = 0;
        texture.epoch = next_epoch();
        drop(entries);
        self.entries.set_reader(target.id(), reader);
        target.note_record();
        true
    }

    /// See [`TextureRenderer::hash_area`](super::TextureRenderer::hash_area):
    /// decided now, kept in `hashes`.
    pub(crate) fn hash_area(&self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
        let hash = {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                return Some(true);
            };
            let (pixmap, _) = texture.scratch.as_ref()?;
            crate::hash::hash(pixmap.data())
        };
        let previous = self
            .hashes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(slot.id(), (slot.liveness(), hash))
            .map(|(_, hash)| hash);
        let changed = previous != Some(hash);
        if changed {
            crate::diagnostics::count(&crate::diagnostics::gpu().area_changes);
        }
        Some(changed)
    }

    /// See [`TextureRenderer::compare_textures`](super::TextureRenderer::compare_textures):
    /// decided now, byte for byte over the premultiplied pixmaps (all a texture
    /// holds), with their sizes and scales; a texture missing or mid-record
    /// differs.
    pub(crate) fn compare(&self, a: &TextureCache, b: &TextureCache) -> bool {
        let entries = self.entries.lock();
        let (Some(Entry::Recorded(a)), Some(Entry::Recorded(b))) =
            (entries.get(&a.id()), entries.get(&b.id()))
        else {
            return true;
        };
        let (Some((x, _)), Some((y, _))) = (a.scratch.as_ref(), b.scratch.as_ref()) else {
            return true;
        };
        a.size != b.size
            || a.scale_factor.to_bits() != b.scale_factor.to_bits()
            || x.width() != y.width()
            || x.height() != y.height()
            || x.data() != y.data()
    }

    /// The texture of `id` resampled by `resample` into the device
    /// rectangle at `origin`, `size` pixels large, as a handle drawn one
    /// texel per device pixel; `None` if it was never recorded or a
    /// record is in progress.
    ///
    /// The pass is kept until anything that decides its pixels changes
    /// — the recording, the map, the raster, the kernel, the corners —
    /// so a composite at rest costs it once and one moving costs it
    /// once per frame, over the pixels it covers.
    pub(crate) fn handle_resampled(
        &self,
        id: Id,
        resample: &Resample,
        origin: (i32, i32),
        size: Size<u32>,
    ) -> Option<image::Handle> {
        self.entries.touch(id);
        let mut entries = self.entries.lock();
        let Some(Entry::Recorded(texture)) = entries.get_mut(&id) else {
            return None;
        };

        let key = ResampleKey::new(texture.epoch, resample, origin, size);
        if let Some((cached, handle)) = &texture.resampled
            && *cached == key
        {
            return Some(handle.clone());
        }

        let (pixmap, _) = texture.scratch.as_ref()?;
        let texels = Texels {
            bytes: pixmap.data(),
            size: texture.size,
        };
        let rgba = resample.run(texels, origin, size);
        let _ = self.resamples.fetch_add(1, Ordering::Relaxed);

        let handle = image::Handle::from_rgba(size.width, size.height, rgba);
        texture.resampled = Some((key, handle.clone()));

        Some(handle)
    }

    /// Rasterises a prepared 3D rendering context over the recorded
    /// textures of `planes`; see `context::rasterise`.
    pub(crate) fn rasterise_context(
        &self,
        prepared: &crate::context::Prepared,
        planes: &[crate::ContextPlane],
    ) -> Vec<u8> {
        self.with_context_textures(planes, |textures| {
            crate::context::rasterise(prepared, planes, textures)
        })
    }

    /// Borrows the exact recorded texels of every context plane for one
    /// complete software evaluation. The entries lock stays held only
    /// for `run`; callers must not record or mutate a cache there.
    pub(crate) fn with_context_textures<T>(
        &self,
        planes: &[crate::ContextPlane],
        run: impl FnOnce(&[Option<Texels<'_>>]) -> T,
    ) -> T {
        let caches: Vec<_> = planes.iter().map(|plane| plane.cache.clone()).collect();
        self.with_textures(&caches, run)
    }

    pub(crate) fn texture_size(&self, id: Id) -> Option<Size<u32>> {
        let entries = self.entries.lock();
        match entries.get(&id) {
            Some(Entry::Recorded(texture)) => Some(texture.size),
            _ => None,
        }
    }

    pub(crate) fn with_textures<T>(
        &self,
        caches: &[TextureCache],
        run: impl FnOnce(&[Option<Texels<'_>>]) -> T,
    ) -> T {
        for cache in caches {
            self.entries.touch(cache.id());
        }
        let entries = self.entries.lock();
        let textures: Vec<Option<Texels<'_>>> = caches
            .iter()
            .map(|cache| match entries.get(&cache.id()) {
                Some(Entry::Recorded(texture)) => {
                    let (pixmap, _) = texture.scratch.as_ref()?;
                    Some(Texels {
                        bytes: pixmap.data(),
                        size: texture.size,
                    })
                }
                _ => None,
            })
            .collect();
        run(&textures)
    }

    /// Freezes one recorded pixmap for a deferred semantic segment.
    /// The returned cache owns an exact premultiplied-BGRA byte copy;
    /// later recording through the public cache handle can neither
    /// mutate nor evict the earlier segment's P sample.
    pub(crate) fn freeze_texture(&self, source: &TextureCache) -> Option<TextureCache> {
        self.entries.touch(source.id());
        let (bytes, size, scale_factor) = {
            let entries = self.entries.lock();
            let Entry::Recorded(texture) = entries.get(&source.id())? else {
                return None;
            };
            let (pixmap, _) = texture.scratch.as_ref()?;
            (
                pixmap.data().to_vec(),
                Size::new(pixmap.width(), pixmap.height()),
                texture.scale_factor,
            )
        };
        let target = TextureCache::new();
        let mut pixmap = tiny_skia::Pixmap::new(size.width, size.height)?;
        pixmap.data_mut().copy_from_slice(&bytes);
        let mut entries = self.entries.lock();
        let _ = entries.insert(
            target.id(),
            Entry::Recorded(TinySkiaTexture {
                recorded_generation: 0,
                resampled: None,
                scratch: Some((pixmap, None)),
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
            }),
        );
        drop(entries);
        target.note_record();
        self.frozen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((target.id(), target.liveness()));
        if soft_entries_trace_enabled() {
            eprintln!(
                "soft-entries freeze store={:p} frame={} source={:?} target={:?} size={size:?} scale={scale_factor:?} reason=deferred-semantic-source",
                std::ptr::from_ref(&self.entries),
                self.frame(),
                source.id(),
                target.id(),
            );
        }
        Some(target)
    }

    /// Retires private copies after deferred payload owners are released.
    /// This is not a frame boundary: no epoch, idle age or publication changes.
    pub(crate) fn retire_frozen(&self) {
        let mut dead = std::collections::HashSet::new();
        self.frozen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(id, owner)| {
                if owner.strong_count() == 0 {
                    dead.insert(*id);
                    false
                } else {
                    true
                }
            });
        if dead.is_empty() {
            return;
        }
        // Same lock order as Entries::trim. A zero strong count cannot
        // be resurrected, and these IDs are never reused.
        let mut nesting = self.entries.nesting();
        let mut entries = self.entries.lock();
        for id in &dead {
            entries.remove(id);
            nesting.children.remove(id);
            nesting.placed_in.remove(id);
        }
        drop((nesting, entries));
        let mut reader = self.entries.reader();
        for id in &dead {
            reader.versions.remove(id);
            reader.sampling.remove(id);
        }
        drop(reader);
        let mut used = self
            .entries
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for id in &dead {
            used.remove(id);
        }
        drop(used);
        let mut evictable = self
            .entries
            .evictable
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for id in &dead {
            evictable.remove(id);
        }
        drop(evictable);
        let mut flattened = self.entries.flattened();
        for id in &dead {
            flattened.read.remove(id);
        }
        flattened
            .surfaces
            .retain(|key, surface| !dead.contains(key) && !dead.contains(surface));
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
        let (size, _) = self.recorded_of(cache.id())?;
        let held = self.freeze_texture(cache)?;
        let sampling = crate::snapshot::Sampling::filtered(size, vec![(held, (0, 0), size)])?;
        self.entries
            .keep_reader_sampling(cache.id(), sampling.clone());
        Some(sampling)
    }

    /// The recorded texel scale of a named glass source. Frost radius
    /// resolves in this lattice, not in the destination renderer's
    /// possibly different scale.
    pub(crate) fn glass_source_scale(&self, id: Id) -> Option<f32> {
        self.entries.source(id).map(|source| source.scale)
    }

    /// Stores one coherent premultiplied RGBA reader picture without a
    /// straight-alpha round trip in the texture used by the software
    /// context evaluator. The iced handle is only its presentation
    /// mirror; exact sampling reads the pixmap bytes below.
    pub(crate) fn store_glass_picture(
        &self,
        target: &TextureCache,
        picture: &crate::glass_graph::soft::Picture,
        scale_factor: f32,
    ) -> bool {
        let width = u32::try_from(picture.region.x1 - picture.region.x0).ok();
        let height = u32::try_from(picture.region.y1 - picture.region.y0).ok();
        let Some(size) = width
            .zip(height)
            .map(|(width, height)| Size::new(width, height))
        else {
            return false;
        };
        if size.width == 0 || size.height == 0 || !fits_cpu(size) {
            return false;
        }
        let mut bgra = picture.rgba.clone();
        for texel in bgra.as_chunks_mut::<4>().0 {
            texel.swap(0, 2);
        }
        let Some(mut pixmap) = tiny_skia::Pixmap::new(size.width, size.height) else {
            return false;
        };
        if pixmap.data().len() != bgra.len() {
            return false;
        }
        pixmap.data_mut().copy_from_slice(&bgra);
        let mut entries = self.entries.lock();
        let entry = entries
            .entry(target.id())
            .or_insert_with(|| Entry::Uncacheable {
                liveness: target.liveness(),
            });
        *entry = Entry::Recorded(TinySkiaTexture {
            recorded_generation: 0,
            resampled: None,
            scratch: Some((pixmap, None)),
            size,
            scale_factor,
            liveness: target.liveness(),
            epoch: next_epoch(),
            placement: UNPLACED,
        });
        drop(entries);
        target.note_record();
        true
    }

    /// Resamples run so far. Diagnostics only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn resample_count(&self) -> u64 {
        self.resamples.load(Ordering::Relaxed)
    }

    /// The image of `id`, if recorded. Only the store's own tests ask:
    /// a composite draws a resample of the pixmap instead.
    #[cfg(test)]
    pub(crate) fn handle(&self, id: Id) -> Option<image::Handle> {
        match self.entries.lock().get(&id)? {
            Entry::Recorded(texture) => texture.handle(),
            Entry::Uncacheable { .. } => None,
        }
    }

    /// Whether `id`'s recorded texture owns a clip mask allocation.
    #[cfg(test)]
    pub(crate) fn has_mask(&self, id: Id) -> Option<bool> {
        match self.entries.lock().get(&id)? {
            Entry::Recorded(texture) => Some(
                texture
                    .scratch
                    .as_ref()
                    .is_some_and(|(_, mask)| mask.is_some()),
            ),
            Entry::Uncacheable { .. } => None,
        }
    }

    /// Epoch, screen placement and size of the texture of `id`.
    ///
    /// Exists for the store's own tests; production code (`frosted`)
    /// reaches `entries.source` directly and has no need of this
    /// wrapper.
    #[cfg(test)]
    pub(crate) fn source(&self, id: Id) -> Option<Source> {
        self.entries.source(id)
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

    /// See [`TextureRenderer::note_window`](super::TextureRenderer::note_window).
    pub(crate) fn note_window(&self, cache: &TextureCache, window: Option<[f32; 4]>) {
        let mut windows = self.windows.lock().unwrap_or_else(PoisonError::into_inner);
        windows.retain(|_, (liveness, _)| liveness.strong_count() > 0);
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

    /// Area hashes kept. Diagnostics only.
    #[cfg(test)]
    pub(crate) fn hash_count(&self) -> usize {
        self.hashes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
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

    /// The store's source snapshots (D22).
    pub(crate) fn snapshots(&self) -> &crate::SnapshotStore {
        &self.entries.snapshots
    }

    /// The stored texels of `id`, premultiplied RGBA:
    /// `testing::texture_bytes`.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn texture_bytes(&self, id: Id) -> Option<(Size<u32>, Vec<u8>)> {
        self.transfer_bytes(id)
            .map(|(size, _, bytes)| (size, bytes))
    }

    /// Canonical bytes and scale captured under one entries lock.
    pub(crate) fn transfer_bytes(&self, id: Id) -> Option<(Size<u32>, f32, Vec<u8>)> {
        let entries = self.entries.lock();
        let Some(Entry::Recorded(texture)) = entries.get(&id) else {
            return None;
        };
        let (pixmap, _) = texture.scratch.as_ref()?;
        let mut bytes = pixmap.data().to_vec();
        for texel in bytes.chunks_mut(4) {
            texel.swap(0, 2);
        }
        Some((
            Size::new(pixmap.width(), pixmap.height()),
            texture.scale_factor,
            bytes,
        ))
    }

    /// Imports canonical premultiplied encoded-RGBA bytes without a
    /// backend round trip. The scratch pixmap remains BGRA, as required
    /// by tiny-skia; the iced handle is its straight-alpha mirror.
    pub(crate) fn import_transfer_image(
        &self,
        image: &crate::TransferImage,
    ) -> Option<TextureCache> {
        if image.size.width == 0
            || image.size.height == 0
            || !image.scale.is_finite()
            || image.scale <= 0.0
            || !fits_cpu(image.size)
            || image.bytes.len() != image.size.width as usize * image.size.height as usize * 4
        {
            return None;
        }
        let target = TextureCache::new();
        let mut pixmap = tiny_skia::Pixmap::new(image.size.width, image.size.height)?;
        let bytes = image.bytes_for(crate::TransferEncoding::EncodedSrgbPremultipliedRgba8);
        pixmap.data_mut().copy_from_slice(&bytes);
        for texel in pixmap.data_mut().as_chunks_mut::<4>().0 {
            texel.swap(0, 2);
        }
        let old = self.entries.lock().insert(
            target.id(),
            Entry::Recorded(TinySkiaTexture {
                recorded_generation: 0,
                resampled: None,
                scratch: Some((pixmap, None)),
                size: image.size,
                scale_factor: image.scale,
                liveness: target.liveness(),
                epoch: next_epoch(),
                placement: UNPLACED,
            }),
        );
        debug_assert!(old.is_none());
        target.note_record();
        Some(target)
    }

    /// Whether the store holds a texture of `id`. Diagnostics only.
    pub(crate) fn holds(&self, id: Id) -> bool {
        self.entries.lock().contains_key(&id)
    }

    /// Textures the store is holding. Diagnostics only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn texture_count(&self) -> usize {
        self.trace_entries("texture-count");
        self.entries.lock().len()
    }

    /// Opt-in allocation ownership receipt; never upgrades or retires an owner.
    pub(crate) fn trace_entries(&self, stage: &str) {
        if !soft_entries_trace_enabled() {
            return;
        }
        let entries = self.entries.lock();
        let mut live = 0_usize;
        let mut dead = 0_usize;
        let mut in_flight = 0_usize;
        let mut live_pixmap_bytes = 0_usize;
        let mut dead_pixmap_bytes = 0_usize;
        let mut rows = Vec::with_capacity(entries.len());
        for (id, entry) in entries.iter() {
            match entry {
                Entry::Recorded(texture) => {
                    let owners = texture.liveness.strong_count();
                    let bytes = texture
                        .scratch
                        .as_ref()
                        .map_or(0, |(pixmap, _)| pixmap.data().len());
                    if owners == 0 {
                        dead += 1;
                        dead_pixmap_bytes += bytes;
                    } else {
                        live += 1;
                        live_pixmap_bytes += bytes;
                    }
                    in_flight += usize::from(texture.scratch.is_none());
                    rows.push(format!(
                        "id={id:?} owners={owners} size={:?} scale={:?} epoch={} scratch={} pixmap_bytes={bytes}",
                        texture.size,
                        texture.scale_factor,
                        texture.epoch,
                        texture.scratch.is_some()
                    ));
                }
                Entry::Uncacheable { liveness } => rows.push(format!(
                    "id={id:?} uncacheable owners={}",
                    liveness.strong_count()
                )),
            }
        }
        drop(entries);
        rows.sort_unstable();
        eprintln!(
            "soft-entries inventory store={:p} frame={} stage={stage} entries={} recorded_live={live} recorded_dead={dead} scratch_absent={in_flight} live_pixmap_bytes={live_pixmap_bytes} dead_pixmap_bytes={dead_pixmap_bytes}",
            std::ptr::from_ref(&self.entries),
            self.frame(),
            rows.len()
        );
        for row in rows {
            eprintln!("soft-entries entry stage={stage} {row}");
        }
    }
}

/// Converts an `iced_tiny_skia` pixmap into the straight-alpha RGBA that
/// `image::Handle::from_rgba` expects.
///
/// `iced_tiny_skia` renders with red and blue swapped (`into_color`
/// feeds `b, g, r` to `tiny_skia` so its buffers match softbuffer's `0RGB`
/// layout), so the pixmap bytes are premultiplied **BGRA**; iced
/// premultiplies again when it uploads a handle, hence the demultiply
/// here. Fully transparent and fully opaque pixels (the overwhelming
/// majority of UI pixels) take the fast paths; the round trip quantizes
/// low-alpha pixels slightly, which is inherent to the straight-alpha
/// handle API.
pub(crate) fn pixmap_to_rgba(premultiplied_bgra: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; premultiplied_bgra.len()];
    let (out_chunks, out_rem) = out.as_chunks_mut::<4>();
    debug_assert_eq!(out_rem, [0_u8; 0]);

    for (src, dst) in premultiplied_bgra.as_chunks::<4>().0.iter().zip(out_chunks) {
        let (b, g, r, a) = (src[0], src[1], src[2], src[3]);

        match a {
            0 => {}
            255 => dst.copy_from_slice(&[r, g, b, 255]),
            _ => {
                let alpha = u32::from(a);
                let demultiply = |c: u8| ((u32::from(c) * 255 + alpha / 2) / alpha).min(255) as u8;
                dst.copy_from_slice(&[demultiply(r), demultiply(g), demultiply(b), a]);
            }
        }
    }

    out
}

#[cfg(test)]
mod store_tests {
    use super::*;
    use iced_core::Renderer as _;
    use iced_core::Transformation;

    /// The square `Source::placement` maps onto the texture.
    const UNIT: Rectangle = Rectangle {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
    };

    const SIZE: Size<u32> = Size {
        width: 4,
        height: 4,
    };

    fn store() -> TinySkiaCacheStore {
        TinySkiaCacheStore::new(Font::DEFAULT, Pixels(16.0))
    }

    #[test]
    fn deferred_copies_retire_without_aging_owned_snapshots() {
        use crate::glass_graph::{Tile, soft::Picture};
        let store = store();
        let source = TextureCache::new();
        let before = Picture {
            region: Tile::new(0, 0, 2, 1),
            rgba: vec![17, 31, 43, 255, 101, 83, 67, 255],
        };
        assert!(store.store_glass_picture(&source, &before, 1.0));
        let held = store.freeze_texture(&source).unwrap();
        let orphan = store.freeze_texture(&source).unwrap();
        let orphan_id = orphan.id();
        let source_epoch = store.source(source.id()).unwrap().epoch;
        let held_epoch = store.source(held.id()).unwrap().epoch;
        let frame = store.frame();
        drop(orphan);
        assert!(store.holds(orphan_id));
        store.retire_frozen();
        assert!(!store.holds(orphan_id));
        assert_eq!(store.frame(), frame);
        assert_eq!(store.source(source.id()).unwrap().epoch, source_epoch);
        assert_eq!(store.source(held.id()).unwrap().epoch, held_epoch);
        assert_eq!(store.texture_bytes(held.id()).unwrap().1, before.rgba);
        let after = Picture {
            region: before.region,
            rgba: vec![0, 255, 0, 255, 0, 0, 255, 255],
        };
        assert!(store.store_glass_picture(&source, &after, 1.0));
        store.begin_frame();
        store.retire_frozen();
        assert_eq!(store.texture_bytes(source.id()).unwrap().1, after.rgba);
        assert_eq!(store.texture_bytes(held.id()).unwrap().1, before.rgba);
        let held_id = held.id();
        let frame = store.frame();
        drop(held);
        store.retire_frozen();
        assert!(!store.holds(held_id));
        assert_eq!(store.frame(), frame);
        assert!(store.holds(source.id()));
    }

    #[test]
    fn reader_provenance_is_direct_per_store_and_per_recorded_version() {
        let store = store();
        let other = self::store();
        let reader = TextureCache::new();
        let ancestor = TextureCache::new();
        assert_eq!(
            store.record(&ancestor, SIZE, 1.0, |r, viewport| {
                assert_eq!(
                    store.record(&reader, SIZE, 1.0, |r, viewport| {
                        store.mark_reader();
                        empty(r, viewport)
                    }),
                    Record::Fresh
                );
                // Compositing an existing direct reader consumes its pending
                // projection and must not mark the ordinary parent's output.
                store.note_composited(reader.id(), UNIT, Transformation::IDENTITY);
                empty(r, viewport)
            }),
            Record::Fresh
        );
        assert!(store.reader_derived(&reader));
        assert!(!store.reader_derived(&ancestor));
        assert_eq!(other.record(&reader, SIZE, 1.0, empty), Record::Fresh);
        assert!(!other.reader_derived(&reader));
        assert!(store.reader_derived(&reader));
        reader.invalidate();
        assert_eq!(store.record(&reader, SIZE, 1.0, empty), Record::Fresh);
        assert!(
            !store.reader_derived(&reader),
            "rerecord clears direct provenance"
        );
    }

    #[test]
    fn reader_native_owner_survives_mutation_and_retires_with_its_version() {
        let store = store();
        let reader = TextureCache::new();
        let paint = |colour, marked| {
            reader.invalidate();
            assert_eq!(
                store.record(&reader, SIZE, 1.0, |mut r, viewport| {
                    r.reset(Rectangle::with_size(viewport.logical_size()));
                    if marked {
                        store.mark_reader();
                    }
                    r.fill_quad(
                        iced_core::renderer::Quad {
                            bounds: Rectangle::with_size(viewport.logical_size()),
                            ..Default::default()
                        },
                        colour,
                    );
                    r
                }),
                Record::Fresh
            );
        };
        paint(iced_core::Color::from_rgb(1.0, 0.0, 0.0), true);
        let old = store.reader_sampling(&reader).unwrap();
        assert_eq!(Some(old.clone()), store.reader_sampling(&reader));
        let held = old.pixels.level0[0].id();
        let bytes = store.texture_bytes(held).unwrap().1;
        assert_eq!(bytes, [255, 0, 0, 255].repeat(16));
        paint(iced_core::Color::from_rgb(0.0, 0.0, 1.0), false);
        store.begin_frame();
        assert!(!store.reader_derived(&reader));
        assert_eq!(store.texture_bytes(held).unwrap().1, bytes);
        assert_eq!(
            store.texture_bytes(reader.id()).unwrap().1,
            [0, 0, 255, 255].repeat(16)
        );
        drop(old);
        store.begin_frame();
        assert!(
            !store.holds(held),
            "frozen source has no self-retaining cache handle"
        );
    }

    /// Review M3/M4, finding 9: the flattened-source mapping of a layer that
    /// is gone is dropped with its texture.
    #[test]
    fn a_dead_layers_flattened_source_is_pruned() {
        let store = store();
        for _ in 0..50 {
            let (own, surface) = (TextureCache::new(), TextureCache::new());
            let _ = store.note_flattened(own.id(), Some(surface.id()));
        }
        store.begin_frame();
        assert_eq!(store.entries.flattened().surfaces.len(), 0);
    }

    /// A record that draws nothing.
    fn empty(
        mut renderer: iced_tiny_skia::Renderer,
        viewport: &iced_graphics::Viewport,
    ) -> iced_tiny_skia::Renderer {
        renderer.reset(Rectangle::with_size(viewport.logical_size()));
        renderer
    }

    /// Records `outer` at 100x100 with each of `inner` composited into it at
    /// `at`, in the outer texture's own coordinates.
    fn record_with_nested(
        store: &TinySkiaCacheStore,
        outer: &TextureCache,
        inner: &[TextureCache],
        at: Rectangle,
    ) {
        let size = Size::new(100, 100);
        for cache in inner {
            assert_eq!(store.record(cache, SIZE, 1.0, empty), Record::Fresh);
        }
        let record = store.record(outer, size, 1.0, |renderer, viewport| {
            for cache in inner {
                store.note_composited(cache.id(), at, Transformation::IDENTITY);
            }
            empty(renderer, viewport)
        });
        assert_eq!(record, Record::Fresh);
    }

    /// Where the texture of `cache` was placed on screen, as the
    /// rectangle that bounds it.
    fn screen_bounds(store: &TinySkiaCacheStore, cache: &TextureCache) -> Rectangle {
        store
            .source(cache.id())
            .expect("recorded")
            .placement
            .bounds_of(UNIT)
    }

    #[test]
    fn a_texture_stretched_into_its_bounds_stretches_what_it_holds() {
        let store = store();
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        record_with_nested(
            &store,
            &outer,
            std::slice::from_ref(&inner),
            Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0)),
        );

        // The 100x100 recording drawn into 200x100 at (50, 0).
        let bounds = Rectangle::new(iced_core::Point::new(50.0, 0.0), Size::new(200.0, 100.0));
        store.note_composited(outer.id(), bounds, Transformation::IDENTITY);
        assert_eq!(
            screen_bounds(&store, &inner),
            Rectangle::new(iced_core::Point::new(70.0, 10.0), Size::new(40.0, 20.0))
        );
    }

    #[test]
    fn a_nonuniform_transformation_scales_each_axis_on_its_own() {
        let store = store();
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let at = Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0));
        record_with_nested(&store, &outer, std::slice::from_ref(&inner), at);

        // x by 2, y by 1: a projection for a 100x200 target, then the
        // inverse of one for 200x200.
        let stretch = Transformation::orthographic(200, 200).inverse()
            * Transformation::orthographic(100, 200);
        let bounds = Rectangle::with_size(Size::new(100.0, 100.0));
        assert_eq!(
            bounds * stretch,
            Rectangle::with_size(Size::new(200.0, 100.0))
        );

        store.note_composited(outer.id(), bounds, stretch);
        assert_eq!(
            screen_bounds(&store, &inner),
            Rectangle::new(iced_core::Point::new(20.0, 10.0), Size::new(40.0, 20.0))
        );
    }

    #[test]
    fn every_nested_texture_is_placed_however_many_there_are() {
        let store = store();
        let outer = TextureCache::new();
        let inner: Vec<TextureCache> = (0..1100).map(|_| TextureCache::new()).collect();
        let at = Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0));
        record_with_nested(&store, &outer, &inner, at);

        store.note_composited(
            outer.id(),
            Rectangle::with_size(Size::new(100.0, 100.0)),
            Transformation::translate(100.0, 0.0),
        );
        for cache in [&inner[0], &inner[1099]] {
            assert_eq!(
                screen_bounds(&store, cache),
                at + iced_core::Vector::new(100.0, 0.0)
            );
        }
    }

    #[test]
    fn a_stale_relation_leading_back_does_not_loop() {
        let store = store();
        let (a, b) = (TextureCache::new(), TextureCache::new());
        let at = Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0));
        // `b` inside `a`, then `a` inside a newer record of `b`.
        record_with_nested(&store, &a, std::slice::from_ref(&b), at);
        b.invalidate();
        let record = store.record(&b, Size::new(100, 100), 1.0, |renderer, viewport| {
            store.note_composited(a.id(), at, Transformation::IDENTITY);
            empty(renderer, viewport)
        });
        assert_eq!(record, Record::Fresh);

        store.note_composited(
            a.id(),
            Rectangle::with_size(Size::new(100.0, 100.0)),
            Transformation::translate(5.0, 0.0),
        );
        assert_eq!(
            screen_bounds(&store, &b),
            at + iced_core::Vector::new(5.0, 0.0)
        );
    }

    #[test]
    fn entries_are_dropped_after_the_last_handle_dies() {
        let store = store();
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.entries.len(), 1);

        store.begin_frame();
        assert_eq!(store.entries.len(), 1, "a live handle keeps its entry");

        drop(cache);
        store.begin_frame();
        assert_eq!(store.entries.len(), 0);
    }

    #[test]
    fn nested_renderers_are_pooled_per_nesting_depth() {
        let store = store();
        let (a, b, inner) = (
            TextureCache::new(),
            TextureCache::new(),
            TextureCache::new(),
        );

        assert_eq!(store.record(&a, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.record(&b, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.pool.len(), 1, "sequential records share one renderer");

        let outer = store.record(&a, SIZE, 2.0, |renderer, viewport| {
            assert_eq!(store.record(&inner, SIZE, 1.0, empty), Record::Fresh);
            empty(renderer, viewport)
        });
        assert_eq!(outer, Record::Fresh);
        assert_eq!(store.pool.len(), 2, "one more renderer per nesting level");
    }

    #[test]
    fn an_uncacheable_cache_has_no_handle_and_recovers() {
        let store = store();
        let cache = TextureCache::new();

        let oversize = Size::new(CPU_MAX_DIMENSION + 1, 1);
        assert_eq!(
            store.record(&cache, oversize, 1.0, empty),
            Record::Uncacheable
        );
        assert!(store.handle(cache.id()).is_none());
        assert_eq!(cache.record_count(), 0);
        assert!(!cache.is_invalidated(), "the flag is consumed either way");

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert!(store.handle(cache.id()).is_some());
    }

    #[test]
    fn a_valid_texture_is_reused_until_invalidated_or_resized() {
        let store = store();
        let cache = TextureCache::new();

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Reused);
        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(
            store.record(&cache, Size::new(5, 4), 1.0, empty),
            Record::Fresh
        );
        assert_eq!(
            store.record(&cache, Size::new(5, 4), 2.0, empty),
            Record::Fresh
        );
        assert_eq!(cache.record_count(), 4);
    }

    #[test]
    fn pixmap_bytes_are_swizzled_and_demultiplied() {
        // Premultiplied BGRA: 50 %-alpha pure red, transparent, opaque (r=30,g=20,b=10).
        let out = pixmap_to_rgba(&[0, 0, 128, 128, 0, 0, 0, 0, 10, 20, 30, 255]);
        assert_eq!(&out[..4], &[255, 0, 0, 128]);
        assert_eq!(&out[4..8], &[0, 0, 0, 0]);
        assert_eq!(&out[8..], &[30, 20, 10, 255]);
    }

    #[test]
    fn every_valid_premultiplied_byte_reseeds_exactly() {
        for alpha in 0..=255_u8 {
            for channel in 0..=alpha {
                let straight = pixmap_to_rgba(&[channel, 0, 0, alpha]);
                // iced's raster loader swaps RGBA to BGRA, then calls this
                // exact tiny-skia premultiply operation.
                let loaded = tiny_skia::ColorU8::from_rgba(straight[2], 0, 0, alpha)
                    .premultiply()
                    .red();
                assert_eq!(loaded, channel, "alpha={alpha}, channel={channel}");
            }
        }
    }

    #[test]
    fn the_store_counts_rasterisations_of_its_own() {
        let store = store();
        let cache = TextureCache::new();

        assert!(store.source(cache.id()).is_none(), "never recorded");

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let first = store.source(cache.id()).expect("recorded");
        assert_eq!(first.size, SIZE);
        assert_eq!(first.scale, 1.0);

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Reused);
        let second = store.source(cache.id()).expect("recorded");
        assert_eq!(second, first, "a reuse is not a new epoch");

        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let third = store.source(cache.id()).expect("recorded");
        assert_ne!(third, second, "a re-record is a new epoch");
    }

    #[test]
    fn a_composite_records_where_the_texture_landed_on_screen() {
        let store = store();
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);

        let bounds = screen_bounds(&store, &cache);
        // The unplaced map has no point in front of the eye: no bounds
        // that anything could be drawn over or found under.
        assert!(
            !crate::geometry::is_finite(bounds),
            "a texture that was never composited claims no place on screen"
        );

        let placed = Rectangle {
            x: 10.0,
            y: 20.0,
            width: 4.0,
            height: 4.0,
        };
        store.note_composited(cache.id(), placed, Transformation::IDENTITY);
        let bounds = screen_bounds(&store, &cache);
        assert_eq!(bounds, placed);

        // A re-record must not lose the placement: the texture is replaced,
        // but where it sits on screen has not moved. This is the branch a
        // blurred derivative depends on — losing it here would leave a pane
        // of glass sampling nothing.
        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let bounds = screen_bounds(&store, &cache);
        assert_eq!(bounds, placed, "an invalidation keeps the placement");

        // A resize reaches the same entry down a different path.
        assert_eq!(
            store.record(&cache, Size::new(5, 4), 1.0, empty),
            Record::Fresh
        );
        let bounds = screen_bounds(&store, &cache);
        assert_eq!(bounds, placed, "so does a resize");

        // An unknown or uncacheable id is a no-op, not a panic.
        store.note_composited(TextureCache::new().id(), placed, Transformation::IDENTITY);
    }

    #[test]
    fn a_cache_recovering_from_uncacheable_starts_with_no_placement() {
        let store = store();
        let cache = TextureCache::new();

        let oversize = Size::new(CPU_MAX_DIMENSION + 1, 1);
        assert_eq!(
            store.record(&cache, oversize, 1.0, empty),
            Record::Uncacheable
        );
        assert!(store.source(cache.id()).is_none(), "nothing to place");

        // The stale texture was dropped, so the new one has never been
        // composited — unlike a re-record, there is no placement to carry.
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let bounds = screen_bounds(&store, &cache);
        assert!(!crate::geometry::is_finite(bounds), "{bounds:?}");
    }

    /// A record that fills the whole texture with opaque red.
    fn red(
        mut renderer: iced_tiny_skia::Renderer,
        viewport: &iced_graphics::Viewport,
    ) -> iced_tiny_skia::Renderer {
        let bounds = Rectangle::with_size(viewport.logical_size());
        renderer.reset(bounds);
        renderer.fill_quad(
            iced_core::renderer::Quad {
                bounds,
                border: iced_core::Border::default(),
                shadow: iced_core::Shadow::default(),
                snap: false,
            },
            iced_core::Background::Color(iced_core::Color::from_rgb(1.0, 0.0, 0.0)),
        );
        renderer
    }

    const GLASS: Rectangle = Rectangle {
        x: 0.0,
        y: 0.0,
        width: 4.0,
        height: 4.0,
    };

    /// A source recorded and composited over `GLASS`.
    fn recorded_source(store: &TinySkiaCacheStore) -> TextureCache {
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, red), Record::Fresh);
        store.note_composited(cache.id(), GLASS, Transformation::IDENTITY);
        cache
    }

    /// D12 on the CPU: two textures compare equal exactly when every byte of
    /// their pixmaps, their sizes and scales agree; one translucent texel's
    /// alpha alone (a difference an opaque composite can hide) is a change.
    #[test]
    fn textures_compare_exactly() {
        let store = store();
        let quad = |colour: iced_core::Color, width: f32| {
            move |mut renderer: iced_tiny_skia::Renderer, viewport: &iced_graphics::Viewport| {
                let bounds = Rectangle::with_size(viewport.logical_size());
                renderer.reset(bounds);
                renderer.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle { width, ..bounds },
                        border: iced_core::Border::default(),
                        shadow: iced_core::Shadow::default(),
                        snap: false,
                    },
                    iced_core::Background::Color(colour),
                );
                renderer
            }
        };
        let half = iced_core::Color::from_rgba(1.0, 0.0, 0.0, 0.5);
        let less = iced_core::Color::from_rgba(1.0, 0.0, 0.0, 0.5 - 1.0 / 255.0);
        let (a, b, c, d) = (
            TextureCache::new(),
            TextureCache::new(),
            TextureCache::new(),
            TextureCache::new(),
        );
        let _ = store.record(&a, SIZE, 1.0, quad(half, 3.0));
        let _ = store.record(&b, SIZE, 1.0, quad(half, 3.0));
        let _ = store.record(&c, SIZE, 1.0, quad(less, 3.0));
        let _ = store.record(&d, SIZE, 2.0, quad(half, 3.0));
        assert!(!store.compare(&a, &b), "the same picture");
        assert!(store.compare(&a, &c), "one alpha step");
        assert!(store.compare(&a, &d), "another scale");
        assert!(store.compare(&a, &TextureCache::new()), "nothing recorded");
    }

    /// The hash kept per area slot goes with the slot: slots dropped, the
    /// next frame boundary forgets them.
    #[test]
    fn area_hashes_die_with_their_slots() {
        let store = store();
        let source = recorded_source(&store);
        let slots: Vec<TextureCache> = (0..8).map(|_| TextureCache::new()).collect();
        for slot in &slots {
            assert_eq!(store.hash_area(&source, slot), Some(true));
        }
        assert_eq!(store.hash_count(), 8);
        drop(slots);
        store.begin_frame();
        assert_eq!(store.hash_count(), 0, "hashes of dropped slots");
    }

    #[test]
    fn entries_reader_and_recording_drop_recover_after_poison() {
        let store = Arc::new(store());
        let cache = TextureCache::new();
        let recording = store.entries.begin_record(cache.id());

        let poison = Arc::clone(&store);
        let handle = std::thread::spawn(move || {
            let _guard = poison.entries.reader.lock().unwrap();
            panic!("poison entries reader mutex");
        });
        assert!(handle.join().is_err());
        assert!(store.entries.reader.is_poisoned());

        // Dropping `Recording` while the mutex is poisoned must not double-panic / abort.
        drop(recording);
        assert_eq!(store.entries.reader().active, Vec::<bool>::new());
        store.entries.mark_reader();
        assert!(!store.entries.reader_derived(cache.id()));
    }

    #[test]
    fn software_reduce_and_snapshot_reduce_reject_oversize_dimensions() {
        let store = store();
        let source = TextureCache::new();
        let target = TextureCache::new();
        assert_eq!(
            store.record(&source, Size::new(8, 8), 1.0, red),
            Record::Fresh
        );

        let too_wide = Size::new(CPU_MAX_DIMENSION + 1, 4);
        let too_many_bytes = Size::new(CPU_MAX_DIMENSION, CPU_MAX_DIMENSION);

        for oversize in [too_wide, too_many_bytes] {
            assert!(!store.reduce(&source, &target, 1, (0, 0), oversize, 1.0, None));
            assert!(!store.snapshot_reduce(&source, &target, 1, (0, 0), oversize, 1.0));
        }
        assert!(store.recorded_of(target.id()).is_none());
    }

    #[test]
    fn derived_software_textures_skip_mask_allocation_and_compute_handle_lazily() {
        use crate::glass_graph::{Tile, soft::Picture};

        let store = store();
        let source = TextureCache::new();
        assert_eq!(
            store.record(&source, Size::new(8, 8), 1.0, red),
            Record::Fresh
        );
        assert_eq!(store.has_mask(source.id()), Some(true));
        assert!(store.handle(source.id()).is_some());

        let reduced = TextureCache::new();
        assert!(store.reduce(&source, &reduced, 1, (0, 0), Size::new(4, 4), 1.0, None));
        assert_eq!(store.has_mask(reduced.id()), Some(false));
        assert!(store.handle(reduced.id()).is_some());

        let frozen = store.freeze_texture(&source).expect("freeze");
        assert_eq!(store.has_mask(frozen.id()), Some(false));
        assert!(store.handle(frozen.id()).is_some());

        let glass = TextureCache::new();
        let picture = Picture {
            region: Tile::new(0, 0, 2, 2),
            rgba: [255, 0, 0, 255].repeat(4),
        };
        assert!(store.store_glass_picture(&glass, &picture, 1.0));
        assert_eq!(store.has_mask(glass.id()), Some(false));
        assert!(store.handle(glass.id()).is_some());

        let imported = store
            .import_transfer_image(&crate::TransferImage {
                size: Size::new(2, 2),
                scale: 1.0,
                encoding: crate::TransferEncoding::EncodedSrgbPremultipliedRgba8,
                bytes: Arc::from([0, 255, 0, 255].repeat(4)),
            })
            .expect("import");
        assert_eq!(store.has_mask(imported.id()), Some(false));
        assert!(store.handle(imported.id()).is_some());

        let filtered = TextureCache::new();
        let css =
            iced_animate::filter::FilterList::new([iced_animate::filter::Filter::Opacity(0.5)]);
        let job = crate::effect::FilterJob::new(
            Arc::new(css.plan(1.0)),
            (0, 0),
            Size::new(8, 8),
            1.0,
            None,
        );
        assert!(store.filter(&source, &filtered, &job));
        assert_eq!(store.has_mask(filtered.id()), Some(false));
        assert!(store.handle(filtered.id()).is_some());
    }

    #[test]
    fn software_record_restores_scratch_and_skips_note_record_on_panic() {
        let store = store();
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, red), Record::Fresh);
        let original = store.texture_bytes(cache.id()).expect("recorded bytes").1;
        assert_eq!(cache.record_count(), 1);

        cache.invalidate();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = store.record(&cache, SIZE, 1.0, |_renderer, _viewport| {
                panic!("boom inside record closure");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(
            cache.record_count(),
            1,
            "a panicking record must not increment record_count"
        );
        assert_eq!(
            store.texture_bytes(cache.id()).expect("scratch restored").1,
            original,
            "a panicking record must restore the prior scratch pixmap"
        );
    }
}
