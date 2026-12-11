//! Backend-agnostic cache store entries, nesting placements, limits and
//! nested-renderer pools shared by the wgpu and `tiny_skia` stores.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use iced_animate::transform::{Affine as TransformAffine, Homography};
use iced_core::{Rectangle, Size};

use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};

/// Software textures are capped per side and in bytes: rasterizing more
/// than this per record is a mistake, and `tiny_skia::Pixmap::new` aborts
/// the process on allocation failure rather than returning `None`.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) const CPU_MAX_DIMENSION: u32 = 16_384;

/// 256 MiB of RGBA8. The cap counts the scratch pixmap only; the
/// straight-alpha copy behind the `image::Handle` and the clip mask roughly
/// double the real footprint of a cache at the limit.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) const CPU_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Default per-store byte budget for retained RGBA8 cache textures (256 MiB).
/// When a store's retained footprint exceeds this cap at a frame boundary,
/// least-recently-used textures from earlier frames are evicted until the
/// store fits within budget.
pub(crate) const DEFAULT_MAX_CACHE_BYTES: u64 = 256 * 1024 * 1024;

/// Whether both sides of `size` are within `max_dimension`.
pub(super) fn fits(size: Size<u32>, max_dimension: u32) -> bool {
    size.width <= max_dimension && size.height <= max_dimension
}

/// Whether a software texture of `size` is allowed (see [`CPU_MAX_DIMENSION`]
/// and [`CPU_MAX_BYTES`]).
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn fits_cpu(size: Size<u32>) -> bool {
    fits(size, CPU_MAX_DIMENSION)
        && u64::from(size.width) * u64::from(size.height) * 4 <= CPU_MAX_BYTES
}

/// Zero dimensions are clamped to one pixel.
pub(super) fn clamp_size(size: Size<u32>) -> Size<u32> {
    Size::new(size.width.max(1), size.height.max(1))
}

/// Pure decision: must the texture be (re)recorded?
pub(super) fn needs_record(
    existing: Option<(Size<u32>, f32)>,
    size: Size<u32>,
    scale_factor: f32,
    invalidated: bool,
) -> bool {
    match existing {
        None => true,
        Some((existing_size, existing_scale)) => {
            invalidated || existing_size != size || existing_scale != scale_factor
        }
    }
}

/// Clamps a group opacity to `0.0..=1.0`; `None` (draw nothing) for `NaN`
/// or non-positive values.
pub(crate) fn normalize_opacity(opacity: f32) -> Option<f32> {
    (opacity > 0.0).then_some(opacity.min(1.0))
}

/// What a store knows about one cache.
pub(super) enum Entry<T> {
    Recorded(T),
    /// The last request exceeded the backend's limits and the warning has
    /// been logged. Replaced when a size fits again.
    Uncacheable {
        liveness: Weak<Inner>,
    },
}

/// The placement of a texture that has never been composited: it collapses
/// the texture to a point, so no pane of glass finds anything under it.
pub(super) const UNPLACED: Homography = Homography::new([0.0; 9]);

/// What a pane of glass needs to know about the texture it reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Source {
    /// Epoch of the last rasterisation. A derived blur texture compares
    /// this against its own to decide whether it is still current.
    pub(super) epoch: u64,
    /// Where that texture was last composited: the map from its own
    /// normalised coordinates (`0..1` across it) to the screen, rotated,
    /// skewed, mirrored or seen through perspective as it was drawn.
    /// [`UNPLACED`] until the first composite.
    pub(crate) placement: Homography,
    /// Its size in physical pixels — the buffer the blur chain runs over.
    pub(super) size: Size<u32>,
    /// The scale it was recorded at: the device scale times the widget's
    /// supersample, not the window's scale. A blur radius is stated in
    /// logical pixels and applied to *this* texture, so this is the number
    /// it has to be converted with.
    pub(super) scale: f32,
}

/// A glass input's window of its grid, alive while its cache is: see
/// [`TextureRenderer::note_window`](super::TextureRenderer::note_window).
pub(super) type Window = (Weak<Inner>, [f32; 4]);

/// The window of `id`, in texels of its blurred derivative at `downscale`:
/// the offset and the grid's size divided by it, the size rounded up as the
/// derivative's own is (`Blur::target_size`), so a grid of one texture and
/// its windows read the same texels.
fn derived_window(
    windows: &Mutex<HashMap<Id, Window>>,
    id: Id,
    downscale: u32,
) -> Option<[f32; 4]> {
    let [x, y, width, height] = windows
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&id)?
        .1;
    let d = downscale.max(1) as f32;
    Some([
        x / d,
        y / d,
        (width / d).ceil().max(1.0),
        (height / d).ceil().max(1.0),
    ])
}

/// What a pane of glass reads from a live store entry: the texture itself,
/// its size in texels, the scale it was recorded at, where it was last placed
/// (its normalised coordinates to the window's logical pixels), the epoch of
/// its last rasterisation, and the window of a tiled layer's grid it is, if
/// it is a window of one. The handle is only held while the pane is drawn.
#[derive(Debug, Clone)]
pub(crate) struct GlassRead {
    pub(crate) cache: TextureCache,
    pub(crate) size: Size<u32>,
    pub(crate) scale: f32,
    pub(crate) placement: Homography,
    /// The recording `placement` is in the own logical pixels of, if it was
    /// placed inside one not composited since (`None`: the window's).
    pub(crate) placed_in: Option<Id>,
    pub(crate) epoch: u64,
    pub(crate) window: Option<[f32; 4]>,
}

/// Where a texture was last placed (`GlassPlaces::placed_within`):
/// its normalised coordinates to the logical pixels of `within`'s texture
/// (its own, from its corner), or of the window when `within` is `None`
/// ([`Nesting::placed_in`]); and its size in texels and recorded scale.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlacedTexture {
    pub(crate) placement: Homography,
    pub(crate) within: Option<Id>,
    pub(crate) size: Size<u32>,
    pub(crate) scale: f32,
}

/// A backend's recorded texture.
pub(super) trait Texture {
    fn liveness(&self) -> &Weak<Inner>;
    /// Size and scale of the last record.
    fn recorded(&self) -> (Size<u32>, f32);
    /// Everything a pane of glass over this texture reads: see [`Source`].
    // Both backends' `frosted` reach this through `Entries::source`, and
    // `lib.rs` refuses a build with neither backend, so there is a caller
    // in every configuration that compiles.
    fn source(&self) -> Source;
    /// Adopts a new screen placement after a composite: see
    /// [`Source::placement`].
    fn note_composited(&mut self, placement: Homography);
    /// Footprint of this recorded RGBA8 texture in bytes.
    fn bytes(&self) -> u64 {
        let (size, _) = self.recorded();
        u64::from(size.width) * u64::from(size.height) * 4
    }
}

impl<T: Texture> Entry<T> {
    fn liveness(&self) -> &Weak<Inner> {
        match self {
            Entry::Recorded(texture) => texture.liveness(),
            Entry::Uncacheable { liveness } => liveness,
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            Entry::Recorded(texture) => texture.bytes(),
            Entry::Uncacheable { .. } => 0,
        }
    }
}

thread_local! {
    static PLACING_PAUSED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether composites describe new scene placements. Replaying a scene
/// into a snapshot preserves the placements of its textures and layers.
pub(crate) fn placing() -> bool {
    PLACING_PAUSED.with(std::cell::Cell::get) == 0
}

/// Runs `f`, a capture of sources drawn where they lie (a backdrop's or a
/// frame boundary's snapshot, `node::Behind::draw`), without noting where
/// the textures it composites are placed: the capture is no new placement of
/// them. Noted, a texture source drawn into its reader's snapshot was placed
/// inside that snapshot, so the next snapshot read it from there — moved by
/// the snapshot's own offset each frame.
pub(crate) fn without_placing<T>(f: impl FnOnce() -> T) -> T {
    struct Resume;
    impl Drop for Resume {
        fn drop(&mut self) {
            PLACING_PAUSED.with(|paused| paused.set(paused.get() - 1));
        }
    }
    PLACING_PAUSED.with(|paused| paused.set(paused.get() + 1));
    let _resume = Resume;
    f()
}

/// The backend-independent half of a store: entries by cache id.
pub(super) struct Entries<T> {
    map: Mutex<HashMap<Id, Entry<T>>>,
    /// The frame each texture was last recorded, composited or read in
    /// (see [`Entries::touch`]), and the frame now: what
    /// [`Entries::release_idle`] goes by.
    pub(super) used: Mutex<HashMap<Id, u64>>,
    pub(super) frame: Arc<std::sync::atomic::AtomicU64>,
    /// Textures eligible for idle eviction once a full frame passes unused
    /// (see [`Entries::set_evictable`]).
    pub(super) evictable: Mutex<std::collections::HashSet<Id>>,
    /// Textures explicitly pinned (`set_evictable(id, false)`) for an active
    /// glass read or publication; exempt from both idle and LRU budget
    /// eviction until unpinned or dropped.
    pinned: Mutex<std::collections::HashSet<Id>>,
    /// Optional per-instance byte cap override (used by unit tests); `None`
    /// consults `diagnostics::settings().max_cache_bytes` and falls back to
    /// [`DEFAULT_MAX_CACHE_BYTES`].
    max_bytes: Option<u64>,
    nesting: Mutex<Nesting>,
    /// Panes of glass over a layer read its flattened picture — its own
    /// plane and its members — which a layer with members keeps in its
    /// surface: the cache read instead of each key, and for each read key the
    /// frames since it was last read.
    flattened: Mutex<Flattened>,
    /// The source snapshots of this store's renderers: freed
    /// with the store.
    pub(super) snapshots: crate::SnapshotStore,
    pub(super) reader: Mutex<ReaderRecords>,
}

#[derive(Default)]
pub(super) struct ReaderRecords {
    pub(super) active: Vec<bool>,
    // Epoch matching clears provenance even when a non-recording producer
    // (import, reduction, replacement) reuses the same handle.
    pub(super) versions: HashMap<Id, u64>,
    pub(super) sampling: HashMap<Id, (u64, crate::snapshot::Sampling)>,
}

/// See [`Entries::flattened`].
#[derive(Debug, Default)]
pub(super) struct Flattened {
    pub(super) surfaces: HashMap<Id, Id>,
    pub(super) read: HashMap<Id, u32>,
}

/// How many frame boundaries a pane of glass's read keeps a layer's
/// flattened picture up to date for.
const FLATTENED_FRAMES: u32 = 2;

/// A texture composited into another one's recording: the size it was drawn
/// at, and how that drawn rectangle (origin at its corner) maps into the
/// space of the texture it was drawn into — rotated, skewed or mirrored as
/// it was drawn.
#[derive(Debug, Clone, Copy)]
pub(super) struct Nested {
    id: Id,
    size: Size,
    to_parent: Homography,
}

/// Which textures were composited into which recording.
///
/// Inside a recording a composite is noted in the recording texture's own
/// coordinates, not the screen's. When that texture is itself composited,
/// what was drawn into it is placed again through the outer composite, so a
/// pane of glass on screen finds a source baked into another texture where
/// it really is.
#[derive(Default)]
pub(super) struct Nesting {
    /// The composites noted by each recording now running (the texture
    /// recorded, and what it noted), innermost last.
    recording: Vec<(Id, Vec<Nested>)>,
    /// The composites drawn into each recorded texture.
    pub(super) children: HashMap<Id, Vec<Nested>>,
    /// The recording a texture's placement ([`Source::placement`]) is in
    /// the own logical pixels of, when it was last placed inside one that
    /// has not been composited since; absent: the window's (G5, finish pass
    /// GLASS: a pane of glass inside a recording reads its source in that
    /// recording's grid, `node::glass`).
    pub(super) placed_in: HashMap<Id, Id>,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ends a recording frame of [`Entries::begin_record`], also on unwind.
pub(super) struct Recording<'a, T: Texture> {
    entries: &'a Entries<T>,
    id: Id,
}

impl<T: Texture> Recording<'_, T> {
    /// The recording completed: its texture now holds what it noted.
    pub(super) fn finish(self) {
        let mut nesting = self.entries.nesting();
        let children = nesting
            .recording
            .pop()
            .map(|(_, children)| children)
            .unwrap_or_default();
        let _ = nesting.children.insert(self.id, children);
        drop(nesting);
        let reader = self.entries.reader().active.pop().unwrap_or(false);
        self.entries.set_reader(self.id, reader);
        std::mem::forget(self);
    }
}

impl<T: Texture> Drop for Recording<'_, T> {
    fn drop(&mut self) {
        let _ = self.entries.nesting().recording.pop();
        let _ = self.entries.reader().active.pop();
    }
}

impl<T: Texture> Entries<T> {
    pub(super) fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            used: Mutex::new(HashMap::new()),
            frame: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            evictable: Mutex::new(std::collections::HashSet::new()),
            pinned: Mutex::new(std::collections::HashSet::new()),
            max_bytes: None,
            nesting: Mutex::new(Nesting::default()),
            flattened: Mutex::new(Flattened::default()),
            snapshots: crate::SnapshotStore::new(),
            reader: Mutex::new(ReaderRecords::default()),
        }
    }

    #[cfg(test)]
    fn with_max_bytes(max_bytes: u64) -> Self {
        Self {
            max_bytes: Some(max_bytes),
            ..Self::new()
        }
    }

    /// Total RGBA8 bytes retained across all live recorded textures.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(super) fn retained_bytes(&self) -> u64 {
        self.lock().values().map(Entry::bytes).sum()
    }

    pub(super) fn flattened(&self) -> MutexGuard<'_, Flattened> {
        self.flattened
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Records that the flattened picture of `id` is `surface` (`None`: its
    /// own texture), and returns whether a pane of glass read `id` lately.
    pub(super) fn note_flattened(&self, id: Id, surface: Option<Id>) -> bool {
        let mut flattened = self.flattened();
        match surface {
            Some(surface) => {
                let _ = flattened.surfaces.insert(id, surface);
            }
            None => {
                let _ = flattened.surfaces.remove(&id);
            }
        }
        flattened.read.contains_key(&id)
    }

    /// The texture a pane of glass over `id` reads, noting the read.
    fn read_flattened(&self, id: Id) -> Id {
        let mut flattened = self.flattened();
        let _ = flattened.read.insert(id, 0);
        flattened.surfaces.get(&id).copied().unwrap_or(id)
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, HashMap<Id, Entry<T>>> {
        self.map.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that the texture of `id` is used this frame: recorded,
    /// composited, or read (by glass, a context, a reduction).
    pub(super) fn touch(&self, id: Id) {
        let frame = self.frame.load(Ordering::Relaxed);
        let _ = self
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, frame);
    }

    /// Marks whether the texture of `id` may be freed once a full frame passes
    /// unused (`evictable == true`), or pins it against idle and LRU budget
    /// eviction (`evictable == false`) while an active glass read or
    /// publication holds it. Checked at every frame boundary, drawn or not —
    /// scrolled-past and off-screen layers included.
    pub(super) fn set_evictable(&self, id: Id, evictable: bool) {
        let mut evict = lock_unpoisoned(&self.evictable);
        let mut pinned = lock_unpoisoned(&self.pinned);
        if evictable {
            let _ = evict.insert(id);
            let _ = pinned.remove(&id);
        } else {
            let _ = evict.remove(&id);
            let _ = pinned.insert(id);
        }
    }

    /// Removes `id` and all of its auxiliary metadata from this store.
    /// Returns the freed byte footprint, or `None` if `id` was absent.
    fn remove_entry(&self, id: Id) -> Option<u64> {
        // Lock order: nesting, then entries, as in `note_composited`.
        let mut nesting = self.nesting();
        let mut map = self.lock();
        let removed = map.remove(&id)?;
        let bytes = removed.bytes();
        let _ = nesting.children.remove(&id);
        let _ = nesting.placed_in.remove(&id);
        drop((nesting, map));
        let _ = lock_unpoisoned(&self.used).remove(&id);
        {
            let mut evict = lock_unpoisoned(&self.evictable);
            let mut pinned = lock_unpoisoned(&self.pinned);
            let _ = evict.remove(&id);
            let _ = pinned.remove(&id);
        }
        let _ = self.flattened().surfaces.remove(&id);
        let mut reader = self.reader();
        reader.versions.remove(&id);
        reader.sampling.remove(&id);
        Some(bytes)
    }

    /// Retires a set of dead private copies (e.g. frozen software pixmaps)
    /// without advancing the frame clock or aging unrelated entries.
    #[cfg(feature = "tiny-skia")]
    pub(super) fn retire(&self, dead: &std::collections::HashSet<Id>) {
        // Same lock order as `trim`. A zero strong count cannot be
        // resurrected, and these IDs are never reused.
        let mut nesting = self.nesting();
        let mut map = self.lock();
        for id in dead {
            let _ = map.remove(id);
            let _ = nesting.children.remove(id);
            let _ = nesting.placed_in.remove(id);
        }
        drop((nesting, map));
        {
            let mut reader = self.reader();
            for id in dead {
                let _ = reader.versions.remove(id);
                let _ = reader.sampling.remove(id);
            }
        }
        {
            let mut used = lock_unpoisoned(&self.used);
            for id in dead {
                let _ = used.remove(id);
            }
        }
        {
            let mut evict = lock_unpoisoned(&self.evictable);
            let mut pinned = lock_unpoisoned(&self.pinned);
            for id in dead {
                let _ = evict.remove(id);
                let _ = pinned.remove(id);
            }
        }
        let mut flattened = self.flattened();
        for id in dead {
            let _ = flattened.read.remove(id);
        }
        flattened
            .surfaces
            .retain(|key, surface| !dead.contains(key) && !dead.contains(surface));
    }

    /// Frees the texture of `id` if it was not used in the just-ended frame
    /// (`ended_frame`) nor in a newer one; returns whether it did. The cache's
    /// handles stay valid: with no texture held, it records again when next
    /// drawn.
    fn release_idle(&self, id: Id, ended_frame: u64) -> bool {
        let idle = lock_unpoisoned(&self.used)
            .get(&id)
            .is_none_or(|&used| used < ended_frame);
        if !idle {
            return false;
        }
        self.remove_entry(id).is_some()
    }

    pub(super) fn nesting(&self) -> MutexGuard<'_, Nesting> {
        lock_unpoisoned(&self.nesting)
    }

    pub(super) fn reader(&self) -> MutexGuard<'_, ReaderRecords> {
        lock_unpoisoned(&self.reader)
    }

    /// Starts collecting the composites drawn into the texture of `id`;
    /// [`Recording::finish`] stores them once the recording completes.
    pub(super) fn begin_record(&self, id: Id) -> Recording<'_, T> {
        self.touch(id);
        self.nesting().recording.push((id, Vec::new()));
        self.reader().active.push(false);
        Recording { entries: self, id }
    }

    pub(super) fn mark_reader(&self) {
        if let Some(active) = self.reader().active.last_mut() {
            *active = true;
        }
    }

    fn epoch(&self, id: Id) -> Option<u64> {
        match self.lock().get(&id)? {
            Entry::Recorded(texture) => Some(texture.source().epoch),
            Entry::Uncacheable { .. } => None,
        }
    }

    pub(super) fn set_reader(&self, id: Id, enabled: bool) {
        let epoch = self.epoch(id);
        let mut reader = self.reader();
        reader.sampling.remove(&id);
        reader.versions.remove(&id);
        if enabled && let Some(epoch) = epoch {
            reader.versions.insert(id, epoch);
        }
    }

    pub(super) fn reader_derived(&self, id: Id) -> bool {
        let epoch = self.epoch(id);
        let marked = self.reader().versions.get(&id).copied();
        epoch.is_some() && marked == epoch
    }

    pub(super) fn reader_sampling(&self, id: Id) -> Option<crate::ReaderSampling> {
        let epoch = self.epoch(id)?;
        self.reader()
            .sampling
            .get(&id)
            .filter(|(version, _)| *version == epoch)
            .map(|(_, sampling)| sampling.clone())
    }

    pub(super) fn keep_reader_sampling(&self, id: Id, sampling: crate::snapshot::Sampling) {
        if let Some(epoch) = self.epoch(id) {
            self.reader().sampling.insert(id, (epoch, sampling));
        }
    }

    /// Drops dead entries (whose last [`TextureCache`] handle was dropped),
    /// evicts idle evictable entries that went a full frame unused, and
    /// enforces the per-store LRU byte budget on older unpinned entries.
    pub(super) fn trim(&self) {
        // Lock order: nesting, then entries, as in `note_composited`.
        let mut nesting = self.nesting();
        let mut map = self.lock();
        map.retain(|_, entry| entry.liveness().strong_count() > 0);
        nesting.children.retain(|id, _| map.contains_key(id));
        nesting.placed_in.retain(|id, _| map.contains_key(id));
        let mut live: std::collections::HashSet<Id> = map.keys().copied().collect();
        drop((nesting, map));
        {
            let mut reader = self.reader();
            reader.versions.retain(|id, _| live.contains(id));
            reader.sampling.retain(|id, _| live.contains(id));
        }
        let ended_frame = self.frame.fetch_add(1, Ordering::Relaxed);
        lock_unpoisoned(&self.used).retain(|id, _| live.contains(id));
        let evictable: Vec<Id> = {
            let mut evict = lock_unpoisoned(&self.evictable);
            let mut pinned = lock_unpoisoned(&self.pinned);
            evict.retain(|id| live.contains(id));
            pinned.retain(|id| live.contains(id));
            evict.iter().copied().collect()
        };
        for id in evictable {
            if self.release_idle(id, ended_frame) {
                let _ = live.remove(&id);
            }
        }
        // Enforce the per-store LRU byte budget on entries older than the
        // frame that just ended (`used < ended_frame`). Entries touched in
        // `ended_frame` or explicitly pinned (`set_evictable(id, false)`) are
        // never evicted by budget pressure.
        let budget = self
            .max_bytes
            .or_else(|| crate::diagnostics::settings().max_cache_bytes)
            .unwrap_or(DEFAULT_MAX_CACHE_BYTES);
        let (mut total_bytes, mut candidates) = {
            let map = self.lock();
            let used = lock_unpoisoned(&self.used);
            let pinned = lock_unpoisoned(&self.pinned);
            let mut total = 0_u64;
            let mut candidates: Vec<(u64, u64, Id, u64)> = Vec::new();
            for (&id, entry) in map.iter() {
                let bytes = entry.bytes();
                total = total.saturating_add(bytes);
                if bytes == 0 || pinned.contains(&id) {
                    continue;
                }
                let last_used = used.get(&id).copied();
                if last_used.is_none_or(|frame| frame < ended_frame) {
                    candidates.push((last_used.unwrap_or(0), id.sort_key(), id, bytes));
                }
            }
            (total, candidates)
        };
        if total_bytes > budget && !candidates.is_empty() {
            candidates.sort_unstable_by_key(|&(last_used, sort_key, _, _)| (last_used, sort_key));
            for (_, _, id, _) in candidates {
                if total_bytes <= budget {
                    break;
                }
                if let Some(freed) = self.remove_entry(id) {
                    total_bytes = total_bytes.saturating_sub(freed);
                    let _ = live.remove(&id);
                }
            }
        }
        let mut flattened = self.flattened();
        flattened.read.retain(|_, frames| {
            *frames += 1;
            *frames <= FLATTENED_FRAMES
        });
        // A layer's mapping goes with its texture: a key nothing records any
        // more, or a surface that is gone, is dropped. A key never recorded
        // is kept only while it is being read.
        let Flattened { surfaces, read } = &mut *flattened;
        surfaces.retain(|key, surface| {
            (live.contains(key) || read.contains_key(key)) && live.contains(surface)
        });
    }

    /// Size and scale of the last record of `id`; `None` if it was never
    /// recorded or is uncacheable.
    pub(super) fn recorded(map: &HashMap<Id, Entry<T>>, id: Id) -> Option<(Size<u32>, f32)> {
        match map.get(&id)? {
            Entry::Recorded(texture) => Some(texture.recorded()),
            Entry::Uncacheable { .. } => None,
        }
    }

    /// What a pane of glass over `id` reads (see [`Source`]); `None` if it
    /// was never recorded or is uncacheable.
    // See `Texture::source`: each backend's `frosted` calls this directly,
    // rather than through a per-store wrapper.
    pub(super) fn source(&self, id: Id) -> Option<Source> {
        self.touch(id);
        match self.lock().get(&id)? {
            Entry::Recorded(texture) => Some(texture.source()),
            Entry::Uncacheable { .. } => None,
        }
    }

    /// What a pane of glass over `id` reads, for canonical glass (see
    /// [`GlassRead`]), noting the read as `frosted` does; `None` when there
    /// is nothing placed to read (never recorded, uncacheable, never
    /// composited, or every handle to it gone).
    pub(super) fn glass_read(
        &self,
        id: Id,
        windows: &Mutex<HashMap<Id, Window>>,
    ) -> Option<GlassRead> {
        let id = self.read_flattened(id);
        let source = self.source(id)?;
        if source.placement == UNPLACED {
            return None;
        }
        let liveness = self.lock().get(&id)?.liveness().clone();
        Some(GlassRead {
            cache: TextureCache::from_weak(id, &liveness)?,
            size: source.size,
            scale: source.scale,
            placement: source.placement,
            placed_in: self.nesting().placed_in.get(&id).copied(),
            epoch: source.epoch,
            window: derived_window(windows, id, 1),
        })
    }

    /// Where the texture of `id` was last placed: see [`PlacedTexture`].
    /// `None` when it was never placed.
    pub(super) fn placed(&self, id: Id) -> Option<PlacedTexture> {
        let source = self.source(id)?;
        (source.placement != UNPLACED).then(|| PlacedTexture {
            placement: source.placement,
            within: self.nesting().placed_in.get(&id).copied(),
            size: source.size,
            scale: source.scale,
        })
    }

    /// Records where `id` was last composited: `bounds` in the drawing
    /// renderer's coordinates, which `transform` maps to its target (the
    /// screen, or the texture being recorded). A no-op for an unknown or
    /// uncacheable cache: a composite of one draws nothing anyway.
    ///
    /// Whatever was composited into the texture of `id` is placed again
    /// through this composite; see [`Nesting`].
    pub(super) fn note_composited(&self, id: Id, bounds: Rectangle, transform: Homography) {
        self.touch(id);
        let nested = Nested {
            id,
            size: bounds.size(),
            to_parent: transform
                * Homography::from(TransformAffine::with_translation(iced_core::Vector::new(
                    bounds.x, bounds.y,
                ))),
        };

        // Drawn into a capture of where it lies (`without_placing`): no new
        // placement, now or through the capture's texture when that is
        // composited.
        if !placing() {
            return;
        }
        let mut nesting = self.nesting();
        let within = nesting.recording.last().map(|(recording, _)| *recording);
        if let Some((_, frame)) = nesting.recording.last_mut() {
            frame.push(nested);
        }

        let mut map = self.lock();
        let Nesting {
            children,
            placed_in,
            ..
        } = &mut *nesting;
        place(
            &mut map,
            children,
            &mut |placed| match within {
                Some(recording) => {
                    let _ = placed_in.insert(placed, recording);
                }
                None => {
                    let _ = placed_in.remove(&placed);
                }
            },
            nested,
            &mut Vec::new(),
        );
    }

    /// Records that `cache` cannot be cached at `size` (any stale texture is
    /// dropped) and logs once per cache.
    pub(super) fn mark_uncacheable(
        &self,
        cache: &TextureCache,
        size: Size<u32>,
        limit: fmt::Arguments<'_>,
    ) {
        let mut map = self.lock();

        if !matches!(map.get(&cache.id()), Some(Entry::Uncacheable { .. })) {
            log::warn!(
                "{} at {}x{} px exceeds the {limit}; it is not recorded",
                cache.id(),
                size.width,
                size.height
            );
        }

        let _ = map.insert(
            cache.id(),
            Entry::Uncacheable {
                liveness: cache.liveness(),
            },
        );
    }

    #[cfg(all(test, feature = "tiny-skia"))]
    pub(super) fn len(&self) -> usize {
        self.lock().len()
    }
}

/// Source of rasterisation epochs. A derived blur texture remembers the
/// epoch it was built from and compares it against the source's: one
/// integer comparison per frame, and nothing is re-blurred until the source
/// is re-recorded. Kept here rather than on [`TextureCache`] because
/// [`TextureCache::record_count`] is documented as diagnostics and should
/// not become part of the contract for this.
static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The next rasterisation epoch.
pub(crate) fn next_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// How many nested renderers a pool keeps: an `iced_wgpu` renderer holds a
/// glyph atlas and a worker thread, so a deep nesting met once must not
/// keep one per level for the life of the window.
const POOL_CAP: usize = 4;

/// Nested renderers, one per nesting depth, reused across records.
pub(crate) struct Pool<R>(Mutex<Vec<R>>);

impl<R> Pool<R> {
    pub(super) fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// Pops a renderer, creating one only when the pool is empty (once per
    /// nesting level).
    pub(crate) fn take(&self, create: impl FnOnce() -> R) -> R {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(create)
    }

    /// Pops a pooled renderer if one is already available, without creating one.
    #[cfg(feature = "wgpu")]
    pub(crate) fn try_take(&self) -> Option<R> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).pop()
    }

    pub(crate) fn return_renderer(&self, renderer: R) {
        let mut pool = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < POOL_CAP {
            pool.push(renderer);
        } else {
            // Deep nesting once does not pin a renderer per level for
            // ever: past the cap, the renderer is dropped.
            drop(pool);
            drop(renderer);
        }
    }

    #[cfg(all(test, feature = "tiny-skia"))]
    pub(super) fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }
}

/// Places `nested` and, through it, everything recorded into its texture.
///
/// A texture's own space spans its recorded logical size, which the
/// composite may stretch into a differently sized rectangle, so its children
/// are scaled by drawn size over recorded size. `path` holds the textures
/// being placed above this one: a relation left over from an older record
/// could otherwise lead back to one of them and never end.
fn place<T: Texture>(
    map: &mut HashMap<Id, Entry<T>>,
    children: &HashMap<Id, Vec<Nested>>,
    placed: &mut impl FnMut(Id),
    nested: Nested,
    path: &mut Vec<Id>,
) {
    let Nested {
        id,
        size,
        to_parent,
    } = nested;
    let Some(Entry::Recorded(texture)) = map.get_mut(&id) else {
        return;
    };
    texture.note_composited(
        to_parent * Homography::from(TransformAffine::with_scale(size.width, size.height)),
    );
    placed(id);

    let (recorded, scale) = texture.recorded();
    let logical = Size::new(
        recorded.width as f32 / scale,
        recorded.height as f32 / scale,
    );
    let stretch = Size::new(size.width / logical.width, size.height / logical.height);
    if !(stretch.width.is_finite() && stretch.height.is_finite()) {
        return;
    }
    let texture_to_parent =
        to_parent * Homography::from(TransformAffine::with_scale(stretch.width, stretch.height));

    path.push(id);
    for child in children.get(&id).into_iter().flatten() {
        if child.id == id || path.contains(&child.id) {
            continue;
        }
        place(
            map,
            children,
            placed,
            Nested {
                to_parent: texture_to_parent * child.to_parent,
                ..*child
            },
            path,
        );
    }
    let _ = path.pop();
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: Size<u32> = Size {
        width: 10,
        height: 20,
    };

    #[test]
    fn new_entry_always_records() {
        assert!(needs_record(None, SIZE, 1.0, false));
    }

    #[test]
    fn unchanged_and_valid_skips() {
        assert!(!needs_record(Some((SIZE, 1.0)), SIZE, 1.0, false));
    }

    #[test]
    fn invalidated_records() {
        assert!(needs_record(Some((SIZE, 1.0)), SIZE, 1.0, true));
    }

    #[test]
    fn size_or_scale_change_records() {
        assert!(needs_record(
            Some((SIZE, 1.0)),
            Size::new(11, 20),
            1.0,
            false
        ));
        assert!(needs_record(Some((SIZE, 1.0)), SIZE, 2.0, false));
    }

    #[test]
    fn oversized_requests_do_not_fit() {
        assert!(!fits(Size::new(10_000, 20), 8192));
        assert!(fits(Size::new(8192, 8192), 8192));
        assert!(!fits(Size::new(1, 8193), 8192));
    }

    #[test]
    fn software_sizes_are_capped_per_side_and_in_bytes() {
        assert!(fits_cpu(Size::new(CPU_MAX_DIMENSION, 1)));
        assert!(!fits_cpu(Size::new(CPU_MAX_DIMENSION + 1, 1)));
        // 8192 x 8192 x 4 = 256 MiB exactly: allowed.
        assert!(fits_cpu(Size::new(8192, 8192)));
        // 16384 x 16384 x 4 = 1 GiB: over the byte cap although each side fits.
        assert!(!fits_cpu(Size::new(CPU_MAX_DIMENSION, CPU_MAX_DIMENSION)));
    }

    #[test]
    fn zero_sizes_are_clamped_to_one_pixel() {
        assert_eq!(clamp_size(Size::new(0, 0)), Size::new(1, 1));
        assert_eq!(clamp_size(Size::new(0, 5)), Size::new(1, 5));
        assert_eq!(clamp_size(SIZE), SIZE);
    }

    #[test]
    fn opacity_is_normalised_once() {
        assert_eq!(normalize_opacity(0.5), Some(0.5));
        assert_eq!(normalize_opacity(3.0), Some(1.0));
        assert_eq!(normalize_opacity(0.0), None);
        assert_eq!(normalize_opacity(-1.0), None);
        assert_eq!(normalize_opacity(f32::NAN), None);
    }

    struct StubTexture {
        liveness: Weak<Inner>,
        size: Size<u32>,
        placement: Homography,
    }

    impl Texture for StubTexture {
        fn liveness(&self) -> &Weak<Inner> {
            &self.liveness
        }

        fn recorded(&self) -> (Size<u32>, f32) {
            (self.size, 1.0)
        }

        fn source(&self) -> Source {
            Source {
                epoch: 1,
                placement: self.placement,
                size: self.size,
                scale: 1.0,
            }
        }

        fn note_composited(&mut self, placement: Homography) {
            self.placement = placement;
        }
    }

    fn insert_stub(entries: &Entries<StubTexture>, cache: &TextureCache, size: Size<u32>) {
        let _ = entries.lock().insert(
            cache.id(),
            Entry::Recorded(StubTexture {
                liveness: cache.liveness(),
                size,
                placement: UNPLACED,
            }),
        );
        entries.touch(cache.id());
    }

    #[test]
    fn entries_tracks_rgba8_byte_footprint_and_drops_dead_handles() {
        let entries = Entries::<StubTexture>::new();
        let a = TextureCache::new();
        let b = TextureCache::new();
        insert_stub(&entries, &a, Size::new(100, 50)); // 20_000 bytes
        insert_stub(&entries, &b, Size::new(20, 10)); // 800 bytes
        assert_eq!(entries.retained_bytes(), 20_800);

        drop(b);
        entries.trim();
        assert_eq!(entries.retained_bytes(), 20_000);
        assert!(entries.lock().contains_key(&a.id()));
    }

    #[test]
    fn idle_evictable_entries_are_freed_after_one_unused_frame() {
        let entries = Entries::<StubTexture>::new();
        let a = TextureCache::new();
        let b = TextureCache::new();
        // Frame 0: both used and marked evictable.
        insert_stub(&entries, &a, Size::new(64, 64));
        insert_stub(&entries, &b, Size::new(64, 64));
        entries.set_evictable(a.id(), true);
        entries.set_evictable(b.id(), true);
        // End of frame 0: both survive (used in frame 0 == ended_frame 0).
        entries.trim();
        assert!(entries.lock().contains_key(&a.id()));
        assert!(entries.lock().contains_key(&b.id()));

        // Frame 1: only `b` is used; `a` sits idle for the full frame.
        entries.touch(b.id());
        // End of frame 1: `a` is freed, `b` stays.
        entries.trim();
        assert!(!entries.lock().contains_key(&a.id()));
        assert!(entries.lock().contains_key(&b.id()));
        assert_eq!(entries.retained_bytes(), 64 * 64 * 4);
    }

    #[test]
    fn lru_byte_budget_evicts_oldest_unpinned_entries_first() {
        // Budget fits at most 2 textures of 100x100 RGBA8 (40_000 bytes each = 80_000).
        let tile = Size::new(100, 100);
        let tile_bytes = 100 * 100 * 4;
        let entries = Entries::<StubTexture>::with_max_bytes(tile_bytes * 2);

        let oldest = TextureCache::new();
        let middle = TextureCache::new();
        let newest = TextureCache::new();

        // Frame 0: insert `oldest` (not marked evictable -> relies on LRU budget).
        insert_stub(&entries, &oldest, tile);
        entries.trim(); // ended_frame = 0, frame -> 1

        // Frame 1: insert `middle`.
        insert_stub(&entries, &middle, tile);
        entries.trim(); // ended_frame = 1, frame -> 2
        assert_eq!(entries.retained_bytes(), tile_bytes * 2);

        // Frame 2: insert `newest` -> total 3 * tile_bytes > budget (2 * tile_bytes).
        insert_stub(&entries, &newest, tile);
        entries.trim(); // ended_frame = 2, frame -> 3

        assert!(
            !entries.lock().contains_key(&oldest.id()),
            "oldest entry must be evicted first under byte budget"
        );
        assert!(
            entries.lock().contains_key(&middle.id()),
            "second-oldest entry must remain once budget is satisfied"
        );
        assert!(
            entries.lock().contains_key(&newest.id()),
            "newest entry touched in the just-ended frame must remain"
        );
        assert_eq!(entries.retained_bytes(), tile_bytes * 2);
    }

    #[test]
    fn lru_byte_budget_never_evicts_current_frame_or_pinned_entries() {
        let tile = Size::new(100, 100);
        let tile_bytes = 100 * 100 * 4;
        // Budget smaller than a single tile.
        let entries = Entries::<StubTexture>::with_max_bytes(tile_bytes / 2);

        let pinned = TextureCache::new();
        let current = TextureCache::new();

        // Frame 0: insert `pinned` and pin it explicitly.
        insert_stub(&entries, &pinned, tile);
        entries.set_evictable(pinned.id(), false);
        entries.trim(); // ended_frame = 0, frame -> 1

        // Frame 1: insert `current` (touched in frame 1); `pinned` is now older
        // (`used = 0 < ended_frame = 1`) but explicitly pinned.
        insert_stub(&entries, &current, tile);
        entries.trim(); // ended_frame = 1, frame -> 2

        assert!(
            entries.lock().contains_key(&pinned.id()),
            "explicitly pinned entries must not be evicted by budget pressure"
        );
        assert!(
            entries.lock().contains_key(&current.id()),
            "entries touched in the just-ended frame must never be evicted"
        );

        // Frame 2: neither touched; `current` is now older than ended_frame (2)
        // and unpinned, so budget pressure evicts `current` while keeping `pinned`.
        entries.trim(); // ended_frame = 2, frame -> 3
        assert!(entries.lock().contains_key(&pinned.id()));
        assert!(!entries.lock().contains_key(&current.id()));
    }
}
