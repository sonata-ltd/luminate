//! Store-owned scene runtime: [`SnapshotStore`], [`Registry`], thread-local
//! scene runtimes, named-source reader declarations & bindings, and
//! cross-window / local snapshot transport glue.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use iced_animate::transform::{Affine, Homography, Matrix3d};
use iced_core::{Point, Rectangle, Size, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::record::SnapshotRenderer;
use crate::texture_cache::{TextureCache, TextureCacheId};

use super::{
    DemandRegion, Held, Node, NodeId, Part, Previous, SNAPSHOT_GUTTER, Snapshot, context_extent,
    demand_snapshot, glass, in_own_pixels, parts_cover_demand,
};

/// The snapshots of one renderer texture store and the state of its frame
/// boundaries, owned by the store: freed with it, so a dropped
/// renderer leaves nothing behind, and a renderer created at its address
/// starts with nothing of it.
#[derive(Default)]
pub(crate) struct Registry {
    /// Its store's identity (`SnapshotStore::id`).
    pub(super) id: usize,
    /// The snapshots, by their source's texture.
    pub(super) snapshots: std::collections::HashMap<TextureCacheId, Snapshot>,
    /// Native parts of tiled layers whose last reader left. Kept only while
    /// they still describe the completed source, even if its viewport tiles go.
    pub(super) dormant_sources: std::collections::HashMap<TextureCacheId, Previous>,
    /// Largest version component of any evicted snapshot. A returning source
    /// starts above this even if an older transfer is still in flight.
    pub(super) retired_version: u64,
    /// The frame the last boundary published for (`publish_feedback`).
    pub(super) published: Option<u64>,
    pub(super) late_record_epoch: Option<u64>,
    pub(super) captured_frame: Option<u64>,
    /// The two latest frames in whose update a snapshot read asked for the
    /// next frame (`Node::feedback_redraw`).
    pub(super) asked: Option<(u64, u64)>,
    /// The comparisons left on the GPU, by tag: the snapshot's source
    /// and the boundary frame whose parts each compares.
    pub(super) comparisons: std::collections::HashMap<u64, (TextureCacheId, u64)>,
    /// Per snapshot and boundary whose comparisons are not all back: how
    /// many parts are left and whether any changed so far.
    pub(super) deciding: std::collections::HashMap<(TextureCacheId, u64), (usize, bool)>,
    /// Snapshot textures recorded (`testing::snapshot_counts`), tiles kept
    /// from the version before, boundaries that took any snapshot and the
    /// time they took (`testing::snapshot_stats`).
    pub(super) records: u64,
    pub(super) reused: u64,
    pub(super) boundaries: u64,
    pub(super) nanos: u64,
}

/// A store's registry, shared by its renderers.
pub(super) type Shared = std::sync::Arc<std::sync::Mutex<Registry>>;

/// Per-store `Send + Sync` scene runtime owned directly by [`SnapshotStore`]:
/// foreign-source diagnostics and canonical glass recording dependencies drop
/// automatically with the store, with zero global/TLS cleanup tables.
#[derive(Default)]
pub(super) struct SceneRuntime {
    /// Sources already reported as drawn only by another renderer's store.
    pub(super) foreign_seen: std::sync::Mutex<std::collections::HashSet<TextureCacheId>>,
    /// Recordings holding canonical glass dependencies (`node::glass`).
    pub(super) glass_holds:
        std::sync::Mutex<std::collections::HashMap<TextureCacheId, glass::Held>>,
}

/// The source snapshots of one renderer texture store: what its
/// frame boundaries take and its snapshot reads sample. A backend keeps one
/// per store, created with [`SnapshotStore::new`], and hands it out from
/// [`SnapshotRenderer::snapshots`]; renderers sharing the store share it, and
/// it is freed with the store. Its contents are this crate's.
///
/// Its identity, [`id`](Self::id), is drawn from a process-wide count and
/// never given twice: a store created where a dropped one lay in memory is
/// another store, and a reader's handle to a dropped one names nothing.
pub(crate) struct SnapshotStore {
    pub(super) id: usize,
    pub(super) registry: Shared,
    pub(super) runtime: SceneRuntime,
    // Shared by the window renderer and every nested recording. A boundary
    // publishes the preceding frame even after begin_frame adopts a new DPI.
    pub(super) window_scale: std::sync::atomic::AtomicU32,
    pub(super) completed_window_scale: std::sync::atomic::AtomicU32,
}

impl SnapshotStore {
    /// An empty store with a new identity.
    ///
    /// # Panics
    /// Panics if the process exhausts the store identity space.
    #[must_use]
    pub(crate) fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
        let id = NEXT
            .try_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |id| id.checked_add(1),
            )
            .unwrap_or_else(|_| panic!("snapshot store identity space exhausted"));
        Self {
            id,
            window_scale: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            completed_window_scale: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            registry: std::sync::Arc::new(std::sync::Mutex::new(Registry {
                id,
                ..Registry::default()
            })),
            runtime: SceneRuntime::default(),
        }
    }

    pub(super) fn glass_holds(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::HashMap<TextureCacheId, glass::Held>> {
        self.runtime
            .glass_holds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn note_foreign_seen(&self, source: TextureCacheId) -> bool {
        self.runtime
            .foreign_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(source)
    }

    pub(crate) fn set_window_scale(&self, scale: f32) {
        self.window_scale
            .store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn finish_window_frame(&self, scale: f32) {
        self.completed_window_scale
            .store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn window_scale(&self) -> f32 {
        f32::from_bits(self.window_scale.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub(super) fn completed_window_scale(&self) -> f32 {
        f32::from_bits(
            self.completed_window_scale
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// The store's identity: unique within the process, never reused.
    #[must_use]
    pub(crate) const fn id(&self) -> usize {
        self.id
    }
}

impl Default for SnapshotStore {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SnapshotStore {
    /// Immediately releases this store's UI-thread runtime entries (`layers`,
    /// `contexts`, `closing`) on the dropping thread; if dropped on another
    /// thread, its `Weak` registry handle expires and is pruned on next access.
    fn drop(&mut self) {
        crate::publication::forget_reader(self.id);
        let removed = RUNTIMES
            .try_with(|runtimes| runtimes.borrow_mut().remove(&self.id))
            .ok()
            .flatten();
        drop(removed);
    }
}

impl std::fmt::Debug for SnapshotStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotStore")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Locks a registry. Never held while anything is drawn: a boundary's
/// captures and a reader's draw ask for snapshots themselves.
pub(super) fn lock(registry: &Shared) -> std::sync::MutexGuard<'_, Registry> {
    registry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The identity of the store a registry belongs to.
pub(super) fn shared_id(shared: &Shared) -> usize {
    lock(shared).id
}

/// `renderer`'s registry.
pub(super) fn registry_of<R: SnapshotRenderer>(renderer: &R) -> Shared {
    std::sync::Arc::clone(&renderer.snapshots().registry)
}

/// Reports, once per reading renderer's store and source, a named source
/// that only another renderer drew: read transparent, as nothing carries
/// it across windows yet and its pixels are not this window's.
pub(super) fn note_foreign(store: &SnapshotStore, source: TextureCacheId) {
    if store.note_foreign_seen(source) {
        crate::diagnostics::add(|local| &local.foreign_source_reads, 1);
        log::warn!(
            "{source}: a backdrop filter names a source that only another window's renderer \
             draws; nothing carries it across windows yet, so it reads nothing"
        );
    }
}

/// See `testing::snapshot_counts`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_counts<R: SnapshotRenderer>(renderer: &R) -> (usize, u64) {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    (registry.snapshots.len(), registry.records)
}

/// See `testing::snapshot_stats`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_stats<R: SnapshotRenderer>(renderer: &R) -> (u64, u64, u64, u64) {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    (
        registry.records,
        registry.reused,
        registry.boundaries,
        registry.nanos,
    )
}

/// The coherent `(generation, content, placement, source frame)` version of
/// a source's current local publication (`testing::snapshot_version`).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_version<R: SnapshotRenderer>(
    renderer: &R,
    source: TextureCacheId,
) -> Option<(u64, u64, u64, u64)> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source)?;
    let held = snapshot.holds.as_ref()?;
    Some((
        u64::try_from(registry.id)
            .expect("snapshot store identity does not fit a publication generation"),
        snapshot.content_version,
        snapshot.placement_version,
        held.source_frame,
    ))
}

/// A handle on a store's registry that does not keep it
/// (`testing::snapshot_probe`).
#[cfg(any(test, feature = "internal-testing"))]
#[derive(Debug, Clone)]
pub(crate) struct Probe(std::sync::Weak<std::sync::Mutex<Registry>>);

#[cfg(any(test, feature = "internal-testing"))]
impl Probe {
    /// The store's snapshot count, `None` once its registry is freed.
    pub(crate) fn alive(&self) -> Option<usize> {
        self.0
            .upgrade()
            .map(|registry| lock(&registry).snapshots.len())
    }
}

/// See `testing::snapshot_probe`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_probe<R: SnapshotRenderer>(renderer: &R) -> Probe {
    Probe(std::sync::Arc::downgrade(&renderer.snapshots().registry))
}

/// A reader of a snapshot (`Backdrop::of` a source it reads a frame late):
/// which store's snapshot of which source — the store by a handle that does
/// not keep it, so a reader outliving its renderer names nothing —
/// and whether the read is feedback.
#[derive(Debug)]
pub(super) struct Reader {
    pub(super) store: std::sync::Weak<std::sync::Mutex<Registry>>,
    pub(super) source: TextureCacheId,
    pub(super) feedback: bool,
    pub(super) last_demand: DemandRegion,
}

/// One named source read shared by `Backdrop::of` and `Frosted`.
/// The public mapping and publisher decorate this same value; snapshot
/// selection itself is never reimplemented by either widget.
#[derive(Debug, Clone)]
pub(crate) struct SourceRead {
    pub(super) source: TextureCache,
    pub(super) publisher: Option<crate::effect::Publisher>,
    pub(super) mapping: crate::effect::SourceMapping,
    pub(super) demand: DemandRegion,
}

/// Planning evidence from the nearest Cached layout, independent of whether
/// its drawing strategy can retain a display list. Readiness is queried from
/// the same immutable frame boundary as `SourceRead`, without importing pixels
/// or refreshing publication interest.
#[derive(Debug, Clone)]
pub(crate) struct ReaderDeclaration {
    pub(crate) source: TextureCacheId,
    pub(crate) publisher: Option<crate::effect::Publisher>,
    pub(crate) mapping: crate::effect::SourceMapping,
    pub(crate) opacity: iced_animate::Anim<f32>,
    pub(crate) frost: Option<crate::Frost>,
}

/// Inputs baked into the owner's recording when a pane draws a snapshot.
/// The opacity handle is sampled during planning, even without a new layout.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ReaderSelection {
    pub(super) version: ImportedVersion,
    pub(super) placement: ResolvedPlacement,
    pub(super) opacity: f32,
    pub(super) radius: f32,
    pub(super) corners: [[u32; 2]; 4],
    pub(super) filter: iced_animate::filter::FilterList,
}

impl ReaderDeclaration {
    pub(super) fn selection<R: SnapshotRenderer>(&self, renderer: &R) -> Option<ReaderSelection> {
        use crate::effect::SourceMapping;
        let frost = self.frost.as_ref()?;
        let opacity = self.opacity.get();
        if opacity.is_nan() || opacity <= 0.0 {
            return None;
        }
        let valid = match self.mapping {
            SourceMapping::AsDrawn => true,
            SourceMapping::Explicit(mapping) => mapping.is_valid(),
            SourceMapping::Desktop(origins) => [
                origins.source.x,
                origins.source.y,
                origins.reader.x,
                origins.reader.y,
            ]
            .iter()
            .all(|value| value.is_finite()),
        };
        if !valid {
            return None;
        }
        let Ok(Some(transfer)) = renderer.source_transfer_at_boundary(self.source, self.publisher)
        else {
            return None;
        };
        if transfer.store != renderer.frames_of() && matches!(self.mapping, SourceMapping::AsDrawn)
        {
            return None;
        }
        let held = transfer.snapshot.held.as_ref()?;
        if held.parts.is_empty() {
            return None;
        }
        let placement = resolved_placement(self.mapping, held, renderer.snapshots())?;
        Some(ReaderSelection {
            version: ImportedVersion::new(
                self.source,
                &transfer,
                !matches!(self.mapping, SourceMapping::Explicit(_)),
            ),
            placement,
            opacity: opacity.min(1.0),
            radius: frost.radius,
            corners: frost.corners.radii().map(|pair| pair.map(f32::to_bits)),
            filter: frost.filter.clone(),
        })
    }
}

impl SourceRead {
    pub(crate) fn configured(
        source: TextureCache,
        publisher: Option<crate::effect::Publisher>,
        mapping: crate::effect::SourceMapping,
    ) -> Self {
        Self {
            source,
            publisher,
            mapping,
            demand: DemandRegion::Whole,
        }
    }

    pub(crate) fn with_demand(mut self, demand: DemandRegion) -> Self {
        self.demand = demand;
        self
    }

    pub(super) fn register_interest<R: SnapshotRenderer>(
        &self,
        renderer: &R,
        instance: &mut ReadInstance,
    ) -> bool {
        let mapping_valid = match self.mapping {
            crate::effect::SourceMapping::AsDrawn => true,
            crate::effect::SourceMapping::Explicit(mapping) => mapping.is_valid(),
            crate::effect::SourceMapping::Desktop(origins) => [
                origins.source.x,
                origins.source.y,
                origins.reader.x,
                origins.reader.y,
            ]
            .iter()
            .all(|value| value.is_finite()),
        };
        if !mapping_valid {
            instance.interest = None;
            instance.binding = None;
            if !instance.invalid_mapping {
                log::warn!(
                    "{}: invalid source mapping; the read is transparent",
                    self.source.id()
                );
            }
            instance.invalid_mapping = true;
            return false;
        }
        instance.invalid_mapping = false;
        let uses_placement = !matches!(self.mapping, crate::effect::SourceMapping::Explicit(_));
        renderer.refresh_source_publication_interest(
            &self.source,
            self.publisher,
            uses_placement,
            self.demand,
            &mut instance.interest,
        );
        true
    }

    pub(super) fn selected<R: SnapshotRenderer>(
        &self,
        renderer: &R,
        instance: &mut ReadInstance,
    ) -> Option<crate::ResolvedTransfer> {
        if !self.register_interest(renderer, instance) {
            return None;
        }
        let transfer = match renderer.source_transfer_at_boundary(self.source.id(), self.publisher)
        {
            Ok(transfer) => {
                instance.ambiguity = None;
                transfer?
            }
            Err(candidates) => {
                if instance.ambiguity != Some(candidates) {
                    log::warn!(
                        "{}: source publication is ambiguous between {candidates} candidates; the read is transparent",
                        self.source.id()
                    );
                }
                instance.ambiguity = Some(candidates);
                return None;
            }
        };
        if transfer.store != renderer.frames_of()
            && matches!(self.mapping, crate::effect::SourceMapping::AsDrawn)
        {
            if !instance.foreign_as_drawn {
                log::warn!(
                    "{}: a cross-renderer AsDrawn source has no explicit map; the read is transparent",
                    self.source.id()
                );
            }
            instance.foreign_as_drawn = true;
            return None;
        }
        instance.foreign_as_drawn = false;
        Some(transfer)
    }

    /// Resolves the immutable source-owned version selected at this store's
    /// frame boundary. No publication yet is transparent; there is no live
    /// texture fallback.
    pub(crate) fn resolve<R: SnapshotRenderer>(
        &self,
        renderer: &R,
        instance: &mut ReadInstance,
    ) -> Option<SourceSnapshot> {
        let Some(transfer) = self.selected(renderer, instance) else {
            instance.binding = None;
            return None;
        };
        let uses_placement = !matches!(self.mapping, crate::effect::SourceMapping::Explicit(_));
        let key = ImportedVersion::new(self.source.id(), &transfer, uses_placement);
        if instance.binding.as_ref().map(|binding| binding.key) != Some(key) {
            let Some(mut held) = transfer.snapshot.held.clone() else {
                instance.binding = None;
                return None;
            };
            let reuse = instance
                .binding
                .as_ref()
                .filter(|binding| binding.key.same_pixels(key))
                .map(|binding| {
                    (
                        binding.textures.clone(),
                        binding.held.parts.clone(),
                        binding.pixels.clone(),
                    )
                });
            let (textures, pixels) = if let Some((textures, parts, pixels)) = reuse {
                // The publisher's placement can advance without changing
                // Vc. Keep this receiver's private storage partition while
                // adopting the new coherent placement metadata.
                held.parts = parts;
                (textures, pixels)
            } else if transfer.store == renderer.frames_of() {
                let Some((textures, local, version, pixels)) =
                    demand_snapshot(renderer, &self.source, None)
                else {
                    instance.binding = None;
                    return None;
                };
                let version = reader_version(version, uses_placement);
                if version != key.version || local != held {
                    instance.binding = None;
                    return None;
                }
                (textures, pixels)
            } else {
                let imported =
                    adopt_gpu_snapshot(renderer, &held, &transfer.snapshot).or_else(|| {
                        if transfer.snapshot.images.len() != held.parts.len() {
                            return None;
                        }
                        import_snapshot(renderer, &held, transfer.snapshot.images.as_ref())
                    });
                let Some((imported, textures)) = imported else {
                    instance.binding = None;
                    return None;
                };
                held = imported;
                let pixels = std::sync::Arc::new(crate::snapshot::Pixels::new(
                    key.version.content,
                    textures.clone(),
                    &held,
                ));
                (textures, pixels)
            };
            instance.binding = Some(ImportedBinding {
                key,
                textures,
                held,
                pixels,
            });
        }
        let binding = instance.binding.as_ref()?;
        let placement = resolved_placement(self.mapping, &binding.held, renderer.snapshots())?;
        Some(SourceSnapshot {
            textures: binding.textures.clone(),
            held: binding.held.clone(),
            pixels: binding.pixels.clone(),
            version: binding.key.version,
            placement,
        })
    }
}

/// Whether one transfer texture fits the real receiver and any narrower
/// receiver-only test limit.
pub(super) fn transfer_fits<R: SnapshotRenderer>(renderer: &R, size: Size<u32>) -> bool {
    renderer.fits(size)
        && crate::diagnostics::settings()
            .transfer_texture_size
            .is_none_or(|max| size.width <= max && size.height <= max)
}

/// Adopts a same-device GPU snapshot without CPU readback or upload.
/// When a simulated transfer size limit is narrower than a published part,
/// subdivides strictly on the GPU via sub-rectangle texture copies.
#[cfg(feature = "wgpu")]
fn adopt_gpu_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    held: &SourceHeld,
    snapshot: &crate::TransferSnapshot,
) -> Option<(SourceHeld, Vec<TextureCache>)> {
    let device_id = renderer.gpu_device_id()?;
    let gpu_images = snapshot.gpu_images.as_ref()?;
    if gpu_images.device_id != device_id || gpu_images.parts.len() != held.parts.len() {
        return None;
    }
    let mut parts = Vec::new();
    let mut textures = Vec::new();
    for (part, gpu_part) in held.parts.iter().copied().zip(gpu_images.parts.iter()) {
        if gpu_part.size != part.size
            || gpu_part.scale.to_bits() != held.scale.to_bits()
            || gpu_part.format != crate::CACHE_FORMAT
        {
            return None;
        }
        if transfer_fits(renderer, gpu_part.size) {
            textures.push(renderer.adopt_gpu_transfer_part(gpu_part)?);
            parts.push(part);
            continue;
        }
        for (child, crop) in repartition_part_rects(renderer, held, part, gpu_part.size)? {
            textures.push(renderer.adopt_gpu_transfer_subrect(gpu_part, crop)?);
            parts.push(child);
        }
    }
    let mut imported = held.clone();
    imported.parts = parts;
    Some((imported, textures))
}

#[cfg(not(feature = "wgpu"))]
fn adopt_gpu_snapshot<R: SnapshotRenderer>(
    _renderer: &R,
    _held: &SourceHeld,
    _snapshot: &crate::TransferSnapshot,
) -> Option<(SourceHeld, Vec<TextureCache>)> {
    None
}

/// Imports one foreign snapshot into the receiver's private texture
/// namespace. A publisher part larger than this receiver's device limit is
/// split directly from its canonical transfer bytes. Children own a
/// half-open partition of the same global texel lattice and retain the
/// source snapshot gutter, so changing device limits changes no sample.
pub(super) fn import_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    held: &SourceHeld,
    images: &[crate::TransferImage],
) -> Option<(SourceHeld, Vec<TextureCache>)> {
    if images.len() != held.parts.len() {
        return None;
    }
    let mut parts = Vec::new();
    let mut textures = Vec::new();
    for (part, image) in held.parts.iter().copied().zip(images) {
        let expected = usize::try_from(image.size.width)
            .ok()?
            .checked_mul(usize::try_from(image.size.height).ok()?)?
            .checked_mul(4)?;
        if image.size != part.size
            || image.scale.to_bits() != held.scale.to_bits()
            || image.bytes.len() != expected
        {
            return None;
        }
        if transfer_fits(renderer, image.size) {
            textures.push(renderer.import_transfer_image(image)?);
            parts.push(part);
            continue;
        }
        for (child, image) in repartition_transfer(renderer, held, part, image)? {
            textures.push(renderer.import_transfer_image(&image)?);
            parts.push(child);
        }
    }
    let mut imported = held.clone();
    imported.parts = parts;
    Some((imported, textures))
}

type TexelCrop = (u32, u32, u32, u32);

/// Receiver-side children of one source part: returns each child [`Part`]
/// paired with its `(x0, y0, x1, y1)` texel crop inside the parent part.
/// Ownership is split; stored texels overlap only by the sampling gutter
/// required at each new edge.
fn repartition_part_rects<R: SnapshotRenderer>(
    renderer: &R,
    held: &SourceHeld,
    part: Part,
    part_size: Size<u32>,
) -> Option<Vec<(Part, TexelCrop)>> {
    let owned = if part.own.is_some() {
        let gutter = SNAPSHOT_GUTTER;
        (
            gutter,
            gutter,
            part_size.width.checked_sub(gutter)?,
            part_size.height.checked_sub(gutter)?,
        )
    } else {
        (0, 0, part_size.width, part_size.height)
    };
    let mut pending = vec![owned];
    let mut children = Vec::new();
    while let Some((x0, y0, x1, y1)) = pending.pop() {
        let crop = (
            x0.saturating_sub(SNAPSHOT_GUTTER),
            y0.saturating_sub(SNAPSHOT_GUTTER),
            x1.saturating_add(SNAPSHOT_GUTTER).min(part_size.width),
            y1.saturating_add(SNAPSHOT_GUTTER).min(part_size.height),
        );
        let size = Size::new(crop.2 - crop.0, crop.3 - crop.1);
        if !transfer_fits(renderer, size) {
            let width = x1 - x0;
            let height = y1 - y0;
            if width >= height && width > 1 {
                let middle = x0 + width / 2;
                pending.push((middle, y0, x1, y1));
                pending.push((x0, y0, middle, y1));
            } else if height > 1 {
                let middle = y0 + height / 2;
                pending.push((x0, middle, x1, y1));
                pending.push((x0, y0, x1, middle));
            } else {
                crate::diagnostics::log_once!(
                    error,
                    "receiver texture limit cannot hold one source texel and its sampling gutter"
                );
                return None;
            }
            continue;
        }
        let grid = (
            part.grid.0.checked_add(i32::try_from(crop.0).ok()?)?,
            part.grid.1.checked_add(i32::try_from(crop.1).ok()?)?,
        );
        let own_grid = (
            part.grid.0.checked_add(i32::try_from(x0).ok()?)?,
            part.grid.1.checked_add(i32::try_from(y0).ok()?)?,
            part.grid.0.checked_add(i32::try_from(x1).ok()?)?,
            part.grid.1.checked_add(i32::try_from(y1).ok()?)?,
        );
        let at = |origin: f32, texel: i32| {
            (f64::from(origin) + f64::from(texel) / f64::from(held.scale)) as f32
        };
        children.push((
            Part {
                rect: Rectangle::new(
                    Point::new(at(held.extent.x, grid.0), at(held.extent.y, grid.1)),
                    Size::new(
                        (f64::from(size.width) / f64::from(held.scale)) as f32,
                        (f64::from(size.height) / f64::from(held.scale)) as f32,
                    ),
                ),
                size,
                own: Some([
                    at(held.extent.x, own_grid.0),
                    at(held.extent.y, own_grid.1),
                    at(held.extent.x, own_grid.2),
                    at(held.extent.y, own_grid.3),
                ]),
                grid,
            },
            crop,
        ));
    }
    Some(children)
}

/// Receiver-side children of one source part. Ownership is split; stored
/// texels overlap only by the sampling gutter required at each new edge.
pub(super) fn repartition_transfer<R: SnapshotRenderer>(
    renderer: &R,
    held: &SourceHeld,
    part: Part,
    image: &crate::TransferImage,
) -> Option<Vec<(Part, crate::TransferImage)>> {
    repartition_part_rects(renderer, held, part, image.size)?
        .into_iter()
        .map(|(child, crop)| Some((child, crop_transfer(image, crop)?)))
        .collect()
}

pub(super) fn crop_transfer(
    image: &crate::TransferImage,
    crop: (u32, u32, u32, u32),
) -> Option<crate::TransferImage> {
    let width = crop.2.checked_sub(crop.0)?;
    let height = crop.3.checked_sub(crop.1)?;
    let row = usize::try_from(width).ok()?.checked_mul(4)?;
    let source_row = usize::try_from(image.size.width).ok()?.checked_mul(4)?;
    let mut bytes = Vec::with_capacity(row.checked_mul(usize::try_from(height).ok()?)?);
    for y in crop.1..crop.3 {
        let start = usize::try_from(y)
            .ok()?
            .checked_mul(source_row)?
            .checked_add(usize::try_from(crop.0).ok()?.checked_mul(4)?)?;
        bytes.extend_from_slice(image.bytes.get(start..start.checked_add(row)?)?);
    }
    Some(crate::TransferImage {
        size: Size::new(width, height),
        scale: image.scale,
        encoding: image.encoding,
        bytes: std::sync::Arc::from(bytes),
    })
}

pub(super) const fn reader_version(
    version: SnapshotVersion,
    uses_placement: bool,
) -> SnapshotVersion {
    SnapshotVersion {
        placement: if uses_placement { version.placement } else { 0 },
        ..version
    }
}

/// Per-reader binding of a named source. Placement-dependent derivative state will be
/// added here rather than attached to the shared snapshot texture.
#[derive(Debug, Default)]
pub(crate) struct ReadInstance {
    pub(super) binding: Option<ImportedBinding>,
    pub(super) interest: Option<crate::PublicationInterest>,
    pub(super) invalid_mapping: bool,
    pub(super) foreign_as_drawn: bool,
    pub(super) ambiguity: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ImportedVersion {
    pub(super) source: TextureCacheId,
    pub(super) store: usize,
    pub(super) store_generation: u64,
    pub(super) claim_generation: Option<u64>,
    pub(super) version: SnapshotVersion,
}

impl ImportedVersion {
    pub(super) fn new(
        source: TextureCacheId,
        transfer: &crate::ResolvedTransfer,
        uses_placement: bool,
    ) -> Self {
        Self {
            source,
            store: transfer.store,
            store_generation: transfer.store_generation,
            claim_generation: transfer.claim_generation,
            version: reader_version(transfer.snapshot.version, uses_placement),
        }
    }

    /// Whether two adopted pairs name the same immutable pixels. Placement
    /// (Vp) may change independently and must update `held`/mapping without
    /// uploading the unchanged foreign images again.
    pub(super) fn same_pixels(self, other: Self) -> bool {
        self.source == other.source
            && self.store == other.store
            && self.store_generation == other.store_generation
            && self.claim_generation == other.claim_generation
            && self.version.generation == other.version.generation
            && self.version.content == other.version.content
    }
}

#[derive(Debug)]
pub(super) struct ImportedBinding {
    pub(super) key: ImportedVersion,
    pub(super) textures: Vec<TextureCache>,
    pub(super) held: SourceHeld,
    pub(super) pixels: std::sync::Arc<crate::snapshot::Pixels>,
}

/// One immutable published source version. Pixels, parts and source-space
/// placement are adopted as one unit at the frame boundary.
pub(crate) struct SourceSnapshot {
    pub(super) textures: Vec<TextureCache>,
    pub(super) held: SourceHeld,
    /// Retains this exact content version and its lazily built mip levels.
    pub(super) pixels: std::sync::Arc<crate::snapshot::Pixels>,
    pub(super) version: SnapshotVersion,
    pub(super) placement: ResolvedPlacement,
}

/// One read instance's mapping from stored source coordinates into the
/// reader's anchor space. It is placement state, never a shared
/// derivative/cache key.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResolvedPlacement {
    pub(crate) anchor: crate::effect::Anchor,
    pub(crate) source_to_anchor: Homography,
    pub(crate) source_clip: Option<Rectangle>,
    pub(crate) destination_clip: Option<Rectangle>,
}

pub(super) fn resolved_placement(
    mapping: crate::effect::SourceMapping,
    held: &SourceHeld,
    reader: &SnapshotStore,
) -> Option<ResolvedPlacement> {
    use crate::effect::{Anchor, SourceMapping};
    match mapping {
        SourceMapping::AsDrawn => Some(ResolvedPlacement {
            anchor: Anchor::Window,
            source_to_anchor: held.to_root,
            source_clip: None,
            destination_clip: None,
        }),
        SourceMapping::Explicit(mapping) => {
            // Public explicit mappings address source-local S, whose origin
            // is the source layout box. Snapshot parts retain the source's
            // layout coordinates so overflow can extend before S(0, 0);
            // carry the authored result into those stored coordinates only
            // at this consumer boundary.
            let from_stored = Homography::from(Affine::with_translation(Vector::new(
                -held.layout_origin.x,
                -held.layout_origin.y,
            )));
            let source_clip = mapping.source_clip().map(|clip| {
                Rectangle::new(
                    clip.position() + Vector::new(held.layout_origin.x, held.layout_origin.y),
                    clip.size(),
                )
            });
            Some(ResolvedPlacement {
                anchor: mapping.anchor(),
                source_to_anchor: mapping.reader_to_source().inverse()? * from_stored,
                source_clip,
                destination_clip: mapping.destination_clip(),
            })
        }
        SourceMapping::Desktop(origins) => {
            let reader_scale = reader.window_scale();
            if !reader_scale.is_finite()
                || reader_scale <= 0.0
                || !held.window_scale.is_finite()
                || held.window_scale <= 0.0
            {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            // form the desktop offset before narrowing to layout coordinates
            let reader_window = Homography::from(Affine::new(
                held.window_scale / reader_scale,
                0.0,
                0.0,
                held.window_scale / reader_scale,
                ((f64::from(origins.source.x) - f64::from(origins.reader.x))
                    / f64::from(reader_scale)) as f32,
                ((f64::from(origins.source.y) - f64::from(origins.reader.y))
                    / f64::from(reader_scale)) as f32,
            ));
            Some(ResolvedPlacement {
                anchor: Anchor::Window,
                source_to_anchor: reader_window * held.to_root,
                source_clip: None,
                destination_clip: None,
            })
        }
    }
}

/// Complete transportable source metadata. Exact pixel/content evidence
/// remains publisher-local; readers need only the immutable parts and the
/// placement paired with their Vc/Vp.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceHeld {
    pub(crate) extent: Rectangle,
    pub(crate) layout_origin: Point,
    pub(crate) scale: f32,
    /// Physical pixels per logical pixel of the completed source window.
    /// Independent of the snapshot's texel density (`scale`).
    pub(crate) window_scale: f32,
    pub(crate) parts: Vec<Part>,
    pub(crate) to_root: Homography,
    pub(crate) placed: bool,
    pub(crate) source_frame: u64,
}

impl From<&Held> for SourceHeld {
    fn from(held: &Held) -> Self {
        Self {
            extent: held.extent,
            layout_origin: held.layout_origin,
            scale: held.scale,
            window_scale: held.window_scale,
            parts: held.parts.clone(),
            to_root: held.to_root,
            placed: held.placed,
            source_frame: held.source_frame,
        }
    }
}

/// Opaque identity of the coherent content and placement version adopted by
/// one reader frame. Renderer implementations may compare or retain this token;
/// its components are assigned by the snapshot owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct SnapshotVersion {
    pub(crate) generation: u64,
    pub(crate) content: u64,
    pub(crate) placement: u64,
}

impl SourceSnapshot {
    /// Whether this snapshot's captured parts already cover `demand`.
    pub(crate) fn covers_demand(&self, demand: DemandRegion) -> bool {
        parts_cover_demand(
            &self.held.parts,
            self.held.extent,
            self.held.layout_origin,
            self.held.to_root,
            self.held.window_scale,
            self.held.scale,
            demand,
        )
    }

    /// Retains every immutable snapshot part for one logical Frosted read.
    /// The concrete backend resolves the current recording target when it
    /// enqueues the graph operation; allocation identities are never used as
    /// content or placement versions.
    pub(crate) fn frosted_input(
        &self,
        source: TextureCacheId,
        identity: TextureCacheId,
        quality: FilterQuality,
    ) -> crate::record::FrostedSnapshotInput {
        assert_eq!(
            self.textures.len(),
            self.held.parts.len(),
            "a published snapshot must retain one texture per canonical part"
        );
        let mut windows: Vec<_> = self
            .textures
            .iter()
            .zip(&self.held.parts)
            .map(|(cache, part)| crate::record::FrostedSnapshotWindow {
                cache: cache.clone(),
                size: part.size,
                grid: part.grid,
                owned: part.own,
            })
            .collect();
        if crate::diagnostics::settings().reverse_snapshot_windows {
            windows.reverse();
        }
        crate::record::FrostedSnapshotInput {
            source,
            identity,
            windows,
            pixels: std::sync::Arc::clone(&self.pixels),
            extent: self.held.extent,
            scale: self.held.scale,
            placement: self.placement,
            quality,
            version: self.version,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TiledSource {
    pub(super) node: Weak<Node>,
    pub(super) node_id: NodeId,
    /// From its layout space to the pixels it was last drawn into: the
    /// device's, or those of the texture `space` names when it was drawn
    /// inside a recording (a group's surface) — see [`resolve`].
    pub(super) to_device: Homography,
    pub(super) space: Option<(TextureCacheId, Size<u32>)>,
    /// The frame it was noted in (`TextureRenderer::frame`).
    pub(super) frame: u64,
    /// The drawing renderer's scale factor then: device pixels per logical
    /// pixel, for a layer drawn straight to the device (`to_root`).
    pub(super) device_scale: f32,
}

/// From `entry`'s layout space to the window's logical pixels, where the
/// frame that noted it drew it: a snapshot's placement, which a scale
/// change since does not move. Drawn straight to the device, its map is in
/// that frame's device pixels; drawn inside a recording, `resolve` carries
/// it through the recording's placement, which the store keeps in logical
/// pixels already.
pub(super) fn to_root<R: SnapshotRenderer>(
    renderer: &R,
    entry: &TiledSource,
) -> Option<Homography> {
    use iced_animate::transform::Affine;
    if entry.space.is_none() {
        let scale = entry.device_scale.max(f32::MIN_POSITIVE);
        return Some(
            Homography::from(Affine::with_scale(1.0 / scale, 1.0 / scale)) * entry.to_device,
        );
    }
    resolve(renderer, entry.to_device, entry.space)
}

/// Per-store UI-thread scene entries (`!Send` node handles). Keyed in
/// [`RUNTIMES`] by [`SnapshotStore::id`], holding only a [`Weak`](std::sync::Weak)
/// reference to the store's `Registry`. Entries are removed immediately in
/// [`SnapshotStore::drop`] on the owning thread and pruned lazily on access if
/// a store drops on another thread.
pub(super) struct ThreadSceneRuntime {
    pub(super) registry: std::sync::Weak<std::sync::Mutex<Registry>>,
    /// Every layer drawn lately by this store's renderer, by its own texture.
    pub(super) layers: std::collections::HashMap<TextureCacheId, TiledSource>,
    /// The 3D contexts drawn lately by this store's renderer, by their root's own texture.
    pub(super) contexts: std::collections::HashMap<TextureCacheId, ContextSource>,
    /// Snapshot sources whose widget state left the tree since this store's
    /// last boundary: kept until that store's next boundary takes them
    /// as last drawn, or until the store drops.
    pub(super) closing: std::collections::HashMap<TextureCacheId, Rc<Node>>,
}

impl ThreadSceneRuntime {
    /// Forgets the layer and context noted for `id` when node `node_id`
    /// drew them; a later layer sharing the cache keeps its own noting.
    fn forget_node(&mut self, id: TextureCacheId, node_id: NodeId) {
        if self
            .layers
            .get(&id)
            .is_some_and(|entry| entry.node_id == node_id)
        {
            let _ = self.layers.remove(&id);
        }
        if self
            .contexts
            .get(&id)
            .is_some_and(|context| context.node_id == node_id)
        {
            let _ = self.contexts.remove(&id);
        }
    }
}

thread_local! {
    /// Active stores' UI-thread scene runtimes on this thread. Zero strong
    /// references to any `SnapshotStore`; dead stores are pruned on access and
    /// removed eagerly on [`SnapshotStore::drop`].
    pub(super) static RUNTIMES: RefCell<std::collections::HashMap<usize, ThreadSceneRuntime>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Drops UI-thread runtime entries for any store whose `SnapshotStore` was
/// dropped (e.g. on another thread). Drops removed `ThreadSceneRuntime`s
/// outside the `RefCell` borrow so releasing `closing` nodes cannot re-enter.
pub(super) fn prune_runtimes() {
    let dead: Vec<ThreadSceneRuntime> = RUNTIMES
        .try_with(|runtimes| {
            let mut runtimes = runtimes.borrow_mut();
            let keys: Vec<usize> = runtimes
                .iter()
                .filter_map(|(&id, runtime)| (runtime.registry.strong_count() == 0).then_some(id))
                .collect();
            keys.into_iter()
                .filter_map(|id| runtimes.remove(&id))
                .collect()
        })
        .unwrap_or_default();
    drop(dead);
}

/// Ensures `snapshots` has a UI-thread runtime entry on this thread.
pub(super) fn ensure_runtime(snapshots: &SnapshotStore) {
    prune_runtimes();
    RUNTIMES.with(|runtimes| {
        let _ = runtimes
            .borrow_mut()
            .entry(snapshots.id)
            .or_insert_with(|| ThreadSceneRuntime {
                registry: std::sync::Arc::downgrade(&snapshots.registry),
                layers: std::collections::HashMap::new(),
                contexts: std::collections::HashMap::new(),
                closing: std::collections::HashMap::new(),
            });
    });
}

pub(super) fn with_store_runtime_mut<R>(
    snapshots: &SnapshotStore,
    f: impl FnOnce(&mut ThreadSceneRuntime) -> R,
) -> R {
    prune_runtimes();
    RUNTIMES.with(|runtimes| {
        let mut runtimes = runtimes.borrow_mut();
        let runtime = runtimes
            .entry(snapshots.id)
            .or_insert_with(|| ThreadSceneRuntime {
                registry: std::sync::Arc::downgrade(&snapshots.registry),
                layers: std::collections::HashMap::new(),
                contexts: std::collections::HashMap::new(),
                closing: std::collections::HashMap::new(),
            });
        f(runtime)
    })
}

pub(super) fn with_store_runtime<R>(
    store: usize,
    f: impl FnOnce(&ThreadSceneRuntime) -> R,
) -> Option<R> {
    prune_runtimes();
    RUNTIMES.with(|runtimes| runtimes.borrow().get(&store).map(f))
}

/// `node`'s widget state left the tree (`State`'s drop): if a live
/// renderer noted this node as the source, the node is kept for that
/// renderer's next boundary (`closing`), which takes it as last drawn
/// when a snapshot reads it (one that starts reading it at that boundary
/// too). Glass reading it live reads it as gone, as before: it is drawn
/// no more. The boundary lets it go.
///
/// Every store that noted the node but does not keep it forgets it here,
/// so the per-store maps hold only nodes in the tree or kept for a
/// boundary; a kept node's entries go when the boundary lets it go
/// (`release_closing_matching`).
pub(crate) fn left_tree(node: &Rc<Node>) {
    prune_runtimes();
    let id = node.own.borrow().id();
    let node_id = node.id;
    let Ok((kept, forgotten)) = RUNTIMES.try_with(|runtimes| {
        let runtimes = runtimes.borrow();
        let mut kept = Vec::new();
        let mut forgotten = Vec::new();
        for (&store, runtime) in runtimes.iter() {
            let layer = runtime
                .layers
                .get(&id)
                .is_some_and(|entry| entry.node_id == node_id);
            let context = runtime
                .contexts
                .get(&id)
                .is_some_and(|context| context.node_id == node_id);
            if !layer && !context {
                continue;
            }
            // Kept whether or not a snapshot reads it yet: a reader that
            // first appears in the same rebuild (a pane painted before its
            // source, which moved the source's widget state) must take it
            // as last drawn by its layer, not as a bare texture.
            if runtime.registry.strong_count() > 0 {
                kept.push(store);
            } else {
                forgotten.push(store);
            }
        }
        (kept, forgotten)
    }) else {
        return;
    };
    if kept.is_empty() && forgotten.is_empty() {
        return;
    }
    let _ = RUNTIMES.try_with(|runtimes| {
        let mut runtimes = runtimes.borrow_mut();
        for store in kept {
            if let Some(runtime) = runtimes.get_mut(&store) {
                let _ = runtime.closing.insert(id, Rc::clone(node));
            }
        }
        for store in forgotten {
            if let Some(runtime) = runtimes.get_mut(&store) {
                runtime.forget_node(id, node_id);
            }
        }
    });
}

/// How many sources store `store` drew are kept for its next boundary
/// (`closing`; `testing::closing_sources`).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn closing_sources(store: usize) -> usize {
    with_store_runtime(store, |runtime| runtime.closing.len()).unwrap_or(0)
}

/// Whether the source store `store` drew into `id` left the tree since
/// that store's last boundary (`closing`).
pub(super) fn is_closing(store: usize, id: TextureCacheId) -> bool {
    with_store_runtime(store, |runtime| runtime.closing.contains_key(&id)).unwrap_or(false)
}

/// After store `store`'s boundary: the sources that left the tree before it
/// were taken as last drawn, and are let go of. Dropped outside the
/// runtime's borrow.
pub(super) fn release_closing(store: usize) {
    release_closing_matching(store, |_, _, _| true);
}

/// An explicit frame can freeze feedback before iced reconciles the tree.
/// Its draw reset may release nodes last drawn before that freeze: the
/// snapshots already own their completed pixels. A node drawn this frame
/// still belongs to the next boundary, even if the caller resets again.
pub(crate) fn release_late_closing(store: usize, frame: u64) {
    release_closing_matching(store, |id, node, layers| {
        let layer_frame = layers
            .get(&id)
            .filter(|entry| entry.node_id == node.id)
            .map(|entry| entry.frame);
        let parts = node.context_state.parts.borrow();
        (layer_frame.is_some() || !parts.is_empty())
            && layer_frame != Some(frame)
            && parts.iter().all(|part| part.frame != frame)
    });
}

pub(super) fn release_closing_matching(
    store: usize,
    matches: impl Fn(
        TextureCacheId,
        &Rc<Node>,
        &std::collections::HashMap<TextureCacheId, TiledSource>,
    ) -> bool,
) {
    prune_runtimes();
    let released: Vec<Rc<Node>> = RUNTIMES.with(|runtimes| {
        let mut runtimes = runtimes.borrow_mut();
        let Some(runtime) = runtimes.get_mut(&store) else {
            return Vec::new();
        };
        let keys: Vec<TextureCacheId> = runtime
            .closing
            .iter()
            .filter_map(|(&id, node)| matches(id, node, &runtime.layers).then_some(id))
            .collect();
        let mut released = Vec::with_capacity(keys.len());
        for id in keys {
            if let Some(node) = runtime.closing.remove(&id) {
                runtime.forget_node(id, node.id);
                released.push(node);
            }
        }
        // Any noting whose node is gone (dropped without leaving through
        // `left_tree`, e.g. a store dropped on another thread) goes too.
        runtime
            .layers
            .retain(|_, entry| entry.node.strong_count() > 0);
        runtime
            .contexts
            .retain(|_, context| context.node.strong_count() > 0);
        released
    });
    drop(released);
}

/// Notes `node`, drawn under `map` (from its layout space to the current
/// space) now, so snapshot capture knows where and how it was drawn.
pub(super) fn note_for_glass<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &R,
    map: Matrix3d,
    own: &TextureCache,
) {
    // A snapshot can replay this layer before its own snapshot is taken
    // at the same boundary. Its recording has no window placement.
    if !crate::record::placing() {
        return;
    }
    node.lifecycle_state.drawn_by.set(renderer.frames_of());
    let scale = renderer.scale_factor();
    let to_device = in_own_pixels(
        renderer,
        Homography::from(
            iced_animate::transform::Affine::with_scale(scale, scale)
                * iced_animate::transform::Affine::from(renderer.transformation()),
        ) * map.flatten(),
    );
    let space = renderer.recording();
    let frame = renderer.frame();
    let source = TiledSource {
        node: Rc::downgrade(node),
        node_id: node.id,
        to_device,
        space,
        frame,
        device_scale: scale,
    };
    let id = own.id();
    with_store_runtime_mut(renderer.snapshots(), |runtime| {
        // Two layers sharing one explicit cache in a window is unsupported
        // (`TextureCache`): they would re-record each other's texture.
        if runtime
            .layers
            .get(&id)
            .is_some_and(|noted| noted.frame == frame && noted.node_id != node.id)
        {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                log::warn!(
                    "two layers share one TextureCache in the same window frame; \
                     each layer needs its own cache"
                );
            }
        }
        let direct = runtime
            .layers
            .get(&id)
            .is_some_and(|noted| noted.frame == frame && noted.space.is_none());
        if !(direct && space.is_some()) {
            let _ = runtime.layers.insert(id, source);
        }
    });
}

/// The layer drawn into `id` by the renderer of store `store`.
pub(super) fn layer_entry(store: usize, id: TextureCacheId) -> Option<TiledSource> {
    with_store_runtime(store, |runtime| runtime.layers.get(&id).cloned()).flatten()
}

/// The context drawn into `id` by the renderer of store `store`.
pub(super) fn context_entry(store: usize, id: TextureCacheId) -> Option<ContextSource> {
    with_store_runtime(store, |runtime| runtime.contexts.get(&id).cloned()).flatten()
}

/// The layer drawn into `id` by the reader's renderer (store `store`, the
/// reader's `Node::drawn_by`): never another renderer's, whatever order
/// the registry holds them in.
pub(super) fn reader_layer(store: usize, id: TextureCacheId) -> Option<TiledSource> {
    layer_entry(store, id)
}

/// Whether a renderer other than store `store`'s drew a live layer, or a
/// context, into `id`: a source of another window.
pub(super) fn drawn_elsewhere(store: usize, id: TextureCacheId) -> bool {
    prune_runtimes();
    RUNTIMES.with(|runtimes| {
        runtimes.borrow().iter().any(|(&other, runtime)| {
            other != store
                && (runtime
                    .layers
                    .get(&id)
                    .is_some_and(|entry| entry.node.strong_count() > 0)
                    || runtime
                        .contexts
                        .get(&id)
                        .is_some_and(|context| context.node.strong_count() > 0))
        })
    })
}

/// How many viewport tiles of `id` are currently held in `renderer`'s store
/// (`testing::held_tiles`).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn held_tiles<R: SnapshotRenderer>(renderer: &R, id: TextureCacheId) -> usize {
    let Some(node) = layer_entry(renderer.frames_of(), id).and_then(|s| s.node.upgrade()) else {
        return 0;
    };
    node.tile_state
        .tiles
        .borrow()
        .values()
        .filter(|tile| renderer.holds(&tile.cache))
        .count()
}

/// How many notings of what store `store` drew stand on this thread
/// (`testing::glass_registrations`).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn glass_registrations(store: usize) -> usize {
    with_store_runtime(store, |runtime| {
        runtime.layers.len() + runtime.contexts.len()
    })
    .unwrap_or(0)
}

/// Forgets `own` as a source of glass drawn by store `store`: that renderer
/// drew it nowhere this frame. Another renderer's notings of it stand.
pub(super) fn forget_for_glass(own: &TextureCache, store: usize) {
    if !crate::record::placing() {
        return;
    }
    let id = own.id();
    RUNTIMES.with(|runtimes| {
        if let Some(runtime) = runtimes.borrow_mut().get_mut(&store) {
            let _ = runtime.layers.remove(&id);
        }
    });
}

/// Forgets the context `node` established, if it did, as store `store`'s
/// renderer drew it: drawn now as anything but a context's root (flat, a
/// plane of another context, not at all), its old planes are no longer what
/// glass over it reads or what the pointer hits. Another renderer's context
/// of the same cache stands.
pub(super) fn forget_context(node: &Node, store: usize) {
    if !crate::record::placing() {
        return;
    }
    node.context_state.parts.borrow_mut().clear();
    if node.context_state.context.borrow_mut().take().is_some() {
        *node.context_state.captures.borrow_mut() = crate::pointer::Captures::default();
        let own = node.own.borrow().id();
        RUNTIMES.with(|runtimes| {
            if let Some(runtime) = runtimes.borrow_mut().get_mut(&store) {
                let _ = runtime.contexts.remove(&own);
            }
        });
    }
}

/// A context's root as glass reads it: where its planes were last drawn
/// (the planes themselves are the root's, `Node::context`, and go with it:
/// nothing here holds a texture), and that space's map to device pixels.
#[derive(Debug, Clone)]
pub(super) struct ContextSource {
    pub(super) node: Weak<Node>,
    pub(super) node_id: NodeId,
}

/// A context's root drawn into one recording (or straight to the device):
/// its planes there, the viewport they were drawn for, where that space
/// lies, and the surface glass reads that part from.
#[derive(Debug)]
pub(crate) struct ContextPart {
    pub(super) frame: u64,
    pub(super) planes: Vec<ContextPlane>,
    pub(super) viewport: Rectangle,
    /// Device texels per logical unit of the target this completed part was
    /// drawn into. A later reader boundary may already have adopted another
    /// window scale; the immutable source still belongs to this one.
    pub(super) scale: f32,
    pub(super) to_device: Homography,
    pub(super) space: Option<(TextureCacheId, Size<u32>)>,
}

/// The parts of a context as drawn last, in the space a pane is drawn in
/// (`back` takes device pixels there): each part's planes carried from its
/// own space, and the region the part shows there, as a polygon.
pub(super) fn context_pieces<R: SnapshotRenderer>(
    node: &Node,
    renderer: &R,
    back: iced_animate::transform::Affine,
) -> Vec<(Vec<ContextPlane>, ClipPolygon)> {
    let parts = node.context_state.parts.borrow();
    let mut pieces = Vec::new();
    for part in parts.iter() {
        let Some(extent) = context_extent(&part.planes, part.viewport) else {
            continue;
        };
        let Some(to_device) = resolve(renderer, part.to_device, part.space) else {
            continue;
        };
        let to_current = Homography::from(back) * to_device;
        let Some(shown) = ClipPolygon::mapped_rect(to_current, extent) else {
            continue;
        };
        let map = matrix_of_homography(to_current);
        let planes = part
            .planes
            .iter()
            .filter_map(|plane| {
                let mut plane = plane.clone();
                plane.carry(map);
                plane.clip = match &plane.clip {
                    Some(clip) => Some(clip.map_homography(to_current)?),
                    None => None,
                };
                Some(plane)
            })
            .collect();
        pieces.push((planes, shown));
    }
    pieces
}

/// A map noted while drawing (`to_pixels`, into the pixels of `space`'s
/// texture when it was drawn inside a recording, else the device's) carried
/// to device pixels: through where that texture was placed, its texels
/// first normalised. Noting it in a recording's own pixels and resolving it
/// at the read keeps glass right however the source is nested — a group's
/// surface composited later, or elsewhere. `None` if the texture was never
/// placed.
pub(super) fn resolve<R: SnapshotRenderer>(
    renderer: &R,
    to_pixels: Homography,
    space: Option<(TextureCacheId, Size<u32>)>,
) -> Option<Homography> {
    let Some((texture, size)) = space else {
        return Some(to_pixels);
    };
    let placement = renderer.placement_of(texture)?;
    let normalise = Homography::from(iced_animate::transform::Affine::with_scale(
        1.0 / size.width.max(1) as f32,
        1.0 / size.height.max(1) as f32,
    ));
    Some(placement * normalise * to_pixels)
}

/// The 3×3 map as a 4×4 one, its depth untouched.
pub(super) fn matrix_of_homography(map: Homography) -> Matrix3d {
    let h = map.to_array();
    Matrix3d::new([
        h[0], h[3], 0.0, h[6], //
        h[1], h[4], 0.0, h[7], //
        0.0, 0.0, 1.0, 0.0, //
        h[2], h[5], 0.0, h[8],
    ])
}

#[cfg(test)]
mod resolved_placement_tests {
    use super::*;
    use crate::record::InternalRenderer;

    fn reader(scale: f32) -> SnapshotStore {
        let store = SnapshotStore::new();
        store.set_window_scale(scale);
        store
    }

    fn held(to_root: Homography, window_scale: f32) -> SourceHeld {
        SourceHeld {
            extent: Rectangle::with_size(Size::new(1.0, 1.0)),
            layout_origin: Point::ORIGIN,
            window_scale,
            scale: 3.0,
            parts: Vec::new(),
            to_root,
            placed: true,
            source_frame: 1,
        }
    }

    #[test]
    fn desktop_mapping_uses_the_adopted_source_scale_and_placement() {
        let held = held(
            Homography::from(Affine::new(1.0, 0.0, 0.0, 1.0, 2.0, 3.0)),
            2.0,
        );
        let placement = resolved_placement(
            crate::effect::SourceMapping::Desktop(crate::effect::DesktopOrigins {
                source: Point::new(100.0, 200.0),
                reader: Point::new(108.0, 212.0),
            }),
            &held,
            &reader(4.0),
        )
        .unwrap();
        assert_eq!(placement.anchor, crate::effect::Anchor::Window);
        assert_eq!(
            placement.source_to_anchor.map_point(Point::new(4.0, 7.0)),
            Some(Point::new(1.0, 2.0))
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn desktop_mapping_inside_nested_recordings_uses_window_dpi() {
        use crate::TextureRenderer as _;
        use crate::effect::{DesktopOrigins, SourceMapping};
        let mut renderer = crate::testing::headless_tiny_skia();
        let size = Size::new(12, 12);
        renderer
            .begin_frame(crate::FrameTarget::new(size, 1.5).unwrap())
            .unwrap();
        let outer_record = renderer.record(&TextureCache::new(), size, 3.0, |outer| {
            let inner_record = outer.record(&TextureCache::new(), size, 4.0, |inner| {
                assert_eq!(inner.scale_factor(), 4.0);
                let placement = resolved_placement(
                    SourceMapping::Desktop(DesktopOrigins {
                        source: Point::ORIGIN,
                        reader: Point::ORIGIN,
                    }),
                    &held(Homography::IDENTITY, 2.0),
                    inner.snapshots(),
                )
                .unwrap();
                assert_eq!(
                    placement.source_to_anchor.map_point(Point::new(3.0, 6.0)),
                    Some(Point::new(4.0, 8.0))
                );
            });
            assert_eq!(inner_record, crate::Record::Fresh);
        });
        assert_eq!(outer_record, crate::Record::Fresh);
    }

    #[test]
    fn explicit_mapping_keeps_its_anchor_and_separate_clips() {
        let source = Rectangle::new(Point::new(1.0, 2.0), Size::new(3.0, 4.0));
        let destination = Rectangle::new(Point::new(5.0, 6.0), Size::new(7.0, 8.0));
        let mapping = crate::effect::Mapping::at_origin()
            .with_anchor(crate::effect::Anchor::Window)
            .with_source_clip(source)
            .with_destination_clip(destination);
        let placement = resolved_placement(
            crate::effect::SourceMapping::Explicit(mapping),
            &held(Homography::IDENTITY, 1.0),
            &reader(1.0),
        )
        .unwrap();
        assert_eq!(placement.source_to_anchor, Homography::IDENTITY);
        assert_eq!(placement.source_clip, Some(source));
        assert_eq!(placement.destination_clip, Some(destination));
    }

    #[test]
    fn explicit_mapping_uses_layout_origin_not_overflow_extent_origin() {
        let source = Rectangle::new(Point::new(-2.0, 3.0), Size::new(4.0, 5.0));
        let destination = Rectangle::new(Point::new(7.0, 8.0), Size::new(9.0, 10.0));
        let mapping = crate::effect::Mapping::at_origin()
            .with_source_clip(source)
            .with_destination_clip(destination);
        let mut held = held(Homography::IDENTITY, 1.0);
        held.extent = Rectangle::new(Point::new(-19.0, -23.0), Size::new(80.0, 90.0));
        held.layout_origin = Point::new(11.0, 13.0);

        let placement = resolved_placement(
            crate::effect::SourceMapping::Explicit(mapping),
            &held,
            &reader(1.0),
        )
        .unwrap();

        assert_eq!(
            placement.source_to_anchor.map_point(Point::new(13.0, 18.0)),
            Some(Point::new(2.0, 5.0)),
            "stored coordinates are relative to the layout origin in source-local space"
        );
        assert_eq!(
            placement.source_clip,
            Some(Rectangle::new(Point::new(9.0, 16.0), Size::new(4.0, 5.0))),
            "source clips share source-local S and are translated to stored coordinates"
        );
        assert_eq!(placement.destination_clip, Some(destination));
    }
}
