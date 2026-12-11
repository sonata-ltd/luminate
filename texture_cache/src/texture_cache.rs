//! Caller-owned invalidation handle for a cached texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn advance_raw(counter: &AtomicU64, kind: &str) -> u64 {
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
            value.checked_add(1)
        })
        .unwrap_or_else(|_| panic!("texture cache {kind} space exhausted"))
}

fn advance(counter: &AtomicU64, kind: &str) -> u64 {
    let previous = advance_raw(counter, kind);
    crate::node::scene_changed();
    previous
}

/// Unique identity of a [`TextureCache`]; shared by all its clones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureCacheId(u64);

impl TextureCacheId {
    /// Internal total-ordering key for canonical set storage without exposing
    /// public ordering semantics on [`TextureCacheId`].
    pub(crate) const fn sort_key(self) -> u64 {
        self.0
    }

    /// Synthetic deterministic identity for direct low-level `draw_frosted`
    /// panes that do not hold a widget-owned [`TextureCache`] handle. Setting
    /// the high bit guarantees disjointness from `NEXT_ID` (which starts at 1).
    pub(crate) const fn synthetic(tag: u64) -> Self {
        Self(tag | (1_u64 << 63))
    }
}

#[cfg(test)]
thread_local! {
    /// Runs inside `take_damage`, standing for another thread: tests only.
    static TAKE_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        std::cell::RefCell::new(None);
}

/// Regions a cache keeps before counting as invalidated whole.
const MAX_REGIONS: usize = 64;

impl std::fmt::Display for TextureCacheId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cache#{}", self.0)
    }
}

#[derive(Debug)]
pub(crate) struct Inner {
    /// Generation last observed by any recording (the public invalidation flag).
    observed: AtomicU64,
    generation: AtomicU64,
    records: AtomicU64,
    /// Consecutive regional invalidations ending at `generation`. A whole
    /// invalidation clears the history. An observer older than the retained
    /// suffix redraws everything. Reads and generation changes share this lock.
    damage: std::sync::Mutex<VecDeque<iced_core::Rectangle>>,
    /// Whether a pane of glass ever read this cache: a layer under it, or
    /// inside it, then draws its content in full (see `crate::discovery`).
    /// A returning reader can sample an offscreen repaint from the last
    /// completed frame, before the source draws again with renewed demand.
    glass_source: AtomicBool,
}

/// A handle to a cached texture. Cloning shares the same cache.
///
/// A new cache starts invalidated so its first draw records. Call
/// [`invalidate`](Self::invalidate) whenever the cached content changed
/// without an event; size and scale changes are detected by the renderer,
/// and [`Layer`](crate::Layer) invalidates on its own when the content
/// reacts to an event.
///
/// # One writer per renderer publication
///
/// A handle identifies one logical source. Clone it to hold the same handle
/// in several places (application state and a subscription, say). Within one
/// renderer publication, do not drive it from two `Layer` widgets: they
/// re-record the same store entry whenever their sizes differ, and whichever
/// draws last wins.
///
/// Different window renderers may intentionally publish the same handle.
/// Their store entries, placements and generations are independent. A named
/// reader resolves the sole publisher or selects an explicit
/// [`Publisher`](crate::effect::Publisher); several live publishers without
/// an explicit selection are ambiguous and read transparently with a
/// diagnostic, never by registration order.
///
/// [`Frosted`](crate::Frosted) is the exception that is not one: it only
/// *reads* the texture a `Cached` wrote, never records into it, so a handle
/// driven by one `Cached` and read by any number of panes of glass is
/// exactly the intended use. The rule above is about two *writers* fighting
/// over the same texture; a reader that never writes cannot be one of them,
/// however many of them there are.
///
/// # Memory
///
/// The GPU texture (or CPU pixmap) behind a cache is released at the start of
/// the next presented frame (or the next headless screenshot) once its last
/// handle is dropped. Store handles where the lifetime of the content is:
/// application state for a long-lived panel, widget state for something that
/// comes and goes.
///
/// A [`Layer`](crate::Layer) removed from the widget tree drops its own
/// handles (its state's, and those of the scene's node, once the layer
/// around has found its members again — that frame); its texture goes at
/// the first frame boundary after the *last* handle, an application's
/// included, is dropped. While handles live, layer textures and uploaded
/// alpha masks that go unused for a whole frame — a scrolled-past row whose
/// widget stays mounted in iced's tree, a layer drawn live or in tiles, a
/// member a culled pass of the layer around no longer found, or a surface no
/// longer drawn — are evicted at the next frame boundary; the handle stays
/// valid and re-records seamlessly on demand when the layer next becomes
/// visible.
///
/// Each store also enforces a default 256 MiB per-store byte budget over
/// retained RGBA8 textures via least-recently-used eviction at frame
/// boundaries, never evicting textures touched in the frame that just ended
/// or explicitly pinned by an active glass read or publication.
///
/// The exact rule. The store stamps a texture with the frame it was last
/// recorded, composited or read in (glass, a context, a reduction, a
/// placement, or an active scene visit); a frame boundary (a `present` or a
/// screenshot, before the frame drawn is rendered) frees an evictable texture
/// whose stamp is older than the frame that just ended — one nothing used
/// throughout that frame. What the frame drew holds its own references (GPU
/// views, CPU handles), so freeing never takes anything from work already
/// drawn. Making a texture evictable does not touch its stamp: a texture used
/// earlier in the frame it becomes evictable in stays past that frame's
/// boundary.
///
/// Out of view, a member is *kept* or *released* by whether the pass that
/// finds the members of the layer around reaches it:
///
/// * Kept, its textures held as its way of drawing holds them: every member of a layer traversed
///   in full (the default, or content not reporting how it draws); under
///   culled discovery, a member whose layout box is in the culled viewport
///   (in view, or on the way to a member in view), or whose transformed
///   footprint is in view, though its box is not.
/// * Released: a member a culled pass does not reach. Its textures, its
///   members', and their prefiltered levels, glass inputs and tiles become
///   evictable, and go by the rule above — at the boundary of the frame the
///   pass ran in when nothing used them in it, later if something did (a
///   pane of glass reading it). Drawn again, it records what was freed
///   before anything reads it; its handles stay valid throughout.
///
/// Selection goes by where a member shows now: its attachment from the
/// pass's own position, its picture as written when it was last updated,
/// and, when its transform stands still, a change of that picture finds
/// the members again in that frame. While its transform moves, no change
/// finds them again (the picture before drawing is sampled at another
/// moment than the one drawn): it stays a member, kept, until it stands
/// still and the next pass refreshes the selection.
///
/// # Examples
///
/// ```no_run
/// use iced::widget::text;
/// use iced_texture_cache::{Layer, TextureCache};
///
/// struct App { cache: TextureCache }
///
/// impl App {
///     fn view(&self) -> iced_texture_cache::Element<'_, ()> {
///         Layer::with_cache(self.cache.clone(), text("expensive")).into()
///     }
///
///     fn content_changed(&mut self) {
///         // Something changed without an event reaching the subtree.
///         self.cache.invalidate();
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct TextureCache {
    id: TextureCacheId,
    inner: Arc<Inner>,
    /// A widget tree tracks its own draw even when another window draws first.
    observed: Option<Arc<AtomicU64>>,
}

impl TextureCache {
    /// Creates a new, invalidated cache with a fresh identity.
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: TextureCacheId(advance_raw(&NEXT_ID, "identity")),
            inner: Arc::new(Inner {
                observed: AtomicU64::new(0),
                generation: AtomicU64::new(1),
                records: AtomicU64::new(0),
                damage: std::sync::Mutex::default(),
                glass_source: AtomicBool::new(false),
            }),
            observed: None,
        }
    }

    /// Whether this is the only handle to the cache: no clone anywhere
    /// else holds it (a snapshot tile no reader or transfer holds).
    pub(crate) fn is_sole_handle(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }

    /// Notes that a pane of glass reads this cache.
    pub(crate) fn mark_glass_source(&self) {
        self.inner.glass_source.store(true, Ordering::Release);
    }

    /// Whether a pane of glass ever read this cache.
    pub(crate) fn is_glass_source(&self) -> bool {
        self.inner.glass_source.load(Ordering::Acquire)
    }

    /// The identity shared by every clone of this handle.
    #[must_use]
    pub fn id(&self) -> TextureCacheId {
        self.id
    }

    /// Marks the cached content stale; the next draw re-records it.
    pub fn invalidate(&self) {
        let mut damage = self.damage();
        damage.clear();
        let _ = advance(&self.inner.generation, "generation");
    }

    /// Marks only `rect` of the cached content stale, in the layout space of
    /// the layer the cache belongs to (the space its content is laid out
    /// in). A layer recorded in tiles re-draws only the tiles and the
    /// full-resolution areas `rect` overlaps; a layer in one texture records
    /// it whole, as [`invalidate`](Self::invalidate) does. Rectangles given
    /// before the next record add up; an `invalidate` in between makes it
    /// everything again.
    pub fn invalidate_region(&self, rect: iced_core::Rectangle) {
        let mut damage = self.damage();
        if damage.len() == MAX_REGIONS {
            damage.pop_front();
        }
        damage.push_back(rect);
        let _ = advance(&self.inner.generation, "generation");
    }

    fn damage(&self) -> std::sync::MutexGuard<'_, VecDeque<iced_core::Rectangle>> {
        self.inner
            .damage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Another widget tree drawing this cache, with its own observation cursor.
    pub(crate) fn for_layer(&self) -> Self {
        Self {
            observed: Some(Arc::new(AtomicU64::new(0))),
            ..self.clone()
        }
    }

    /// Re-record this layer after a renderer-local input changed. Generation
    /// zero predates the initial whole invalidation, so a tiled layer also
    /// treats its entire recording as stale. Other trees retain their cursors.
    pub(crate) fn invalidate_layer_recording(&self) {
        self.observed().store(0, Ordering::Release);
        crate::node::scene_changed();
    }

    fn observed(&self) -> &AtomicU64 {
        self.observed.as_deref().unwrap_or(&self.inner.observed)
    }

    fn observe(&self, generation: u64) -> u64 {
        let previous = self.observed().swap(generation, Ordering::AcqRel);
        if self.observed.is_some() {
            self.inner.observed.store(generation, Ordering::Release);
        }
        if previous != generation {
            crate::node::scene_changed();
        }
        previous
    }

    fn regions_since(
        damage: &VecDeque<iced_core::Rectangle>,
        elapsed: u64,
    ) -> Option<Vec<iced_core::Rectangle>> {
        let count = usize::try_from(elapsed).ok()?;
        let start = damage.len().checked_sub(count)?;
        Some(damage.range(start..).copied().collect())
    }

    /// Changes since this ancestor last propagated them, even if another
    /// window already propagated or recorded the same changes.
    #[allow(clippy::option_option)]
    pub(crate) fn damage_since(&self, seen: &mut u64) -> Option<Option<Vec<iced_core::Rectangle>>> {
        if *seen == self.generation() {
            return None;
        }
        let damage = self.damage();
        let generation = self.generation();
        let elapsed = generation - std::mem::replace(seen, generation);
        Some(Self::regions_since(&damage, elapsed))
    }

    #[cfg(test)]
    pub(crate) fn damage_regions(&self) -> Option<Vec<iced_core::Rectangle>> {
        let damage = self.damage();
        Self::regions_since(
            &damage,
            self.generation() - self.observed().load(Ordering::Acquire),
        )
    }

    #[allow(clippy::option_option)]
    pub(crate) fn take_damage(&self) -> Option<Option<Vec<iced_core::Rectangle>>> {
        #[cfg(test)]
        TAKE_HOOK.with(|hook| {
            if let Some(hook) = hook.borrow_mut().as_mut() {
                hook();
            }
        });
        let damage = self.damage();
        let generation = self.generation();
        let previous = self.observe(generation);
        (previous != generation).then(|| Self::regions_since(&damage, generation - previous))
    }

    /// Whether an invalidation is pending. On an application-owned handle a
    /// record in any window clears this flag. Each store also checks the
    /// generation of its own texture before reuse.
    #[must_use]
    pub fn is_invalidated(&self) -> bool {
        self.observed().load(Ordering::Acquire) != self.generation()
    }

    /// Number of whole or regional invalidations,
    /// plus one for the initial invalidation. Never decreases; consuming the
    /// flag by recording does not change it. Nested caches use it to
    /// propagate an invalidation to their ancestors exactly once.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Number of times this cache has been rasterized. Diagnostics only.
    #[must_use]
    pub fn record_count(&self) -> u64 {
        self.inner.records.load(Ordering::Acquire)
    }

    /// Clears the invalidation flag and returns whether it was set.
    ///
    /// A widget that records through [`TextureRenderer::record`](crate::TextureRenderer::record)
    /// never needs it (the renderer consumes the flag); it is for a widget
    /// that keeps the result of an invalidation itself.
    #[must_use]
    pub fn take_invalidated(&self) -> bool {
        self.take_generation().1
    }

    /// Snapshot the generation before recording. Each store commits this
    /// value with its pixels, so an invalidation during draw stays pending.
    pub(crate) fn take_generation(&self) -> (u64, bool) {
        let _damage = self.damage();
        let generation = self.generation();
        (generation, self.observe(generation) != generation)
    }

    /// Counts one rasterization (see [`record_count`](Self::record_count)):
    /// once per `Record::Fresh`.
    pub(crate) fn note_record(&self) {
        let _ = advance(&self.inner.records, "record version");
    }

    pub(crate) fn liveness(&self) -> Weak<Inner> {
        Arc::downgrade(&self.inner)
    }

    /// A handle to the cache `id` whose liveness is `inner`, while any
    /// other handle to it lives: what a store hands canonical glass to
    /// composite the texture it reads (`record::GlassRead`).
    pub(crate) fn from_weak(id: TextureCacheId, inner: &Weak<Inner>) -> Option<Self> {
        Some(Self {
            id,
            inner: inner.upgrade()?,
            observed: None,
        })
    }
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for TextureCache {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for TextureCache {}

impl std::hash::Hash for TextureCache {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An `invalidate` that lands while a renderer takes the damage of a
    /// region invalidation is never lost: either that take reports the
    /// whole, or the next one does. The hook stands for the other thread:
    /// with the take in two halves it ran between them (and the whole was
    /// lost); now the take is one transition, and the hook runs just before
    /// it.
    #[test]
    fn a_whole_invalidation_during_a_take_is_never_lost() {
        let cache = TextureCache::new();
        let _ = cache.take_damage();
        cache.invalidate_region(iced_core::Rectangle::new(
            iced_core::Point::ORIGIN,
            iced_core::Size::new(4.0, 4.0),
        ));
        let other = cache.clone();
        TAKE_HOOK.with(|hook| *hook.borrow_mut() = Some(Box::new(move || other.invalidate())));
        let first = cache.take_damage();
        TAKE_HOOK.with(|hook| *hook.borrow_mut() = None);
        let second = cache.take_damage();
        assert!(
            first == Some(None) || second == Some(None),
            "the whole invalidation was lost: {first:?} then {second:?}"
        );
    }

    #[test]
    fn each_layer_observes_its_own_pending_regions() {
        let cache = TextureCache::new();
        let fast = cache.for_layer();
        let slow = cache.for_layer();
        assert_eq!(fast.take_damage(), Some(None));
        assert_eq!(slow.take_damage(), Some(None));
        for n in 0..=MAX_REGIONS {
            let rect = iced_core::Rectangle::new(
                iced_core::Point::new(n as f32, 0.),
                iced_core::Size::UNIT,
            );
            cache.invalidate_region(rect);
            assert_eq!(fast.take_damage(), Some(Some(vec![rect])));
        }
        assert_eq!(
            slow.take_damage(),
            Some(None),
            "older than the regional history"
        );
        cache.invalidate();
        let rect = iced_core::Rectangle::with_size(iced_core::Size::UNIT);
        assert_eq!(fast.take_damage(), Some(None));
        cache.invalidate_region(rect);
        assert_eq!(fast.take_damage(), Some(Some(vec![rect])));
        assert_eq!(
            slow.take_damage(),
            Some(None),
            "a later region cannot hide the whole invalidation"
        );
        drop(cache);
        assert_eq!(slow.take_damage(), None);
    }

    #[test]
    fn a_changed_reader_input_only_stales_its_own_recording() {
        let cache = TextureCache::new();
        let reader = cache.for_layer();
        let other = cache.for_layer();
        assert_eq!(reader.take_damage(), Some(None));
        assert_eq!(other.take_damage(), Some(None));
        let rect = iced_core::Rectangle::with_size(iced_core::Size::UNIT);
        cache.invalidate_region(rect);

        let generation = cache.generation();
        reader.invalidate_layer_recording();
        assert_eq!(cache.generation(), generation);
        assert_eq!(reader.take_damage(), Some(None));
        assert_eq!(other.take_damage(), Some(Some(vec![rect])));
        assert_eq!(reader.take_damage(), None);
    }

    #[test]
    fn new_cache_starts_invalidated() {
        let cache = TextureCache::new();
        assert!(cache.is_invalidated());
        assert_eq!(cache.record_count(), 0);
    }

    #[test]
    fn take_invalidated_clears_flag_once() {
        let cache = TextureCache::new();
        assert!(cache.take_invalidated());
        assert!(!cache.take_invalidated());
        assert!(!cache.is_invalidated());
    }

    #[test]
    fn clones_share_state_and_ids_are_unique() {
        let a = TextureCache::new();
        let b = a.clone();
        let c = TextureCache::new();
        let _ = a.take_invalidated();
        assert!(!b.is_invalidated());
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.id(), b.id());
    }

    #[test]
    fn liveness_dies_when_all_handles_drop() {
        let a = TextureCache::new();
        let weak = a.liveness();
        let b = a.clone();
        drop(a);
        assert!(weak.upgrade().is_some());
        drop(b);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn record_count_is_per_cache() {
        let a = TextureCache::new();
        let b = a.clone();
        a.note_record();
        a.note_record();
        assert_eq!(b.record_count(), 2);
        assert_eq!(TextureCache::new().record_count(), 0);
    }

    #[test]
    fn identities_and_versions_stop_before_wraparound() {
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(advance(&counter, "test"), u64::MAX - 1);
        assert!(std::panic::catch_unwind(|| advance(&counter, "test")).is_err());
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn invalidate_bumps_the_generation_every_time() {
        let cache = TextureCache::new();
        let fresh = cache.generation();
        assert!(fresh >= 1, "a new cache has already been invalidated once");
        cache.invalidate();
        assert_eq!(cache.generation(), fresh + 1);
        // Already invalidated: still bumps, so a pending invalidation of a
        // hidden cache reaches its ancestors exactly once more.
        cache.invalidate();
        assert_eq!(cache.generation(), fresh + 2);
        let _ = cache.take_invalidated();
        assert_eq!(
            cache.generation(),
            fresh + 2,
            "consuming the flag is not a change"
        );
    }

    #[test]
    fn id_displays_with_its_number_and_clones_share_it() {
        let a = TextureCache::new();
        let b = a.clone();
        assert_eq!(a.id(), b.id());
        assert!(a.id().to_string().starts_with("cache#"));
        let _: TextureCacheId = a.id();
    }
}
