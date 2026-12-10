//! Named scroll and view timeline registry (CSS `scroll-timeline-name`,
//! `view-timeline-name`, and `animation-timeline`).

use std::borrow::Borrow;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use iced_core::Rectangle;

use super::scroll::{
    RegistrySignal, ScrollAxis, ScrollMetrics, ScrollTimeline, SlotState, TimelineSlot,
};
use super::view::{ViewInset, ViewMetrics, ViewTimeline};

/// Interned name of a timeline registered in a [`TimelineRegistry`].
///
/// Implements [`Borrow<str>`], so registry lookups and updates by `&str` never
/// allocate once the entry exists.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimelineName(Arc<str>);

impl TimelineName {
    /// Creates a timeline name from any string-like value.
    #[must_use]
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self(name.into())
    }

    /// The underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TimelineName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for TimelineName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for TimelineName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TimelineName {
    fn from(name: &str) -> Self {
        Self(Arc::from(name))
    }
}

impl From<String> for TimelineName {
    fn from(name: String) -> Self {
        Self(Arc::from(name))
    }
}

impl From<Arc<str>> for TimelineName {
    fn from(name: Arc<str>) -> Self {
        Self(name)
    }
}

/// One slot in the registry: `strong` is `Some` while a producer owns the
/// timeline, and `weak` keeps forward-referenced consumer handles connected
/// across registration, removal, and re-registration without leaking.
struct RegistryEntry {
    strong: Option<Arc<TimelineSlot>>,
    weak: Weak<TimelineSlot>,
}

struct RegistryInner {
    entries: Mutex<HashMap<TimelineName, RegistryEntry>>,
    signal: Arc<RegistrySignal>,
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A registry of named scroll and view timelines, cheap to clone.
///
/// Consumers request handles via [`scroll`](Self::scroll) or
/// [`view`](Self::view) at any time — even before the corresponding scroll
/// container or subject has mounted (forward references start inactive and
/// activate automatically once the producer reports metrics).
///
/// Producers publish state via [`update_scroll`](Self::update_scroll),
/// [`update_view`](Self::update_view), or [`attach_view`](Self::attach_view),
/// and clean up on unmount via [`deactivate`](Self::deactivate) or
/// [`remove`](Self::remove).
#[derive(Clone)]
pub struct TimelineRegistry(Arc<RegistryInner>);

impl Default for TimelineRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for TimelineRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = f.debug_struct("TimelineRegistry");
        match self.0.entries.try_lock() {
            Ok(entries) => {
                let registered = entries.values().filter(|e| e.strong.is_some()).count();
                out.field("registered", &registered)
                    .field("entries", &entries.len())
            }
            Err(_) => out.field("entries", &"<locked>"),
        };
        out.field("version", &self.version()).finish()
    }
}

impl TimelineRegistry {
    /// Creates an empty timeline registry.
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(RegistryInner {
            entries: Mutex::new(HashMap::new()),
            signal: Arc::new(RegistrySignal::new()),
        }))
    }

    fn fresh_slot(&self) -> Arc<TimelineSlot> {
        Arc::new(TimelineSlot::new(
            SlotState::Inactive,
            Some(Arc::clone(&self.0.signal)),
        ))
    }

    /// Looks up or creates a weak-referenced slot for consumer handles without
    /// marking the name as registered.
    fn get_or_create_weak(&self, name: impl Into<TimelineName>) -> Arc<TimelineSlot> {
        let name = name.into();
        let mut entries = locked(&self.0.entries);
        if let Some(entry) = entries.get_mut(name.as_str()) {
            if let Some(slot) = &entry.strong {
                return Arc::clone(slot);
            }
            if let Some(slot) = entry.weak.upgrade() {
                return slot;
            }
            let slot = self.fresh_slot();
            entry.weak = Arc::downgrade(&slot);
            return slot;
        }
        let slot = self.fresh_slot();
        let _ = entries.insert(
            name,
            RegistryEntry {
                strong: None,
                weak: Arc::downgrade(&slot),
            },
        );
        slot
    }

    /// Returns the live slot for `name` without inserting or promoting a
    /// strong registration.
    fn lookup_live_in(
        entries: &HashMap<TimelineName, RegistryEntry>,
        name: &str,
    ) -> Option<Arc<TimelineSlot>> {
        entries
            .get(name)
            .and_then(|entry| entry.strong.clone().or_else(|| entry.weak.upgrade()))
    }

    /// Zero-allocation weak lookup by `&str` within an already-locked table.
    fn get_or_create_weak_in(
        &self,
        entries: &mut HashMap<TimelineName, RegistryEntry>,
        name: &str,
    ) -> Arc<TimelineSlot> {
        if let Some(entry) = entries.get_mut(name) {
            if let Some(slot) = &entry.strong {
                return Arc::clone(slot);
            }
            if let Some(slot) = entry.weak.upgrade() {
                return slot;
            }
            let slot = self.fresh_slot();
            entry.weak = Arc::downgrade(&slot);
            return slot;
        }
        let slot = self.fresh_slot();
        let _ = entries.insert(
            TimelineName::from(name),
            RegistryEntry {
                strong: None,
                weak: Arc::downgrade(&slot),
            },
        );
        slot
    }

    /// Zero-allocation strong lookup by `&str` within an already-locked table,
    /// upgrading any existing forward-referenced weak slot so live consumer
    /// handles activate at once.
    fn get_or_create_strong_in(
        &self,
        entries: &mut HashMap<TimelineName, RegistryEntry>,
        name: &str,
    ) -> Arc<TimelineSlot> {
        if let Some(entry) = entries.get_mut(name) {
            if let Some(slot) = &entry.strong {
                return Arc::clone(slot);
            }
            let slot = entry.weak.upgrade().unwrap_or_else(|| self.fresh_slot());
            entry.strong = Some(Arc::clone(&slot));
            entry.weak = Arc::downgrade(&slot);
            return slot;
        }
        let slot = self.fresh_slot();
        let _ = entries.insert(
            TimelineName::from(name),
            RegistryEntry {
                strong: Some(Arc::clone(&slot)),
                weak: Arc::downgrade(&slot),
            },
        );
        slot
    }

    /// Zero-allocation strong lookup by `&str`, upgrading any existing
    /// forward-referenced weak slot so live consumer handles activate at once.
    fn get_or_create_strong(&self, name: &str) -> Arc<TimelineSlot> {
        let mut entries = locked(&self.0.entries);
        self.get_or_create_strong_in(&mut entries, name)
    }

    /// Returns a [`ScrollTimeline`] bound to `name` along `axis`.
    ///
    /// Safe to call before any producer registers `name`: the returned handle
    /// starts inactive and activates automatically when
    /// [`update_scroll`](Self::update_scroll) is called for `name`.
    #[must_use]
    pub fn scroll(&self, name: impl Into<TimelineName>, axis: ScrollAxis) -> ScrollTimeline {
        let slot = self.get_or_create_weak(name);
        ScrollTimeline::from_slot(slot, axis)
    }

    /// Returns a [`ViewTimeline`] bound to `name` along `axis`.
    ///
    /// Safe to call before any producer registers `name`: the returned handle
    /// starts inactive and activates automatically when
    /// [`update_view`](Self::update_view) or [`attach_view`](Self::attach_view)
    /// is called for `name`.
    #[must_use]
    pub fn view(&self, name: impl Into<TimelineName>, axis: ScrollAxis) -> ViewTimeline {
        let slot = self.get_or_create_weak(name);
        ViewTimeline::from_slot(slot, axis)
    }

    /// Registers or updates a named scroll timeline with `metrics`.
    ///
    /// Zero-allocation when `name` is already present. Returns `true` if and
    /// only if the slot's state bitwise-changed.
    #[allow(clippy::must_use_candidate)]
    pub fn update_scroll(&self, name: &str, metrics: ScrollMetrics) -> bool {
        let slot = self.get_or_create_strong(name);
        slot.set_state(SlotState::Scroll {
            axis: None,
            metrics,
        })
    }

    /// Registers or updates a named standalone view timeline with `metrics`.
    ///
    /// Zero-allocation when `name` is already present. Returns `true` if and
    /// only if the slot's state bitwise-changed.
    #[allow(clippy::must_use_candidate)]
    pub fn update_view(&self, name: &str, metrics: ViewMetrics) -> bool {
        let slot = self.get_or_create_strong(name);
        slot.set_state(SlotState::View {
            axis: None,
            metrics,
            override_handle_inset: false,
        })
    }

    /// Registers or updates a named view timeline attached to the named scroll
    /// timeline `scroller_name` for O(1) scroll propagation.
    ///
    /// Rejects self-references and cycles (returning `false` without mutating
    /// state). Returns `true` if and only if the slot's state bitwise-changed.
    #[allow(clippy::must_use_candidate)]
    pub fn attach_view(
        &self,
        name: &str,
        scroller_name: &str,
        axis: ScrollAxis,
        subject: Rectangle,
        inset: ViewInset,
    ) -> bool {
        if name == scroller_name {
            return false;
        }
        let mut entries = locked(&self.0.entries);
        // Check for cycles (and chain-depth limits) before mutating `entries`
        // so a rejected attachment never promotes `name` to a strong
        // registration.
        if let Some(existing_scroller) = Self::lookup_live_in(&entries, scroller_name) {
            let existing_slot = Self::lookup_live_in(&entries, name);
            if existing_scroller.references_slot(existing_slot.as_ref()) {
                return false;
            }
        }
        let slot = self.get_or_create_strong_in(&mut entries, name);
        let scroller = self.get_or_create_weak_in(&mut entries, scroller_name);
        slot.set_state(SlotState::AttachedView {
            axis: Some(axis),
            scroller,
            subject,
            inset: Some(inset),
            override_handle_inset: false,
        })
    }

    /// Marks the named timeline inactive while keeping its registration entry.
    ///
    /// Returns `true` if the slot's state changed from active to inactive.
    #[allow(clippy::must_use_candidate)]
    pub fn deactivate(&self, name: &str) -> bool {
        let slot = {
            let entries = locked(&self.0.entries);
            entries
                .get(name)
                .and_then(|entry| entry.strong.clone().or_else(|| entry.weak.upgrade()))
        };
        slot.is_some_and(|slot| slot.set_state(SlotState::Inactive))
    }

    /// Unregisters `name`: deactivates its slot, drops the registry's strong
    /// reference, and removes the map entry when no external handles remain.
    ///
    /// Existing consumer handles stay linked to the same slot via the weak
    /// entry and reactivate automatically if `name` is registered again later.
    /// Returns `true` if `name` was strongly registered.
    #[allow(clippy::must_use_candidate)]
    pub fn remove(&self, name: &str) -> bool {
        let mut entries = locked(&self.0.entries);
        let Some(entry) = entries.get_mut(name) else {
            return false;
        };
        let removed = entry.strong.take();
        let was_registered = removed.is_some();
        if let Some(slot) = removed {
            let _ = slot.set_state(SlotState::Inactive);
            drop(slot);
        } else if let Some(slot) = entry.weak.upgrade() {
            let _ = slot.set_state(SlotState::Inactive);
        }
        if entry.weak.strong_count() == 0 {
            let _ = entries.remove(name);
        }
        was_registered
    }

    /// Drops dead weak-only entries whose consumer handles have all been
    /// dropped.
    pub fn prune(&self) {
        let mut entries = locked(&self.0.entries);
        entries.retain(|_, entry| entry.strong.is_some() || entry.weak.strong_count() > 0);
    }

    /// Returns `true` if `name` currently has a strong producer registration
    /// (false for forward-referenced-only or removed names).
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        let entries = locked(&self.0.entries);
        entries
            .get(name)
            .is_some_and(|entry| entry.strong.is_some())
    }

    /// Monotonic counter incremented whenever any registered timeline in this
    /// registry bitwise-changes state.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.0.signal.version()
    }

    /// Atomically reads and clears the layout-invalidation flag set when a
    /// [`Tier::Layout`](crate::Tier::Layout) timeline in this registry changes.
    pub(crate) fn take_layout_dirty(&self) -> bool {
        self.0.signal.take_layout_dirty()
    }
}
