//! Scroll-progress timelines (CSS Scroll-Driven Animations Level 1 §3) and
//! the shared lock-free slot backing scroll and view timelines.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use arc_swap::ArcSwap;
use iced_core::{Rectangle, Size, Vector};

use super::view::{AnimationRange, ViewInset, ViewMetrics};
use super::{TimelinePhase, TimelineSample};
use crate::Tier;
use crate::track::UNMARKED;
use crate::values::LengthPercentage;

/// Which axis of a scroll container a timeline tracks (CSS Scroll-Driven
/// Animations Level 1 §3.1). A closed CSS keyword set.
///
/// In iced's horizontal-tb writing mode, [`Block`](Self::Block) resolves to
/// the vertical axis ([`Y`](Self::Y)) and [`Inline`](Self::Inline) resolves to
/// the horizontal axis ([`X`](Self::X)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScrollAxis {
    /// Block progression axis (vertical in horizontal-tb, the default).
    #[default]
    Block,
    /// Inline progression axis (horizontal in horizontal-tb).
    Inline,
    /// Physical horizontal axis.
    X,
    /// Physical vertical axis.
    Y,
}

impl ScrollAxis {
    /// Whether this axis tracks the vertical coordinate (`y` / `height`).
    pub(crate) const fn is_vertical(self) -> bool {
        matches!(self, Self::Block | Self::Y)
    }
}

/// Snapshot of a scroll container's current scroll offset, content extent, and
/// viewport extent in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScrollMetrics {
    /// Current scroll offset along each axis (logical pixels).
    pub offset: Vector,
    /// Total scrollable content dimensions (logical pixels).
    pub content_size: Size,
    /// Visible scrollport dimensions (logical pixels).
    pub viewport_size: Size,
}

impl ScrollMetrics {
    /// Creates metrics from an explicit offset, content size, and viewport size.
    #[must_use]
    pub const fn new(offset: Vector, content_size: Size, viewport_size: Size) -> Self {
        Self {
            offset,
            content_size,
            viewport_size,
        }
    }

    /// Creates vertical-only scroll metrics (`x = 0`, `width = 0`).
    #[must_use]
    pub const fn vertical(offset: f32, content_height: f32, viewport_height: f32) -> Self {
        Self {
            offset: Vector::new(0.0, offset),
            content_size: Size::new(0.0, content_height),
            viewport_size: Size::new(0.0, viewport_height),
        }
    }

    /// Creates horizontal-only scroll metrics (`y = 0`, `height = 0`).
    #[must_use]
    pub const fn horizontal(offset: f32, content_width: f32, viewport_width: f32) -> Self {
        Self {
            offset: Vector::new(offset, 0.0),
            content_size: Size::new(content_width, 0.0),
            viewport_size: Size::new(viewport_width, 0.0),
        }
    }

    /// Bitwise equality across every scalar field (treats `NaN` bit patterns
    /// as equal to themselves and distinguishes `+0.0` from `-0.0`).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.offset.x.to_bits() == other.offset.x.to_bits()
            && self.offset.y.to_bits() == other.offset.y.to_bits()
            && self.content_size.width.to_bits() == other.content_size.width.to_bits()
            && self.content_size.height.to_bits() == other.content_size.height.to_bits()
            && self.viewport_size.width.to_bits() == other.viewport_size.width.to_bits()
            && self.viewport_size.height.to_bits() == other.viewport_size.height.to_bits()
    }

    /// Extracts `(offset, content_len, viewport_len)` along `axis` in `f32`.
    pub(crate) fn axis_scalars_f32(self, axis: ScrollAxis) -> (f32, f32, f32) {
        if axis.is_vertical() {
            (
                self.offset.y,
                self.content_size.height,
                self.viewport_size.height,
            )
        } else {
            (
                self.offset.x,
                self.content_size.width,
                self.viewport_size.width,
            )
        }
    }

    /// Extracts `(offset, content_len, viewport_len)` along `axis` in `f64`.
    pub(crate) fn axis_scalars(self, axis: ScrollAxis) -> (f64, f64, f64) {
        let (offset, content_len, viewport_len) = self.axis_scalars_f32(axis);
        (
            f64::from(offset),
            f64::from(content_len),
            f64::from(viewport_len),
        )
    }
}

/// Bitwise equality on two [`Rectangle`]s.
pub(crate) fn rect_exact_eq(a: Rectangle, b: Rectangle) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.width.to_bits() == b.width.to_bits()
        && a.height.to_bits() == b.height.to_bits()
}

/// Shared invalidation counters owned by a [`TimelineRegistry`](super::TimelineRegistry).
#[derive(Debug, Default)]
pub(crate) struct RegistrySignal {
    version: AtomicU64,
    layout_dirty: AtomicBool,
}

impl RegistrySignal {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn notify(&self, is_layout: bool) {
        let _ = self.version.fetch_add(1, Ordering::Release);
        if is_layout {
            self.layout_dirty.store(true, Ordering::Release);
        }
    }

    pub(crate) fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    pub(crate) fn take_layout_dirty(&self) -> bool {
        self.layout_dirty.swap(false, Ordering::AcqRel)
    }
}

/// Immutable payload stored inside a lock-free [`TimelineSlot`].
#[derive(Debug)]
pub(crate) enum SlotState {
    Inactive,
    Scroll {
        axis: Option<ScrollAxis>,
        metrics: ScrollMetrics,
    },
    View {
        axis: Option<ScrollAxis>,
        metrics: ViewMetrics,
        /// `true` when `metrics.inset` came from `set_subject_with_inset` and
        /// therefore overrides a builder-level `with_inset`.
        override_handle_inset: bool,
    },
    AttachedView {
        axis: Option<ScrollAxis>,
        scroller: Arc<TimelineSlot>,
        subject: Rectangle,
        /// `None` uses the `ViewTimeline` handle's configured inset.
        inset: Option<ViewInset>,
        /// `true` when `inset` came from `set_subject_with_inset` and therefore
        /// overrides a builder-level `with_inset`.
        override_handle_inset: bool,
    },
}

impl SlotState {
    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Inactive, Self::Inactive) => true,
            (
                Self::Scroll {
                    axis: a1,
                    metrics: m1,
                },
                Self::Scroll {
                    axis: a2,
                    metrics: m2,
                },
            ) => a1 == a2 && m1.exact_eq(m2),
            (
                Self::View {
                    axis: a1,
                    metrics: m1,
                    override_handle_inset: o1,
                },
                Self::View {
                    axis: a2,
                    metrics: m2,
                    override_handle_inset: o2,
                },
            ) => a1 == a2 && m1.exact_eq(m2) && o1 == o2,
            (
                Self::AttachedView {
                    axis: a1,
                    scroller: s1,
                    subject: r1,
                    inset: i1,
                    override_handle_inset: o1,
                },
                Self::AttachedView {
                    axis: a2,
                    scroller: s2,
                    subject: r2,
                    inset: i2,
                    override_handle_inset: o2,
                },
            ) => {
                let inset_eq = match (i1, i2) {
                    (Some(x), Some(y)) => x.exact_eq(y),
                    (None, None) => true,
                    _ => false,
                };
                a1 == a2 && Arc::ptr_eq(s1, s2) && rect_exact_eq(*r1, *r2) && inset_eq && o1 == o2
            }
            _ => false,
        }
    }
}

/// Lock-free state cell shared by every handle referencing a scroll or view
/// timeline.
#[derive(Debug)]
pub(crate) struct TimelineSlot {
    state: ArcSwap<SlotState>,
    version: AtomicU64,
    tier: AtomicU8,
    registry_signal: Option<Arc<RegistrySignal>>,
}

/// Maximum `AttachedView` indirection hops walked when checking for cycles or
/// combining versions.
const MAX_CHAIN_DEPTH: usize = 64;

impl TimelineSlot {
    pub(crate) fn new(state: SlotState, registry_signal: Option<Arc<RegistrySignal>>) -> Self {
        Self {
            state: ArcSwap::from_pointee(state),
            version: AtomicU64::new(0),
            tier: AtomicU8::new(UNMARKED),
            registry_signal,
        }
    }

    pub(crate) fn load(&self) -> arc_swap::Guard<Arc<SlotState>> {
        self.state.load()
    }

    /// Replaces the slot's state if bitwise different, bumping `version` and
    /// signalling the owning registry (if any) only on an actual change.
    pub(crate) fn set_state(&self, next: SlotState) -> bool {
        if let SlotState::AttachedView { scroller, .. } = &next
            && let Some(tier) = self.tier()
        {
            scroller.mark_tier(tier);
        }

        let current = self.state.load();
        if current.exact_eq(&next) {
            return false;
        }
        self.state.store(Arc::new(next));
        let _ = self.version.fetch_add(1, Ordering::Release);
        if let Some(signal) = &self.registry_signal {
            signal.notify(self.tier() == Some(Tier::Layout));
        }
        true
    }

    /// Returns `true` if `self` is `target`, transitively attaches to `target`
    /// via [`SlotState::AttachedView`], or exceeds [`MAX_CHAIN_DEPTH`].
    pub(crate) fn references_slot(self: &Arc<Self>, target: Option<&Arc<Self>>) -> bool {
        if let Some(target) = target
            && Arc::ptr_eq(self, target)
        {
            return true;
        }
        let mut current = Arc::clone(self);
        for _ in 0..MAX_CHAIN_DEPTH {
            let next = {
                let guard = current.state.load();
                match &**guard {
                    SlotState::AttachedView { scroller, .. } => Arc::clone(scroller),
                    _ => return false,
                }
            };
            if let Some(target) = target
                && Arc::ptr_eq(&next, target)
            {
                return true;
            }
            current = next;
        }
        true
    }

    /// Monotonic version of this slot; for an attached view timeline, mixes in
    /// the scroller's version so scrolling updates the digest in O(1).
    pub(crate) fn version(&self) -> u64 {
        let slot_v = self.version.load(Ordering::Acquire);
        let guard = self.state.load();
        match &**guard {
            SlotState::AttachedView { scroller, .. } => {
                let scroller_v = scroller.version.load(Ordering::Acquire);
                slot_v.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ scroller_v
            }
            _ => slot_v,
        }
    }

    pub(crate) fn tier(&self) -> Option<Tier> {
        Tier::from_mark(self.tier.load(Ordering::Relaxed))
    }

    pub(crate) fn mark_tier(&self, tier: Tier) {
        let _ = self.tier.fetch_max(tier.mark(), Ordering::Relaxed);
        let guard = self.state.load();
        if let SlotState::AttachedView { scroller, .. } = &**guard {
            let _ = scroller.tier.fetch_max(tier.mark(), Ordering::Relaxed);
        }
    }
}

/// Evaluates a scroll offset `o` against an active range `[start_px, end_px]`
/// within a timeline whose `100%` endpoint lies at `timeline_end` (Web
/// Animations Level 2 §4.8.3).
pub(crate) fn sample_range(
    offset: f64,
    start_px: f64,
    end_px: f64,
    timeline_end: f64,
) -> Option<TimelineSample> {
    if !offset.is_finite()
        || !start_px.is_finite()
        || !end_px.is_finite()
        || !timeline_end.is_finite()
    {
        return None;
    }

    let span = end_px - start_px;
    if !span.is_finite() {
        return None;
    }

    if span <= 0.0 {
        // Zero-duration (or inverted) active range: before start is `Before`,
        // at or past start is `After`.
        return Some(if offset < start_px {
            TimelineSample {
                phase: TimelinePhase::Before,
                progress: 0.0,
                raw_progress: 0.0,
            }
        } else {
            TimelineSample {
                phase: TimelinePhase::After,
                progress: 1.0,
                raw_progress: 1.0,
            }
        });
    }

    let raw = (offset - start_px) / span;
    if !raw.is_finite() {
        return None;
    }

    let phase = if offset < start_px {
        TimelinePhase::Before
    } else if offset < end_px || (offset == end_px && end_px >= timeline_end) {
        // Web Animations 2 §4.8.3: when the active range reaches the end of
        // the timeline (`end_px >= timeline_end`), landing at `end_px` stays
        // in the active phase at `progress = 1.0`.
        TimelinePhase::Active
    } else {
        TimelinePhase::After
    };

    let progress = raw.clamp(0.0, 1.0) as f32;
    let raw_progress = raw.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;

    Some(TimelineSample {
        phase,
        progress,
        raw_progress,
    })
}

/// A scroll-progress timeline (CSS Scroll-Driven Animations Level 1 §3):
/// maps a scroll container's offset over its scroll range onto `0..=1`.
///
/// Cheap to clone: clones share the same underlying state slot, while each
/// handle may configure its own [`ScrollAxis`] and [`AnimationRange`].
///
/// A freshly constructed `ScrollTimeline` starts **inactive** until
/// [`update`](Self::update) receives valid scrollable metrics (positive
/// `content_size - viewport_size` along the tracked axis).
#[derive(Clone)]
pub struct ScrollTimeline {
    slot: Arc<TimelineSlot>,
    axis: ScrollAxis,
    range: AnimationRange,
}

impl std::fmt::Debug for ScrollTimeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScrollTimeline")
            .field("axis", &self.axis)
            .field("range", &self.range)
            .field("version", &self.version())
            .field("tier", &self.tier())
            .finish_non_exhaustive()
    }
}

impl ScrollTimeline {
    /// Creates an inactive scroll timeline tracking `axis` over the full
    /// `0%..=100%` scroll range.
    #[must_use]
    pub fn new(axis: ScrollAxis) -> Self {
        Self {
            slot: Arc::new(TimelineSlot::new(SlotState::Inactive, None)),
            axis,
            range: AnimationRange::normal(),
        }
    }

    /// Creates a handle backed by a shared registry slot.
    pub(crate) fn from_slot(slot: Arc<TimelineSlot>, axis: ScrollAxis) -> Self {
        Self {
            slot,
            axis,
            range: AnimationRange::normal(),
        }
    }

    /// Exposes the underlying slot for [`ViewTimeline::from_scroller`](super::ViewTimeline::from_scroller).
    pub(crate) fn slot(&self) -> &Arc<TimelineSlot> {
        &self.slot
    }

    /// Restricts this handle to `range` (CSS `animation-range`).
    ///
    /// Named view ranges on `range` are ignored for a scroll timeline; only
    /// their `<length-percentage>` offsets resolve against the scroll range.
    #[must_use]
    pub fn with_range(mut self, range: AnimationRange) -> Self {
        self.range = range;
        self
    }

    /// Restricts this handle to the `<length-percentage>` scroll offsets
    /// `start..=end` (percentages resolve against `content - viewport`).
    #[must_use]
    pub fn with_offsets(
        mut self,
        start: impl Into<LengthPercentage>,
        end: impl Into<LengthPercentage>,
    ) -> Self {
        self.range = AnimationRange::offsets(start, end);
        self
    }

    /// The scroll axis this handle tracks.
    #[must_use]
    pub const fn axis(&self) -> ScrollAxis {
        self.axis
    }

    /// The attachment range configured on this handle.
    #[must_use]
    pub const fn range(&self) -> &AnimationRange {
        &self.range
    }

    /// Publishes fresh scroll metrics into the shared slot.
    ///
    /// Returns `true` if and only if the stored metrics bitwise-changed
    /// (bumping [`version`](Self::version)).
    #[allow(clippy::must_use_candidate)]
    pub fn update(&self, metrics: ScrollMetrics) -> bool {
        self.slot.set_state(SlotState::Scroll {
            axis: None,
            metrics,
        })
    }

    /// Marks the timeline inactive (for example when its scroll container is
    /// unmounted). Returns `true` if the state changed.
    #[allow(clippy::must_use_candidate)]
    pub fn deactivate(&self) -> bool {
        self.slot.set_state(SlotState::Inactive)
    }

    /// Samples the timeline's current phase and progress (CSS Scroll-Driven
    /// Animations Level 1 §3.2) in `f64`.
    ///
    /// Returns `None` while the timeline is inactive: unreported, deactivated,
    /// non-finite, negative content or viewport size, non-positive scroll
    /// range (`content <= viewport`), or non-finite resolved range endpoints.
    #[must_use]
    pub fn sample(&self) -> Option<TimelineSample> {
        let guard = self.slot.load();
        let SlotState::Scroll { axis, metrics } = &**guard else {
            return None;
        };
        let axis = axis.unwrap_or(self.axis);
        let (offset_f32, content_f32, viewport_f32) = metrics.axis_scalars_f32(axis);
        if !offset_f32.is_finite() || !content_f32.is_finite() || !viewport_f32.is_finite() {
            return None;
        }
        if content_f32 < 0.0 || viewport_f32 < 0.0 {
            return None;
        }
        // Compute the scroll range in `f32` before widening to `f64` so an
        // `f32` scroller's exact maximum representable offset
        // (`content_f32 - viewport_f32`) matches `timeline_end` bit-for-bit
        // rather than falling short or overshooting into `After` by 0.5 ULP.
        let scroll_range_f32 = content_f32 - viewport_f32;
        if !scroll_range_f32.is_finite() || scroll_range_f32 <= 0.0 {
            return None;
        }

        let offset = f64::from(offset_f32);
        let scroll_range = f64::from(scroll_range_f32);
        let start_px = self.range.start.offset.resolve_wide(scroll_range);
        let end_px = self.range.end.offset.resolve_wide(scroll_range);
        sample_range(offset, start_px, end_px, scroll_range)
    }

    /// Clamped progress in `0.0..=1.0`, or `None` while inactive.
    #[must_use]
    pub fn progress(&self) -> Option<f32> {
        self.sample().map(|sample| sample.progress)
    }

    /// Whether [`sample`](Self::sample) currently yields an active sample.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.sample().is_some()
    }

    /// Monotonic counter incremented whenever the slot's state bitwise changes.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.slot.version()
    }

    /// Highest presentation [`Tier`] marked by any widget bound to this
    /// timeline, or `None` if unmarked.
    #[must_use]
    pub fn tier(&self) -> Option<Tier> {
        self.slot.tier()
    }

    /// Raises the slot's presentation tier to at least `tier`.
    pub(crate) fn mark_tier(&self, tier: Tier) {
        self.slot.mark_tier(tier);
    }
}
