//! View-progress timelines and attachment ranges (CSS Scroll-Driven Animations
//! Level 1 §4–§5).

use std::sync::Arc;

use iced_core::Rectangle;

use super::TimelineSample;
use super::scroll::{
    ScrollAxis, ScrollMetrics, ScrollTimeline, SlotState, TimelineSlot, sample_range,
};
use crate::Tier;
use crate::values::LengthPercentage;

/// Named view timeline range (CSS Scroll-Driven Animations Level 1 §4.3). A
/// closed CSS keyword set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ViewRangeName {
    /// From first entry at the scrollport's end edge to final exit past its
    /// start edge (`cover`, the default).
    #[default]
    Cover,
    /// While the subject is fully contained within the scrollport — or, when
    /// the subject is larger than the scrollport, while it completely covers
    /// the scrollport (`contain`).
    Contain,
    /// While the subject enters the scrollport until it is either fully
    /// entered or completely covers the scrollport (`entry`).
    Entry,
    /// While the subject leaves the scrollport from the moment it stops being
    /// fully contained (or covering) until it has completely exited (`exit`).
    Exit,
    /// While the subject crosses the scrollport's end edge (`entry-crossing`).
    EntryCrossing,
    /// While the subject crosses the scrollport's start edge (`exit-crossing`).
    ExitCrossing,
}

/// Start and end insets applied to a scrollport when measuring a view
/// timeline (CSS `view-timeline-inset`, Level 1 §4.1).
///
/// Positive insets shrink the effective scrollport; negative insets expand it
/// (outsets). Percentages resolve against the scrollport length along the
/// tracked axis.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ViewInset {
    /// Inset from the scrollport's start edge (top / left).
    pub start: LengthPercentage,
    /// Inset from the scrollport's end edge (bottom / right).
    pub end: LengthPercentage,
}

impl ViewInset {
    /// Zero inset on both edges (`0px 0px`).
    pub const ZERO: Self = Self {
        start: LengthPercentage::ZERO,
        end: LengthPercentage::ZERO,
    };

    /// Creates an inset with explicit `start` and `end` edges.
    #[must_use]
    pub fn new(start: impl Into<LengthPercentage>, end: impl Into<LengthPercentage>) -> Self {
        Self {
            start: start.into(),
            end: end.into(),
        }
    }

    /// Creates a symmetric inset with the same value on both edges.
    #[must_use]
    pub fn uniform(inset: impl Into<LengthPercentage>) -> Self {
        let inset = inset.into();
        Self {
            start: inset.clone(),
            end: inset,
        }
    }

    /// Bitwise structural equality on both edge insets.
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.start.exact_eq(&other.start) && self.end.exact_eq(&other.end)
    }
}

/// Self-contained snapshot of a view timeline: the scroll container's metrics,
/// the subject box in scroll-content coordinates, and the scrollport inset.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ViewMetrics {
    /// Scroll container metrics.
    pub scroll: ScrollMetrics,
    /// Subject rectangle in the scroll container's content coordinate space.
    pub subject: Rectangle,
    /// Scrollport inset (`0px 0px` by default).
    pub inset: ViewInset,
}

impl ViewMetrics {
    /// Creates view metrics with zero inset.
    #[must_use]
    pub const fn new(scroll: ScrollMetrics, subject: Rectangle) -> Self {
        Self {
            scroll,
            subject,
            inset: ViewInset::ZERO,
        }
    }

    /// Replaces the scrollport inset.
    #[must_use]
    pub fn with_inset(mut self, inset: ViewInset) -> Self {
        self.inset = inset;
        self
    }

    /// Bitwise structural equality across scroll metrics, subject, and inset.
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.scroll.exact_eq(&other.scroll)
            && super::scroll::rect_exact_eq(self.subject, other.subject)
            && self.inset.exact_eq(&other.inset)
    }
}

/// One endpoint of an [`AnimationRange`]: an optional named view range and a
/// `<length-percentage>` offset within it (CSS `animation-range-start` /
/// `animation-range-end`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RangeOffset {
    /// Named view range (`None` defaults to `cover` on a [`ViewTimeline`] and
    /// to the full scroll range on a [`ScrollTimeline`]).
    pub range: Option<ViewRangeName>,
    /// Offset within the range (`0%` = start of the range, `100%` = end).
    pub offset: LengthPercentage,
}

impl RangeOffset {
    /// An endpoint at `offset` within `range`.
    #[must_use]
    pub fn new(range: ViewRangeName, offset: impl Into<LengthPercentage>) -> Self {
        Self {
            range: Some(range),
            offset: offset.into(),
        }
    }

    /// An unnamed offset (resolves against the scroll range on a scroll
    /// timeline or against [`ViewRangeName::Cover`] on a view timeline).
    #[must_use]
    pub fn offset(offset: impl Into<LengthPercentage>) -> Self {
        Self {
            range: None,
            offset: offset.into(),
        }
    }

    /// `cover <offset>`.
    #[must_use]
    pub fn cover(offset: impl Into<LengthPercentage>) -> Self {
        Self::new(ViewRangeName::Cover, offset)
    }

    /// `contain <offset>`.
    #[must_use]
    pub fn contain(offset: impl Into<LengthPercentage>) -> Self {
        Self::new(ViewRangeName::Contain, offset)
    }

    /// `entry <offset>`.
    #[must_use]
    pub fn entry(offset: impl Into<LengthPercentage>) -> Self {
        Self::new(ViewRangeName::Entry, offset)
    }

    /// `exit <offset>`.
    #[must_use]
    pub fn exit(offset: impl Into<LengthPercentage>) -> Self {
        Self::new(ViewRangeName::Exit, offset)
    }

    /// `entry-crossing <offset>`.
    #[must_use]
    pub fn entry_crossing(offset: impl Into<LengthPercentage>) -> Self {
        Self::new(ViewRangeName::EntryCrossing, offset)
    }

    /// `exit-crossing <offset>`.
    #[must_use]
    pub fn exit_crossing(offset: impl Into<LengthPercentage>) -> Self {
        Self::new(ViewRangeName::ExitCrossing, offset)
    }

    /// Bitwise structural equality.
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.range == other.range && self.offset.exact_eq(&other.offset)
    }
}

/// Active attachment range of a scroll- or view-driven animation (CSS
/// `animation-range`, Level 1 §5.1).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationRange {
    /// Where `progress = 0.0` begins (`animation-range-start`).
    pub start: RangeOffset,
    /// Where `progress = 1.0` ends (`animation-range-end`).
    pub end: RangeOffset,
}

impl Default for AnimationRange {
    fn default() -> Self {
        Self::normal()
    }
}

impl AnimationRange {
    /// CSS `animation-range: normal` (`0%` to `100%`, i.e. `cover 0%` to
    /// `cover 100%` on a view timeline).
    #[must_use]
    pub const fn normal() -> Self {
        Self {
            start: RangeOffset {
                range: None,
                offset: LengthPercentage::ZERO,
            },
            end: RangeOffset {
                range: None,
                offset: LengthPercentage::fraction(1.0),
            },
        }
    }

    /// Explicit start and end [`RangeOffset`]s.
    #[must_use]
    pub const fn new(start: RangeOffset, end: RangeOffset) -> Self {
        Self { start, end }
    }

    /// Unnamed start and end `<length-percentage>` offsets.
    #[must_use]
    pub fn offsets(start: impl Into<LengthPercentage>, end: impl Into<LengthPercentage>) -> Self {
        Self {
            start: RangeOffset::offset(start),
            end: RangeOffset::offset(end),
        }
    }

    /// Full span of a single named range (`<range> 0%` to `<range> 100%`).
    #[must_use]
    pub const fn named(range: ViewRangeName) -> Self {
        Self::between(range, range)
    }

    /// Span from `start 0%` to `end 100%` (for example `entry` to `exit`).
    #[must_use]
    pub const fn between(start: ViewRangeName, end: ViewRangeName) -> Self {
        Self {
            start: RangeOffset {
                range: Some(start),
                offset: LengthPercentage::ZERO,
            },
            end: RangeOffset {
                range: Some(end),
                offset: LengthPercentage::fraction(1.0),
            },
        }
    }

    /// `cover 0%` to `cover 100%`.
    #[must_use]
    pub const fn cover() -> Self {
        Self::named(ViewRangeName::Cover)
    }

    /// `contain 0%` to `contain 100%`.
    #[must_use]
    pub const fn contain() -> Self {
        Self::named(ViewRangeName::Contain)
    }

    /// `entry 0%` to `entry 100%`.
    #[must_use]
    pub const fn entry() -> Self {
        Self::named(ViewRangeName::Entry)
    }

    /// `exit 0%` to `exit 100%`.
    #[must_use]
    pub const fn exit() -> Self {
        Self::named(ViewRangeName::Exit)
    }

    /// `entry-crossing 0%` to `entry-crossing 100%`.
    #[must_use]
    pub const fn entry_crossing() -> Self {
        Self::named(ViewRangeName::EntryCrossing)
    }

    /// `exit-crossing 0%` to `exit-crossing 100%`.
    #[must_use]
    pub const fn exit_crossing() -> Self {
        Self::named(ViewRangeName::ExitCrossing)
    }

    /// Bitwise structural equality.
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.start.exact_eq(&other.start) && self.end.exact_eq(&other.end)
    }
}

/// Evaluates CSS Scroll-Driven Animations Level 1 §4.2–§4.3 view-progress math
/// in `f64`.
fn evaluate_view(
    scroll: ScrollMetrics,
    subject: Rectangle,
    inset: &ViewInset,
    axis: ScrollAxis,
    range: &AnimationRange,
) -> Option<TimelineSample> {
    let (offset, content_len, viewport_len) = scroll.axis_scalars(axis);
    let (subj_pos, subj_len) = if axis.is_vertical() {
        (f64::from(subject.y), f64::from(subject.height))
    } else {
        (f64::from(subject.x), f64::from(subject.width))
    };

    if !offset.is_finite()
        || !content_len.is_finite()
        || !viewport_len.is_finite()
        || !subj_pos.is_finite()
        || !subj_len.is_finite()
    {
        return None;
    }
    if content_len < 0.0 || viewport_len < 0.0 || subj_len < 0.0 {
        return None;
    }

    let scroll_range = content_len - viewport_len;
    if !scroll_range.is_finite() || scroll_range <= 0.0 {
        return None;
    }

    let inset_start = inset.start.resolve_wide(viewport_len);
    let inset_end = inset.end.resolve_wide(viewport_len);
    if !inset_start.is_finite() || !inset_end.is_finite() {
        return None;
    }

    let effective_viewport = viewport_len - inset_start - inset_end;
    if !effective_viewport.is_finite() || effective_viewport < 0.0 {
        return None;
    }
    if effective_viewport + subj_len <= 0.0 {
        return None;
    }

    let cover_start = subj_pos - (viewport_len - inset_end);
    let cover_end = subj_pos + subj_len - inset_start;
    let o_end_aligned = cover_start + subj_len;
    let o_start_aligned = cover_end - subj_len;

    let named_bounds = |name: ViewRangeName| -> (f64, f64) {
        match name {
            ViewRangeName::Cover => (cover_start, cover_end),
            ViewRangeName::Contain => (
                o_end_aligned.min(o_start_aligned),
                o_end_aligned.max(o_start_aligned),
            ),
            ViewRangeName::Entry => (cover_start, o_end_aligned.min(o_start_aligned)),
            ViewRangeName::Exit => (o_end_aligned.max(o_start_aligned), cover_end),
            ViewRangeName::EntryCrossing => (cover_start, o_end_aligned),
            ViewRangeName::ExitCrossing => (o_start_aligned, cover_end),
        }
    };

    let resolve_endpoint = |endpoint: &RangeOffset| -> f64 {
        let (r_start, r_end) = named_bounds(endpoint.range.unwrap_or(ViewRangeName::Cover));
        r_start + endpoint.offset.resolve_wide(r_end - r_start)
    };

    let start_px = resolve_endpoint(&range.start);
    let end_px = resolve_endpoint(&range.end);

    sample_range(offset, start_px, end_px, cover_end)
}

/// A view-progress timeline (CSS Scroll-Driven Animations Level 1 §4):
/// tracks a subject box's passage through a scrollport across all six CSS
/// named ranges ([`ViewRangeName`]).
///
/// Cheap to clone: clones share the same lock-free slot, while each handle may
/// specify its own [`AnimationRange`] and [`ViewInset`].
///
/// Use [`new`](Self::new) + [`update`](Self::update) for self-contained
/// metrics, [`from_scroller`](Self::from_scroller) +
/// [`set_subject`](Self::set_subject) for O(1) shared-scroller updates (where
/// scrolling updates one [`ScrollTimeline`] and every attached view timeline
/// sees the new scroll offset immediately), or
/// [`TimelineRegistry::view`](super::TimelineRegistry::view) for named
/// timelines.
#[derive(Clone)]
pub struct ViewTimeline {
    slot: Arc<TimelineSlot>,
    attached_scroller: Option<Arc<TimelineSlot>>,
    axis: ScrollAxis,
    range: AnimationRange,
    inset: ViewInset,
    has_inset_override: bool,
}

impl std::fmt::Debug for ViewTimeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewTimeline")
            .field("axis", &self.axis)
            .field("range", &self.range)
            .field("inset", &self.inset)
            .field("version", &self.version())
            .field("tier", &self.tier())
            .finish_non_exhaustive()
    }
}

impl ViewTimeline {
    /// Creates an inactive standalone view timeline tracking `axis` over
    /// `cover 0%..=100%`.
    #[must_use]
    pub fn new(axis: ScrollAxis) -> Self {
        Self {
            slot: Arc::new(TimelineSlot::new(SlotState::Inactive, None)),
            attached_scroller: None,
            axis,
            range: AnimationRange::normal(),
            inset: ViewInset::ZERO,
            has_inset_override: false,
        }
    }

    /// Creates an inactive view timeline attached to `scroller`'s underlying
    /// slot.
    ///
    /// Once [`set_subject`](Self::set_subject) (or
    /// [`set_subject_with_inset`](Self::set_subject_with_inset)) records the
    /// subject box, subsequent scroll updates to `scroller` propagate in O(1)
    /// without touching this timeline's slot.
    #[must_use]
    pub fn from_scroller(scroller: &ScrollTimeline, axis: ScrollAxis) -> Self {
        Self {
            slot: Arc::new(TimelineSlot::new(SlotState::Inactive, None)),
            attached_scroller: Some(Arc::clone(scroller.slot())),
            axis,
            range: AnimationRange::normal(),
            inset: ViewInset::ZERO,
            has_inset_override: false,
        }
    }

    /// Creates a handle backed by a shared registry slot.
    pub(crate) fn from_slot(slot: Arc<TimelineSlot>, axis: ScrollAxis) -> Self {
        Self {
            slot,
            attached_scroller: None,
            axis,
            range: AnimationRange::normal(),
            inset: ViewInset::ZERO,
            has_inset_override: false,
        }
    }

    /// Restricts this handle to `range` (CSS `animation-range`).
    #[must_use]
    pub fn with_range(mut self, range: AnimationRange) -> Self {
        self.range = range;
        self
    }

    /// Applies `inset` (CSS `view-timeline-inset`) on this handle.
    #[must_use]
    pub fn with_inset(mut self, inset: ViewInset) -> Self {
        self.inset = inset;
        self.has_inset_override = true;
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

    /// The scrollport inset configured on this handle.
    #[must_use]
    pub const fn inset(&self) -> &ViewInset {
        &self.inset
    }

    /// Publishes standalone view metrics into the shared slot.
    ///
    /// Returns `true` if and only if the stored metrics bitwise-changed.
    #[allow(clippy::must_use_candidate)]
    pub fn update(&self, metrics: ViewMetrics) -> bool {
        self.slot.set_state(SlotState::View {
            axis: None,
            metrics,
            override_handle_inset: false,
        })
    }

    /// Updates the subject rectangle (in scroll-content coordinates).
    ///
    /// For a timeline created with [`from_scroller`](Self::from_scroller),
    /// attaches to that scroller using this handle's configured inset (or
    /// preserving any inset previously applied via
    /// [`set_subject_with_inset`](Self::set_subject_with_inset)). For a
    /// timeline already holding attached or standalone state, updates its
    /// subject in place. Returns `false` if no scroller or metrics exist yet.
    #[allow(clippy::must_use_candidate)]
    pub fn set_subject(&self, subject: Rectangle) -> bool {
        if let Some(scroller) = &self.attached_scroller {
            let (inset, override_handle_inset) = {
                let guard = self.slot.load();
                match &**guard {
                    SlotState::AttachedView {
                        inset,
                        override_handle_inset,
                        ..
                    } => (inset.clone(), *override_handle_inset),
                    _ => (None, false),
                }
            };
            return self.slot.set_state(SlotState::AttachedView {
                axis: None,
                scroller: Arc::clone(scroller),
                subject,
                inset,
                override_handle_inset,
            });
        }
        let next = {
            let guard = self.slot.load();
            match &**guard {
                SlotState::AttachedView {
                    axis,
                    scroller,
                    inset,
                    override_handle_inset,
                    ..
                } => Some(SlotState::AttachedView {
                    axis: *axis,
                    scroller: Arc::clone(scroller),
                    subject,
                    inset: inset.clone(),
                    override_handle_inset: *override_handle_inset,
                }),
                SlotState::View {
                    axis,
                    metrics,
                    override_handle_inset,
                } => {
                    let mut updated = metrics.clone();
                    updated.subject = subject;
                    Some(SlotState::View {
                        axis: *axis,
                        metrics: updated,
                        override_handle_inset: *override_handle_inset,
                    })
                }
                SlotState::Inactive | SlotState::Scroll { .. } => None,
            }
        };
        next.is_some_and(|state| self.slot.set_state(state))
    }

    /// Updates both the subject rectangle and an explicit scrollport `inset`.
    ///
    /// Returns `true` if the stored state bitwise-changed, or `false` if
    /// unchanged or if no scroller/metrics exist yet.
    #[allow(clippy::must_use_candidate)]
    pub fn set_subject_with_inset(&self, subject: Rectangle, inset: ViewInset) -> bool {
        if let Some(scroller) = &self.attached_scroller {
            return self.slot.set_state(SlotState::AttachedView {
                axis: None,
                scroller: Arc::clone(scroller),
                subject,
                inset: Some(inset),
                override_handle_inset: true,
            });
        }
        let next = {
            let guard = self.slot.load();
            match &**guard {
                SlotState::AttachedView { axis, scroller, .. } => Some(SlotState::AttachedView {
                    axis: *axis,
                    scroller: Arc::clone(scroller),
                    subject,
                    inset: Some(inset),
                    override_handle_inset: true,
                }),
                SlotState::View { axis, metrics, .. } => {
                    let mut updated = metrics.clone();
                    updated.subject = subject;
                    updated.inset = inset;
                    Some(SlotState::View {
                        axis: *axis,
                        metrics: updated,
                        override_handle_inset: true,
                    })
                }
                SlotState::Inactive | SlotState::Scroll { .. } => None,
            }
        };
        next.is_some_and(|state| self.slot.set_state(state))
    }

    /// Clears the subject, making the timeline inactive until updated again.
    #[allow(clippy::must_use_candidate)]
    pub fn clear_subject(&self) -> bool {
        self.slot.set_state(SlotState::Inactive)
    }

    /// Marks the timeline inactive. Equivalent to [`clear_subject`](Self::clear_subject).
    #[allow(clippy::must_use_candidate)]
    pub fn deactivate(&self) -> bool {
        self.slot.set_state(SlotState::Inactive)
    }

    /// Samples the view timeline's current phase and progress in `f64` across
    /// all six CSS named ranges (CSS Scroll-Driven Animations Level 1 §4.2–§4.3).
    ///
    /// Returns `None` when inactive (unreported, cleared, deactivated,
    /// non-finite, `scroll_range <= 0`, `subject < 0`, effective viewport
    /// `V < 0`, or `V + S <= 0`).
    #[must_use]
    pub fn sample(&self) -> Option<TimelineSample> {
        let guard = self.slot.load();
        match &**guard {
            SlotState::View {
                axis,
                metrics,
                override_handle_inset,
            } => {
                let axis = axis.unwrap_or(self.axis);
                let inset = if !*override_handle_inset && self.has_inset_override {
                    &self.inset
                } else {
                    &metrics.inset
                };
                evaluate_view(metrics.scroll, metrics.subject, inset, axis, &self.range)
            }
            SlotState::AttachedView {
                axis,
                scroller,
                subject,
                inset: slot_inset,
                override_handle_inset,
            } => {
                let scroller_guard = scroller.load();
                let SlotState::Scroll {
                    metrics: scroll, ..
                } = &**scroller_guard
                else {
                    return None;
                };
                let axis = axis.unwrap_or(self.axis);
                let inset = match (slot_inset, *override_handle_inset, self.has_inset_override) {
                    (Some(explicit), true, _) | (Some(explicit), false, false) => explicit,
                    _ => &self.inset,
                };
                evaluate_view(*scroll, *subject, inset, axis, &self.range)
            }
            SlotState::Inactive | SlotState::Scroll { .. } => None,
        }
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

    /// Monotonic version of this view timeline, incorporating the attached
    /// scroller's version when attached.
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

    /// Raises the slot's (and any attached scroller's) presentation tier to at
    /// least `tier`.
    pub(crate) fn mark_tier(&self, tier: Tier) {
        self.slot.mark_tier(tier);
        if let Some(scroller) = &self.attached_scroller {
            scroller.mark_tier(tier);
        }
    }
}
