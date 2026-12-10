//! CSS Scroll-Driven Animations Level 1: scroll-progress timelines,
//! view-progress timelines, named timeline registries, and pure keyframe
//! evaluation.
//!
//! Unlike clock-driven tracks on [`Motion`](crate::Motion), a scroll or view
//! timeline is driven directly by scroll geometry and never asks the animation
//! engine for continuous frames while stationary. Widgets observe changes via
//! [`Anim::driven_version`](crate::Anim::driven_version) and invalidate layout
//! or request a redraw only when the timeline's version advances.

mod registry;
mod scroll;
mod view;

#[cfg(test)]
mod tests;

pub use registry::{TimelineName, TimelineRegistry};
pub use scroll::{ScrollAxis, ScrollMetrics, ScrollTimeline};
pub use view::{AnimationRange, RangeOffset, ViewInset, ViewMetrics, ViewRangeName, ViewTimeline};

use crate::{
    Compose, CompositeOperation, Fill, Interpolate, InterpolateContext,
    IterationCompositeOperation, Keyframes, Progress, Repeat, Tier, TimingFunction,
};

/// Where a timeline's current position falls relative to its active
/// [`AnimationRange`] (Web Animations Level 2 §4.8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimelinePhase {
    /// Before the start of the active range.
    Before,
    /// Inside the active range (including the `100%` endpoint when the range
    /// reaches the end of the timeline).
    Active,
    /// Past the end of the active range.
    After,
}

/// One sample of an active timeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimelineSample {
    /// Current animation phase relative to the configured [`AnimationRange`].
    pub phase: TimelinePhase,
    /// Normalised progress clamped to `0.0..=1.0`.
    pub progress: f32,
    /// Unclamped progress relative to the active range (may be `< 0.0` in
    /// [`Before`](TimelinePhase::Before) or `> 1.0` in
    /// [`After`](TimelinePhase::After)).
    pub raw_progress: f32,
}

/// Options controlling how a [`Timeline`] evaluates a [`Keyframes`] list.
///
/// Defaults match CSS Animations Level 1: linear timing, one forward
/// iteration ([`Repeat::ONCE`]), [`Fill::None`] (returning the underlying
/// `base` value outside the active range), and
/// [`InterpolateContext::DEFAULT`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TimelineOptions {
    /// Overall timing function applied to each iteration's directed progress.
    pub timing: TimingFunction,
    /// Iteration count and playback direction across the active range.
    pub repeat: Repeat,
    /// Fill mode outside the active range (`Fill::None` by default, matching
    /// CSS `animation-fill-mode: none`).
    pub fill: Fill,
    /// Interpolation context (reference box and colour space).
    pub context: InterpolateContext,
    /// Default composite operation for keyframes that do not specify one.
    pub composite: CompositeOperation,
    /// How values combine across repeated iterations.
    pub iteration_composite: IterationCompositeOperation,
}

impl Default for TimelineOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TimelineOptions {
    /// Creates default timeline evaluation options (`Linear`, `Repeat::ONCE`,
    /// `Fill::None`, `InterpolateContext::DEFAULT`,
    /// `CompositeOperation::Replace`, `IterationCompositeOperation::Replace`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            timing: TimingFunction::Linear,
            repeat: Repeat::ONCE,
            fill: Fill::None,
            context: InterpolateContext::DEFAULT,
            composite: CompositeOperation::Replace,
            iteration_composite: IterationCompositeOperation::Replace,
        }
    }

    /// Sets the overall iteration timing function.
    #[must_use]
    pub fn with_timing(mut self, timing: TimingFunction) -> Self {
        self.timing = timing;
        self
    }

    /// Sets the iteration count and playback direction.
    #[must_use]
    pub const fn with_repeat(mut self, repeat: Repeat) -> Self {
        self.repeat = repeat;
        self
    }

    /// Sets the fill mode outside the active range.
    #[must_use]
    pub const fn with_fill(mut self, fill: Fill) -> Self {
        self.fill = fill;
        self
    }

    /// Sets the interpolation context (reference box and colour space).
    #[must_use]
    pub const fn with_context(mut self, context: InterpolateContext) -> Self {
        self.context = context;
        self
    }

    /// Sets the default [`CompositeOperation`] for keyframes without a
    /// per-keyframe override.
    #[must_use]
    pub const fn with_composite(mut self, composite: CompositeOperation) -> Self {
        self.composite = composite;
        self
    }

    /// Sets the [`IterationCompositeOperation`] across repeated iterations.
    #[must_use]
    pub const fn with_iteration_composite(
        mut self,
        iteration_composite: IterationCompositeOperation,
    ) -> Self {
        self.iteration_composite = iteration_composite;
        self
    }
}

/// Any externally driven timeline that can sample progress and drive an
/// [`Anim`](crate::Anim).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Timeline {
    /// A scroll-progress timeline ([`ScrollTimeline`]).
    Scroll(ScrollTimeline),
    /// A view-progress timeline ([`ViewTimeline`]).
    View(ViewTimeline),
    /// A manual progress handle ([`Progress`]).
    Progress(Progress),
}

impl From<ScrollTimeline> for Timeline {
    fn from(timeline: ScrollTimeline) -> Self {
        Self::Scroll(timeline)
    }
}

impl From<&ScrollTimeline> for Timeline {
    fn from(timeline: &ScrollTimeline) -> Self {
        Self::Scroll(timeline.clone())
    }
}

impl From<ViewTimeline> for Timeline {
    fn from(timeline: ViewTimeline) -> Self {
        Self::View(timeline)
    }
}

impl From<&ViewTimeline> for Timeline {
    fn from(timeline: &ViewTimeline) -> Self {
        Self::View(timeline.clone())
    }
}

impl From<Progress> for Timeline {
    fn from(progress: Progress) -> Self {
        Self::Progress(progress)
    }
}

impl From<&Progress> for Timeline {
    fn from(progress: &Progress) -> Self {
        Self::Progress(progress.clone())
    }
}

impl Timeline {
    /// Samples the timeline's current phase and progress, or `None` while
    /// inactive.
    #[must_use]
    pub fn sample(&self) -> Option<TimelineSample> {
        match self {
            Self::Scroll(timeline) => timeline.sample(),
            Self::View(timeline) => timeline.sample(),
            Self::Progress(progress) => {
                let raw = progress.get();
                if !raw.is_finite() {
                    return None;
                }
                let phase = if raw < 0.0 {
                    TimelinePhase::Before
                } else if raw > 1.0 {
                    TimelinePhase::After
                } else {
                    TimelinePhase::Active
                };
                Some(TimelineSample {
                    phase,
                    progress: raw.clamp(0.0, 1.0),
                    raw_progress: raw,
                })
            }
        }
    }

    /// Clamped progress in `0.0..=1.0`, or `None` while inactive.
    #[must_use]
    pub fn progress(&self) -> Option<f32> {
        self.sample().map(|sample| sample.progress)
    }

    /// Whether [`sample`](Self::sample) currently returns `Some`.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.sample().is_some()
    }

    /// Monotonic version counter incremented whenever the underlying driver
    /// state bitwise changes.
    #[must_use]
    pub fn version(&self) -> u64 {
        match self {
            Self::Scroll(timeline) => timeline.version(),
            Self::View(timeline) => timeline.version(),
            Self::Progress(progress) => progress.version(),
        }
    }

    /// Highest presentation [`Tier`] marked by any widget bound to this
    /// timeline, or `None` if unmarked.
    #[must_use]
    pub fn tier(&self) -> Option<Tier> {
        match self {
            Self::Scroll(timeline) => timeline.tier(),
            Self::View(timeline) => timeline.tier(),
            Self::Progress(progress) => progress.tier(),
        }
    }

    /// Raises the underlying timeline's presentation tier to at least `tier`.
    pub fn mark_tier(&self, tier: Tier) {
        match self {
            Self::Scroll(timeline) => timeline.mark_tier(tier),
            Self::View(timeline) => timeline.mark_tier(tier),
            Self::Progress(progress) => progress.mark_tier(tier),
        }
    }

    /// Evaluates `keyframes` against this timeline's current sample using
    /// `base` and `options`. See [`evaluate_keyframes`].
    #[must_use]
    pub fn evaluate<T: Interpolate>(
        &self,
        keyframes: &Keyframes<T>,
        base: &T,
        options: &TimelineOptions,
    ) -> T {
        evaluate_keyframes(self.sample(), keyframes, base, options)
    }

    /// Evaluates `keyframes` against this timeline's current sample with Web
    /// Animations composition against `base`. See
    /// [`evaluate_keyframes_composed`].
    #[must_use]
    pub fn evaluate_composed<T: Compose>(
        &self,
        keyframes: &Keyframes<T>,
        base: &T,
        options: &TimelineOptions,
    ) -> T {
        evaluate_keyframes_composed(self.sample(), keyframes, base, options)
            .unwrap_or_else(|| base.clone())
    }
}

/// Pure Web Animations Level 2 keyframe evaluation for a timeline sample.
///
/// * When `sample` is `None` (inactive timeline), returns `base` regardless of
///   `options.fill`.
/// * In [`TimelinePhase::Before`], returns `base` unless `options.fill` fills
///   backwards, in which case it evaluates iteration `0` at progress `0.0`
///   with the CSS `before` flag set when playing forwards.
/// * In [`TimelinePhase::After`], returns `base` unless `options.fill` fills
///   forwards, in which case it evaluates the end of the final iteration with
///   the CSS `before` flag set when playing backwards.
/// * In [`TimelinePhase::Active`], maps `sample.progress` across
///   `options.repeat` (fractions included; on a finite progress timeline,
///   [`Repeat::forever`] plays a single cycle across `0..=1`).
#[must_use]
pub fn evaluate_keyframes<T: Interpolate>(
    sample: Option<TimelineSample>,
    keyframes: &Keyframes<T>,
    base: &T,
    options: &TimelineOptions,
) -> T {
    evaluate_keyframes_lazy(sample, keyframes, || base.clone(), options)
}

/// Resolves a timeline sample and `options` into `(iteration, eased_progress, before)`,
/// or `None` when the timeline is inactive, outside its active range without a
/// covering fill, or the timing function evaluates to `NaN`.
fn resolve_timeline_step(
    sample: Option<TimelineSample>,
    options: &TimelineOptions,
) -> Option<(u64, f32, bool)> {
    let sample = sample?;

    let eval_iteration = |iteration: u64, iter_progress: f64, before: bool| {
        let reversed = options.repeat.is_reversed(iteration);
        let directed = if reversed {
            1.0 - iter_progress
        } else {
            iter_progress
        };
        let eased = options.timing.value(directed as f32, before);
        (!eased.is_nan()).then_some((iteration, eased, before))
    };

    let count = f64::from(options.repeat.count());

    match sample.phase {
        TimelinePhase::Before => {
            if !options.fill.backwards() {
                return None;
            }
            let before = !options.repeat.is_reversed(0);
            eval_iteration(0, 0.0, before)
        }
        TimelinePhase::After => {
            if !options.fill.forwards() {
                return None;
            }
            let (iteration, iter_progress) = options.repeat.end();
            let before = options.repeat.is_reversed(iteration);
            eval_iteration(iteration, iter_progress, before)
        }
        TimelinePhase::Active => {
            if count <= 0.0 {
                if !options.fill.forwards() {
                    return None;
                }
                let before = options.repeat.is_reversed(0);
                return eval_iteration(0, 0.0, before);
            }
            let progress = f64::from(sample.progress).clamp(0.0, 1.0);
            let (iteration, iter_progress) = if !count.is_finite() {
                (0, progress)
            } else if progress >= 1.0 {
                options.repeat.end()
            } else {
                let scaled = progress * count;
                let iteration = scaled.floor() as u64;
                let iter_progress = scaled - scaled.floor();
                (iteration, iter_progress)
            };
            eval_iteration(iteration, iter_progress, false)
        }
    }
}

/// Pure Web Animations Level 2 composed keyframe evaluation for a timeline
/// sample.
///
/// Returns `None` when `sample` is `None` (inactive) or falls outside the
/// active range without a covering [`Fill`], allowing multi-animation stacks
/// ([`Anim::compose`](crate::Anim::compose)) to skip inactive layers
/// transparently. Otherwise samples `keyframes` via
/// [`Keyframes::sample_composed`] against `underlying` using
/// `options.composite`, `options.iteration_composite`, and `options.context`.
#[must_use]
pub fn evaluate_keyframes_composed<T: Compose>(
    sample: Option<TimelineSample>,
    keyframes: &Keyframes<T>,
    underlying: &T,
    options: &TimelineOptions,
) -> Option<T> {
    let (iteration, eased, before) = resolve_timeline_step(sample, options)?;
    Some(keyframes.sample_composed(
        eased,
        before,
        iteration,
        underlying,
        options.composite,
        options.iteration_composite,
        &options.context,
    ))
}

/// Internal variant of [`evaluate_keyframes`] that computes the underlying
/// `base` lazily so deferred resolvers (such as [`TransformPose`](crate::transform::TransformPose))
/// evaluate `keyframes` against the layout reference box only when needed.
pub(crate) fn evaluate_keyframes_lazy<T: Interpolate>(
    sample: Option<TimelineSample>,
    keyframes: &Keyframes<T>,
    base: impl FnOnce() -> T,
    options: &TimelineOptions,
) -> T {
    match resolve_timeline_step(sample, options) {
        Some((_, eased, before)) => keyframes.sample(eased, before, &options.context),
        None => base(),
    }
}
