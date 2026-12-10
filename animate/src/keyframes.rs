//! Keyframe lists: a value sampled at a progress (CSS `@keyframes`).

use std::sync::Arc;

use crate::compose::{Compose, CompositeOperation, IterationCompositeOperation};
use crate::interpolate::{Interpolate, InterpolateContext};
use crate::timing::TimingFunction;

/// One keyframe: a value at an offset of the way through, the timing function
/// of the interval that starts here (CSS `animation-timing-function` inside a
/// keyframe), and an optional per-keyframe [`CompositeOperation`].
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframe<T> {
    /// Where the keyframe sits, `0.0..=1.0`.
    pub offset: f32,
    /// The value there.
    pub value: T,
    /// How the interval from this keyframe to the next is eased.
    pub timing: TimingFunction,
    /// Optional per-keyframe override for the animation's
    /// [`CompositeOperation`] (Web Animations Level 1 §5.2.3).
    pub composite: Option<CompositeOperation>,
}

impl<T> Keyframe<T> {
    /// `value` at `offset`, eased linearly to the next keyframe.
    #[must_use]
    pub fn new(offset: f32, value: T) -> Self {
        Self {
            offset,
            value,
            timing: TimingFunction::Linear,
            composite: None,
        }
    }

    /// The same keyframe, its interval eased by `timing`.
    #[must_use]
    pub fn eased(mut self, timing: TimingFunction) -> Self {
        self.timing = timing;
        self
    }

    /// The same keyframe, overriding the animation's composite operation with
    /// `composite`.
    #[must_use]
    pub const fn with_composite(mut self, composite: CompositeOperation) -> Self {
        self.composite = Some(composite);
        self
    }

    /// The per-keyframe composite override, if any.
    #[must_use]
    pub const fn composite(&self) -> Option<CompositeOperation> {
        self.composite
    }
}

/// A keyframe list, sampled at a progress: the pure half of a CSS
/// animation. Cheap to clone (shared).
///
/// The engine plays one over time ([`Motion::animate`](crate::Motion::animate),
/// [`Motion::animate_with`](crate::Motion::animate_with)); a host drives one
/// by a progress or timeline of its own ([`Anim::driven`](crate::Anim::driven),
/// [`Anim::from_timeline`](crate::Anim::from_timeline),
/// [`Anim::from_timeline_composed`](crate::Anim::from_timeline_composed)).
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframes<T> {
    frames: Arc<[Keyframe<T>]>,
    implicit_start: bool,
    implicit_end: bool,
}

impl<T: Interpolate> Keyframes<T> {
    /// A list from `frames`, in any order.
    ///
    /// Offsets are clamped to `0..=1` (a `NaN` one counts as `0`) and
    /// sorted, keyframes at one offset keeping their order. A list with no
    /// keyframe at `0` (or `1`) holds its first (last) value there: use
    /// [`partial`](Self::partial) instead when omitted endpoints should act as
    /// Web Animations neutral underlying keyframes.
    ///
    /// # Panics
    ///
    /// When `frames` is empty.
    #[must_use]
    pub fn new(frames: impl IntoIterator<Item = Keyframe<T>>) -> Self {
        let mut frames = normalise_frames(frames);
        assert!(!frames.is_empty(), "a keyframe list needs a keyframe");
        if frames[0].offset > 0.0 {
            let mut first = Keyframe::new(0.0, frames[0].value.clone());
            first.composite = frames[0].composite;
            frames.insert(0, first);
        }
        if let Some(last) = frames.last()
            && last.offset < 1.0
        {
            let mut end = Keyframe::new(1.0, last.value.clone());
            end.composite = last.composite;
            frames.push(end);
        }
        Self {
            frames: frames.into(),
            implicit_start: false,
            implicit_end: false,
        }
    }

    /// A partial keyframe list without cloning missing `0.0` / `1.0`
    /// endpoints (Web Animations Level 1 §5.3.2).
    ///
    /// Offsets are clamped to `0..=1` (a `NaN` one counts as `0`) and sorted
    /// stably. Returns `None` when `frames` is empty.
    ///
    /// When evaluated with [`sample_composed`](Self::sample_composed), an
    /// omitted `0.0` or `1.0` endpoint acts as a neutral keyframe whose value
    /// is the underlying value (so an animation targeting only `to { ... }`
    /// smoothly interpolates from whatever lies underneath). When evaluated
    /// with non-composed [`sample`](Self::sample), omitted endpoints hold the
    /// nearest authored keyframe.
    #[must_use]
    pub fn partial(frames: impl IntoIterator<Item = Keyframe<T>>) -> Option<Self> {
        let frames = normalise_frames(frames);
        if frames.is_empty() {
            return None;
        }
        let implicit_start = frames[0].offset > 0.0;
        let implicit_end = frames.last().is_some_and(|frame| frame.offset < 1.0);
        Some(Self {
            frames: frames.into(),
            implicit_start,
            implicit_end,
        })
    }

    /// From `from` to `to`, linearly.
    #[must_use]
    pub fn between(from: T, to: T) -> Self {
        Self::new([Keyframe::new(0.0, from), Keyframe::new(1.0, to)])
    }

    /// The keyframes, sorted.
    #[must_use]
    pub fn frames(&self) -> &[Keyframe<T>] {
        &self.frames
    }

    /// Whether this list has an omitted `0.0` endpoint (created via
    /// [`partial`](Self::partial)).
    #[must_use]
    pub const fn has_implicit_start(&self) -> bool {
        self.implicit_start
    }

    /// Whether this list has an omitted `1.0` endpoint (created via
    /// [`partial`](Self::partial)).
    #[must_use]
    pub const fn has_implicit_end(&self) -> bool {
        self.implicit_end
    }

    /// The value at `progress`, with CSS's default context. See
    /// [`sample`](Self::sample).
    #[must_use]
    pub fn at(&self, progress: f32) -> T {
        self.sample(progress, false, &InterpolateContext::DEFAULT)
    }

    /// The value at `progress` (Web Animations' keyframe effect value):
    /// the interval holding it, its own progress eased by its starting
    /// keyframe's timing function, the two keyframes interpolated by that.
    ///
    /// `before` is CSS's before flag for step timing functions (set when
    /// the progress is moving backwards). Outside `0..=1` the first or last
    /// interval extrapolates (for a [`partial`](Self::partial) list, progress
    /// before an omitted `0.0` or past an omitted `1.0` holds the nearest
    /// authored keyframe).
    #[must_use]
    pub fn sample(&self, progress: f32, before: bool, cx: &InterpolateContext) -> T {
        let frames = &self.frames;
        if frames.len() == 1 {
            return frames[0].value.clone();
        }
        let progress = if progress.is_nan() { 0.0 } else { progress };
        if self.implicit_start && progress < frames[0].offset {
            return frames[0].value.clone();
        }
        if self.implicit_end && progress > frames[frames.len() - 1].offset {
            return frames[frames.len() - 1].value.clone();
        }
        // The interval: the last keyframe at or before `progress` that has
        // a keyframe after it (the first interval below 0, or at 0 with the
        // `before` flag set so duplicate 0.0 keyframes return the first).
        let start = if progress < 0.0 || (progress == 0.0 && before) {
            0
        } else {
            frames[..frames.len() - 1]
                .iter()
                .rposition(|frame| frame.offset <= progress)
                .unwrap_or(0)
        };
        let (a, b) = (&frames[start], &frames[start + 1]);
        let span = b.offset - a.offset;
        if span <= 0.0 {
            return if progress < a.offset || (progress == 0.0 && a.offset == 0.0 && before) {
                a.value.clone()
            } else {
                b.value.clone()
            };
        }
        let local = (progress - a.offset) / span;
        let eased = a.timing.value(local, before);
        if eased.is_nan() {
            return a.value.clone();
        }
        a.value.interpolate(&b.value, eased, cx)
    }
}

enum VirtualFrame<'a, T> {
    Neutral,
    Authored(&'a Keyframe<T>),
}

impl<T: Compose> Keyframes<T> {
    fn eval_virtual_frame(
        &self,
        frame: &VirtualFrame<'_, T>,
        iter_count: u32,
        underlying: &T,
        composite: CompositeOperation,
        cx: &InterpolateContext,
    ) -> T {
        let authored = &self.frames;
        match frame {
            VirtualFrame::Authored(kf) => {
                let op = kf.composite.unwrap_or(composite);
                if iter_count == 0 {
                    return kf.value.composite(underlying, op, cx);
                }
                if !self.implicit_end {
                    let end_kf = &authored[authored.len() - 1];
                    let end_op = end_kf.composite.unwrap_or(composite);
                    if op == CompositeOperation::Replace && end_op != CompositeOperation::Replace {
                        let end_eff_0 = end_kf.value.composite(underlying, end_op, cx);
                        let acc = kf.value.accumulate(&end_eff_0, 1, cx);
                        if iter_count > 1 {
                            acc.accumulate(&end_kf.value, iter_count - 1, cx)
                        } else {
                            acc
                        }
                    } else {
                        kf.value
                            .accumulate(&end_kf.value, iter_count, cx)
                            .composite(underlying, op, cx)
                    }
                } else if composite == CompositeOperation::Replace {
                    kf.value
                        .accumulate(underlying, iter_count, cx)
                        .composite(underlying, op, cx)
                } else {
                    kf.value.composite(underlying, op, cx)
                }
            }
            VirtualFrame::Neutral => {
                if iter_count == 0 {
                    underlying.clone()
                } else if !self.implicit_end {
                    let end_kf = &authored[authored.len() - 1];
                    let end_op = end_kf.composite.unwrap_or(composite);
                    if end_op == CompositeOperation::Replace {
                        underlying.accumulate(&end_kf.value, iter_count, cx)
                    } else {
                        let acc = end_kf.value.accumulate(&end_kf.value, iter_count - 1, cx);
                        acc.composite(underlying, end_op, cx)
                    }
                } else if composite == CompositeOperation::Replace {
                    underlying.accumulate(underlying, iter_count, cx)
                } else {
                    underlying.clone()
                }
            }
        }
    }

    /// Samples this keyframe list with Web Animations Level 1 §5.3.2
    /// composition: per-keyframe and default [`CompositeOperation`],
    /// [`IterationCompositeOperation`] at `iteration`, and virtual neutral
    /// endpoints for [`partial`](Self::partial) lists.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_composed(
        &self,
        progress: f32,
        before: bool,
        iteration: u64,
        underlying: &T,
        composite: CompositeOperation,
        iteration_composite: IterationCompositeOperation,
        cx: &InterpolateContext,
    ) -> T {
        let authored = &self.frames;
        let start_pad = usize::from(self.implicit_start);
        let vlen = start_pad + authored.len() + usize::from(self.implicit_end);

        let iter_count = match iteration_composite {
            IterationCompositeOperation::Replace => 0,
            IterationCompositeOperation::Accumulate => u32::try_from(iteration).unwrap_or(u32::MAX),
        };

        let virtual_frame = |idx: usize| -> VirtualFrame<'_, T> {
            if (self.implicit_start && idx == 0) || (self.implicit_end && idx + 1 == vlen) {
                VirtualFrame::Neutral
            } else {
                VirtualFrame::Authored(&authored[idx - start_pad])
            }
        };

        let offset_at = |idx: usize| -> f32 {
            if self.implicit_start && idx == 0 {
                0.0
            } else if self.implicit_end && idx + 1 == vlen {
                1.0
            } else {
                authored[idx - start_pad].offset
            }
        };

        let eval_virtual = |idx: usize| -> T {
            self.eval_virtual_frame(&virtual_frame(idx), iter_count, underlying, composite, cx)
        };

        if vlen == 1 {
            return eval_virtual(0);
        }

        let progress = if progress.is_nan() { 0.0 } else { progress };
        let start = if progress < 0.0 || (progress == 0.0 && before) {
            0
        } else {
            (0..vlen - 1)
                .rev()
                .find(|&i| offset_at(i) <= progress)
                .unwrap_or(0)
        };
        let a_idx = start;
        let b_idx = start + 1;
        let a_offset = offset_at(a_idx);
        let b_offset = offset_at(b_idx);
        let span = b_offset - a_offset;
        if span <= 0.0 {
            return if progress < a_offset || (progress == 0.0 && a_offset == 0.0 && before) {
                eval_virtual(a_idx)
            } else {
                eval_virtual(b_idx)
            };
        }

        let local = (progress - a_offset) / span;
        let eased = match virtual_frame(a_idx) {
            VirtualFrame::Neutral => TimingFunction::Linear.value(local, before),
            VirtualFrame::Authored(kf) => kf.timing.value(local, before),
        };
        if eased.is_nan() || eased == 0.0 {
            return eval_virtual(a_idx);
        }
        if eased == 1.0 {
            return eval_virtual(b_idx);
        }
        eval_virtual(a_idx).interpolate(&eval_virtual(b_idx), eased, cx)
    }
}

fn normalise_frames<T>(frames: impl IntoIterator<Item = Keyframe<T>>) -> Vec<Keyframe<T>> {
    let mut frames: Vec<_> = frames
        .into_iter()
        .map(|mut frame| {
            frame.offset = if frame.offset.is_nan() {
                0.0
            } else {
                frame.offset.clamp(0.0, 1.0)
            };
            frame
        })
        .collect();
    frames.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    frames
}

#[cfg(test)]
mod tests {
    use super::{Keyframe, Keyframes};
    use crate::timing::TimingFunction;

    #[test]
    fn a_list_samples_its_intervals() {
        let frames = Keyframes::new([
            Keyframe::new(1.0, 10.0_f32),
            Keyframe::new(0.0, 0.0),
            Keyframe::new(0.5, 100.0).eased(TimingFunction::STEP_END),
        ]);
        // Exact: linear and step arithmetic on representable numbers.
        assert_eq!(frames.at(0.0), 0.0);
        assert_eq!(frames.at(0.25), 50.0);
        assert_eq!(frames.at(0.5), 100.0);
        assert_eq!(frames.at(0.75), 100.0, "step-end holds the interval");
        assert_eq!(frames.at(1.0), 10.0);
        assert_eq!(frames.at(-0.25), -50.0, "extrapolates the first interval");
    }

    #[test]
    fn missing_ends_hold_the_nearest_keyframe() {
        let frames = Keyframes::new([Keyframe::new(0.5, 4.0_f32)]);
        assert_eq!(frames.at(0.0), 4.0);
        assert_eq!(frames.at(1.0), 4.0);
        let frames = Keyframes::new([Keyframe::new(0.25, 0.0_f32), Keyframe::new(0.75, 1.0)]);
        assert_eq!(frames.at(0.1), 0.0);
        assert_eq!(frames.at(0.5), 0.5);
        assert_eq!(frames.at(0.9), 1.0);
    }

    #[test]
    fn endpoint_at_one_respects_before_flag_and_piecewise_linear_output() {
        use crate::InterpolateContext;

        let step = Keyframes::new([
            Keyframe::new(0.0, 0.0_f32).eased(TimingFunction::STEP_END),
            Keyframe::new(1.0, 100.0),
        ]);
        assert_eq!(step.sample(1.0, false, &InterpolateContext::DEFAULT), 100.0);
        assert_eq!(
            step.sample(1.0, true, &InterpolateContext::DEFAULT),
            0.0,
            "before flag takes the left-hand limit at the step boundary t = 1.0"
        );

        let linear_half = TimingFunction::linear([(Some(0.0), 0.0), (Some(1.0), 0.5)])
            .expect("valid piecewise linear");
        let frames = Keyframes::new([
            Keyframe::new(0.0, 0.0_f32).eased(linear_half),
            Keyframe::new(1.0, 100.0),
        ]);
        assert_eq!(
            frames.sample(1.0, false, &InterpolateContext::DEFAULT),
            50.0,
            "piecewise linear with y(1) = 0.5 must not snap to the end keyframe"
        );
    }

    #[test]
    fn t4_duplicate_zero_keyframes_follow_web_animations_boundary_rules() {
        use crate::InterpolateContext;

        let cx = InterpolateContext::DEFAULT;

        // Two duplicates at 0.0:
        let two = Keyframes::new([
            Keyframe::new(0.0, 10.0_f32),
            Keyframe::new(0.0, 20.0),
            Keyframe::new(1.0, 100.0),
        ]);
        assert_eq!(
            two.sample(-0.25, false, &cx),
            10.0,
            "progress < 0.0 with duplicate 0.0 keyframes must return the first keyframe"
        );
        assert_eq!(two.sample(-0.25, true, &cx), 10.0);
        assert_eq!(
            two.sample(0.0, true, &cx),
            10.0,
            "progress == 0.0 with before == true must return the first keyframe at 0.0"
        );
        assert_eq!(
            two.sample(0.0, false, &cx),
            20.0,
            "progress == 0.0 with before == false must return the last keyframe at 0.0"
        );

        // Three duplicates at 0.0:
        let three = Keyframes::new([
            Keyframe::new(0.0, 10.0_f32),
            Keyframe::new(0.0, 20.0),
            Keyframe::new(0.0, 30.0),
            Keyframe::new(1.0, 100.0),
        ]);
        assert_eq!(three.sample(-0.25, false, &cx), 10.0);
        assert_eq!(three.sample(0.0, true, &cx), 10.0);
        assert_eq!(three.sample(0.0, false, &cx), 30.0);

        // Three duplicates at 1.0:
        let end_dups = Keyframes::new([
            Keyframe::new(0.0, 0.0_f32),
            Keyframe::new(1.0, 80.0),
            Keyframe::new(1.0, 90.0),
            Keyframe::new(1.0, 100.0),
        ]);
        assert_eq!(end_dups.sample(1.0, false, &cx), 100.0);
        assert_eq!(
            end_dups.sample(1.0, true, &cx),
            100.0,
            "progress == 1.0 with duplicate 1.0 keyframes must return the last keyframe even with before == true"
        );
        assert_eq!(end_dups.sample(1.25, false, &cx), 100.0);
        assert_eq!(end_dups.sample(1.25, true, &cx), 100.0);
    }

    #[test]
    fn r2_new_preserves_composite_on_synthesised_boundary_keyframes() {
        use crate::{CompositeOperation, InterpolateContext, IterationCompositeOperation};

        let frames =
            Keyframes::new([Keyframe::new(0.5, 5.0_f32).with_composite(CompositeOperation::Add)]);
        assert_eq!(frames.frames().len(), 3);
        assert_eq!(frames.frames()[0].offset, 0.0);
        assert_eq!(
            frames.frames()[0].composite(),
            Some(CompositeOperation::Add),
            "synthesised 0.0 boundary keyframe must preserve first keyframe's composite"
        );
        assert_eq!(frames.frames()[2].offset, 1.0);
        assert_eq!(
            frames.frames()[2].composite(),
            Some(CompositeOperation::Add),
            "synthesised 1.0 boundary keyframe must preserve last keyframe's composite"
        );

        let cx = InterpolateContext::DEFAULT;
        assert_eq!(
            frames.sample_composed(
                0.0,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &cx,
            ),
            15.0
        );
        assert_eq!(
            frames.sample_composed(
                1.0,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &cx,
            ),
            15.0
        );
    }
}
