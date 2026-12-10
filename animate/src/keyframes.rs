//! Keyframe lists: a value sampled at a progress (CSS `@keyframes`).

use std::sync::Arc;

use crate::interpolate::{Interpolate, InterpolateContext};
use crate::timing::TimingFunction;

/// One keyframe: a value at an offset of the way through, and the timing
/// function of the interval that starts here (CSS
/// `animation-timing-function` inside a keyframe).
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframe<T> {
    /// Where the keyframe sits, `0.0..=1.0`.
    pub offset: f32,
    /// The value there.
    pub value: T,
    /// How the interval from this keyframe to the next is eased.
    pub timing: TimingFunction,
}

impl<T> Keyframe<T> {
    /// `value` at `offset`, eased linearly to the next keyframe.
    #[must_use]
    pub fn new(offset: f32, value: T) -> Self {
        Self {
            offset,
            value,
            timing: TimingFunction::Linear,
        }
    }

    /// The same keyframe, its interval eased by `timing`.
    #[must_use]
    pub fn eased(mut self, timing: TimingFunction) -> Self {
        self.timing = timing;
        self
    }
}

/// A keyframe list, sampled at a progress: the pure half of a CSS
/// animation. Cheap to clone (shared).
///
/// The engine plays one over time ([`Motion::animate`](crate::Motion::animate));
/// a host drives one by a progress of its own
/// ([`Anim::driven`](crate::Anim::driven)).
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframes<T> {
    frames: Arc<[Keyframe<T>]>,
}

impl<T: Interpolate> Keyframes<T> {
    /// A list from `frames`, in any order.
    ///
    /// Offsets are clamped to `0..=1` (a `NaN` one counts as `0`) and
    /// sorted, keyframes at one offset keeping their order. A list with no
    /// keyframe at `0` (or `1`) holds its first (last) value there: a CSS
    /// host supplies the underlying value as an explicit keyframe instead.
    ///
    /// # Panics
    ///
    /// When `frames` is empty.
    #[must_use]
    pub fn new(frames: impl IntoIterator<Item = Keyframe<T>>) -> Self {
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
        assert!(!frames.is_empty(), "a keyframe list needs a keyframe");
        frames.sort_by(|a, b| a.offset.total_cmp(&b.offset));
        if frames[0].offset > 0.0 {
            let first = Keyframe::new(0.0, frames[0].value.clone());
            frames.insert(0, first);
        }
        if let Some(last) = frames.last()
            && last.offset < 1.0
        {
            let end = Keyframe::new(1.0, last.value.clone());
            frames.push(end);
        }
        Self {
            frames: frames.into(),
        }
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
    /// interval extrapolates.
    #[must_use]
    pub fn sample(&self, progress: f32, before: bool, cx: &InterpolateContext) -> T {
        let frames = &self.frames;
        if frames.len() == 1 {
            return frames[0].value.clone();
        }
        let progress = if progress.is_nan() { 0.0 } else { progress };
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
}
