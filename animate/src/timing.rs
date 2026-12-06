//! CSS timing functions (CSS Easing Functions Levels 1 & 2) with full
//! `before`-flag evaluation for reversed and step-discontinuous curves.

use std::sync::Arc;

use iced_core::animation::Easing;

/// Where the jumps of a [`TimingFunction::Steps`] curve occur (CSS Easing
/// Functions Level 1 §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StepPosition {
    /// First jump occurs at the start (`t = 0`): CSS `jump-start`.
    JumpStart,
    /// Last jump occurs at the end (`t = 1`): CSS `jump-end` (the default).
    #[default]
    JumpEnd,
    /// Neither start nor end jumps (`count - 1` jumps, spanning `0..=1`): CSS
    /// `jump-none`.
    JumpNone,
    /// Both start and end jump (`count + 1` jumps): CSS `jump-both`.
    JumpBoth,
    /// Equivalent to [`JumpStart`](Self::JumpStart): CSS `start`.
    Start,
    /// Equivalent to [`JumpEnd`](Self::JumpEnd): CSS `end`.
    End,
}

/// A crate-owned timing function: maps a normalised input progress `t` to an
/// output progress, respecting CSS's `before` flag on discontinuous curves.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum TimingFunction {
    /// Identity mapping: `t`.
    #[default]
    Linear,
    /// CSS `cubic-bezier(x1, y1, x2, y2)` with `x1, x2 ∈ [0, 1]`.
    CubicBezier(f32, f32, f32, f32),
    /// CSS `steps(count, position)`.
    ///
    /// `count` is the number of intervals (`0` is treated as `1`).
    Steps {
        /// Number of step intervals.
        count: u32,
        /// Where the jumps occur.
        position: StepPosition,
    },
    /// CSS `linear(...)` piecewise-linear easing: `(input, output)` control
    /// points sorted by `input`.
    PiecewiseLinear(Arc<[(f32, f32)]>),
    /// Compatibility wrapper around `iced_core::animation::Easing` (including
    /// `Easing::Custom`).
    Easing(Easing),
}

impl TimingFunction {
    /// CSS `ease`: `cubic-bezier(0.25, 0.1, 0.25, 1.0)`.
    pub const EASE: Self = Self::CubicBezier(0.25, 0.1, 0.25, 1.0);

    /// CSS `ease-in`: `cubic-bezier(0.42, 0.0, 1.0, 1.0)`.
    pub const EASE_IN: Self = Self::CubicBezier(0.42, 0.0, 1.0, 1.0);

    /// CSS `ease-out`: `cubic-bezier(0.0, 0.0, 0.58, 1.0)`.
    pub const EASE_OUT: Self = Self::CubicBezier(0.0, 0.0, 0.58, 1.0);

    /// CSS `ease-in-out`: `cubic-bezier(0.42, 0.0, 0.58, 1.0)`.
    pub const EASE_IN_OUT: Self = Self::CubicBezier(0.42, 0.0, 0.58, 1.0);

    /// CSS `step-start`: `steps(1, jump-start)`.
    pub const STEP_START: Self = Self::Steps {
        count: 1,
        position: StepPosition::JumpStart,
    };

    /// CSS `step-end`: `steps(1, jump-end)`.
    pub const STEP_END: Self = Self::Steps {
        count: 1,
        position: StepPosition::JumpEnd,
    };

    /// Converts an `iced_core::animation::Easing` into a [`TimingFunction`]
    /// in a `const` context.
    #[must_use]
    pub const fn from_easing(easing: Easing) -> Self {
        match easing {
            Easing::Linear => Self::Linear,
            other => Self::Easing(other),
        }
    }

    /// Evaluates the timing function at input progress `t`.
    ///
    /// `before` is CSS's *before flag* (CSS Easing Functions Level 1 §2.3.1,
    /// Web Animations Level 1 §4.9.1): `false` during normal forward playback,
    /// `true` when sampling a reversed run or before-phase boundary so that
    /// step discontinuities (`Steps`, duplicate-input `PiecewiseLinear`) take
    /// the left-hand limit at jump points.
    #[must_use]
    pub fn value(&self, t: f32, before: bool) -> f32 {
        if t.is_nan() {
            return f32::NAN;
        }
        match self {
            Self::Linear => t,
            Self::CubicBezier(x1, y1, x2, y2) => eval_cubic_bezier(*x1, *y1, *x2, *y2, t),
            Self::Steps { count, position } => eval_steps(*count, *position, t, before),
            Self::PiecewiseLinear(points) => eval_piecewise_linear(points, t, before),
            Self::Easing(easing) => easing.value(t),
        }
    }
}

impl From<Easing> for TimingFunction {
    fn from(easing: Easing) -> Self {
        Self::from_easing(easing)
    }
}

/// Evaluates CSS `cubic-bezier(x1, y1, x2, y2)` at `t` in `f64` (CSS Easing
/// Functions Level 1 §2.2.1).
fn eval_cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, t: f32) -> f32 {
    let x1 = f64::from(x1).clamp(0.0, 1.0);
    let x2 = f64::from(x2).clamp(0.0, 1.0);
    let y1 = f64::from(y1);
    let y2 = f64::from(y2);
    let t = f64::from(t);

    if t <= 0.0 {
        let slope = if x1 > 0.0 {
            y1 / x1
        } else if x2 > 0.0 {
            y2 / x2
        } else {
            0.0
        };
        return (t * slope) as f32;
    }
    if t >= 1.0 {
        let slope = if x2 < 1.0 {
            (1.0 - y2) / (1.0 - x2)
        } else if x1 < 1.0 {
            (1.0 - y1) / (1.0 - x1)
        } else {
            0.0
        };
        return (1.0 + (t - 1.0) * slope) as f32;
    }

    let cx = 3.0 * x1;
    let bx = 3.0 * (x2 - x1) - cx;
    let ax = 1.0 - cx - bx;

    let cy = 3.0 * y1;
    let by = 3.0 * (y2 - y1) - cy;
    let ay = 1.0 - cy - by;

    let sample_x = |u: f64| ((ax * u + bx) * u + cx) * u;
    let deriv_x = |u: f64| (3.0 * ax * u + 2.0 * bx) * u + cx;
    let sample_y = |u: f64| ((ay * u + by) * u + cy) * u;

    // Bracketed Newton-Raphson with guaranteed bisection fallback.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = t;

    for _ in 0..48 {
        let err = sample_x(u) - t;
        if err.abs() <= 1e-10 || (hi - lo) <= 1e-12 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let d = deriv_x(u);
        if d.abs() > 1e-12 {
            let candidate = u - err / d;
            if candidate > lo && candidate < hi {
                u = candidate;
                continue;
            }
        }
        u = f64::midpoint(lo, hi);
    }

    sample_y(u) as f32
}

/// Evaluates CSS `steps(count, position)` at `t` with the CSS `before` flag
/// (CSS Easing Functions Level 1 §2.3.1).
fn eval_steps(count: u32, position: StepPosition, t: f32, before: bool) -> f32 {
    let steps = count.max(1);
    let t = f64::from(t);
    let scaled = t * f64::from(steps);

    let mut current_step = scaled.floor();

    if matches!(
        position,
        StepPosition::JumpStart | StepPosition::Start | StepPosition::JumpBoth
    ) {
        current_step += 1.0;
    }

    if before && scaled.rem_euclid(1.0) == 0.0 {
        current_step -= 1.0;
    }

    if t >= 0.0 && current_step < 0.0 {
        current_step = 0.0;
    }

    let jumps = match position {
        StepPosition::JumpStart
        | StepPosition::Start
        | StepPosition::JumpEnd
        | StepPosition::End => steps,
        StepPosition::JumpNone => steps.saturating_sub(1).max(1),
        StepPosition::JumpBoth => steps.saturating_add(1),
    };
    let jumps = f64::from(jumps);

    if t <= 1.0 && current_step > jumps {
        current_step = jumps;
    }

    (current_step / jumps) as f32
}

/// Evaluates CSS `linear(...)` piecewise-linear easing at `t` with the CSS
/// `before` flag (CSS Easing Functions Level 2 §2.1.1).
fn eval_piecewise_linear(points: &[(f32, f32)], t: f32, before: bool) -> f32 {
    match points {
        [] => return t,
        [(_, y)] => return *y,
        _ => {}
    }

    let lerp_pair = |a: (f32, f32), b: (f32, f32)| -> f32 {
        let dx = f64::from(b.0) - f64::from(a.0);
        if dx == 0.0 {
            return a.1;
        }
        let ratio = (f64::from(t) - f64::from(a.0)) / dx;
        (f64::from(a.1) + (f64::from(b.1) - f64::from(a.1)) * ratio) as f32
    };

    let first = points[0];
    let last = points[points.len() - 1];

    if t < first.0 {
        return lerp_pair(points[0], points[1]);
    }
    if t > last.0 {
        return lerp_pair(points[points.len() - 2], last);
    }

    if before {
        // Left-hand limit at discontinuities: first point with input >= t.
        let idx = points.partition_point(|&(x, _)| x < t);
        if points[idx].0 == t {
            return points[idx].1;
        }
        lerp_pair(points[idx - 1], points[idx])
    } else {
        // Right-hand limit at discontinuities: last point with input <= t.
        let after = points.partition_point(|&(x, _)| x <= t);
        let idx = after.saturating_sub(1);
        if points[idx].0 == t {
            return points[idx].1;
        }
        lerp_pair(points[idx], points[idx + 1])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use iced_core::animation::Easing;

    use super::{StepPosition, TimingFunction};

    #[test]
    fn linear_is_identity() {
        let f = TimingFunction::Linear;
        for t in [-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5] {
            assert_eq!(f.value(t, false), t);
            assert_eq!(f.value(t, true), t);
        }
        assert!(f.value(f32::NAN, false).is_nan());
    }

    #[test]
    fn cubic_bezier_matches_css_presets_and_boundaries() {
        // Linear cubic-bezier(0, 0, 1, 1) matches identity.
        let linear = TimingFunction::CubicBezier(0.0, 0.0, 1.0, 1.0);
        for i in 0..=10 {
            let t = i as f32 / 10.0;
            assert!((linear.value(t, false) - t).abs() < 1e-6);
        }

        // CSS `ease`: cubic-bezier(0.25, 0.1, 0.25, 1.0)
        // Known midpoint at t = 0.5 is ~0.8024034.
        let ease = TimingFunction::EASE;
        assert_eq!(ease.value(0.0, false), 0.0);
        assert_eq!(ease.value(1.0, false), 1.0);
        let mid = ease.value(0.5, false);
        assert!((mid - 0.802_403_4).abs() < 1e-4, "ease(0.5) = {mid}");

        // CSS `ease-in-out` is symmetric around (0.5, 0.5).
        let eio = TimingFunction::EASE_IN_OUT;
        assert!((eio.value(0.5, false) - 0.5).abs() < 1e-5);
        assert!((eio.value(0.25, false) + eio.value(0.75, false) - 1.0).abs() < 1e-5);

        // Overshooting control points (y > 1 and y < 0) produce overshoot.
        let back = TimingFunction::CubicBezier(0.34, 1.56, 0.64, 1.0);
        assert!(back.value(0.5, false) > 1.0);

        // Tangent extrapolation outside [0, 1].
        let curve = TimingFunction::CubicBezier(0.25, 0.5, 0.75, 0.5);
        assert!((curve.value(-0.5, false) - (-1.0)).abs() < 1e-5);
        assert!((curve.value(1.5, false) - 2.0).abs() < 1e-5);
    }

    #[test]
    fn steps_follow_css_easing_spec_including_before_flag() {
        // steps(4, jump-end)
        let jump_end = TimingFunction::Steps {
            count: 4,
            position: StepPosition::JumpEnd,
        };
        assert_eq!(jump_end.value(0.0, false), 0.0);
        assert_eq!(jump_end.value(0.24, false), 0.0);
        assert_eq!(jump_end.value(0.25, false), 0.25);
        assert_eq!(jump_end.value(0.5, false), 0.5);
        assert_eq!(jump_end.value(0.75, false), 0.75);
        assert_eq!(jump_end.value(1.0, false), 1.0);

        // With `before = true`, exact jump boundaries step down by one.
        assert_eq!(jump_end.value(0.0, true), 0.0);
        assert_eq!(jump_end.value(0.25, true), 0.0);
        assert_eq!(jump_end.value(0.5, true), 0.25);
        assert_eq!(jump_end.value(0.75, true), 0.5);
        assert_eq!(jump_end.value(1.0, true), 0.75);

        // steps(4, jump-start)
        let jump_start = TimingFunction::Steps {
            count: 4,
            position: StepPosition::JumpStart,
        };
        assert_eq!(jump_start.value(0.0, false), 0.25);
        assert_eq!(jump_start.value(0.25, false), 0.5);
        assert_eq!(jump_start.value(0.75, false), 1.0);
        assert_eq!(jump_start.value(1.0, false), 1.0);
        assert_eq!(jump_start.value(0.0, true), 0.0);
        assert_eq!(jump_start.value(0.25, true), 0.25);
        assert_eq!(jump_start.value(0.5, true), 0.5);
        assert_eq!(jump_start.value(1.0, true), 1.0);

        // steps(4, jump-none): 3 jumps -> 0, 1/3, 2/3, 1.
        let jump_none = TimingFunction::Steps {
            count: 4,
            position: StepPosition::JumpNone,
        };
        assert_eq!(jump_none.value(0.0, false), 0.0);
        assert!((jump_none.value(0.25, false) - 1.0 / 3.0).abs() < 1e-6);
        assert!((jump_none.value(0.5, false) - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(jump_none.value(0.75, false), 1.0);
        assert_eq!(jump_none.value(0.25, true), 0.0);
        assert!((jump_none.value(0.5, true) - 1.0 / 3.0).abs() < 1e-6);

        // steps(4, jump-both): 5 jumps -> 1/5, 2/5, 3/5, 4/5.
        let jump_both = TimingFunction::Steps {
            count: 4,
            position: StepPosition::JumpBoth,
        };
        assert!((jump_both.value(0.0, false) - 0.2).abs() < 1e-6);
        assert!((jump_both.value(0.25, false) - 0.4).abs() < 1e-6);
        assert!((jump_both.value(0.75, false) - 0.8).abs() < 1e-6);
        assert_eq!(jump_both.value(1.0, false), 1.0);
        assert_eq!(jump_both.value(0.0, true), 0.0);
        assert!((jump_both.value(0.25, true) - 0.2).abs() < 1e-6);
        assert!((jump_both.value(1.0, true) - 0.8).abs() < 1e-6);

        // Aliases `Start` / `End` agree with `JumpStart` / `JumpEnd`.
        let start = TimingFunction::Steps {
            count: 4,
            position: StepPosition::Start,
        };
        let end = TimingFunction::Steps {
            count: 4,
            position: StepPosition::End,
        };
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for before in [false, true] {
                assert_eq!(start.value(t, before), jump_start.value(t, before));
                assert_eq!(end.value(t, before), jump_end.value(t, before));
            }
        }
    }

    #[test]
    fn piecewise_linear_interpolates_extrapolates_and_respects_before() {
        let f = TimingFunction::PiecewiseLinear(Arc::from([
            (0.0, 0.0),
            (0.5, 0.2),
            (0.5, 0.8),
            (1.0, 1.0),
        ]));
        assert_eq!(f.value(0.0, false), 0.0);
        assert!((f.value(0.25, false) - 0.1).abs() < 1e-6);
        assert_eq!(f.value(0.5, false), 0.8);
        assert_eq!(f.value(0.5, true), 0.2);
        assert!((f.value(0.75, false) - 0.9).abs() < 1e-6);
        assert_eq!(f.value(1.0, false), 1.0);
        // Extrapolation past ends.
        assert!((f.value(-0.5, false) - (-0.2)).abs() < 1e-6);
        assert!((f.value(1.5, false) - 1.2).abs() < 1e-6);
    }

    #[test]
    fn from_iced_easing_matches_exactly() {
        let linear: TimingFunction = Easing::Linear.into();
        assert_eq!(linear, TimingFunction::Linear);

        let ease_out: TimingFunction = Easing::EaseOut.into();
        for i in 0..=10 {
            let t = i as f32 / 10.0;
            assert_eq!(ease_out.value(t, false), Easing::EaseOut.value(t));
        }
    }
}
