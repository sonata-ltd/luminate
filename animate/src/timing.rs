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

    /// Returns the first input progress `t ∈ [0.0, 1.0]` at which
    /// `self.value(t, false) >= threshold`, or `1.0` if it never reaches
    /// `threshold` within `[0.0, 1.0]`.
    ///
    /// Solves [`Linear`](Self::Linear), [`CubicBezier`](Self::CubicBezier),
    /// [`Steps`](Self::Steps), and [`PiecewiseLinear`](Self::PiecewiseLinear)
    /// analytically so narrow spikes and discontinuities are never missed by
    /// uniform sampling.
    pub(crate) fn first_crossing(&self, threshold: f32) -> f32 {
        match self {
            Self::Linear => threshold.clamp(0.0, 1.0),
            Self::CubicBezier(x1, y1, x2, y2) => {
                first_crossing_cubic_bezier(*x1, *y1, *x2, *y2, threshold).unwrap_or(1.0)
            }
            Self::Steps { count, position } => first_crossing_steps(*count, *position, threshold),
            Self::PiecewiseLinear(points) => first_crossing_piecewise_linear(points, threshold),
            Self::Easing(..) => {
                const STEPS: u32 = 4096;
                let mut previous = 0.0;
                for step in 0..=STEPS {
                    let p = step as f32 / STEPS as f32;
                    if self.value(p, false) >= threshold {
                        if step == 0 {
                            return 0.0;
                        }
                        let (mut low, mut high) = (previous, p);
                        for _ in 0..32 {
                            let mid = f32::midpoint(low, high);
                            if self.value(mid, false) >= threshold {
                                high = mid;
                            } else {
                                low = mid;
                            }
                        }
                        return high;
                    }
                    previous = p;
                }
                1.0
            }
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

/// Returns `[0.0, ...roots..., 1.0]` sorted, where `roots` are the real roots
/// of `3·ay·u² + 2·by·u + cy = 0` strictly inside `(0, 1)`.
fn cubic_bezier_y_knots(ay: f64, by: f64, cy: f64) -> ([f64; 4], usize) {
    let mut knots = [0.0_f64; 4];
    let mut len = 1_usize;

    let a = 3.0 * ay;
    let b = 2.0 * by;
    let c = cy;
    let scale = b.abs() + c.abs() + 1.0;

    if a.abs() <= 1e-12 * scale {
        if b.abs() > 1e-15 {
            let r = -c / b;
            if r > 0.0 && r < 1.0 {
                knots[len] = r;
                len += 1;
            }
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc > 0.0 {
            let sqrt_disc = disc.sqrt();
            let (r1, r2) = if b == 0.0 {
                let root = sqrt_disc / (2.0 * a).abs();
                (-root, root)
            } else {
                let q = -0.5 * (b + sqrt_disc.copysign(b));
                (q / a, c / q)
            };
            for r in [r1, r2] {
                if r > 0.0 && r < 1.0 {
                    knots[len] = r;
                    len += 1;
                }
            }
        } else if disc >= -1e-12 * (b * b + 4.0 * (a * c).abs() + 1.0) {
            let r = -b / (2.0 * a);
            if r > 0.0 && r < 1.0 {
                knots[len] = r;
                len += 1;
            }
        }
    }

    knots[len] = 1.0;
    len += 1;
    knots[..len].sort_by(f64::total_cmp);
    (knots, len)
}

/// Bisects a monotonic interval `[u0, u1]` where `pred(u0)` is `false` and
/// `pred(u1)` is `true`, returning the smallest `u` satisfying `pred`.
fn bisect_u(mut lo: f64, mut hi: f64, pred: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if pred(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Analytically finds the first `t ∈ [0.0, 1.0]` where
/// `eval_cubic_bezier(x1, y1, x2, y2, t) >= threshold`, or `None` if the
/// curve never reaches `threshold` within `[0.0, 1.0]`.
///
/// Because `x(u)` is monotonically increasing on `[0, 1]` for clamped
/// `x1, x2 ∈ [0, 1]`, the earliest `t = x(u)` with `y(u) >= threshold`
/// corresponds to the smallest `u ∈ [0, 1]` with `y(u) >= threshold`.
/// Partitioning `[0, 1]` at the real roots of `y'(u) = 0` in `(0, 1)` yields
/// at most three monotonic intervals, so narrow early spikes are never missed.
fn first_crossing_cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, threshold: f32) -> Option<f32> {
    if threshold.is_nan()
        || !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
    {
        return None;
    }
    if threshold <= 0.0 {
        return Some(0.0);
    }
    if !threshold.is_finite() {
        return None;
    }

    let x1_c = f64::from(x1).clamp(0.0, 1.0);
    let x2_c = f64::from(x2).clamp(0.0, 1.0);
    let y1_d = f64::from(y1);
    let y2_d = f64::from(y2);
    let th = f64::from(threshold);

    let cx = 3.0 * x1_c;
    let bx = 3.0 * (x2_c - x1_c) - cx;
    let ax = 1.0 - cx - bx;

    let cy = 3.0 * y1_d;
    let by = 3.0 * (y2_d - y1_d) - cy;
    let ay = 1.0 - cy - by;

    let sample_x = |u: f64| ((ax * u + bx) * u + cx) * u;
    let sample_y = |u: f64| ((ay * u + by) * u + cy) * u;
    let (knots, len) = cubic_bezier_y_knots(ay, by, cy);

    let to_t = |u: f64| -> f32 {
        let mut t = (sample_x(u) as f32).clamp(0.0, 1.0);
        if t < 1.0 && eval_cubic_bezier(x1, y1, x2, y2, t) < threshold {
            let next = t.next_up().min(1.0);
            if eval_cubic_bezier(x1, y1, x2, y2, next) >= threshold {
                t = next;
            }
        }
        t
    };

    for pair in knots[..len].windows(2) {
        let (u0, u1) = (pair[0], pair[1]);
        if u0 >= u1 {
            continue;
        }
        let y0 = sample_y(u0);
        if y0 >= th || (y0 as f32) >= threshold {
            return Some(to_t(u0));
        }
        let y1_val = sample_y(u1);
        if y1_val >= th {
            return Some(to_t(bisect_u(u0, u1, |u| sample_y(u) >= th)));
        }
        if (y1_val as f32) >= threshold {
            return Some(to_t(bisect_u(u0, u1, |u| {
                (sample_y(u) as f32) >= threshold
            })));
        }
    }

    let y_end = sample_y(1.0);
    (y_end >= th || (y_end as f32) >= threshold).then_some(1.0)
}

/// Analytically finds the first `t ∈ [0.0, 1.0]` where
/// `eval_steps(count, position, t, false) >= threshold`.
fn first_crossing_steps(count: u32, position: StepPosition, threshold: f32) -> f32 {
    if threshold <= 0.0 {
        return 0.0;
    }
    let steps = u64::from(count.max(1));
    let offset = u64::from(matches!(
        position,
        StepPosition::JumpStart | StepPosition::Start | StepPosition::JumpBoth
    ));
    let jumps = match position {
        StepPosition::JumpStart
        | StepPosition::Start
        | StepPosition::JumpEnd
        | StepPosition::End => steps,
        StepPosition::JumpNone => steps.saturating_sub(1).max(1),
        StepPosition::JumpBoth => steps.saturating_add(1),
    };

    let scaled = f64::from(threshold) * jumps as f64;
    if !scaled.is_finite() || scaled > jumps as f64 {
        return 1.0;
    }
    let mut step_needed = scaled.ceil().max(0.0) as u64;
    // Account for `f64 -> f32` rounding where `(step_needed - 1) / jumps`
    // already rounds up to `threshold`.
    if step_needed > 0 && ((step_needed - 1) as f64 / jumps as f64) as f32 >= threshold {
        step_needed -= 1;
    }
    if step_needed > jumps {
        return 1.0;
    }

    let k = step_needed.saturating_sub(offset);
    if k >= steps {
        return 1.0;
    }
    let mut t = (k as f64 / steps as f64) as f32;
    if t < 1.0 && eval_steps(count, position, t, false) < threshold {
        t = t.next_up().min(1.0);
    }
    t
}

/// Analytically finds the first `t ∈ [0.0, 1.0]` where
/// `eval_piecewise_linear(points, t, false) >= threshold`.
fn first_crossing_piecewise_linear(points: &[(f32, f32)], threshold: f32) -> f32 {
    match points {
        [] => return threshold.clamp(0.0, 1.0),
        [(_, y)] => return if *y >= threshold { 0.0 } else { 1.0 },
        _ => {}
    }

    if eval_piecewise_linear(points, 0.0, false) >= threshold {
        return 0.0;
    }

    let check_segment = |a: (f32, f32), b: (f32, f32), lo: f32, hi: f32| -> Option<f32> {
        if lo >= hi {
            return None;
        }
        let (x0, y0) = (f64::from(a.0), f64::from(a.1));
        let (x1, y1) = (f64::from(b.0), f64::from(b.1));
        let dx = x1 - x0;
        if dx == 0.0 {
            return None;
        }
        let dy = y1 - y0;
        let th = f64::from(threshold);
        let y_lo = y0 + dy * (f64::from(lo) - x0) / dx;
        if y_lo >= th {
            return Some(lo);
        }
        let y_hi = y0 + dy * (f64::from(hi) - x0) / dx;
        if dy > 0.0 && y_hi >= th {
            if y_hi == th && eval_piecewise_linear(points, hi, false) < threshold {
                return None;
            }
            let t = (x0 + (th - y0) / dy * dx).clamp(f64::from(lo), f64::from(hi));
            return Some(t as f32);
        }
        None
    };

    // 1. Leading extrapolation before `points[0].0`.
    let first = points[0];
    if first.0 > 0.0 {
        let hi = first.0.min(1.0);
        if let Some(t) = check_segment(points[0], points[1], 0.0, hi) {
            return t;
        }
    }

    // 2. Authored segments in order, handling duplicate-input discontinuities
    // using the right-hand limit (`before = false`).
    for i in 0..points.len() - 1 {
        let a = points[i];
        let b = points[i + 1];

        if (0.0..=1.0).contains(&a.0) && b.0 > a.0 && a.1 >= threshold {
            return a.0;
        }
        if b.0 <= a.0 {
            continue;
        }

        let lo = a.0.max(0.0);
        let hi = b.0.min(1.0);
        if lo < hi
            && let Some(t) = check_segment(a, b, lo, hi)
        {
            return t;
        }
        if b.0 >= 1.0 {
            break;
        }
    }

    // 3. Final knot when inside `[0.0, 1.0]`.
    let last = points[points.len() - 1];
    if (0.0..=1.0).contains(&last.0) && last.1 >= threshold {
        return last.0;
    }

    // 4. Trailing extrapolation after `last.0`.
    if last.0 < 1.0 {
        let lo = last.0.max(0.0);
        if let Some(t) = check_segment(points[points.len() - 2], last, lo, 1.0) {
            return t;
        }
    }

    1.0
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

    #[test]
    fn first_crossing_is_exact_for_linear_steps_and_narrow_piecewise_linear() {
        assert_eq!(TimingFunction::Linear.first_crossing(0.5), 0.5);
        assert_eq!(TimingFunction::STEP_START.first_crossing(0.5), 0.0);
        assert_eq!(TimingFunction::STEP_END.first_crossing(0.5), 1.0);
        assert_eq!(
            TimingFunction::Steps {
                count: 4,
                position: StepPosition::JumpStart,
            }
            .first_crossing(0.5),
            0.25
        );
        assert_eq!(
            TimingFunction::Steps {
                count: 4,
                position: StepPosition::JumpEnd,
            }
            .first_crossing(0.5),
            0.5
        );
        assert_eq!(
            TimingFunction::Steps {
                count: 4,
                position: StepPosition::JumpNone,
            }
            .first_crossing(0.5),
            0.5
        );
        assert_eq!(
            TimingFunction::Steps {
                count: 4,
                position: StepPosition::JumpBoth,
            }
            .first_crossing(0.5),
            0.5
        );

        // Narrow spike between 4096-grid samples at 0.1000.
        let spike = TimingFunction::PiecewiseLinear(Arc::from([
            (0.0, 0.0),
            (0.0999, 0.0),
            (0.1000, 0.8),
            (0.1001, 0.0),
            (0.95, 1.0),
            (1.0, 1.0),
        ]));
        let crossing = spike.first_crossing(0.5);
        let expected = 0.0999 + (0.5 / 0.8) * 0.0001;
        assert!(
            (crossing - expected).abs() < 1e-6,
            "narrow spike crossing = {crossing}, expected {expected}"
        );

        // Duplicate-input jump discontinuity at 0.3.
        let jump = TimingFunction::PiecewiseLinear(Arc::from([
            (0.0, 0.0),
            (0.3, 0.2),
            (0.3, 0.7),
            (1.0, 1.0),
        ]));
        assert_eq!(jump.first_crossing(0.5), 0.3);

        // Approaches 0.5 then drops at the knot via discontinuity: must not trigger there.
        let drop_at_half = TimingFunction::PiecewiseLinear(Arc::from([
            (0.0, 0.0),
            (0.2, 0.5),
            (0.2, 0.1),
            (1.0, 1.0),
        ]));
        let after_drop = drop_at_half.first_crossing(0.5);
        let expected_after = 0.2 + (0.4 / 0.9) * 0.8;
        assert!(
            (after_drop - expected_after).abs() < 1e-5,
            "got {after_drop}, expected {expected_after}"
        );
    }

    #[test]
    fn first_crossing_cubic_bezier_catches_narrow_early_spike_and_edge_cases() {
        use super::first_crossing_cubic_bezier;

        // Narrow early peak above 0.5 with x-width strictly smaller than 1/4096:
        // peaks around u ≈ 0.0035 (t ≈ 3.6e-5, strictly between grid steps 0 and 1
        // of a 4096-step uniform grid), dips deeply negative, and only crosses 0.5
        // again near the end of the curve.
        let (x1, y1, x2, y2) = (0.0_f32, 140.0_f32, 1.0_f32, -20_000.0_f32);
        let bezier = TimingFunction::CubicBezier(x1, y1, x2, y2);
        let grid_hit = (0..=4096_u32)
            .map(|s| s as f32 / 4096.0)
            .find(|&p| bezier.value(p, false) >= 0.5)
            .expect("eventually reaches 1.0");
        assert!(
            grid_hit > 0.9,
            "sanity check: 4096-step grid should miss the narrow early spike (hit {grid_hit})"
        );
        let exact = first_crossing_cubic_bezier(x1, y1, x2, y2, 0.5).expect("early crossing");
        assert!(
            exact > 0.0 && exact < 1.0 / 4096.0,
            "analytical crossing must catch the early spike inside (0, 1/4096), got {exact}"
        );
        assert!(
            bezier.value(exact, false) >= 0.5,
            "curve at exact crossing {exact} must reach >= 0.5, got {}",
            bezier.value(exact, false)
        );
        assert!(
            bezier.value(exact * 0.25, false) < 0.5,
            "curve must be below 0.5 before the early spike"
        );
        assert_eq!(bezier.first_crossing(0.5), exact);

        // Edge case: threshold <= 0.0 returns Some(0.0).
        assert_eq!(
            first_crossing_cubic_bezier(0.25, 0.1, 0.25, 1.0, 0.0),
            Some(0.0)
        );
        assert_eq!(
            first_crossing_cubic_bezier(0.25, 0.1, 0.25, 1.0, -0.5),
            Some(0.0)
        );

        // Edge case: curve never reaches threshold returns None (first_crossing -> 1.0).
        assert_eq!(first_crossing_cubic_bezier(0.25, 0.1, 0.25, 1.0, 1.5), None);
        assert_eq!(TimingFunction::EASE.first_crossing(1.5), 1.0);

        // Edge case: tangential overshoot peak touching threshold = 0.5 at u = 0.25.
        // y1 = 41/27, y2 = -10/9 has y(0.25) = 0.5 and y'(0.25) = 0 (local maximum).
        let (tx1, ty1, tx2, ty2) = (0.2_f32, 41.0 / 27.0, 0.8_f32, -10.0 / 9.0);
        let tangent = first_crossing_cubic_bezier(tx1, ty1, tx2, ty2, 0.5)
            .expect("tangential peak must be detected");
        // x(0.25) for x1=0.2, x2=0.8: cx=0.6, bx=1.2, ax=-0.8 -> (( -0.8*0.25 + 1.2)*0.25 + 0.6)*0.25 = 0.2125.
        assert!(
            (tangent - 0.2125).abs() < 1e-4,
            "tangential crossing expected ~0.2125, got {tangent}"
        );

        // Edge case: degenerate quadratic y(u) where ay == 0 (y2 = y1 + 1/3).
        let (qx1, qy1, qx2, qy2) = (0.25_f32, 2.0_f32, 0.75_f32, 2.0_f32 + 1.0 / 3.0);
        let quad_t = first_crossing_cubic_bezier(qx1, qy1, qx2, qy2, 0.5).expect("quadratic");
        let quad = TimingFunction::CubicBezier(qx1, qy1, qx2, qy2);
        assert!(quad.value(quad_t, false) >= 0.5);
        assert!(quad.value((quad_t - 1e-4).max(0.0), false) < 0.5);

        // Edge cases: x1 == 0 && x2 == 0 and x1 == 1 && x2 == 1.
        let t00 = first_crossing_cubic_bezier(0.0, 0.0, 0.0, 0.0, 0.5).expect("0,0");
        assert!((t00 - 0.5).abs() < 1e-5, "got {t00}");
        let t11 = first_crossing_cubic_bezier(1.0, 1.0, 1.0, 1.0, 0.5).expect("1,1");
        assert!((t11 - 0.5).abs() < 1e-5, "got {t11}");
        let t00_fast = first_crossing_cubic_bezier(0.0, 1.0, 0.0, 1.0, 0.5).expect("0,1,0,1");
        let expected_00_fast = (1.0 - 0.5_f64.cbrt()).powi(3) as f32;
        assert!(
            (t00_fast - expected_00_fast).abs() < 1e-5,
            "got {t00_fast}, expected {expected_00_fast}"
        );
        let t11_slow = first_crossing_cubic_bezier(1.0, 0.0, 1.0, 0.0, 0.5).expect("1,0,1,0");
        let expected_11_slow = (1.0 - (1.0 - 0.5_f64.cbrt()).powi(3)) as f32;
        assert!(
            (t11_slow - expected_11_slow).abs() < 1e-5,
            "got {t11_slow}, expected {expected_11_slow}"
        );

        // Standard CSS presets cross 0.5 accurately.
        for preset in [
            TimingFunction::EASE,
            TimingFunction::EASE_IN,
            TimingFunction::EASE_OUT,
            TimingFunction::EASE_IN_OUT,
        ] {
            let t = preset.first_crossing(0.5);
            assert!(preset.value(t, false) >= 0.5, "{preset:?} at {t}");
            assert!(
                preset.value((t - 1e-4).max(0.0), false) < 0.5,
                "{preset:?} before {t}"
            );
        }
    }
}
