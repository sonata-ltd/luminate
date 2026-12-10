//! Structured springs: a value made of numbers arranged in
//! a structure — a [`LengthPercentage`](crate::values::LengthPercentage)
//! expression, a [`TransformOrigin`](crate::transform::TransformOrigin), a
//! [`Gradient`](crate::gradient::Gradient) — animated number by number.
//!
//! Each number (a *leaf*) is its own one-component engine track, so every
//! curve the engine runs applies to it unchanged: a spring keeps its
//! velocity across a retarget, an ease restarts its progress. What the
//! structure adds is the *correspondence* between the leaves of the value
//! the state holds and those of a new target: corresponding leaves
//! retarget in place, keeping position and velocity; parts of the
//! state the target lacks fade their coefficient to zero and are removed,
//! exactly, once it rests there; parts new in the target enter at
//! coefficient zero, at rest.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use arc_swap::ArcSwap;
use iced_core::Color;

use crate::color::{self, ColorSpace, Component, HueMethod, Interpolation, StopColor};
use crate::key::{MotionKey, TrackKey};
use crate::timing::TimingFunction;
use crate::track::{self, Curve, CurveKind, Nanos, Tier, Track};

/// The space an animated colour moves through from one value to the next.
///
/// Shared by gradient colour stops, drop-shadow colours, box- and text-shadow
/// colours, and future colour-bearing CSS properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ColorAnimation {
    /// CSS `<color>` interpolation's default (Color 4 §13.3): Oklab, or
    /// gamma-encoded sRGB when both colours are legacy. Rectangular: no
    /// hue route.
    #[default]
    Default,
    /// Another space (an extension of CSS). A polar space gives hue leaves,
    /// unwrapped on each retarget against their current position by the hue
    /// method; under a bouncy spring the hue need not move monotonically.
    In(Interpolation),
}

/// The space a colour's leaves are in, and its hue method when it is polar
/// (opt-in).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafSpace {
    pub(crate) space: ColorSpace,
    hue: Option<HueMethod>,
    /// Read back as a legacy colour (both ends legacy, sRGB).
    legacy: bool,
}

pub(crate) fn leaf_space(colors: ColorAnimation, a_legacy: bool, b_legacy: bool) -> LeafSpace {
    match colors {
        ColorAnimation::Default | ColorAnimation::In(Interpolation::Default) => {
            if a_legacy && b_legacy {
                LeafSpace {
                    space: ColorSpace::Srgb,
                    hue: None,
                    legacy: true,
                }
            } else {
                LeafSpace {
                    space: ColorSpace::Oklab,
                    hue: None,
                    legacy: false,
                }
            }
        }
        ColorAnimation::In(Interpolation::Rectangular(space)) => LeafSpace {
            space: space.into(),
            hue: None,
            legacy: false,
        },
        ColorAnimation::In(Interpolation::Polar(space, method)) => LeafSpace {
            space: space.into(),
            hue: Some(method),
            legacy: false,
        },
    }
}

/// `color` in `space`, components and alpha, missing as `None`.
pub(crate) fn components(color: &StopColor, space: ColorSpace) -> ([Option<f64>; 3], Option<f64>) {
    let converted = color::convert(color, space);
    (converted.components, converted.alpha)
}

/// Premultiplied leaves from plain components (the hue, if any, is not
/// premultiplied).
pub(crate) fn premultiply(space: ColorSpace, c: [f64; 3], alpha: f64) -> [f32; 4] {
    let hue = color::hue_index(space);
    let mut out = [0.0_f32; 4];
    for i in 0..3 {
        out[i] = if Some(i) == hue { c[i] } else { c[i] * alpha } as f32;
    }
    out[3] = alpha as f32;
    out
}

/// Unpremultiplies `leaves` in `space`, keeping any polar hue untouched.
pub(crate) fn unpremultiply(space: ColorSpace, leaves: [f32; 4]) -> ([f64; 3], f64) {
    let hue = color::hue_index(space);
    let alpha = f64::from(leaves[3]);
    let mut c = [0.0; 3];
    for i in 0..3 {
        let v = f64::from(leaves[i]);
        c[i] = if Some(i) == hue || alpha == 0.0 {
            if Some(i) == hue { v } else { 0.0 }
        } else {
            v / alpha
        };
    }
    (c, alpha)
}

/// Premultiplied leaves (unpremultiplied when alpha is missing) and
/// missing-component flags for `color` resting in `space`.
pub(crate) fn rest_leaves(color: &StopColor, space: ColorSpace) -> ([f32; 4], [bool; 4]) {
    let (c, alpha) = components(color, space);
    let missing = [
        c[0].is_none(),
        c[1].is_none(),
        c[2].is_none(),
        alpha.is_none(),
    ];
    let plain = c.map(|v| v.unwrap_or(0.0));
    let values = match alpha {
        Some(a) => premultiply(space, plain, a),
        None => [plain[0] as f32, plain[1] as f32, plain[2] as f32, 0.0],
    };
    (values, missing)
}

/// Unpremultiplies `leaves` in `space` in `f64`, leaving polar hue and
/// alpha-missing states unscaled.
fn unpremultiply_f64(space: ColorSpace, leaves: [f64; 4], alpha_missing: bool) -> ([f64; 3], f64) {
    let hue = color::hue_index(space);
    let alpha = leaves[3];
    let mut c = [0.0; 3];
    for i in 0..3 {
        let v = leaves[i];
        c[i] = if Some(i) == hue || alpha_missing {
            v
        } else if alpha == 0.0 {
            0.0
        } else {
            v / alpha
        };
    }
    (c, alpha)
}

/// Premultiplies `c` in `space` in `f64`, leaving polar hue and alpha-missing
/// states unscaled.
fn premultiply_f64(space: ColorSpace, c: [f64; 3], alpha: f64, alpha_missing: bool) -> [f64; 4] {
    let hue = color::hue_index(space);
    let mut out = [0.0; 4];
    for i in 0..3 {
        out[i] = if Some(i) == hue || alpha_missing {
            c[i]
        } else {
            c[i] * alpha
        };
    }
    out[3] = if alpha_missing { 0.0 } else { alpha };
    out
}

/// Rebuilds a [`StopColor`] from its `leaves` in `space`, preserving channels
/// marked missing (`missing[3]` means leaves `0..3` are stored unpremultiplied).
pub(crate) fn color_of(space: LeafSpace, leaves: [f32; 4], missing: [bool; 4]) -> StopColor {
    let (c, alpha) = if missing[3] {
        (
            [
                f64::from(leaves[0]),
                f64::from(leaves[1]),
                f64::from(leaves[2]),
            ],
            None,
        )
    } else {
        let (c, a) = unpremultiply(space.space, leaves);
        (c, Some(a))
    };
    let comps = std::array::from_fn(|i| {
        if missing[i] {
            Component::Missing
        } else {
            Component::Value(c[i] as f32)
        }
    });
    let alpha = match alpha {
        Some(a) => Component::Value((a as f32).clamp(0.0, 1.0)),
        None => Component::Missing,
    };
    let made = if space.legacy {
        StopColor::legacy(space.space, comps, alpha)
    } else {
        StopColor::new(space.space, comps, alpha)
    };
    made.unwrap_or_else(|_| StopColor::from(iced_core::Color::TRANSPARENT))
}

/// A colour's retarget, formed before any leaf changes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColorPlan {
    space: LeafSpace,
    /// Per-leaf reseats `(position, velocity)` applied before retargeting
    /// (space conversion, missing-component carry-forward, alpha
    /// re-premultiplication, or powerless-hue jump).
    reseat: [Option<(f32, f32)>; 4],
    /// Turns taken off the hue leaf (renormalised), and which leaf.
    shift: Option<(usize, f32)>,
    goal: [f32; 4],
    missing: [bool; 4],
    /// Whether this plan fills any missing non-hue colour channel or missing
    /// alpha, which would visually jump before a positive delay elapses.
    fills_visible_missing: bool,
}

impl ColorPlan {
    /// Whether carrying forward missing components would change the displayed
    /// colour immediately if applied ahead of a positive delay.
    pub(crate) const fn fills_visible_missing(&self) -> bool {
        self.fills_visible_missing
    }
}

/// Points a colour's leaves at `color`: in the pair's space,
/// converting the state's leaves — position and velocity — when the space
/// changes; missing components carry forward per CSS Color 4 §13.4–13.5;
/// polar hues unwrap against the current position.
///
/// `None` when a converted position or velocity, or the goal, is past
/// `f32`: the pair is then not representable leaf by leaf.
pub(crate) fn plan_color(
    stop_color: &[Leaf; 4],
    stop_space: LeafSpace,
    stop_missing: [bool; 4],
    color: &StopColor,
    colors: ColorAnimation,
    leaves: &Leaves<'_>,
) -> Option<ColorPlan> {
    let space = leaf_space(colors, stop_space.legacy, color.is_legacy());
    let mut now = stop_color.map(|leaf| leaves.value(leaf));
    let mut vel = stop_color.map(|leaf| leaves.velocity(leaf));
    let mut reseat: [Option<(f32, f32)>; 4] = [None; 4];
    let mut cur_missing = stop_missing;
    let mut converted_hue_powerless = false;

    if space.space != stop_space.space {
        let h = 1e-3_f64;
        let now_f64 = now.map(f64::from);
        let vel_f64 = vel.map(f64::from);
        let ahead_in: [f64; 4] = std::array::from_fn(|i| now_f64[i] + vel_f64[i] * h);

        let alpha_missing = stop_missing[3];
        let (mut to_src_c, to_alpha) = unpremultiply_f64(stop_space.space, now_f64, alpha_missing);
        let (mut ahead_src_c, ahead_alpha) =
            unpremultiply_f64(stop_space.space, ahead_in, alpha_missing);
        for i in 0..3 {
            if stop_missing[i] {
                to_src_c[i] = 0.0;
                ahead_src_c[i] = 0.0;
            }
        }

        let to_c = color::from_xyz(space.space, color::to_xyz(stop_space.space, to_src_c));
        let ahead_c = color::from_xyz(space.space, color::to_xyz(stop_space.space, ahead_src_c));

        let carried = color::carry_forward_missing(
            stop_space.space,
            [stop_missing[0], stop_missing[1], stop_missing[2]],
            space.space,
        );
        cur_missing = [carried[0], carried[1], carried[2], alpha_missing];

        let to_out = premultiply_f64(space.space, to_c, to_alpha, alpha_missing);
        let ahead_out = premultiply_f64(space.space, ahead_c, ahead_alpha, alpha_missing);
        let mut pos_f64 = to_out;
        let mut out_vel_f64: [f64; 4] = std::array::from_fn(|i| (ahead_out[i] - to_out[i]) / h);

        if let Some(h_idx) = color::hue_index(space.space) {
            if cur_missing[h_idx] {
                pos_f64[h_idx] = 0.0;
                out_vel_f64[h_idx] = 0.0;
            } else if to_c[h_idx].is_nan() || color::is_powerless(space.space, to_c) {
                pos_f64[h_idx] = 0.0;
                out_vel_f64[h_idx] = 0.0;
                converted_hue_powerless = true;
            } else if ahead_c[h_idx].is_nan() || color::is_powerless(space.space, ahead_c) {
                pos_f64[h_idx] = to_c[h_idx];
                out_vel_f64[h_idx] = 0.0;
            } else {
                // Unwrap the hue delta across 0°/360° so a colour moving past
                // red does not receive a ~360,000°/s finite-difference velocity.
                let dh = (ahead_c[h_idx] - to_c[h_idx] + 180.0).rem_euclid(360.0) - 180.0;
                pos_f64[h_idx] = to_c[h_idx];
                out_vel_f64[h_idx] = dh / h;
            }
        }

        for i in 0..3 {
            if cur_missing[i] {
                pos_f64[i] = 0.0;
                out_vel_f64[i] = 0.0;
            }
        }
        if alpha_missing {
            pos_f64[3] = 0.0;
            out_vel_f64[3] = 0.0;
        }

        for i in 0..4 {
            let p = pos_f64[i] as f32;
            let v = out_vel_f64[i] as f32;
            if !p.is_finite() || !v.is_finite() {
                return None;
            }
            now[i] = p;
            vel[i] = v;
            reseat[i] = Some((p, v));
        }
    }

    finish_color_plan(
        space,
        now,
        vel,
        reseat,
        cur_missing,
        converted_hue_powerless,
        color,
    )
}

/// Plans a retarget from an authored colour that has settled at rest,
/// re-seating the leaves in the pair's space directly from `settled` with
/// CSS Color 4 §13.4–13.5 missing-component carry-forward applied before
/// premultiplication, so no stale [`LeafSpace`], round-trip drift, or
/// flattened `Component::Missing` carries over.
pub(crate) fn plan_settled_color(
    settled: &StopColor,
    color: &StopColor,
    colors: ColorAnimation,
) -> Option<ColorPlan> {
    let space = leaf_space(colors, settled.is_legacy(), color.is_legacy());
    let (start_c, start_alpha) = components(settled, space.space);
    let (target_c, target_alpha) = components(color, space.space);

    let mut from_plain = [0.0_f64; 3];
    let mut to_plain = [0.0_f64; 3];
    let mut missing = [false; 4];
    for i in 0..3 {
        match (start_c[i], target_c[i]) {
            (Some(a), Some(b)) => {
                from_plain[i] = a;
                to_plain[i] = b;
            }
            (Some(a), None) => {
                from_plain[i] = a;
                to_plain[i] = a;
            }
            (None, Some(b)) => {
                from_plain[i] = b;
                to_plain[i] = b;
            }
            (None, None) => {
                missing[i] = true;
            }
        }
    }

    let (from_alpha, to_alpha) = match (start_alpha, target_alpha) {
        (Some(a), Some(b)) => (Some(a), Some(b)),
        (Some(a), None) => (Some(a), Some(a)),
        (None, Some(b)) => (Some(b), Some(b)),
        (None, None) => {
            missing[3] = true;
            (None, None)
        }
    };

    if let (Some(method), Some(h)) = (space.hue, color::hue_index(space.space)) {
        if missing[h] {
            // Both hues are missing: keep leaf at 0 and missing.
        } else if start_c[h].is_none() {
            let to = to_plain[h].rem_euclid(360.0);
            from_plain[h] = to;
            to_plain[h] = to;
        } else if target_c[h].is_none() {
            let from = from_plain[h].rem_euclid(360.0);
            from_plain[h] = from;
            to_plain[h] = from;
        } else {
            // Both hues authored (or converted, where a powerless hue came
            // back missing above): CSS Color 4 makes a hue powerless only
            // on conversion, so an authored hue always interpolates, as it
            // does in a gradient between the same two colours.
            let base = from_plain[h].rem_euclid(360.0);
            let (a, b) = color::fix_hues(base, to_plain[h].rem_euclid(360.0), method);
            from_plain[h] = base;
            to_plain[h] = base + (b - a);
        }
    }

    let pack = |plain: [f64; 3], alpha: Option<f64>| -> [f32; 4] {
        match alpha {
            Some(a) => premultiply(space.space, plain, a),
            None => [plain[0] as f32, plain[1] as f32, plain[2] as f32, 0.0],
        }
    };
    let hue_idx = color::hue_index(space.space);
    let fills_visible_missing = (0..3)
        .any(|i| Some(i) != hue_idx && start_c[i].is_none() && !missing[i])
        || (start_alpha.is_none() && !missing[3]);
    let now = pack(from_plain, from_alpha);
    let goal = pack(to_plain, to_alpha);
    (now.iter().all(|v| v.is_finite()) && goal.iter().all(|v| v.is_finite())).then_some(ColorPlan {
        space,
        reseat: now.map(|position| Some((position, 0.0))),
        shift: None,
        goal,
        missing,
        fills_visible_missing,
    })
}

fn finish_color_plan(
    space: LeafSpace,
    mut now: [f32; 4],
    vel: [f32; 4],
    mut reseat: [Option<(f32, f32)>; 4],
    cur_missing: [bool; 4],
    converted_hue_powerless: bool,
    color: &StopColor,
) -> Option<ColorPlan> {
    let (current, current_alpha) = if cur_missing[3] {
        (
            [f64::from(now[0]), f64::from(now[1]), f64::from(now[2])],
            None,
        )
    } else {
        let (c, a) = unpremultiply(space.space, now);
        (c, Some(a))
    };
    let (target, target_alpha) = components(color, space.space);

    let mut next_missing = [false; 4];
    let goal_alpha = target_alpha.or(current_alpha);
    next_missing[3] = goal_alpha.is_none();
    let start_alpha = current_alpha.or(goal_alpha);
    let hue_idx = color::hue_index(space.space);

    // If current alpha was missing (leaves stored unpremultiplied) and target
    // brings a present alpha, carry that alpha to the start and re-premultiply
    // existing non-hue colour leaves while preserving their velocities.
    if cur_missing[3]
        && let Some(a) = goal_alpha
    {
        for i in 0..3 {
            if !cur_missing[i] && Some(i) != hue_idx {
                let p = (f64::from(now[i]) * a) as f32;
                let v = (f64::from(vel[i]) * a) as f32;
                if !p.is_finite() || !v.is_finite() {
                    return None;
                }
                now[i] = p;
                reseat[i] = Some((p, v));
            }
        }
        let a_f32 = a as f32;
        if !a_f32.is_finite() {
            return None;
        }
        now[3] = a_f32;
        reseat[3] = Some((a_f32, 0.0));
    }

    let mut start_plain = current;
    let mut plain = [0.0_f64; 3];
    for i in 0..3 {
        match (cur_missing[i], target[i]) {
            (false, Some(b)) => plain[i] = b,
            (false, None) => plain[i] = current[i],
            (true, Some(b)) => {
                start_plain[i] = b;
                plain[i] = b;
                // Carry present target channel to the start pose (polar hue is
                // handled below so it also gets normalised).
                if Some(i) != hue_idx || space.hue.is_none() {
                    let (p, v) = if Some(i) == hue_idx || next_missing[3] {
                        (b as f32, 0.0)
                    } else {
                        let a0 = start_alpha.unwrap_or(0.0);
                        let va = if cur_missing[3] {
                            0.0
                        } else {
                            f64::from(vel[3])
                        };
                        ((b * a0) as f32, (b * va) as f32)
                    };
                    if !p.is_finite() || !v.is_finite() {
                        return None;
                    }
                    now[i] = p;
                    reseat[i] = Some((p, v));
                }
            }
            (true, None) => {
                next_missing[i] = true;
            }
        }
    }

    let shift = adjust_polar_hue(
        space,
        &mut now,
        &mut reseat,
        &mut plain,
        &current,
        &start_plain,
        &target,
        cur_missing,
        next_missing,
        converted_hue_powerless,
    );

    let fills_visible_missing = (0..3)
        .any(|i| Some(i) != hue_idx && cur_missing[i] && !next_missing[i])
        || (cur_missing[3] && !next_missing[3]);
    let goal = match goal_alpha {
        Some(a) => premultiply(space.space, plain, a),
        None => [plain[0] as f32, plain[1] as f32, plain[2] as f32, 0.0],
    };
    goal.iter().all(|v| v.is_finite()).then_some(ColorPlan {
        space,
        reseat,
        shift,
        goal,
        missing: next_missing,
        fills_visible_missing,
    })
}

#[allow(clippy::too_many_arguments)]
fn adjust_polar_hue(
    space: LeafSpace,
    now: &mut [f32; 4],
    reseat: &mut [Option<(f32, f32)>; 4],
    plain: &mut [f64; 3],
    current: &[f64; 3],
    start_plain: &[f64; 3],
    target: &[Option<f64>; 3],
    cur_missing: [bool; 4],
    next_missing: [bool; 4],
    converted_hue_powerless: bool,
) -> Option<(usize, f32)> {
    let (Some(method), Some(h)) = (space.hue, color::hue_index(space.space)) else {
        return None;
    };
    if next_missing[h] {
        return None;
    }
    if cur_missing[h] {
        let to = target[h].unwrap_or(0.0).rem_euclid(360.0) as f32;
        reseat[h] = Some((to, 0.0));
        plain[h] = f64::from(to);
        return None;
    }
    // Powerless only where a conversion made it so (CSS Color 4): an
    // authored hue interpolates even at zero chroma.
    let _ = start_plain;
    let target_powerless = target[h].is_none();
    let current_powerless = converted_hue_powerless;
    if target_powerless {
        // The missing/powerless target hue takes the current one's.
        plain[h] = current[h];
    } else if current_powerless {
        // A powerless hue jumps, invisibly: its chroma is within ε.
        let to = target[h].unwrap_or(0.0).rem_euclid(360.0) as f32;
        reseat[h] = Some((to, 0.0));
        now[h] = to;
        plain[h] = f64::from(to);
    } else {
        let at = f64::from(now[h]);
        let base = at.rem_euclid(360.0);
        let (a, b) = color::fix_hues(base, target[h].unwrap_or(0.0).rem_euclid(360.0), method);
        plain[h] = at + (b - a);
    }
    // Renormalised far from zero, the motion unchanged.
    let position = f64::from(now[h]);
    if position.abs() > 720.0 || plain[h].abs() > 720.0 {
        let turns = (position / 360.0).trunc() * 360.0;
        plain[h] -= turns;
        return Some((h, -(turns as f32)));
    }
    None
}

/// Carries out [`plan_color`] or [`plan_settled_color`]'s plan.
pub(crate) fn apply_color(
    stop_color: &[Leaf; 4],
    stop_space: &mut LeafSpace,
    stop_missing: &mut [bool; 4],
    plan: ColorPlan,
    leaves: &mut Leaves<'_>,
) {
    for (leaf, reseat) in stop_color.iter().zip(plan.reseat) {
        if let Some((position, velocity)) = reseat {
            leaves.reseat(*leaf, position, velocity, position);
        }
    }
    *stop_space = plan.space;
    *stop_missing = plan.missing;
    if let Some((h, delta)) = plan.shift
        && delta != 0.0
    {
        leaves.shift(stop_color[h], delta);
    }
    for (leaf, value) in stop_color.iter().zip(plan.goal) {
        leaves.retarget(*leaf, value);
    }
}

/// A colour's leaves as the colour they show: in sRGB, clamped there for
/// sRGB leaves (a spring's overshoot), gamut-mapped (CSS Color 4 §13) from
/// any other space.
pub(crate) fn read_color(space: LeafSpace, values: [f32; 4]) -> Color {
    let (c, alpha) = unpremultiply(space.space, values);
    let alpha = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let rgb = if space.space == ColorSpace::Srgb {
        c.map(|v| v as f32)
    } else {
        let linear = color::from_xyz(ColorSpace::SrgbLinear, color::to_xyz(space.space, c));
        color::gamut_map(linear.map(|v| v as f32)).map(color::encode_srgb)
    };
    let [r, g, b] = rgb.map(|v| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    });
    Color { r, g, b, a: alpha }
}

/// Blends two sRGB colours `t` of the way in the space `colors` selects
/// (premultiplied, gamut-mapped back to sRGB when leaving sRGB).
pub(crate) fn interpolate_color(a: Color, b: Color, t: f32, colors: ColorAnimation) -> Color {
    let space = leaf_space(colors, true, true);
    let method = match colors {
        ColorAnimation::In(Interpolation::Polar(_, method)) => method,
        _ => HueMethod::Shorter,
    };
    let (pa, pb) = color::pair(
        &color::convert(&StopColor::from(a), space.space),
        &color::convert(&StopColor::from(b), space.space),
        space.space,
        method,
    );
    let t64 = f64::from(t);
    let p: [f32; 4] = std::array::from_fn(|i| (pa[i] + (pb[i] - pa[i]) * t64) as f32);
    read_color(space, p)
}

/// The timeline of a discrete switch (CSS's 50% rule), the progress it
/// switches at, and, for a monotonic single-run timeline, how long after
/// its start it switches.
///
/// Under an ease the switch follows the curve's own progress (≥ 0.5),
/// which an overshooting timing function can cross more than once. Under a
/// spring it follows a linear timeline over the spring's perceptual
/// duration (plus its delay), switching once at its middle.
pub(crate) fn timeline(curve: &Curve) -> (Curve, f32, Option<Duration>) {
    match curve.kind() {
        CurveKind::Ease { .. } => (curve.clone(), 0.5, None),
        // A spring has no iterations: its repeat and direction are ignored
        // (warned once by its track), so its switch runs once and forwards.
        CurveKind::Spring(params) => (
            Curve::ease(TimingFunction::Linear, params.duration()).delayed(curve.delay()),
            0.5,
            Some(after(curve, params.duration().as_secs_f64() / 2.0)),
        ),
    }
}

/// How long after a declaration under `curve` a switch `seconds` into its
/// run happens: at once when a negative delay starts the run past it.
fn after(curve: &Curve, seconds: f64) -> Duration {
    Duration::from_secs_f64((curve.delay().as_secs_f64() + seconds).max(0.0))
}

/// Adds an optional duration to the engine clock in nanoseconds.
pub(crate) fn instant(clock: u64, after: Option<Duration>) -> Option<u64> {
    after.map(|after| clock.saturating_add(u64::try_from(after.as_nanos()).unwrap_or(u64::MAX)))
}

/// A leaf: an index into the state's tracks.
pub(crate) type Leaf = u32;

/// A value animated leaf by leaf; see the [module](self).
pub(crate) trait Structure: Clone + PartialEq + Send + Sync + 'static {
    /// Its leaves, in the structure the state holds: the union of the
    /// structures retargeted to and not yet removed.
    type State: Clone + Send + Sync + 'static;
    /// What a handle reads.
    type Output: Clone + PartialEq + Send + Sync + 'static;

    /// A state resting at `self`.
    fn rest(&self, leaves: &mut Leaves<'_>) -> Self::State;

    /// A state resting at `output` (preserving any options on `self`), used
    /// when a transition takes over from a one-shot currently showing its
    /// underlying `base`.
    fn rest_from_output(&self, output: &Self::Output, leaves: &mut Leaves<'_>) -> Self::State;

    /// Points `state` at `self`.
    fn retarget(&self, state: &mut Self::State, leaves: &mut Leaves<'_>);

    /// Removes, exactly, what rests at no contribution ("removal is
    /// exact"); the default removes nothing.
    fn prune(_state: &mut Self::State, _leaves: &mut Leaves<'_>) {}

    /// The leaves that run on a curve of their own (a discrete change's
    /// timeline), which a change of the value's curve does not retune.
    fn timelines(_state: &Self::State) -> Vec<Leaf> {
        Vec::new()
    }

    /// After the value's curve changed: restarts what runs on a curve
    /// derived from it (a pending switch's timeline). The default has none.
    fn restart_timelines(_state: &mut Self::State, _leaves: &mut Leaves<'_>) {}

    /// The value `state` shows, its leaves read through `reader`.
    fn read(state: &Self::State, reader: &dyn Reader) -> Self::Output;
}

/// The leaves as a read sees them.
pub(crate) trait Reader {
    /// The leaf's value (its target, for a target read).
    fn at(&self, leaf: Leaf) -> f32;
    /// Whether this read represents the leaf at its authored declaration.
    fn at_declaration(&self, leaf: Leaf) -> bool;
    /// The engine's clock, in nanoseconds (`u64::MAX` for a target read:
    /// every pending instant has passed).
    fn clock(&self) -> u64;
}

/// The leaves of one structured value: creates, retargets and releases the
/// tracks behind them, under the engine's track map lock.
pub(crate) struct Leaves<'a> {
    pub(crate) key: MotionKey,
    pub(crate) group: u64,
    pub(crate) curve: Curve,
    /// The strongest tier a consumer has marked on this group.
    pub(crate) tier: Option<Tier>,
    /// The engine's clock, in nanoseconds, at this declaration.
    pub(crate) clock: u64,
    /// What the engine's tracks share.
    pub(crate) cx: &'a track::Context,
    pub(crate) map: &'a mut HashMap<TrackKey, Arc<Track>>,
    pub(crate) tracks: &'a mut Vec<Option<Arc<Track>>>,
    /// The `TrackKey::Leaf` ordinal for each occupied slot in `tracks`.
    pub(crate) ordinals: &'a mut Vec<Option<u64>>,
    pub(crate) free: &'a mut Vec<Leaf>,
    pub(crate) salt: &'a mut u64,
    /// Whether any leaf was created or released through this handle.
    pub(crate) mutated: bool,
    /// Whether leaf retargets inside this operation start a one-shot run
    /// ([`Motion::play`](crate::Motion::play)): marks leaves as one-shot with
    /// `hold_before = false` so reversed delays show their backwards-filled
    /// start, while [`OneShot`] tracks `outside` fill against `base`.
    pub(crate) one_shot: bool,
}

impl Leaves<'_> {
    /// The curve leaves are retargeted under.
    pub(crate) fn curve(&self) -> &Curve {
        &self.curve
    }

    /// A new leaf resting at `value`.
    pub(crate) fn rest(&mut self, value: f32) -> Leaf {
        *self.salt += 1;
        let ordinal = *self.salt;
        let key = TrackKey::Leaf {
            parent: self.key,
            group: self.group,
            ordinal,
        };
        let track = Arc::new(Track::new(&self.curve, &[value], None, key, self.cx));
        if let Some(tier) = self.tier {
            track.mark_tier(tier);
        }
        let _ = self.map.insert(key, Arc::clone(&track));
        self.mutated = true;
        if let Some(leaf) = self.free.pop() {
            self.tracks[leaf as usize] = Some(track);
            self.ordinals[leaf as usize] = Some(ordinal);
            leaf
        } else {
            let leaf = Leaf::try_from(self.tracks.len()).expect("fewer than 2³² leaves");
            self.tracks.push(Some(track));
            self.ordinals.push(Some(ordinal));
            leaf
        }
    }

    /// A new leaf at `from`, at rest, headed for `to` under the curve.
    pub(crate) fn enter(&mut self, from: f32, to: f32) -> Leaf {
        let leaf = self.rest(from);
        self.retarget(leaf, to);
        leaf
    }

    fn track(&self, leaf: Leaf) -> &Arc<Track> {
        self.tracks[leaf as usize]
            .as_ref()
            .expect("a leaf the state holds")
    }

    /// A new leaf at `from`, at rest, headed for `to` under `curve` rather
    /// than the value's: a discrete change's timeline.
    pub(crate) fn enter_with(&mut self, curve: &Curve, from: f32, to: f32) -> Leaf {
        let leaf = self.rest(from);
        if self.one_shot {
            let leaf_curve = curve.clone().fill(crate::track::Fill::Both);
            self.track(leaf)
                .restart(&leaf_curve, &[from], &[to], self.clock);
        } else {
            self.track(leaf).retarget(curve, &[to], self.clock);
        }
        leaf
    }

    /// Restarts `leaf` from `from` to `to` under `curve` (used for the
    /// one-shot gate track).
    pub(crate) fn restart_track(&mut self, leaf: Leaf, curve: &Curve, from: f32, to: f32) {
        self.track(leaf).restart(curve, &[from], &[to], self.clock);
    }

    /// Moves `leaf`, and its target, by `delta`, its motion unchanged.
    pub(crate) fn shift(&mut self, leaf: Leaf, delta: f32) {
        self.track(leaf).shift(&[delta]);
    }

    /// Points `leaf` at `to`, keeping its position and velocity.
    pub(crate) fn retarget(&mut self, leaf: Leaf, to: f32) {
        if self.one_shot {
            let from = self.value(leaf);
            let leaf_curve = self.curve.clone().fill(crate::track::Fill::Both);
            self.track(leaf)
                .restart(&leaf_curve, &[from], &[to], self.clock);
            return;
        }
        let curve = self.curve.clone();
        self.track(leaf).retarget(&curve, &[to], self.clock);
    }

    /// Points every `(leaf, to)` at its target as the parts of one value:
    /// when any target changed, an ease restarts them all in one run from
    /// where they are (an unchanged one too), shortened only when every
    /// moving part reverses (CSS Transitions §3 applies to the value as a
    /// whole). Springs keep each leaf's motion, as [`retarget`](Self::retarget).
    pub(crate) fn retarget_together(&mut self, targets: &[(Leaf, f32)]) {
        if self.one_shot {
            for &(leaf, to) in targets {
                self.retarget(leaf, to);
            }
            return;
        }
        let curve = self.curve.clone();
        if !matches!(curve.kind(), crate::CurveKind::Ease { .. }) {
            for &(leaf, to) in targets {
                self.retarget(leaf, to);
            }
            return;
        }
        if targets
            .iter()
            .all(|&(leaf, to)| self.track(leaf).is_declared(&curve, &[to]))
        {
            return;
        }
        let reversing = targets
            .iter()
            .all(|&(leaf, to)| self.track(leaf).reverses_or_holds(&curve, &[to]));
        for &(leaf, to) in targets {
            self.track(leaf)
                .retarget_in_group(&curve, &[to], self.clock, reversing);
        }
    }

    /// Puts `leaf` at `position`, moving at `velocity`, headed for `to`.
    pub(crate) fn reseat(&mut self, leaf: Leaf, position: f32, velocity: f32, to: f32) {
        let curve = self.curve.clone();
        self.track(leaf)
            .reseat(&curve, &[position], &[velocity], &[to], self.clock);
    }

    pub(crate) fn value(&self, leaf: Leaf) -> f32 {
        self.track(leaf).value()[0]
    }

    pub(crate) fn target(&self, leaf: Leaf) -> f32 {
        let mut out = [0.0];
        self.track(leaf).target_into(&mut out);
        out[0]
    }

    pub(crate) fn velocity(&self, leaf: Leaf) -> f32 {
        self.track(leaf).velocity()[0]
    }

    pub(crate) fn is_settled(&self, leaf: Leaf) -> bool {
        self.track(leaf).is_settled()
    }

    /// Whether the leaf has settled at a declaration of exactly `value`.
    /// A leaf returned to its origin still needs its declaration if recurved.
    pub(crate) fn rests_at(&self, leaf: Leaf, value: f32) -> bool {
        self.rests_at_declaration(leaf) && self.value(leaf) == value && self.target(leaf) == value
    }

    /// Whether the leaf's run ends at its declaration (not, say, back
    /// at its start after an even number of alternating runs).
    pub(crate) fn ends_at_declaration(&self, leaf: Leaf) -> bool {
        self.track(leaf).ends_at_declaration()
    }

    pub(crate) fn rests_at_declaration(&self, leaf: Leaf) -> bool {
        self.track(leaf).ends_at_declaration() && self.is_settled(leaf)
    }

    /// Every leaf the state holds, under the value's new curve: each keeps
    /// its target, position and velocity, and the curve applies as a
    /// changed curve does to a scalar track (an ease restarts its progress,
    /// a spring retunes, a repeat or delay starts over) — except `skip`.
    pub(crate) fn recurve(&mut self, skip: &[Leaf]) {
        let curve = self.curve.clone();
        for (index, track) in self.tracks.iter().enumerate() {
            let Some(track) = track else { continue };
            if skip.contains(&(index as Leaf)) {
                continue;
            }
            track.recurve(&curve, self.clock);
        }
    }

    /// Lets go of `leaf`: stops it where it is and removes its track from the
    /// engine map immediately so it is never ticked again.
    pub(crate) fn release(&mut self, leaf: Leaf) {
        if let Some(track) = self.tracks[leaf as usize].take() {
            if let Some(ordinal) = self.ordinals[leaf as usize].take() {
                let _ = self.map.remove(&TrackKey::Leaf {
                    parent: self.key,
                    group: self.group,
                    ordinal,
                });
            }
            self.free.push(leaf);
            self.mutated = true;
            if !track.is_settled() {
                let here = track.value();
                track.reseat(&self.curve, &here, &[0.0], &here, self.clock);
            }
        }
    }
}

/// One-shot (`Motion::play`) fill and base state for a structured group.
///
/// The group's leaves run `from -> to` with [`Fill::Both`](crate::track::Fill::Both);
/// `gate` tracks when the run is outside its active/filled interval so reads
/// show `base` (the value displayed before `play`) during an unfilled delay or
/// after an unfilled finish.
#[derive(Clone)]
pub(crate) struct OneShot<O> {
    pub(crate) base: O,
    pub(crate) fill: crate::track::Fill,
    pub(crate) is_spring: bool,
    pub(crate) gate: Leaf,
}

fn one_shot_outside<O>(one_shot: &OneShot<O>, tracks: &[Option<Arc<Track>>], target: bool) -> bool {
    let Some(Some(gate)) = tracks.get(one_shot.gate as usize) else {
        return false;
    };
    if !one_shot.is_spring {
        return if target {
            gate.is_rest_outside()
        } else {
            gate.is_outside()
        };
    }
    if target {
        return !one_shot.fill.forwards();
    }
    if !gate.is_settled() {
        return gate.is_outside();
    }
    if one_shot.fill.forwards() {
        return false;
    }
    tracks
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != one_shot.gate as usize)
        .filter_map(|(_, track)| track.as_ref())
        .all(|track| track.is_settled())
}

fn start_play_gate(leaves: &mut Leaves<'_>, curve: &Curve, same_ends: bool) -> (Leaf, bool) {
    let is_spring = matches!(curve.kind(), CurveKind::Spring(_));
    let gate = leaves.rest(0.0);
    if same_ends {
        leaves.restart_track(gate, curve, 0.0, 0.0);
    } else if is_spring {
        let gate_curve = Curve::ease(TimingFunction::Linear, Duration::ZERO)
            .with_delay(curve.delay())
            .fill(curve.fill_mode());
        leaves.restart_track(gate, &gate_curve, 0.0, 1.0);
    } else {
        leaves.restart_track(gate, curve, 0.0, 1.0);
    }
    (gate, is_spring)
}

/// What every handle on a structured key reads: the state and the tracks
/// of its leaves, published together.
pub(crate) struct Published<S, O> {
    pub(crate) state: S,
    pub(crate) tracks: Arc<[Option<Arc<Track>>]>,
    pub(crate) one_shot: Option<OneShot<O>>,
}

struct SliceReader<'a> {
    tracks: &'a [Option<Arc<Track>>],
    target: bool,
    clock: u64,
}

impl Reader for SliceReader<'_> {
    fn at(&self, leaf: Leaf) -> f32 {
        let Some(Some(track)) = self.tracks.get(leaf as usize) else {
            return 0.0;
        };
        let mut out = [0.0];
        if self.target {
            track.target_into(&mut out);
        } else {
            track.value_into(&mut out);
        }
        out[0]
    }

    fn at_declaration(&self, leaf: Leaf) -> bool {
        let Some(Some(track)) = self.tracks.get(leaf as usize) else {
            return true;
        };
        track.ends_at_declaration() && (self.target || track.is_settled())
    }

    fn clock(&self) -> u64 {
        if self.target { u64::MAX } else { self.clock }
    }
}

/// The working state of a structured key, behind its lock, and what it
/// last published.
pub(crate) struct Shared<T: Structure> {
    pub(crate) key: MotionKey,
    pub(crate) group: u64,
    pub(crate) working: Mutex<Working<T>>,
    pub(crate) published: ArcSwap<Published<T::State, T::Output>>,
    pub(crate) anchor: Arc<Track>,
    pub(crate) clock: Arc<std::sync::atomic::AtomicU64>,
}

pub(crate) struct Working<T: Structure> {
    pub(crate) state: T::State,
    pub(crate) target: T,
    /// The curve last declared.
    pub(crate) curve: Curve,
    pub(crate) tracks: Vec<Option<Arc<Track>>>,
    /// The `TrackKey::Leaf` ordinal for each occupied slot in `tracks`.
    pub(crate) ordinals: Vec<Option<u64>>,
    /// Vacant indices in `tracks`, reusable in constant time.
    pub(crate) free: Vec<Leaf>,
    pub(crate) salt: u64,
    /// Active one-shot state when driven by [`Motion::play`](crate::Motion::play).
    pub(crate) one_shot: Option<OneShot<T::Output>>,
}

impl<T: Structure> Shared<T> {
    /// Creates a new structured group resting at `target`, registering its
    /// leaves in `map`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        key: MotionKey,
        group: u64,
        curve: &Curve,
        target: T,
        anchor: Arc<Track>,
        clock: Arc<std::sync::atomic::AtomicU64>,
        now: Nanos,
        cx: &track::Context,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> Arc<Self> {
        let mut tracks = Vec::new();
        let mut ordinals = Vec::new();
        let mut free = Vec::new();
        let mut salt = 0;
        let mut leaves = Leaves {
            key,
            group,
            curve: curve.clone(),
            tier: None,
            clock: now,
            cx,
            map,
            tracks: &mut tracks,
            ordinals: &mut ordinals,
            free: &mut free,
            salt: &mut salt,
            mutated: false,
            one_shot: false,
        };
        let state = target.rest(&mut leaves);
        let working = Working {
            state,
            target,
            curve: curve.clone(),
            tracks,
            ordinals,
            free,
            salt,
            one_shot: None,
        };
        Arc::new(Self {
            key,
            group,
            published: ArcSwap::from_pointee(Published {
                state: working.state.clone(),
                tracks: working.tracks.clone().into(),
                one_shot: None,
            }),
            working: Mutex::new(working),
            anchor,
            clock,
        })
    }

    /// Creates a new structured group entering from `from` toward `to` under
    /// `curve` (which should already be single-run via `curve.once()`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_entering(
        key: MotionKey,
        group: u64,
        curve: &Curve,
        from: &T,
        to: T,
        anchor: Arc<Track>,
        clock: Arc<std::sync::atomic::AtomicU64>,
        now: Nanos,
        cx: &track::Context,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> Arc<Self> {
        let mut tracks = Vec::new();
        let mut ordinals = Vec::new();
        let mut free = Vec::new();
        let mut salt = 0;
        let mut leaves = Leaves {
            key,
            group,
            curve: curve.clone(),
            tier: None,
            clock: now,
            cx,
            map,
            tracks: &mut tracks,
            ordinals: &mut ordinals,
            free: &mut free,
            salt: &mut salt,
            mutated: false,
            one_shot: false,
        };
        let mut state = from.rest(&mut leaves);
        if *from != to {
            to.retarget(&mut state, &mut leaves);
            if leaves
                .tracks
                .iter()
                .flatten()
                .all(|track| track.is_settled())
            {
                T::prune(&mut state, &mut leaves);
            }
        }
        let working = Working {
            state,
            target: to,
            curve: curve.clone(),
            tracks,
            ordinals,
            free,
            salt,
            one_shot: None,
        };
        Arc::new(Self {
            key,
            group,
            published: ArcSwap::from_pointee(Published {
                state: working.state.clone(),
                tracks: working.tracks.clone().into(),
                one_shot: None,
            }),
            working: Mutex::new(working),
            anchor,
            clock,
        })
    }

    /// Creates a new structured group playing `from -> to` as a one-shot under
    /// `curve` (honouring `repeat`, `delay` and `fill`, with `base` set to
    /// `from`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_play(
        key: MotionKey,
        group: u64,
        curve: &Curve,
        from: &T,
        to: T,
        anchor: Arc<Track>,
        clock: Arc<std::sync::atomic::AtomicU64>,
        now: Nanos,
        cx: &track::Context,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> Arc<Self> {
        let mut tracks = Vec::new();
        let mut ordinals = Vec::new();
        let mut free = Vec::new();
        let mut salt = 0;
        let same_ends = *from == to;
        let mut leaves = Leaves {
            key,
            group,
            curve: curve.clone(),
            tier: None,
            clock: now,
            cx,
            map,
            tracks: &mut tracks,
            ordinals: &mut ordinals,
            free: &mut free,
            salt: &mut salt,
            mutated: false,
            one_shot: true,
        };
        let mut state = from.rest(&mut leaves);
        let base = T::read(
            &state,
            &SliceReader {
                tracks: leaves.tracks,
                target: false,
                clock: now,
            },
        );
        if !same_ends {
            to.retarget(&mut state, &mut leaves);
        }
        let (gate, is_spring) = start_play_gate(&mut leaves, curve, same_ends);
        let one_shot = Some(OneShot {
            base,
            fill: curve.fill_mode(),
            is_spring,
            gate,
        });
        let working = Working {
            state,
            target: to,
            curve: curve.clone(),
            tracks,
            ordinals,
            free,
            salt,
            one_shot: one_shot.clone(),
        };
        Arc::new(Self {
            key,
            group,
            published: ArcSwap::from_pointee(Published {
                state: working.state.clone(),
                tracks: working.tracks.clone().into(),
                one_shot,
            }),
            working: Mutex::new(working),
            anchor,
            clock,
        })
    }

    /// Restarts an existing structured group in place as a one-shot
    /// `from -> to` under `curve`, keeping the same `Arc<Shared<T>>` so all
    /// existing handles follow the new run.
    ///
    /// Returns whether the immediately displayed value changed from what was
    /// shown before `play`.
    pub(crate) fn play_in_place(
        &self,
        curve: &Curve,
        make_ends: impl FnOnce(Option<&T>) -> (T, T),
        now: Nanos,
        cx: &track::Context,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> bool {
        let mut working = lock(self);
        let working = &mut *working;
        let prev_shown = self.read(false);
        let (from, to) = make_ends(Some(&working.target));
        let same_ends = from == to;
        let mut leaves = Leaves {
            key: self.key,
            group: self.group,
            curve: curve.clone(),
            tier: self.anchor.tier(),
            clock: now,
            cx,
            map,
            tracks: &mut working.tracks,
            ordinals: &mut working.ordinals,
            free: &mut working.free,
            salt: &mut working.salt,
            mutated: false,
            one_shot: true,
        };
        for idx in 0..leaves.tracks.len() {
            if leaves.tracks[idx].is_some() {
                leaves.release(idx as Leaf);
            }
        }
        let mut state = from.rest(&mut leaves);
        if !same_ends {
            to.retarget(&mut state, &mut leaves);
        }
        let (gate, is_spring) = start_play_gate(&mut leaves, curve, same_ends);
        working.state = state;
        working.target = to;
        working.curve = curve.clone();
        working.one_shot = Some(OneShot {
            base: prev_shown.clone(),
            fill: curve.fill_mode(),
            is_spring,
            gate,
        });
        self.publish(working);
        self.read(false) != prev_shown
    }

    /// Prunes, recurves and retargets an existing structured group in place,
    /// publishing if anything changed.
    /// Returns whether the target or curve changed.
    pub(crate) fn update(
        &self,
        curve: &Curve,
        target: T,
        now: Nanos,
        cx: &track::Context,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> bool {
        self.update_with(curve, |_| target, now, cx, map)
    }

    /// Like [`update`](Self::update), allowing the caller to build the target
    /// from the existing target (e.g. to preserve options on `retire`).
    pub(crate) fn update_with(
        &self,
        curve: &Curve,
        make_target: impl FnOnce(Option<&T>) -> T,
        now: Nanos,
        cx: &track::Context,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> bool {
        let mut working = lock(self);
        let working = &mut *working;
        let target = make_target(Some(&working.target));

        if let Some(one_shot) = working.one_shot.take() {
            let was_outside = one_shot_outside(&one_shot, &working.tracks, false);
            let mut leaves = Leaves {
                key: self.key,
                group: self.group,
                curve: curve.clone(),
                tier: self.anchor.tier(),
                clock: now,
                cx,
                map,
                tracks: &mut working.tracks,
                ordinals: &mut working.ordinals,
                free: &mut working.free,
                salt: &mut working.salt,
                mutated: false,
                one_shot: false,
            };
            if was_outside {
                for idx in 0..leaves.tracks.len() {
                    if leaves.tracks[idx].is_some() {
                        leaves.release(idx as Leaf);
                    }
                }
                working.state = target.rest_from_output(&one_shot.base, &mut leaves);
                target.retarget(&mut working.state, &mut leaves);
            } else {
                leaves.release(one_shot.gate);
                T::prune(&mut working.state, &mut leaves);
                target.retarget(&mut working.state, &mut leaves);
            }
            working.target = target;
            working.curve = curve.clone();
            self.publish(working);
            return true;
        }

        let mut leaves = Leaves {
            key: self.key,
            group: self.group,
            curve: curve.clone(),
            tier: self.anchor.tier(),
            clock: now,
            cx,
            map,
            tracks: &mut working.tracks,
            ordinals: &mut working.ordinals,
            free: &mut working.free,
            salt: &mut working.salt,
            mutated: false,
            one_shot: false,
        };
        T::prune(&mut working.state, &mut leaves);
        let mut dirty = leaves.mutated;
        let mut changed = false;
        if working.target != target {
            changed = true;
            target.retarget(&mut working.state, &mut leaves);
            working.target = target;
            working.curve = curve.clone();
            dirty = true;
        } else if working.curve != *curve {
            changed = true;
            // A changed curve alone is a retarget, as for a scalar track.
            let skip = T::timelines(&working.state);
            leaves.recurve(&skip);
            T::restart_timelines(&mut working.state, &mut leaves);
            working.curve = curve.clone();
            dirty = true;
        }
        if dirty {
            self.publish(working);
        }
        changed
    }

    pub(crate) fn publish(&self, working: &Working<T>) {
        self.published.store(Arc::new(Published {
            state: working.state.clone(),
            tracks: working.tracks.clone().into(),
            one_shot: working.one_shot.clone(),
        }));
    }

    /// The value, or the target, every leaf at its own.
    pub(crate) fn read(&self, target: bool) -> T::Output {
        let published = self.published.load();
        if let Some(one_shot) = &published.one_shot
            && one_shot_outside(one_shot, &published.tracks, target)
        {
            return one_shot.base.clone();
        }
        T::read(
            &published.state,
            &SliceReader {
                tracks: &published.tracks,
                target,
                clock: self.clock.load(std::sync::atomic::Ordering::Relaxed),
            },
        )
    }

    /// A leaf's current value and velocity: diagnostics and tests.
    #[cfg(test)]
    pub(crate) fn leaf(&self, leaf: Leaf) -> (f32, f32) {
        let published = self.published.load();
        match published.tracks.get(leaf as usize) {
            Some(Some(track)) => (track.value()[0], track.velocity()[0]),
            _ => (0.0, 0.0),
        }
    }

    /// How many leaves the state holds: diagnostics.
    pub(crate) fn leaf_count(&self) -> usize {
        self.published.load().tracks.iter().flatten().count()
    }
}

/// A group of tracks a handle stands on: what `Anim` needs of them.
pub(crate) trait Source: std::any::Any + Send + Sync {
    fn for_each(&self, f: &mut dyn FnMut(&Track));
    fn leaf_count(&self) -> usize;
    fn mark_tier(&self, tier: Tier);
    fn tier(&self) -> Option<Tier>;
    /// Removes all live leaf tracks belonging to this group from `map`.
    fn remove_leaves(&self, map: &mut HashMap<TrackKey, Arc<Track>>);
    /// Runs [`Structure::prune`] on this group, removing dead leaf tracks
    /// from `map` and publishing the pruned state if anything changed.
    ///
    /// Returns `true` when any leaves were released or replaced.
    fn prune(
        &self,
        map: &mut HashMap<TrackKey, Arc<Track>>,
        clock: u64,
        cx: &track::Context,
    ) -> bool;
    /// Every leaf track (not the anchor).
    fn for_each_leaf(&self, f: &mut dyn FnMut(Arc<Track>));
    /// The group's anchor track (holds public `Phase`, `Tier`, and order).
    fn anchor(&self) -> &Track;
    /// Monotonic order of the group's anchor track, for chronological event
    /// tie-breaking.
    fn anchor_order(&self) -> u64;
}

impl<T: Structure> Source for Shared<T> {
    fn for_each(&self, f: &mut dyn FnMut(&Track)) {
        f(&self.anchor);
        for track in self.published.load().tracks.iter().flatten() {
            f(track);
        }
    }

    fn leaf_count(&self) -> usize {
        Shared::leaf_count(self)
    }

    fn mark_tier(&self, tier: Tier) {
        if self.anchor.tier() >= Some(tier) {
            return;
        }
        // Serialize a promotion with leaf creation. Later declarations inherit
        // the mark from the anchor, even after the current leaves are pruned.
        let working = lock(self);
        for track in working.tracks.iter().flatten() {
            track.mark_tier(tier);
        }
        self.anchor.mark_tier(tier);
    }

    fn tier(&self) -> Option<Tier> {
        self.anchor.tier()
    }

    fn remove_leaves(&self, map: &mut HashMap<TrackKey, Arc<Track>>) {
        let working = lock(self);
        for ordinal in working.ordinals.iter().flatten() {
            let _ = map.remove(&TrackKey::Leaf {
                parent: self.key,
                group: self.group,
                ordinal: *ordinal,
            });
        }
    }

    fn for_each_leaf(&self, f: &mut dyn FnMut(Arc<Track>)) {
        for track in self.published.load().tracks.iter().flatten() {
            f(Arc::clone(track));
        }
    }

    fn anchor(&self) -> &Track {
        &self.anchor
    }

    fn anchor_order(&self) -> u64 {
        self.anchor.order()
    }

    fn prune(
        &self,
        map: &mut HashMap<TrackKey, Arc<Track>>,
        clock: u64,
        cx: &track::Context,
    ) -> bool {
        let mut working = lock(self);
        let working = &mut *working;
        let mut leaves = Leaves {
            key: self.key,
            group: self.group,
            curve: working.curve.clone(),
            tier: self.anchor.tier(),
            clock,
            cx,
            map,
            tracks: &mut working.tracks,
            ordinals: &mut working.ordinals,
            free: &mut working.free,
            salt: &mut working.salt,
            mutated: false,
            one_shot: false,
        };
        T::prune(&mut working.state, &mut leaves);
        let mutated = leaves.mutated;
        if mutated {
            self.publish(working);
        }
        mutated
    }
}

/// Every leaf of a group not actively moving (settled or paused).
pub(crate) fn settled(source: &dyn Source) -> bool {
    let mut settled = true;
    source.for_each(&mut |track| settled &= !track.is_moving());
    settled
}

/// Every leaf of a group truly settled (`false` while any leaf is running or
/// paused).
pub(crate) fn is_settled(source: &dyn Source) -> bool {
    let mut settled = true;
    source.for_each(&mut |track| settled &= track.is_settled());
    settled
}

pub(crate) fn touch(source: &dyn Source) {
    source.for_each(&mut |track| track.touch());
}

/// The lock of a working state, poisoned or not.
pub(crate) fn lock<T: Structure>(shared: &Shared<T>) -> std::sync::MutexGuard<'_, Working<T>> {
    shared
        .working
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use crate::TimingFunction;
    use crate::key::{MotionKey, TrackKey};
    use crate::structured::Leaves;
    use crate::track::Curve;

    #[test]
    fn release_removes_leaf_track_from_engine_map_immediately() {
        let key = MotionKey::unique();
        let group = 7;
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
        let mut map = HashMap::new();
        let mut tracks = Vec::new();
        let mut ordinals = Vec::new();
        let mut free = Vec::new();
        let mut salt = 0;

        let mut leaves = Leaves {
            key,
            group,
            curve,
            tier: None,
            clock: 0,
            cx: &crate::track::Context::detached(),
            map: &mut map,
            tracks: &mut tracks,
            ordinals: &mut ordinals,
            free: &mut free,
            salt: &mut salt,
            mutated: false,
            one_shot: false,
        };

        let a = leaves.enter(0.0, 100.0);
        let b = leaves.rest(5.0);
        assert_eq!(leaves.map.len(), 2);
        assert!(!leaves.is_settled(a));

        leaves.mutated = false;
        leaves.release(a);
        assert!(leaves.mutated);
        assert_eq!(
            leaves.map.len(),
            1,
            "released leaf must leave the engine track map immediately"
        );
        assert!(
            !leaves.map.contains_key(&TrackKey::Leaf {
                parent: key,
                group,
                ordinal: 1,
            }),
            "released leaf's exact TrackKey must be removed"
        );
        assert!(
            leaves.map.contains_key(&TrackKey::Leaf {
                parent: key,
                group,
                ordinal: 2,
            }),
            "sibling leaf stays in the engine map"
        );

        // Reusing the freed slot assigns a fresh ordinal and never collides.
        let c = leaves.rest(9.0);
        assert_eq!(c, a, "slot index is recycled from the free list");
        assert_eq!(leaves.map.len(), 2);
        assert!(leaves.map.contains_key(&TrackKey::Leaf {
            parent: key,
            group,
            ordinal: 3,
        }));
        assert_eq!(leaves.value(b), 5.0);
        assert_eq!(leaves.value(c), 9.0);
    }
}

#[cfg(test)]
mod powerless {
    use crate::color::{HueMethod, Interpolation, PolarSpace, StopColor};
    use crate::structured::{ColorAnimation, plan_settled_color};

    /// An authored zero-chroma hue still interpolates, as it does in a
    /// gradient between the same two stops (CSS Color 4: a hue is powerless
    /// only when a conversion produced it).
    #[test]
    fn an_authored_achromatic_hue_interpolates() {
        let plan = plan_settled_color(
            &StopColor::oklch(0.5, 0.0, 30.0),
            &StopColor::oklch(0.7, 0.1, 200.0),
            ColorAnimation::In(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter)),
        )
        .expect("representable");
        // Exact: authored hues, no conversion.
        assert_eq!(plan.reseat[2].map(|(hue, _)| hue), Some(30.0));
        assert_eq!(plan.goal[2], 200.0);
    }
}
