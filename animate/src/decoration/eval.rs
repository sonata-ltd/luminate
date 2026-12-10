//! Backend-free analytic device-space SDF evaluator for [`DecorationLine`].
//!
//! Shared by `iced_texture_cache`'s CPU (tiny-skia) rasteriser and mirrored
//! operation-for-operation by its GPU (wgpu) WGSL decoration shader.
//!
//! All segment endpoint mapping, `ref_px` projection, and phase/offset folding
//! happen in `f64` inside [`prepare_device_stroke`] so that [`coverage`] runs
//! purely in small local `f32` coordinates relative to `ref_px` — giving
//! bit-exact translation invariance even at scrolled coordinates exceeding
//! `33_554_436` px.

// Mirrored by the WGSL shader operation for operation: `0.5 * (a + b)` stays
// as written, and geometry keeps its standard single-letter names.
#![allow(clippy::many_single_char_names, clippy::manual_midpoint)]

use std::sync::Arc;

use iced_core::Point;

use super::{
    DecorationLine, DecorationStyle, StrokeCap, effective_dash_pattern, effective_gap,
    effective_wave,
};

/// Maximum number of even-expanded dash segments stored inline for GPU upload.
pub const MAX_GPU_DASH_SEGMENTS: usize = 16;

/// Solid line style discriminant.
pub const STYLE_SOLID: u32 = 0;

/// Double parallel line style discriminant.
pub const STYLE_DOUBLE: u32 = 1;

/// Dotted line style discriminant.
pub const STYLE_DOTTED: u32 = 2;

/// Dashed line style discriminant.
pub const STYLE_DASHED: u32 = 3;

/// Sinusoidal wavy line style discriminant.
pub const STYLE_WAVY: u32 = 4;

/// Butt line-cap discriminant.
pub const CAP_BUTT: u32 = 0;

/// Round line-cap discriminant.
pub const CAP_ROUND: u32 = 1;

/// Square line-cap discriminant.
pub const CAP_SQUARE: u32 = 2;

/// Number of evenly spaced starting seeds for wavy closest-point search.
const WAVY_SEEDS: usize = 9;

/// Number of safeguarded Newton–Raphson iterations per wavy seed.
const WAVY_NEWTON_ITERS: usize = 3;

/// `√2` in `f32`.
const SQRT_2: f32 = std::f32::consts::SQRT_2;

/// Device-space decoration stroke parameters re-anchored relative to `ref_px`
/// in `f64` for drift-free `f32` evaluation on CPU and GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceStroke {
    /// Projection of `ref_px` onto the infinite stroke centreline, minus
    /// `ref_px`, in device pixels.
    pub proj_rel: [f32; 2],
    /// Unit tangent direction along `(start -> end)`.
    pub dir: [f32; 2],
    /// Signed start coordinate along `dir` relative to the projection of
    /// `ref_px` (`-s_ref`), clamped for `f32`.
    pub x_lo: f32,
    /// Signed end coordinate along `dir` relative to the projection of
    /// `ref_px` (`L - s_ref`), clamped for `f32`.
    pub x_hi: f32,
    /// Half stroke thickness in device pixels (`0.5 * thickness * scale`).
    pub half_t: f32,
    /// Style-specific parameter 0:
    /// - [`STYLE_DOUBLE`]: half centre-to-centre separation `0.5 * (T + gap)`.
    /// - [`STYLE_DOTTED`]: centre-to-centre dot pitch `T + gap`.
    /// - [`STYLE_WAVY`]: wave amplitude `A` in device pixels.
    /// - [`STYLE_SOLID`] / [`STYLE_DASHED`]: `0.0`.
    pub param0: f32,
    /// Style-specific parameter 1:
    /// - [`STYLE_DASHED`]: dash cycle period in device pixels.
    /// - [`STYLE_WAVY`]: angular frequency `ω = 2π / λ` in radians per device
    ///   pixel.
    /// - [`STYLE_SOLID`] / [`STYLE_DOUBLE`] / [`STYLE_DOTTED`]: `0.0`.
    pub param1: f32,
    /// Phase or offset folded at `ref_px` in `f64`:
    /// - [`STYLE_WAVY`]: `φ_ref ∈ [0, 2π)` radians such that
    ///   `y(x) = A · sin(ω · x + φ_ref)`.
    /// - [`STYLE_DOTTED`]: `offset_at_ref ∈ [0, pitch)` device pixels.
    /// - [`STYLE_DASHED`]: `offset_at_ref ∈ [0, period)` device pixels.
    /// - [`STYLE_SOLID`] / [`STYLE_DOUBLE`]: `0.0`.
    pub phase: f32,
    /// Even-length dash array in device pixels (up to [`MAX_GPU_DASH_SEGMENTS`]).
    pub dash: [f32; MAX_GPU_DASH_SEGMENTS],
    /// Active length of [`dash`](Self::dash) (always even,
    /// `<= MAX_GPU_DASH_SEGMENTS`).
    pub dash_len: u32,
    /// Style discriminant (`STYLE_*`).
    pub style: u32,
    /// Effective cap discriminant (`CAP_*`).
    pub cap: u32,
    /// Whether ink is clipped flush to `[x_lo, x_hi]` along `dir`.
    pub clip_ends: bool,
    /// `true` when the expanded dash array exceeded [`MAX_GPU_DASH_SEGMENTS`]
    /// and is carried in [`ext_dash`](Self::ext_dash) for CPU evaluation.
    pub has_ext_dash: bool,
    /// Overflow dash array for CPU evaluation when the doubled dash pattern has
    /// more than [`MAX_GPU_DASH_SEGMENTS`] entries.
    pub ext_dash: Option<Arc<[f32]>>,
}

const fn cap_to_u32(cap: StrokeCap) -> u32 {
    match cap {
        StrokeCap::Butt => CAP_BUTT,
        StrokeCap::Round => CAP_ROUND,
        StrokeCap::Square => CAP_SQUARE,
    }
}

/// Computes a tight conservative device-pixel bounding box
/// `[min_x, min_y, max_x, max_y]` for `line` along `(start -> end)`, including
/// end caps and a 1 px antialiasing margin.
///
/// Returns `None` if `line` is invisible, `scale` is non-positive or
/// non-finite, any coordinate/offset is non-finite, or `start == end`.
#[must_use]
pub fn device_bounds_f64(
    line: &DecorationLine,
    start: Point,
    end: Point,
    scale: f64,
    offset: [f64; 2],
) -> Option<[f64; 4]> {
    if line.is_invisible()
        || !scale.is_finite()
        || scale <= 0.0
        || !offset[0].is_finite()
        || !offset[1].is_finite()
        || !start.x.is_finite()
        || !start.y.is_finite()
        || !end.x.is_finite()
        || !end.y.is_finite()
    {
        return None;
    }

    let sx = f64::from(start.x) * scale + offset[0];
    let sy = f64::from(start.y) * scale + offset[1];
    let dx = (f64::from(end.x) - f64::from(start.x)) * scale;
    let dy = (f64::from(end.y) - f64::from(start.y)) * scale;
    let len = dx.hypot(dy);
    if !(sx.is_finite() && sy.is_finite() && len.is_finite() && len > 0.0) {
        return None;
    }

    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;

    let t_dev = f64::from(line.thickness()) * scale;
    let half_t = 0.5 * t_dev;
    let perp = match line.style() {
        DecorationStyle::Solid
        | DecorationStyle::Dotted { .. }
        | DecorationStyle::Dashed { .. } => half_t,
        DecorationStyle::Double { gap } => {
            let g_dev = f64::from(effective_gap(*gap, line.thickness())) * scale;
            t_dev + 0.5 * g_dev
        }
        DecorationStyle::Wavy { wave } => {
            let a_dev = f64::from(effective_wave(*wave, line.thickness()).amplitude()) * scale;
            if line.effective_cap() == StrokeCap::Square && !line.clip_ends() {
                a_dev + half_t * std::f64::consts::SQRT_2
            } else {
                a_dev + half_t
            }
        }
    };

    let cap_ext = if line.clip_ends() {
        0.0
    } else if matches!(line.style(), DecorationStyle::Dotted { .. }) {
        (half_t - 0.5 * len).max(0.0)
    } else {
        match line.effective_cap() {
            StrokeCap::Butt => {
                if matches!(line.style(), DecorationStyle::Wavy { .. }) {
                    // A sloped wavy endpoint has a tilted tangent normal whose
                    // axial projection reaches up to `half_t` past the endpoint.
                    half_t
                } else {
                    0.0
                }
            }
            StrokeCap::Round => half_t,
            StrokeCap::Square => {
                if matches!(line.style(), DecorationStyle::Wavy { .. }) {
                    half_t * std::f64::consts::SQRT_2
                } else {
                    half_t
                }
            }
        }
    };

    let s_lo = -cap_ext;
    let s_hi = len + cap_ext;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for s in [s_lo, s_hi] {
        for d in [-perp, perp] {
            let px = sx + ux * s + nx * d;
            let py = sy + uy * s + ny * d;
            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
        }
    }

    let out = [min_x - 1.0, min_y - 1.0, max_x + 1.0, max_y + 1.0];
    out.iter().all(|v| v.is_finite()).then_some(out)
}

struct PreparedStyle {
    style: u32,
    param0: f32,
    param1: f32,
    phase: f32,
    dash: [f32; MAX_GPU_DASH_SEGMENTS],
    dash_len: u32,
    has_ext_dash: bool,
    ext_dash: Option<Arc<[f32]>>,
}

fn prepare_style(
    line: &DecorationLine,
    scale: f64,
    t_dev: f64,
    s_ref: f64,
    clip_ends: bool,
) -> PreparedStyle {
    let mut out = PreparedStyle {
        style: STYLE_SOLID,
        param0: 0.0,
        param1: 0.0,
        phase: 0.0,
        dash: [0.0; MAX_GPU_DASH_SEGMENTS],
        dash_len: 0,
        has_ext_dash: false,
        ext_dash: None,
    };

    match line.style() {
        DecorationStyle::Solid => {}
        DecorationStyle::Double { gap } => {
            let g_dev = f64::from(effective_gap(*gap, line.thickness())) * scale;
            out.param0 = (0.5 * (t_dev + g_dev)) as f32;
            out.style = STYLE_DOUBLE;
        }
        DecorationStyle::Dotted { gap, offset: off } => {
            let g_dev = f64::from(effective_gap(*gap, line.thickness())) * scale;
            let pitch = t_dev + g_dev;
            if pitch.is_finite() && pitch > 0.0 {
                let off_dev = if off.is_finite() {
                    f64::from(*off) * scale
                } else {
                    0.0
                };
                // When `!clip_ends`, align dot lattice to `[T/2, L - T/2]`
                // matching `DecorationLine::to_path`; when `clip_ends`, use the
                // continuous periodic lattice from `s = 0`.
                let base_s = if clip_ends {
                    s_ref + off_dev
                } else {
                    s_ref - 0.5 * t_dev + off_dev
                };
                let mut ph = base_s.rem_euclid(pitch);
                if ph >= pitch {
                    ph = 0.0;
                }
                out.param0 = pitch as f32;
                out.phase = ph as f32;
                out.style = STYLE_DOTTED;
            }
        }
        DecorationStyle::Dashed {
            pattern,
            offset: off,
        } => {
            let pat = effective_dash_pattern(pattern.as_ref(), *off, line.thickness());
            if !pat.is_solid() {
                let segs = pat.segments();
                let expanded: Vec<f64> = if segs.len() % 2 == 1 {
                    segs.iter()
                        .chain(segs.iter())
                        .map(|&v| f64::from(v) * scale)
                        .collect()
                } else {
                    segs.iter().map(|&v| f64::from(v) * scale).collect()
                };
                let period_f64: f64 = expanded.iter().sum();
                if period_f64.is_finite() && period_f64 > 0.0 {
                    let off_dev = f64::from(pat.offset()) * scale;
                    let mut ph = (s_ref + off_dev).rem_euclid(period_f64);
                    if ph >= period_f64 {
                        ph = 0.0;
                    }
                    for (slot, &v) in out.dash.iter_mut().zip(&expanded) {
                        *slot = v as f32;
                    }
                    if expanded.len() <= MAX_GPU_DASH_SEGMENTS {
                        out.dash_len = expanded.len() as u32;
                    } else {
                        out.dash_len = MAX_GPU_DASH_SEGMENTS as u32;
                        out.has_ext_dash = true;
                        out.ext_dash = Some(expanded.iter().map(|&v| v as f32).collect());
                    }
                    out.param1 = period_f64 as f32;
                    out.phase = ph as f32;
                    out.style = STYLE_DASHED;
                }
            }
        }
        DecorationStyle::Wavy { wave } => {
            let w = effective_wave(*wave, line.thickness());
            let amp_dev = f64::from(w.amplitude()) * scale;
            let lam_dev = f64::from(w.wavelength()) * scale;
            if amp_dev > 0.0 && lam_dev > 0.0 && amp_dev.is_finite() && lam_dev.is_finite() {
                let omega = std::f64::consts::TAU / lam_dev;
                let cycles = (s_ref / lam_dev + f64::from(w.phase())).rem_euclid(1.0);
                let mut ph = cycles * std::f64::consts::TAU;
                if ph >= std::f64::consts::TAU {
                    ph = 0.0;
                }
                out.param0 = amp_dev as f32;
                out.param1 = omega as f32;
                out.phase = ph as f32;
                out.style = STYLE_WAVY;
            }
        }
    }

    out
}

/// Prepares device-space stroke parameters for `line` along `(start -> end)`
/// re-anchored at `ref_px` in `f64` for drift-free `f32` evaluation.
///
/// Returns `None` if `line` is invisible, any input is non-finite, `scale <= 0`,
/// or `start == end`.
#[must_use]
pub fn prepare_device_stroke(
    line: &DecorationLine,
    start: Point,
    end: Point,
    scale: f64,
    offset: [f64; 2],
    ref_px: [f64; 2],
) -> Option<DeviceStroke> {
    const MAX_X: f64 = 1e30;

    if line.is_invisible()
        || !scale.is_finite()
        || scale <= 0.0
        || !offset[0].is_finite()
        || !offset[1].is_finite()
        || !ref_px[0].is_finite()
        || !ref_px[1].is_finite()
        || !start.x.is_finite()
        || !start.y.is_finite()
        || !end.x.is_finite()
        || !end.y.is_finite()
    {
        return None;
    }

    let sx = f64::from(start.x) * scale + offset[0];
    let sy = f64::from(start.y) * scale + offset[1];
    let dx = (f64::from(end.x) - f64::from(start.x)) * scale;
    let dy = (f64::from(end.y) - f64::from(start.y)) * scale;
    let len = dx.hypot(dy);
    if !(sx.is_finite() && sy.is_finite() && len.is_finite() && len > 0.0) {
        return None;
    }

    let ux = dx / len;
    let uy = dy / len;

    // Cancel large scroll coordinates in `f64` first.
    let rx = ref_px[0] - sx;
    let ry = ref_px[1] - sy;
    let s_ref = rx * ux + ry * uy;
    let proj_rel_x = ux * s_ref - rx;
    let proj_rel_y = uy * s_ref - ry;
    if !(proj_rel_x.is_finite() && proj_rel_y.is_finite()) {
        return None;
    }

    let x_lo = (-s_ref).clamp(-MAX_X, MAX_X) as f32;
    let x_hi = (len - s_ref).clamp(-MAX_X, MAX_X) as f32;
    let t_dev = f64::from(line.thickness()) * scale;
    let half_t = (0.5 * t_dev) as f32;
    if !(half_t.is_finite() && half_t > 0.0) {
        return None;
    }

    let cap = cap_to_u32(line.effective_cap());
    let clip_ends = line.clip_ends();
    let prepared = prepare_style(line, scale, t_dev, s_ref, clip_ends);

    Some(DeviceStroke {
        proj_rel: [proj_rel_x as f32, proj_rel_y as f32],
        dir: [ux as f32, uy as f32],
        x_lo,
        x_hi,
        half_t,
        param0: prepared.param0,
        param1: prepared.param1,
        phase: prepared.phase,
        dash: prepared.dash,
        dash_len: prepared.dash_len,
        style: prepared.style,
        cap,
        clip_ends,
        has_ext_dash: prepared.has_ext_dash,
        ext_dash: prepared.ext_dash,
    })
}

/// Energy-conserving 1 px box-filtered coverage for signed/unsigned distance
/// `dist` to a stroke of half-thickness `half_t`:
/// `clamp(min(dist + 0.5, half_t) - max(dist - 0.5, -half_t), 0, 1)`.
///
/// For hairline strokes (`half_t < 0.5`), peak coverage is `2 * half_t` so
/// integrated ink energy equals the stroke thickness.
#[inline]
fn stroke_coverage(dist: f32, half_t: f32) -> f32 {
    ((dist + 0.5).min(half_t) - (dist - 0.5).max(-half_t)).clamp(0.0, 1.0)
}

/// Exact 1 px box-filtered coverage of the 1D interval `[lo, hi]` at `x`.
#[inline]
fn box_1d(x: f32, lo: f32, hi: f32) -> f32 {
    ((x + 0.5).min(hi) - (x - 0.5).max(lo)).clamp(0.0, 1.0)
}

/// Coverage of a single straight segment `[a, b]` along `x` at transverse
/// coordinate `y` with half-thickness `half_t` and cap `cap`.
///
/// Works identically for zero-length dots (`a == b`): `CAP_ROUND` produces a
/// circle of radius `half_t`, `CAP_SQUARE` a square of side `2 * half_t`, and
/// `CAP_BUTT` zero coverage.
#[inline]
fn segment_coverage(x: f32, y: f32, a: f32, b: f32, half_t: f32, cap: u32) -> f32 {
    match cap {
        CAP_BUTT => box_1d(x, a, b) * stroke_coverage(y.abs(), half_t),
        CAP_SQUARE => box_1d(x, a - half_t, b + half_t) * stroke_coverage(y.abs(), half_t),
        _ => {
            let cx = x.clamp(a, b);
            let dist = (x - cx).hypot(y);
            stroke_coverage(dist, half_t)
        }
    }
}

/// Evaluates the closest point `t* ∈ [window[0], window[1]]` and minimum
/// squared distance from `pt = [x, y]` to `f(t) = amp · sin(omega · t + phi)`
/// using [`WAVY_SEEDS`] evenly spaced seeds and [`WAVY_NEWTON_ITERS`]
/// safeguarded Newton–Raphson iterations.
#[inline]
fn wavy_closest(
    pt: [f32; 2],
    amp: f32,
    omega: f32,
    phi: f32,
    window: [f32; 2],
    max_step: f32,
) -> (f32, f32) {
    let [x, y] = pt;
    let [w_lo, w_hi] = window;
    let dist_sq = |t: f32| -> f32 {
        let dx = t - x;
        let dy = amp * (omega * t + phi).sin() - y;
        dx * dx + dy * dy
    };

    if w_hi <= w_lo {
        let d2 = dist_sq(w_lo);
        return (w_lo, d2);
    }

    let mut best_t = w_lo;
    let mut best_d2 = dist_sq(w_lo);
    let span = w_hi - w_lo;
    let inv_intervals = 1.0 / ((WAVY_SEEDS - 1) as f32);

    for i in 0..WAVY_SEEDS {
        let mut t = w_lo + (i as f32) * inv_intervals * span;
        let mut d2 = dist_sq(t);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }

        for _ in 0..WAVY_NEWTON_ITERS {
            let theta = omega * t + phi;
            let (s, c) = theta.sin_cos();
            let ft = amp * s;
            let df = amp * omega * c;
            let dy = ft - y;
            let dx = t - x;
            // D(t) = 0.5 * (dx² + dy²)
            // D'(t) = dx + dy * f'(t)
            // D''(t) = 1 + f'(t)² - ω² * dy * f(t)
            let g1 = dx + dy * df;
            let g2 = 1.0 + df * df - omega * omega * dy * ft;

            let mut accepted = false;
            if g2 > 1e-4 {
                let step = (g1 / g2).clamp(-max_step, max_step);
                let cand = (t - step).clamp(w_lo, w_hi);
                let cand_d2 = dist_sq(cand);
                if cand_d2 < d2 {
                    t = cand;
                    d2 = cand_d2;
                    accepted = true;
                }
            }
            if !accepted {
                // Gauss–Newton fallback: always positive definite (`1 + f'² >= 1`).
                let gn_step = (g1 / (1.0 + df * df)).clamp(-max_step, max_step);
                let cand = (t - gn_step).clamp(w_lo, w_hi);
                let cand_d2 = dist_sq(cand);
                if cand_d2 < d2 {
                    t = cand;
                    d2 = cand_d2;
                } else {
                    break;
                }
            }
        }

        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }
    }

    (best_t, best_d2)
}

/// Evaluates outward-tangent and perpendicular projections at a wavy endpoint
/// `t_e` (`out_sign = -1.0` at `x_lo`, `+1.0` at `x_hi`).
#[inline]
fn wavy_endpoint_frame(
    x: f32,
    y: f32,
    t_e: f32,
    out_sign: f32,
    amp: f32,
    omega: f32,
    phi: f32,
) -> (f32, f32) {
    let theta = omega * t_e + phi;
    let (s, c) = theta.sin_cos();
    let ce_y = amp * s;
    let slope = amp * omega * c;
    let inv_len = 1.0 / (1.0 + slope * slope).sqrt();
    let tx = inv_len;
    let ty = slope * inv_len;
    let ox = out_sign * tx;
    let oy = out_sign * ty;
    let nx = -ty;
    let ny = tx;
    let dx = x - t_e;
    let dy = y - ce_y;
    let along_out = dx * ox + dy * oy;
    let perp_d = (dx * nx + dy * ny).abs();
    (along_out, perp_d)
}

/// Returns whether `best_t` is at or within `0.75` px along the wave curve of
/// endpoint `t_e`, so butt-cap antialiasing applies smoothly without falsely
/// clipping steep waves that turn back in `y` near `t_e`.
#[inline]
fn wavy_near_endpoint(best_t: f32, t_e: f32, amp: f32, omega: f32, phi: f32) -> bool {
    let dx = (best_t - t_e).abs();
    if dx <= 1e-5 {
        return true;
    }
    if dx >= 0.75 {
        return false;
    }
    let dy = amp * (omega * best_t + phi).sin() - amp * (omega * t_e + phi).sin();
    dx * dx + dy * dy < 0.5625
}

#[inline]
fn dotted_coverage(stroke: &DeviceStroke, x: f32, y: f32) -> f32 {
    const EPS: f32 = 1e-4;
    let half_t = stroke.half_t;
    let pitch = stroke.param0;
    if pitch <= 0.0 || stroke.cap == CAP_BUTT || y.abs() > half_t + 0.5 {
        return 0.0;
    }
    if stroke.clip_ends {
        let k = ((x + stroke.phase) / pitch).round();
        let dot_x = k * pitch - stroke.phase;
        let c0 = segment_coverage(x, y, dot_x, dot_x, half_t, stroke.cap);
        let k_nbr = if x > dot_x { k + 1.0 } else { k - 1.0 };
        let nbr_x = k_nbr * pitch - stroke.phase;
        let c1 = segment_coverage(x, y, nbr_x, nbr_x, half_t, stroke.cap);
        return (c0 + c1).min(1.0);
    }
    let inset_lo = stroke.x_lo + half_t;
    let inset_hi = stroke.x_hi - half_t;
    if inset_hi <= inset_lo {
        let mid = 0.5 * (stroke.x_lo + stroke.x_hi);
        return segment_coverage(x, y, mid, mid, half_t, stroke.cap);
    }
    let k_min = ((inset_lo + stroke.phase) / pitch - EPS).ceil();
    let k_max = ((inset_hi + stroke.phase) / pitch + EPS).floor();
    if k_min > k_max {
        return 0.0;
    }
    let k = ((x + stroke.phase) / pitch).round().clamp(k_min, k_max);
    let dot_x = k * pitch - stroke.phase;
    let c0 = segment_coverage(x, y, dot_x, dot_x, half_t, stroke.cap);
    let k_nbr = if x > dot_x { k + 1.0 } else { k - 1.0 };
    if k_nbr >= k_min && k_nbr <= k_max {
        let nbr_x = k_nbr * pitch - stroke.phase;
        let c1 = segment_coverage(x, y, nbr_x, nbr_x, half_t, stroke.cap);
        (c0 + c1).min(1.0)
    } else {
        c0
    }
}

#[inline]
fn dashed_coverage(stroke: &DeviceStroke, x: f32, y: f32) -> f32 {
    let half_t = stroke.half_t;
    let period = stroke.param1;
    if period <= 0.0 || y.abs() > half_t + 0.5 {
        return 0.0;
    }
    let arr: &[f32] = if stroke.has_ext_dash {
        stroke
            .ext_dash
            .as_deref()
            .unwrap_or(&stroke.dash[..stroke.dash_len as usize])
    } else {
        &stroke.dash[..(stroke.dash_len as usize).min(MAX_GPU_DASH_SEGMENTS)]
    };
    let (pairs, _) = arr.as_chunks::<2>();

    if stroke.cap == CAP_BUTT {
        if x < stroke.x_lo - 0.5 || x > stroke.x_hi + 0.5 {
            return 0.0;
        }
        let sy = stroke_coverage(y.abs(), half_t);
        if period < 0.25 {
            let mut on_sum = 0.0_f32;
            for &[on_len, _] in pairs {
                on_sum += on_len;
            }
            let duty = (on_sum / period).clamp(0.0, 1.0);
            return duty * box_1d(x, stroke.x_lo, stroke.x_hi) * sy;
        }
        let cyc_lo = ((x - 0.5 + stroke.phase) / period).floor();
        let cyc_hi = ((x + 0.5 + stroke.phase) / period).floor();
        let mut x_cov = 0.0_f32;
        for step in 0..6_u32 {
            let cyc = cyc_lo + (step as f32);
            if cyc > cyc_hi {
                break;
            }
            let mut cursor = cyc * period - stroke.phase;
            for &[on_len, off_len] in pairs {
                let raw_a = cursor;
                let raw_b = cursor + on_len;
                cursor += on_len + off_len;
                if on_len > 0.0 {
                    let a = raw_a.max(stroke.x_lo);
                    let b = raw_b.min(stroke.x_hi);
                    if b > a {
                        x_cov += box_1d(x, a, b);
                    }
                }
            }
        }
        return x_cov.min(1.0) * sy;
    }

    let x_anchor = if stroke.clip_ends {
        x
    } else {
        x.clamp(stroke.x_lo, stroke.x_hi)
    };
    let cyc0 = ((x_anchor + stroke.phase) / period).floor();
    let mut acc = 0.0_f32;
    for dc in [-1.0_f32, 0.0, 1.0] {
        let mut cursor = (cyc0 + dc) * period - stroke.phase;
        for &[on_len, off_len] in pairs {
            let raw_a = cursor;
            let raw_b = cursor + on_len;
            cursor += on_len + off_len;

            if stroke.clip_ends {
                let c = segment_coverage(x, y, raw_a, raw_b, half_t, stroke.cap);
                acc = acc.max(c);
            } else if on_len == 0.0 {
                if raw_a >= stroke.x_lo - 1e-4 && raw_a <= stroke.x_hi + 1e-4 {
                    let c = segment_coverage(x, y, raw_a, raw_a, half_t, stroke.cap);
                    acc = acc.max(c);
                }
            } else {
                let a = raw_a.max(stroke.x_lo);
                let b = raw_b.min(stroke.x_hi);
                if b > a {
                    let c = segment_coverage(x, y, a, b, half_t, stroke.cap);
                    acc = acc.max(c);
                }
            }
        }
    }
    acc
}

#[inline]
fn wavy_coverage(stroke: &DeviceStroke, x: f32, y: f32) -> f32 {
    let half_t = stroke.half_t;
    let amp = stroke.param0;
    let omega = stroke.param1;
    let phi = stroke.phase;
    let y_margin = if stroke.cap == CAP_SQUARE && !stroke.clip_ends {
        amp + half_t * SQRT_2 + 1.0
    } else {
        amp + half_t + 1.0
    };
    let x_margin = if stroke.clip_ends {
        0.5
    } else if stroke.cap == CAP_SQUARE {
        half_t * SQRT_2 + 0.5
    } else {
        half_t + 0.5
    };

    if omega <= 0.0
        || y.abs() > y_margin
        || x < stroke.x_lo - x_margin
        || x > stroke.x_hi + x_margin
    {
        return 0.0;
    }

    let lambda = std::f32::consts::TAU / omega;
    let r_full = half_t + 0.75;
    let max_step = 0.25 * lambda;

    let (has_curve, best_t, best_d2) = if stroke.clip_ends {
        let r = r_full.min(0.5 * lambda);
        let (t, d2) = wavy_closest([x, y], amp, omega, phi, [x - r, x + r], max_step);
        (true, t, d2)
    } else {
        let a = (x - r_full).max(stroke.x_lo);
        let b = (x + r_full).min(stroke.x_hi);
        if b < a {
            (false, stroke.x_lo, f32::INFINITY)
        } else {
            let window = if b - a > lambda {
                let w_lo = (x - 0.5 * lambda).clamp(a, b - lambda);
                [w_lo, w_lo + lambda]
            } else {
                [a, b]
            };
            let (t, d2) = wavy_closest([x, y], amp, omega, phi, window, max_step);
            (true, t, d2)
        }
    };

    let mut cov = if has_curve {
        stroke_coverage(best_d2.sqrt(), half_t)
    } else {
        0.0
    };

    if stroke.clip_ends || stroke.cap == CAP_ROUND {
        return cov;
    }

    if stroke.cap == CAP_SQUARE {
        let cap_reach = half_t * SQRT_2 + 0.5;
        if x >= stroke.x_lo - cap_reach && x <= stroke.x_lo + cap_reach {
            let (along_out, perp_d) = wavy_endpoint_frame(x, y, stroke.x_lo, -1.0, amp, omega, phi);
            let cap_cov = box_1d(along_out, 0.0, half_t) * stroke_coverage(perp_d, half_t);
            cov = cov.max(cap_cov);
        }
        if x >= stroke.x_hi - cap_reach && x <= stroke.x_hi + cap_reach {
            let (along_out, perp_d) = wavy_endpoint_frame(x, y, stroke.x_hi, 1.0, amp, omega, phi);
            let cap_cov = box_1d(along_out, 0.0, half_t) * stroke_coverage(perp_d, half_t);
            cov = cov.max(cap_cov);
        }
        return cov;
    }

    if !has_curve {
        return 0.0;
    }

    if wavy_near_endpoint(best_t, stroke.x_lo, amp, omega, phi) {
        let (along_out, _) = wavy_endpoint_frame(x, y, stroke.x_lo, -1.0, amp, omega, phi);
        cov *= (0.5 - along_out).clamp(0.0, 1.0);
    }
    if wavy_near_endpoint(best_t, stroke.x_hi, amp, omega, phi) {
        let (along_out, _) = wavy_endpoint_frame(x, y, stroke.x_hi, 1.0, amp, omega, phi);
        cov *= (0.5 - along_out).clamp(0.0, 1.0);
    }
    cov
}

/// Evaluates analytic antialiased coverage in `[0.0, 1.0]` of `stroke` at
/// pixel centre `p_rel` (relative to `ref_px`, in device pixels).
#[must_use]
pub fn coverage(stroke: &DeviceStroke, p_rel: [f32; 2]) -> f32 {
    let half_t = stroke.half_t;
    if half_t <= 0.0 || stroke.x_hi <= stroke.x_lo {
        return 0.0;
    }

    let qx = p_rel[0] - stroke.proj_rel[0];
    let qy = p_rel[1] - stroke.proj_rel[1];
    let x = qx * stroke.dir[0] + qy * stroke.dir[1];
    let y = -qx * stroke.dir[1] + qy * stroke.dir[0];

    let mut cov = match stroke.style {
        STYLE_SOLID => {
            if stroke.clip_ends {
                stroke_coverage(y.abs(), half_t)
            } else {
                segment_coverage(x, y, stroke.x_lo, stroke.x_hi, half_t, stroke.cap)
            }
        }
        STYLE_DOUBLE => {
            let sep = stroke.param0;
            let (c0, c1) = if stroke.clip_ends {
                (
                    stroke_coverage((y - sep).abs(), half_t),
                    stroke_coverage((y + sep).abs(), half_t),
                )
            } else {
                (
                    segment_coverage(x, y - sep, stroke.x_lo, stroke.x_hi, half_t, stroke.cap),
                    segment_coverage(x, y + sep, stroke.x_lo, stroke.x_hi, half_t, stroke.cap),
                )
            };
            (c0 + c1).min(1.0)
        }
        STYLE_DOTTED => dotted_coverage(stroke, x, y),
        STYLE_DASHED => dashed_coverage(stroke, x, y),
        STYLE_WAVY => wavy_coverage(stroke, x, y),
        _ => 0.0,
    };

    if stroke.clip_ends {
        cov = cov.min(box_1d(x, stroke.x_lo, stroke.x_hi));
    }

    cov.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use iced_core::{Color, Point};

    use super::*;
    use crate::decoration::{DecorationLine, DecorationStyle, StrokeCap, Wave};
    use crate::path::DashPattern;

    /// Dense 10,000-sample + local `f64` refinement ground-truth distance to
    /// `A sin(ωt + φ)` on `[lo, hi]`.
    fn ground_truth_wavy_dist(
        x: f64,
        y: f64,
        amp: f64,
        omega: f64,
        phi: f64,
        lo: f64,
        hi: f64,
    ) -> f64 {
        const SAMPLES: usize = 10_000;
        let dist_sq = |t: f64| -> f64 {
            let dy = amp * (omega * t + phi).sin() - y;
            (t - x) * (t - x) + dy * dy
        };
        let mut best_t = lo;
        let mut best_d2 = f64::INFINITY;
        for i in 0..=SAMPLES {
            let t = lo + (hi - lo) * (i as f64 / SAMPLES as f64);
            let d2 = dist_sq(t);
            if d2 < best_d2 {
                best_d2 = d2;
                best_t = t;
            }
        }
        // Refine around best_t with golden-section search in f64 to < 1e-12 px.
        let dt = (hi - lo) / SAMPLES as f64;
        let mut a = (best_t - dt).max(lo);
        let mut b = (best_t + dt).min(hi);
        let phi_g = 0.5 * (5.0_f64.sqrt() - 1.0);
        for _ in 0..50 {
            let m1 = b - phi_g * (b - a);
            let m2 = a + phi_g * (b - a);
            if dist_sq(m1) < dist_sq(m2) {
                b = m2;
            } else {
                a = m1;
            }
        }
        dist_sq(0.5 * (a + b)).min(best_d2).sqrt()
    }

    #[test]
    fn wavy_sdf_matches_dense_ground_truth_for_gentle_standard_and_steep_waves() {
        // Gentle (A/λ = 0.1), standard (A/λ = 0.25), steep (A/λ = 1.0, Aω² > 1).
        let cases = [
            ("gentle", 20.0_f32, 2.0_f32, 2.0_f32),
            ("standard", 16.0, 4.0, 2.0),
            ("steep", 20.0, 20.0, 3.0),
        ];

        for (label, lam, amp, thickness) in cases {
            let omega = std::f32::consts::TAU / lam;
            let phi = 0.7_f32;
            let x_lo = 0.0_f32;
            let x_hi = 60.0_f32;
            let half_t = 0.5 * thickness;
            let r = (half_t + 0.75).min(0.5 * lam);
            let max_step = 0.25 * lam;

            let mut max_err = 0.0_f64;
            for ix in 0..=40 {
                let x = -2.0 + 64.0 * (ix as f32 / 40.0);
                for iy in 0..=20 {
                    let y = -(amp + half_t + 0.4) + 2.0 * (amp + half_t + 0.4) * (iy as f32 / 20.0);

                    let gt = ground_truth_wavy_dist(
                        f64::from(x),
                        f64::from(y),
                        f64::from(amp),
                        f64::from(omega),
                        f64::from(phi),
                        f64::from(x_lo),
                        f64::from(x_hi),
                    );
                    // Only points within the stroke's active AA band matter for
                    // coverage (`gt <= half_t + 0.5`); outside it both yield 0.
                    if gt > f64::from(half_t + 0.5) {
                        continue;
                    }

                    let w_lo = (x - r).clamp(x_lo, x_hi);
                    let w_hi = (x + r).clamp(x_lo, x_hi);
                    let (_, d2) = wavy_closest([x, y], amp, omega, phi, [w_lo, w_hi], max_step);
                    let got = f64::from(d2.sqrt());
                    let err = (got - gt).abs();
                    max_err = max_err.max(err);
                }
            }
            assert!(
                max_err < 0.005,
                "{label} wave (A/λ = {}): max distance error {max_err} >= 0.005 px",
                amp / lam
            );
        }
    }

    #[test]
    fn all_five_styles_and_three_caps_behave_as_specified() {
        let start = Point::new(10.0, 50.0);
        let end = Point::new(90.0, 50.0);
        let ref_px = [10.0, 50.0];

        let styles = [
            DecorationStyle::solid(),
            DecorationStyle::double(),
            DecorationStyle::dotted(),
            DecorationStyle::dashed(),
            DecorationStyle::wavy(),
        ];
        let caps = [StrokeCap::Butt, StrokeCap::Round, StrokeCap::Square];

        for style in &styles {
            for cap in caps {
                let line = DecorationLine::new(style.clone(), 4.0, Color::BLACK).with_cap(cap);
                let bounds = device_bounds_f64(&line, start, end, 1.0, [0.0, 0.0]).unwrap();
                assert!(bounds[2] > bounds[0] && bounds[3] > bounds[1]);

                let stroke =
                    prepare_device_stroke(&line, start, end, 1.0, [0.0, 0.0], ref_px).unwrap();
                // Sample across the bounding box: every coverage value must be
                // finite and in [0, 1].
                let mut any_hit = false;
                for ix in -6..=86 {
                    for iy in -12..=12 {
                        let c = coverage(&stroke, [ix as f32, iy as f32]);
                        assert!(c.is_finite() && (0.0..=1.0).contains(&c));
                        if c > 0.5 {
                            any_hit = true;
                        }
                    }
                }
                if !(matches!(style, DecorationStyle::Dotted { .. }) && cap == StrokeCap::Butt) {
                    assert!(any_hit, "style {style:?} with cap {cap:?} drew nothing");
                }
            }
        }

        // Verify Butt vs Round vs Square end caps on Solid line `[0, 80]` with half_t = 4.
        let base = DecorationLine::solid(8.0, Color::BLACK);
        let butt = prepare_device_stroke(
            &base.clone().with_cap(StrokeCap::Butt),
            start,
            end,
            1.0,
            [0.0, 0.0],
            ref_px,
        )
        .unwrap();
        let round = prepare_device_stroke(
            &base.clone().with_cap(StrokeCap::Round),
            start,
            end,
            1.0,
            [0.0, 0.0],
            ref_px,
        )
        .unwrap();
        let square = prepare_device_stroke(
            &base.with_cap(StrokeCap::Square),
            start,
            end,
            1.0,
            [0.0, 0.0],
            ref_px,
        )
        .unwrap();

        // Point (-2, 0): outside Butt, inside Round and Square.
        assert_eq!(coverage(&butt, [-2.0, 0.0]), 0.0);
        assert!(coverage(&round, [-2.0, 0.0]) > 0.99);
        assert!(coverage(&square, [-2.0, 0.0]) > 0.99);

        // Corner (-3, 3): distance sqrt(18) ≈ 4.24 > 4 -> outside Round, inside Square!
        assert!(coverage(&round, [-3.0, 3.0]) < 0.4);
        assert!(coverage(&square, [-3.0, 3.0]) > 0.99);
    }

    #[test]
    fn hairline_thickness_conserves_energy() {
        let line = DecorationLine::solid(0.5, Color::BLACK);
        let stroke = prepare_device_stroke(
            &line,
            Point::new(0.0, 0.0),
            Point::new(40.0, 0.0),
            1.0,
            [0.0, 0.0],
            [20.0, 0.0],
        )
        .unwrap();

        // Peak coverage at centreline is 0.5 (not 1.0), and vertical integral
        // across pixel centres sums to exact thickness 0.5.
        assert!((coverage(&stroke, [0.0, 0.0]) - 0.5).abs() < 1e-6);
        let sum: f32 = (-5..=5).map(|iy| coverage(&stroke, [0.0, iy as f32])).sum();
        assert!((sum - 0.5).abs() < 1e-5, "vertical sum {sum} != 0.5");

        // Subpixel shifted vertical integral still equals 0.5!
        let sum_shifted: f32 = (-5..=5)
            .map(|iy| coverage(&stroke, [0.0, iy as f32 + 0.37]))
            .sum();
        assert!(
            (sum_shifted - 0.5).abs() < 1e-5,
            "shifted vertical sum {sum_shifted} != 0.5"
        );
    }

    #[test]
    fn clip_ends_and_dotted_alignment_match_to_path() {
        // Dotted !clip_ends on [0, 20] with T=4, gap=4 (pitch=8): dots at 2, 10, 18.
        let dotted = DecorationLine::dotted(4.0, Color::BLACK);
        let s = prepare_device_stroke(
            &dotted,
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert_eq!(coverage(&s, [2.0, 0.0]), 1.0, "dot at 2");
        assert_eq!(coverage(&s, [6.0, 0.0]), 0.0, "gap at 6");
        assert_eq!(coverage(&s, [10.0, 0.0]), 1.0, "dot at 10");
        assert_eq!(coverage(&s, [14.0, 0.0]), 0.0, "gap at 14");
        assert_eq!(coverage(&s, [18.0, 0.0]), 1.0, "dot at 18");
        assert_eq!(coverage(&s, [-1.0, 0.0]), 0.0, "edge-flush: no bleed left");
        assert_eq!(coverage(&s, [21.0, 0.0]), 0.0, "edge-flush: no bleed right");

        // Dotted with clip_ends = true: continuous lattice starting at x = 0,
        // clipped cleanly at x = 0 (coverage = 0.5 at x = 0, 0.0 at x = -1).
        let clipped_dot = dotted.with_clip_ends(true);
        let sc = prepare_device_stroke(
            &clipped_dot,
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert_eq!(coverage(&sc, [-1.0, 0.0]), 0.0);
        assert!((coverage(&sc, [0.0, 0.0]) - 0.5).abs() < 1e-5);
        assert_eq!(coverage(&sc, [1.0, 0.0]), 1.0);

        // Short dotted line L < T (!clip_ends): single midpoint dot.
        let short_s = prepare_device_stroke(
            &DecorationLine::dotted(6.0, Color::BLACK),
            Point::new(0.0, 0.0),
            Point::new(4.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert_eq!(coverage(&short_s, [2.0, 0.0]), 1.0, "midpoint dot at 2");

        // Dashed `[0.0, 10.0]` round dots via STYLE_DASHED.
        let zero_dash = DecorationLine::new(
            DecorationStyle::dashed_with_pattern(DashPattern::dotted(10.0)),
            4.0,
            Color::BLACK,
        )
        .with_cap(StrokeCap::Round);
        let sd = prepare_device_stroke(
            &zero_dash,
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert_eq!(coverage(&sd, [0.0, 0.0]), 1.0);
        assert_eq!(coverage(&sd, [5.0, 0.0]), 0.0);
        assert_eq!(coverage(&sd, [10.0, 0.0]), 1.0);
        assert_eq!(coverage(&sd, [20.0, 0.0]), 1.0);
    }

    #[test]
    fn far_coordinate_translation_is_bit_exact() {
        const FAR: f32 = 33_554_436.0;
        const SCALE: f64 = 1.5;

        let styles = [
            DecorationStyle::solid(),
            DecorationStyle::double(),
            DecorationStyle::dotted().with_offset(3.25),
            DecorationStyle::dashed_with_pattern(DashPattern::dashed(7.0, 5.0)).with_offset(2.5),
            DecorationStyle::wavy_with(Wave::new(14.0, 4.0).with_phase(0.3)),
        ];

        for style in styles {
            let line = DecorationLine::new(style.clone(), 3.0, Color::BLACK);
            let near = prepare_device_stroke(
                &line,
                Point::new(0.0, 20.0),
                Point::new(80.0, 20.0),
                SCALE,
                [0.0, 0.0],
                [15.0, 30.0],
            )
            .unwrap();
            let far = prepare_device_stroke(
                &line,
                Point::new(FAR, 20.0),
                Point::new(FAR + 80.0, 20.0),
                SCALE,
                [0.0, 0.0],
                [f64::from(FAR) * SCALE + 15.0, 30.0],
            )
            .unwrap();

            assert_eq!(
                near.proj_rel[0].to_bits(),
                far.proj_rel[0].to_bits(),
                "proj_rel.x for {style:?}"
            );
            assert_eq!(
                near.proj_rel[1].to_bits(),
                far.proj_rel[1].to_bits(),
                "proj_rel.y for {style:?}"
            );
            assert_eq!(
                near.x_lo.to_bits(),
                far.x_lo.to_bits(),
                "x_lo for {style:?}"
            );
            assert_eq!(
                near.x_hi.to_bits(),
                far.x_hi.to_bits(),
                "x_hi for {style:?}"
            );
            assert_eq!(
                near.phase.to_bits(),
                far.phase.to_bits(),
                "phase for {style:?}"
            );

            for ix in -10..=10 {
                for iy in -10..=10 {
                    let p = [ix as f32 + 0.5, iy as f32 + 0.5];
                    assert_eq!(
                        coverage(&near, p).to_bits(),
                        coverage(&far, p).to_bits(),
                        "bit-exact coverage mismatch at {p:?} for {style:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn extended_dash_pattern_over_16_segments_evaluates_on_cpu() {
        // 18 entries (> MAX_GPU_DASH_SEGMENTS = 16).
        let segs: Vec<f32> = (0..18)
            .map(|i| if i % 2 == 0 { 4.0 } else { 2.0 })
            .collect();
        let line = DecorationLine::new(
            DecorationStyle::dashed_with_pattern(DashPattern::new(segs)),
            2.0,
            Color::BLACK,
        );
        let stroke = prepare_device_stroke(
            &line,
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert!(stroke.has_ext_dash);
        assert_eq!(stroke.ext_dash.as_ref().unwrap().len(), 18);
        assert_eq!(coverage(&stroke, [2.0, 0.0]), 1.0);
        assert_eq!(coverage(&stroke, [5.0, 0.0]), 0.0);
    }

    #[test]
    fn wavy_butt_cap_bounds_include_tilted_normal_reach() {
        let line = DecorationLine::wavy(4.0, Color::BLACK)
            .with_style(DecorationStyle::wavy_with(
                Wave::new(15.0, 6.0).with_phase(0.17),
            ))
            .with_cap(StrokeCap::Butt)
            .with_clip_ends(false);
        let bounds = device_bounds_f64(
            &line,
            Point::new(18.0, 24.0),
            Point::new(75.0, 24.0),
            1.0,
            [0.0, 0.0],
        )
        .unwrap();
        // half_t = 2.0 plus 1.0 AA margin => bounds extend at least 3.0 px past 18 and 75.
        assert!(bounds[0] <= 15.0 + 1e-6, "left bound clipped: {bounds:?}");
        assert!(bounds[2] >= 78.0 - 1e-6, "right bound clipped: {bounds:?}");
    }

    #[test]
    fn d1_wavy_search_window_near_endpoints_when_thick_relative_to_wavelength() {
        let line = DecorationLine::wavy(10.0, Color::BLACK)
            .with_style(DecorationStyle::wavy_with(Wave::new(6.0, 6.0)))
            .with_cap(StrokeCap::Round)
            .with_clip_ends(false);
        let stroke = prepare_device_stroke(
            &line,
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();

        // At t = 4.5, f(4.5) = -6.0, distance to (0.0, -6.0) is <= 4.5 <= half_t (5.0).
        let cov_origin_trough = coverage(&stroke, [0.0, -6.0]);
        assert!(
            cov_origin_trough > 0.99,
            "D1: expected ~1.0 at (0.0, -6.0), got {cov_origin_trough}"
        );

        // Compare near-endpoint points (including x < x_lo and x > x_hi where
        // the old `min(half_t + 0.75, 0.5 * lambda)` window collapsed) directly
        // against the dense f64 ground-truth distance on [0, 100].
        let omega = std::f64::consts::TAU / 6.0;
        for pt in [
            [0.0_f32, -6.0_f32],
            [-3.1, 6.0],
            [-3.9, 6.0],
            [102.1, 6.0],
            [103.5, 6.0],
        ] {
            let gt_d = ground_truth_wavy_dist(
                f64::from(pt[0]),
                f64::from(pt[1]),
                6.0,
                omega,
                0.0,
                0.0,
                100.0,
            ) as f32;
            let expected = stroke_coverage(gt_d, 5.0);
            let got = coverage(&stroke, pt);
            assert!(
                (got - expected).abs() < 0.01,
                "D1: mismatch at {pt:?}: got {got}, expected {expected} (gt_d = {gt_d})"
            );
        }
    }

    #[test]
    fn d2_wavy_butt_and_square_caps_have_no_phantom_beam() {
        let wave = Wave::new(4.0, 5.0);
        for cap in [StrokeCap::Butt, StrokeCap::Square] {
            let line = DecorationLine::wavy(10.0, Color::BLACK)
                .with_style(DecorationStyle::wavy_with(wave))
                .with_cap(cap)
                .with_clip_ends(false);
            let stroke = prepare_device_stroke(
                &line,
                Point::new(0.0, 0.0),
                Point::new(100.0, 0.0),
                1.0,
                [0.0, 0.0],
                [0.0, 0.0],
            )
            .unwrap();
            let cov = coverage(&stroke, [-3.0, 10.0]);
            assert_eq!(
                cov, 0.0,
                "D2: phantom beam at (-3.0, 10.0) for {cap:?}: got {cov}"
            );
        }

        // Short segment (x_hi - x_lo = 1e-6 <= 1e-5): neither Butt nor Square may paint a phantom beam.
        let butt_short = prepare_device_stroke(
            &DecorationLine::wavy(10.0, Color::BLACK)
                .with_style(DecorationStyle::wavy_with(wave))
                .with_cap(StrokeCap::Butt)
                .with_clip_ends(false),
            Point::new(0.0, 0.0),
            Point::new(1e-6, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert_eq!(
            coverage(&butt_short, [2.0, 3.0]),
            0.0,
            "D2: phantom beam on 1e-6 Butt segment at (2.0, 3.0)"
        );

        let square_short = prepare_device_stroke(
            &DecorationLine::wavy(4.0, Color::BLACK)
                .with_style(DecorationStyle::wavy_with(wave))
                .with_cap(StrokeCap::Square)
                .with_clip_ends(false),
            Point::new(0.0, 0.0),
            Point::new(1e-6, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        assert_eq!(
            coverage(&square_short, [2.0, 3.0]),
            0.0,
            "D2: phantom beam on 1e-6 Square segment at (2.0, 3.0)"
        );
    }

    #[test]
    fn d3_wavy_square_cap_corners_preserved_when_interior_curve_is_closer() {
        let line = DecorationLine::wavy(8.0, Color::BLACK)
            .with_style(DecorationStyle::wavy_with(
                Wave::new(12.0, 20.0).with_phase(0.25),
            ))
            .with_cap(StrokeCap::Square)
            .with_clip_ends(false);
        let stroke = prepare_device_stroke(
            &line,
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();

        let cov = coverage(&stroke, [-3.5, 16.5]);
        assert!(
            cov > 0.99,
            "D3: expected ~1.0 inside Square cap corner (-3.5, 16.5), got {cov}"
        );

        // Also test a rotated 45-degree square cap corner beyond `x_lo - (half_t + 0.75)` (where `b < a`).
        // A * omega = 1.0 => A = lambda / TAU.
        let tilted = DecorationLine::wavy(20.0, Color::BLACK)
            .with_style(DecorationStyle::wavy_with(Wave::new(
                20.0,
                20.0 / std::f32::consts::TAU,
            )))
            .with_cap(StrokeCap::Square)
            .with_clip_ends(false);
        let tilted_stroke = prepare_device_stroke(
            &tilted,
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        // At x_lo = 0, out_T = (-1/sqrt2, -1/sqrt2), N = (-1/sqrt2, 1/sqrt2).
        // Point (-12.0, 0.0): along_out = 8.485 <= 10.0, perp = 8.485 <= 10.0 -> coverage 1.0!
        let tilted_cov = coverage(&tilted_stroke, [-12.0, 0.0]);
        assert!(
            tilted_cov > 0.99,
            "D3: expected ~1.0 at rotated Square cap corner (-12.0, 0.0) when b < a, got {tilted_cov}"
        );
    }

    #[test]
    fn d4_dashed_thick_end_caps_and_subpixel_period() {
        // Part A: half_t (6.0) > period (3.0) with Round and Square caps (!clip_ends).
        for cap in [StrokeCap::Round, StrokeCap::Square] {
            let line = DecorationLine::new(
                DecorationStyle::dashed_with_pattern(DashPattern::dashed(1.5, 1.5)),
                12.0,
                Color::BLACK,
            )
            .with_cap(cap)
            .with_clip_ends(false);
            let stroke = prepare_device_stroke(
                &line,
                Point::new(0.0, 0.0),
                Point::new(100.0, 0.0),
                1.0,
                [0.0, 0.0],
                [0.0, 0.0],
            )
            .unwrap();

            let cov_left = coverage(&stroke, [-5.0, 0.0]);
            assert!(
                cov_left > 0.99,
                "D4: expected ~1.0 at left cap (-5.0, 0.0) for {cap:?}, got {cov_left}"
            );
            let cov_right = coverage(&stroke, [105.2, 0.0]);
            assert!(
                cov_right > 0.99,
                "D4: expected ~1.0 at right cap (105.2, 0.0) for {cap:?}, got {cov_right}"
            );
        }

        // Part B: CAP_BUTT with period < 0.25 (exact duty cycle) and 0.25 <= period < 0.5.
        let tiny_period = DecorationLine::new(
            DecorationStyle::dashed_with_pattern(DashPattern::dashed(0.1, 0.1)),
            4.0,
            Color::BLACK,
        )
        .with_cap(StrokeCap::Butt);
        let tiny_stroke = prepare_device_stroke(
            &tiny_period,
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        let cov_tiny = coverage(&tiny_stroke, [50.0, 0.0]);
        assert!(
            (cov_tiny - 0.5).abs() < 1e-4,
            "D4: expected 0.5 duty cycle for period=0.2 CAP_BUTT, got {cov_tiny}"
        );

        let mid_period = DecorationLine::new(
            DecorationStyle::dashed_with_pattern(DashPattern::dashed(0.15, 0.15)),
            4.0,
            Color::BLACK,
        )
        .with_cap(StrokeCap::Butt);
        let mid_stroke = prepare_device_stroke(
            &mid_period,
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        // Over [49.5, 50.5], dashes of [0.15, 0.15] are [49.5, 49.65] (0.15),
        // [49.8, 49.95] (0.15), [50.1, 50.25] (0.15), [50.4, 50.5] (0.10) => exact 0.55.
        let cov_mid = coverage(&mid_stroke, [50.0, 0.0]);
        assert!(
            (cov_mid - 0.55).abs() < 1e-3,
            "D4: expected ~0.55 for period=0.3 CAP_BUTT at x=50.0, got {cov_mid}"
        );
    }

    #[test]
    fn d8_dotted_len_equals_thickness_matches_to_path() {
        let line = DecorationLine::dotted(4.0, Color::BLACK)
            .with_style(DecorationStyle::dotted().with_offset(2.0))
            .with_clip_ends(false);
        let path = line.to_path(Point::ORIGIN, Point::new(4.0, 0.0)).unwrap();
        assert_eq!(path.subpath_count(), 1);
        assert!((path.subpaths[0].segments[0].p0.x - 2.0).abs() < 1e-4);

        let stroke = prepare_device_stroke(
            &line,
            Point::ORIGIN,
            Point::new(4.0, 0.0),
            1.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        .unwrap();
        let cov = coverage(&stroke, [2.0, 0.0]);
        assert!(
            cov > 0.99,
            "D8: expected midpoint dot coverage 1.0 when len == thickness, got {cov}"
        );
    }
}
