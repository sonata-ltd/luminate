//! Closed-form rounded-rectangle box-shadow evaluation and spread geometry in
//! device pixels.
//!
//! Shared by `iced_texture_cache`'s CPU (tiny-skia) rasteriser and mirrored
//! operation-for-operation by its GPU (wgpu) box-shadow shader.

// Mirrored by the WGSL shader operation for operation: `0.5 * (a + b)` stays
// as written (`midpoint` rounds differently), and geometry keeps its standard
// single-letter names.
#![allow(clippy::many_single_char_names, clippy::manual_midpoint)]

use crate::geometry::{self, RoundedRect};
use crate::shadow::{BLUR_OUTSET_SIGMAS, spread_radii_f64};

/// `√2`.
const SQRT_2: f32 = std::f32::consts::SQRT_2;

/// `1 / √π`, used by the closed-form pixel-box-averaged `erf` antiderivative.
const FRAC_1_SQRT_PI: f32 = 0.564_189_6;

/// Sigma threshold below which we evaluate the exact pixel-box-averaged
/// Gaussian antiderivative so `rounded_rect_shadow` remains continuously
/// accurate to within 1 8-bit level all the way down to `σ -> 0+` on
/// fractional edges. Above this threshold, point-sampled `erf` agrees with the
/// box-averaged integral to within `0.16 / 255` and avoids cancellation for
/// arbitrarily large `σ`.
const BOX_FILTER_MAX_SIGMA: f32 = 4.0;

/// Maximum number of vertical quadrature bins per curved corner band.
const MAX_CORNER_BAND_SAMPLES: usize = 20;

/// Fast `erf(a)` approximation for finite non-negative `a >= 0.0`
/// (Abramowitz & Stegun 7.1.28, max error `3e-7`), using zero `exp()` calls:
/// a degree-6 Horner polynomial followed by four squarings and one reciprocal.
///
/// Clamping `a` to `6.0` prevents `t^16` overflow for large arguments while
/// evaluating to exact `1.0_f32` at `a >= 6.0` and exact `0.0_f32` at `a == 0.0`.
#[inline]
fn erf_approx_nonneg(a: f32) -> f32 {
    const C1: f32 = 0.070_523_08;
    const C2: f32 = 0.042_282_014;
    const C3: f32 = 0.009_270_527;
    const C4: f32 = 0.000_152_014_3;
    const C5: f32 = 0.000_276_567_2;
    const C6: f32 = 0.000_043_063_8;

    let x = a.min(6.0);
    let t = 1.0 + x * (C1 + x * (C2 + x * (C3 + x * (C4 + x * (C5 + x * C6)))));
    let t2 = t * t;
    let t4 = t2 * t2;
    let t8 = t4 * t4;
    let t16 = t8 * t8;
    1.0 - 1.0 / t16
}

/// Fast `erf(x)` approximation (Abramowitz & Stegun 7.1.28, max error
/// `3e-7`, zero `exp()` calls), with exact odd symmetry
/// (`erf(-x) == -erf(x)`, `erf(0) == 0`) and saturation to `±1.0` for
/// `|x| >= 6.0`.
#[inline]
#[must_use]
pub fn erf_approx(x: f32) -> f32 {
    if x.is_nan() || x == 0.0 {
        return 0.0;
    }
    let y = erf_approx_nonneg(x.abs());
    if x < 0.0 { -y } else { y }
}

/// Sums three `f64` values, combining the two largest-magnitude terms first so
/// opposing huge coordinates, offsets, or spreads cancel cleanly before adding
/// the smaller residual.
#[inline]
fn sum3_f64(a: f64, b: f64, c: f64) -> f64 {
    let (aa, ab, ac) = (a.abs(), b.abs(), c.abs());
    if aa <= ab && aa <= ac {
        (b + c) + a
    } else if ab <= ac {
        (a + c) + b
    } else {
        (a + b) + c
    }
}

/// Computes the spread-adjusted and offset shadow shape (in device pixels)
/// from `f64` border-box coordinates, corner radii, offset, and spread,
/// applying CSS Backgrounds 3 §7.1.1's spread-radius rules before clamping the
/// resulting coordinates into `[-1e35, 1e35]` for `f32` evaluation.
///
/// Evaluating the box dimensions, offset, spread, and radius normalisation in
/// `f64` before clamping avoids both `f32` span overflow on wide boxes (such
/// as `[-2e38, -2e38, 2e38, 2e38]`) and premature clamping bias when large
/// offsets, spreads, or border boxes cancel or combine.
///
/// Returns `None` when `border_rect` is invalid or empty, or when the spread
/// collapses the box to zero or negative width or height
/// (`right <= left || bottom <= top`). For an outer shadow, `None` means the
/// shadow paints nothing; for an inset shadow, `None` means the inner cutout
/// collapsed so the shadow fills the entire border box solidly.
#[must_use]
pub fn spread_shape_f64(
    border_rect: [f64; 4],
    radii: [[f64; 2]; 4],
    offset: [f64; 2],
    spread: f64,
    inset: bool,
) -> Option<RoundedRect> {
    // Symmetric clamp bound so `cr - cl` and `cb - ct` stay finite in `f32`
    // (`<= 2e35`) without ever falsely collapsing a huge expanding spread to
    // `None`.
    const MAX_COORD: f64 = 1e35;

    let [l, t, r, b] = border_rect;
    if !(l.is_finite() && t.is_finite() && r.is_finite() && b.is_finite()) {
        return None;
    }
    let w = r - l;
    let h = b - t;
    if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
        return None;
    }
    let spread = if spread.is_finite() { spread } else { 0.0 };
    let ox = if offset[0].is_finite() {
        offset[0]
    } else {
        0.0
    };
    let oy = if offset[1].is_finite() {
        offset[1]
    } else {
        0.0
    };
    let d = if inset { -spread } else { spread };

    let nl = sum3_f64(l, ox, -d);
    let nt = sum3_f64(t, oy, -d);
    let nr = sum3_f64(r, ox, d);
    let nb = sum3_f64(b, oy, d);
    if !nl.is_finite()
        || !nt.is_finite()
        || !nr.is_finite()
        || !nb.is_finite()
        || nr <= nl
        || nb <= nt
    {
        return None;
    }

    let cl = nl.clamp(-MAX_COORD, MAX_COORD) as f32;
    let ct = nt.clamp(-MAX_COORD, MAX_COORD) as f32;
    let cr = nr.clamp(-MAX_COORD, MAX_COORD) as f32;
    let cb = nb.clamp(-MAX_COORD, MAX_COORD) as f32;
    let nw = cr - cl;
    let nh = cb - ct;
    if !(nw.is_finite() && nh.is_finite() && nw > 0.0 && nh > 0.0) {
        return None;
    }

    let raw_radii = spread_radii_f64(w, h, radii, spread, inset);
    let radii = geometry::normalise_radii_f64(f64::from(nw), f64::from(nh), raw_radii)
        .map(|corner| corner.map(|v| v as f32));
    Some(RoundedRect {
        rect: [cl, ct, cr, cb],
        radii,
    })
}

/// Computes the spread-adjusted and offset shadow shape (in device pixels)
/// for `border_box`, applying CSS Backgrounds 3 §7.1.1's spread-radius rules.
///
/// Delegates to [`spread_shape_f64`]. Returns `None` when the spread collapses
/// the box to zero or negative width or height (`right <= left || bottom <= top`).
/// For an outer shadow, `None` means the shadow paints nothing; for an inset
/// shadow, `None` means the inner cutout collapsed so the shadow fills the
/// entire border box solidly.
#[must_use]
pub fn spread_shape(
    border_box: &RoundedRect,
    offset: [f32; 2],
    spread: f32,
    inset: bool,
) -> Option<RoundedRect> {
    spread_shape_f64(
        border_box.rect.map(f64::from),
        border_box.radii.map(|corner| corner.map(f64::from)),
        offset.map(f64::from),
        f64::from(spread),
        inset,
    )
}

/// Antiderivative of `erf(u)`: `F(u) = u · erf(u) + exp(-u²) / √π`.
/// Even function (`F(-u) == F(u)`); for `|u| >= 6.0`, `F(u) == |u|`.
#[inline]
fn erf_antiderivative(u: f32) -> f32 {
    let a = u.abs();
    if a >= 6.0 {
        a
    } else {
        a * erf_approx_nonneg(a) + FRAC_1_SQRT_PI * (-a * a).exp()
    }
}

/// Signed 1D cumulative Gaussian edge value at offset `a = p - edge`, using
/// precomputed `s = sigma * √2` and `inv_s = 1 / s`.
///
/// - For `sigma < BOX_FILTER_MAX_SIGMA`: exact pixel-box average
///   `∫_{a - 0.5}^{a + 0.5} ½ erf(u / (σ√2)) du`, which converges smoothly to
///   exact 1D pixel coverage `a.clamp(-0.5, 0.5)` as `σ -> 0+`.
/// - For `sigma >= BOX_FILTER_MAX_SIGMA`: `½ erf(a / (σ√2))`, branchless and
///   free of `exp()`.
///
/// Guaranteed odd-symmetric (`cdf_edge(-a, σ) == -cdf_edge(a, σ)`) and bounded
/// in `[-0.5, 0.5]`.
#[inline]
fn cdf_edge_with(a: f32, sigma: f32, s: f32, inv_s: f32) -> f32 {
    if sigma < BOX_FILTER_MAX_SIGMA {
        if a == 0.0 {
            return 0.0;
        }
        let b = a.abs();
        let u_minus = (b - 0.5) * inv_s;
        let mag = if u_minus >= 6.0 {
            0.5
        } else {
            let u_plus = (b + 0.5) * inv_s;
            let f_plus = erf_antiderivative(u_plus);
            let f_minus = erf_antiderivative(u_minus);
            (0.5 * s * (f_plus - f_minus)).clamp(0.0, 0.5)
        };
        if a < 0.0 { -mag } else { mag }
    } else {
        cdf_edge_large(a, inv_s)
    }
}

/// Fast branchless, zero-`exp()` signed 1D Gaussian edge value for
/// `sigma >= BOX_FILTER_MAX_SIGMA`: `½ erf(a · inv_s)`.
#[inline]
fn cdf_edge_large(a: f32, inv_s: f32) -> f32 {
    let mag = 0.5 * erf_approx_nonneg(a.abs() * inv_s);
    if a < 0.0 { -mag } else { mag }
}

/// Exact 1D (pixel-box-averaged for small `σ`) Gaussian integral over `[lo, hi]`
/// evaluated at `p`, using precomputed `s` and `inv_s`.
#[inline]
fn cdf_interval_with(p: f32, lo: f32, hi: f32, sigma: f32, s: f32, inv_s: f32) -> f32 {
    if hi <= lo {
        return 0.0;
    }
    (cdf_edge_with(p - lo, sigma, s, inv_s) - cdf_edge_with(p - hi, sigma, s, inv_s))
        .clamp(0.0, 1.0)
}

/// Horizontal inset from a vertical box edge into a corner ellipse of radii
/// `(rx, ry)` at distance `dy` from the horizontal edge (`0 <= dy <= ry`).
/// Cancellation-free near both `dy -> 0` and `dy -> ry`.
#[inline]
fn corner_x_inset(dy: f32, rx: f32, ry: f32) -> f32 {
    if dy <= 0.0 {
        return rx;
    }
    if dy >= ry {
        return 0.0;
    }
    let w = dy / ry;
    if w < 0.5 {
        rx * (1.0 - (w * (2.0 - w)).sqrt())
    } else {
        let u = (ry - dy) / ry;
        rx * (u * u) / (1.0 + (1.0 - u * u).sqrt())
    }
}

/// Left horizontal edge `x_l(y)` of `shape` at row `y` (`t <= y <= b`).
#[inline]
fn row_x_left(shape: &RoundedRect, y: f32) -> f32 {
    let [l, t, _, b] = shape.rect;
    let [tl, _, _, bl] = shape.radii;
    if tl[0] > 0.0 && tl[1] > 0.0 && y < t + tl[1] {
        l + corner_x_inset(y - t, tl[0], tl[1])
    } else if bl[0] > 0.0 && bl[1] > 0.0 && y > b - bl[1] {
        l + corner_x_inset(b - y, bl[0], bl[1])
    } else {
        l
    }
}

/// Right horizontal edge `x_r(y)` of `shape` at row `y` (`t <= y <= b`).
#[inline]
fn row_x_right(shape: &RoundedRect, y: f32) -> f32 {
    let [_, t, r, b] = shape.rect;
    let [_, tr, br, _] = shape.radii;
    if tr[0] > 0.0 && tr[1] > 0.0 && y < t + tr[1] {
        r - corner_x_inset(y - t, tr[0], tr[1])
    } else if br[0] > 0.0 && br[1] > 0.0 && y > b - br[1] {
        r - corner_x_inset(b - y, br[0], br[1])
    } else {
        r
    }
}

/// Horizontal cross-section `[x_left, x_right]` of `shape` at row `y`
/// (`t <= y <= b`). Handles all four elliptical corners independently so even
/// asymmetric opposite corners whose vertical radii exceed the box height
/// evaluate without overlap.
#[inline]
fn row_x_bounds(shape: &RoundedRect, y: f32) -> (f32, f32) {
    (row_x_left(shape, y), row_x_right(shape, y))
}

/// Adaptive quadrature bin count for a curved corner band `[a, c]`.
///
/// Depends solely on the band geometry and `sigma` (independent of `px`) so
/// per-row CPU plans and GPU subgroups share the exact same bin count without
/// horizontal divergence.
#[inline]
fn band_sample_count(shape: &RoundedRect, a: f32, c: f32, sigma: f32) -> usize {
    let (xl_a, xr_a) = row_x_bounds(shape, a);
    let (xl_c, xr_c) = row_x_bounds(shape, c);
    let dx = (xl_a - xl_c).abs().max((xr_c - xr_a).abs());
    let dy = c - a;
    let scale = sigma.max(0.5);
    let metric = (dx / scale).max(0.5 * dy / scale);
    (2.0 + 1.5 * metric)
        .ceil()
        .clamp(3.0, MAX_CORNER_BAND_SAMPLES as f32) as usize
}

/// Integrates a top-anchored curved band `[a, c]` (`t <= a < c`) using
/// adaptive bins spaced uniformly in `s = √(y - t)` (which removes the
/// `√(y - t)` edge-tangent singularity at `y = t`) with exact telescoping
/// Gaussian bin weights and single-side horizontal saturation.
#[allow(clippy::too_many_arguments)]
fn integrate_top_band(
    shape: &RoundedRect,
    px: f32,
    py: f32,
    sigma: f32,
    s: f32,
    inv_s: f32,
    reach: f32,
    t: f32,
    a: f32,
    c: f32,
    left_curved: bool,
    right_curved: bool,
) -> f32 {
    if c <= a {
        return 0.0;
    }
    let [l, _, r, _] = shape.rect;
    if !left_curved && !right_curved {
        let y_cov = cdf_interval_with(py, a, c, sigma, s, inv_s);
        if px >= l + reach && px <= r - reach {
            return y_cov;
        }
        return y_cov * cdf_interval_with(px, l, r, sigma, s, inv_s);
    }

    let n = band_sample_count(shape, a, c, sigma);
    let s0 = (a - t).max(0.0).sqrt();
    let s1 = (c - t).max(0.0).sqrt();
    let ds = (s1 - s0) / n as f32;
    let mut cdf_prev = cdf_edge_with(py - a, sigma, s, inv_s);
    let mut acc = 0.0_f32;

    if left_curved && !right_curved {
        let cdf_r = if px <= r - reach {
            -0.5
        } else {
            cdf_edge_with(px - r, sigma, s, inv_s)
        };
        for k in 0..n {
            let sk = s0 + (k as f32) * ds;
            let sk1 = if k + 1 == n {
                s1
            } else {
                s0 + ((k + 1) as f32) * ds
            };
            let v_next = if k + 1 == n { c } else { t + sk1 * sk1 };
            let cdf_next = cdf_edge_with(py - v_next, sigma, s, inv_s);
            let w = cdf_prev - cdf_next;
            if w > 0.0 {
                let s_mid = 0.5 * (sk + sk1);
                let y_mid = t + s_mid * s_mid;
                let x_l = row_x_left(shape, y_mid);
                let x_cov = (cdf_edge_with(px - x_l, sigma, s, inv_s) - cdf_r).clamp(0.0, 1.0);
                acc += w * x_cov;
            }
            cdf_prev = cdf_next;
        }
        return acc;
    }

    if !left_curved && right_curved {
        let cdf_l = if px >= l + reach {
            0.5
        } else {
            cdf_edge_with(px - l, sigma, s, inv_s)
        };
        for k in 0..n {
            let sk = s0 + (k as f32) * ds;
            let sk1 = if k + 1 == n {
                s1
            } else {
                s0 + ((k + 1) as f32) * ds
            };
            let v_next = if k + 1 == n { c } else { t + sk1 * sk1 };
            let cdf_next = cdf_edge_with(py - v_next, sigma, s, inv_s);
            let w = cdf_prev - cdf_next;
            if w > 0.0 {
                let s_mid = 0.5 * (sk + sk1);
                let y_mid = t + s_mid * s_mid;
                let x_r = row_x_right(shape, y_mid);
                let x_cov = (cdf_l - cdf_edge_with(px - x_r, sigma, s, inv_s)).clamp(0.0, 1.0);
                acc += w * x_cov;
            }
            cdf_prev = cdf_next;
        }
        return acc;
    }

    for k in 0..n {
        let sk = s0 + (k as f32) * ds;
        let sk1 = if k + 1 == n {
            s1
        } else {
            s0 + ((k + 1) as f32) * ds
        };
        let v_next = if k + 1 == n { c } else { t + sk1 * sk1 };
        let cdf_next = cdf_edge_with(py - v_next, sigma, s, inv_s);
        let w = cdf_prev - cdf_next;
        if w > 0.0 {
            // `x(y)` is linear in `s = sqrt(y - t)` near `y = t`, so the
            // midpoint in `s` avoids the first-bin RMS bias of `(v_k+v_{k+1})/2`.
            let s_mid = 0.5 * (sk + sk1);
            let y_mid = t + s_mid * s_mid;
            let (x_l, x_r) = row_x_bounds(shape, y_mid);
            if x_r > x_l {
                acc += w * cdf_interval_with(px, x_l, x_r, sigma, s, inv_s);
            }
        }
        cdf_prev = cdf_next;
    }
    acc
}

/// Integrates a bottom-anchored curved band `[a, c]` (`a < c <= b`), iterating
/// from `c` down to `a` in `s = √(b - y)` so its arithmetic is the exact
/// vertical mirror of [`integrate_top_band`].
#[allow(clippy::too_many_arguments)]
fn integrate_bottom_band(
    shape: &RoundedRect,
    px: f32,
    py: f32,
    sigma: f32,
    s: f32,
    inv_s: f32,
    reach: f32,
    b: f32,
    a: f32,
    c: f32,
    left_curved: bool,
    right_curved: bool,
) -> f32 {
    if c <= a {
        return 0.0;
    }
    let [l, _, r, _] = shape.rect;
    if !left_curved && !right_curved {
        let y_cov = cdf_interval_with(py, a, c, sigma, s, inv_s);
        if px >= l + reach && px <= r - reach {
            return y_cov;
        }
        return y_cov * cdf_interval_with(px, l, r, sigma, s, inv_s);
    }

    let n = band_sample_count(shape, a, c, sigma);
    let s0 = (b - c).max(0.0).sqrt();
    let s1 = (b - a).max(0.0).sqrt();
    let ds = (s1 - s0) / n as f32;
    // Since `cdf_edge` is odd, `cdf(py - v_lo) - cdf(py - v_hi)` equals
    // `cdf(v_hi - py) - cdf(v_lo - py)`, making this bitwise symmetric with
    // `integrate_top_band` under vertical reflection.
    let mut cdf_prev = cdf_edge_with(c - py, sigma, s, inv_s);
    let mut acc = 0.0_f32;

    if left_curved && !right_curved {
        let cdf_r = if px <= r - reach {
            -0.5
        } else {
            cdf_edge_with(px - r, sigma, s, inv_s)
        };
        for k in 0..n {
            let sk = s0 + (k as f32) * ds;
            let sk1 = if k + 1 == n {
                s1
            } else {
                s0 + ((k + 1) as f32) * ds
            };
            let v_next = if k + 1 == n { a } else { b - sk1 * sk1 };
            let cdf_next = cdf_edge_with(v_next - py, sigma, s, inv_s);
            let w = cdf_prev - cdf_next;
            if w > 0.0 {
                let s_mid = 0.5 * (sk + sk1);
                let y_mid = b - s_mid * s_mid;
                let x_l = row_x_left(shape, y_mid);
                let x_cov = (cdf_edge_with(px - x_l, sigma, s, inv_s) - cdf_r).clamp(0.0, 1.0);
                acc += w * x_cov;
            }
            cdf_prev = cdf_next;
        }
        return acc;
    }

    if !left_curved && right_curved {
        let cdf_l = if px >= l + reach {
            0.5
        } else {
            cdf_edge_with(px - l, sigma, s, inv_s)
        };
        for k in 0..n {
            let sk = s0 + (k as f32) * ds;
            let sk1 = if k + 1 == n {
                s1
            } else {
                s0 + ((k + 1) as f32) * ds
            };
            let v_next = if k + 1 == n { a } else { b - sk1 * sk1 };
            let cdf_next = cdf_edge_with(v_next - py, sigma, s, inv_s);
            let w = cdf_prev - cdf_next;
            if w > 0.0 {
                let s_mid = 0.5 * (sk + sk1);
                let y_mid = b - s_mid * s_mid;
                let x_r = row_x_right(shape, y_mid);
                let x_cov = (cdf_l - cdf_edge_with(px - x_r, sigma, s, inv_s)).clamp(0.0, 1.0);
                acc += w * x_cov;
            }
            cdf_prev = cdf_next;
        }
        return acc;
    }

    for k in 0..n {
        let sk = s0 + (k as f32) * ds;
        let sk1 = if k + 1 == n {
            s1
        } else {
            s0 + ((k + 1) as f32) * ds
        };
        let v_next = if k + 1 == n { a } else { b - sk1 * sk1 };
        let cdf_next = cdf_edge_with(v_next - py, sigma, s, inv_s);
        let w = cdf_prev - cdf_next;
        if w > 0.0 {
            let s_mid = 0.5 * (sk + sk1);
            let y_mid = b - s_mid * s_mid;
            let (x_l, x_r) = row_x_bounds(shape, y_mid);
            if x_r > x_l {
                acc += w * cdf_interval_with(px, x_l, x_r, sigma, s, inv_s);
            }
        }
        cdf_prev = cdf_next;
    }
    acc
}

/// Returns each corner's active `(rx, ry)` radii (`[0.0, 0.0]` when either axis
/// is `<= 1e-4`), plus `(max_l_rx, max_r_rx)` across left and right corners.
#[inline]
fn active_corner_radii(shape: &RoundedRect) -> ([[f32; 2]; 4], f32, f32) {
    let active = |rad: [f32; 2]| -> [f32; 2] {
        if rad[0] > 1e-4 && rad[1] > 1e-4 {
            rad
        } else {
            [0.0, 0.0]
        }
    };
    let radii = shape.radii.map(active);
    let max_l_rx = radii[0][0].max(radii[3][0]);
    let max_r_rx = radii[1][0].max(radii[2][0]);
    (radii, max_l_rx, max_r_rx)
}

/// Computes non-overlapping `(top_end, bot_start)` band boundaries for a shape
/// spanning `[t, b]` with active corner `radii`.
#[inline]
fn curved_band_bounds(t: f32, b: f32, radii: [[f32; 2]; 4]) -> (f32, f32) {
    let y_top = (t + radii[0][1].max(radii[1][1])).min(b);
    let y_bot = (b - radii[3][1].max(radii[2][1])).max(t);
    if y_top <= y_bot {
        (y_top, y_bot)
    } else {
        let mid = 0.5 * (y_top + y_bot);
        (mid, mid)
    }
}

/// Evaluates the 2D Gaussian-convolved alpha of `shape` (in device pixels) at
/// pixel centre `p` with Gaussian standard deviation `sigma` (in device
/// pixels).
///
/// - When `sigma` is `+∞`, returns `0.0` (an infinitely diffused finite shape
///   has zero density everywhere).
/// - When `sigma.is_nan()` or `sigma <= 1e-4`, returns [`geometry::coverage`]
///   directly.
/// - When all corners are square (`min(rx, ry) <= 1e-4`), uses the exact
///   separable closed form with zero loops.
/// - For general elliptical rounded rectangles, decomposes `[t, b]` into a
///   top curved band, an exact closed-form middle straight band (when present),
///   and a bottom curved band — clamping overlapping opposite-corner bands
///   cleanly at their midpoint so there is never double counting, and
///   collapsing bands horizontally whenever `p.x` lies beyond Gaussian reach
///   of the active corners.
#[must_use]
pub fn rounded_rect_shadow(shape: &RoundedRect, p: [f32; 2], sigma: f32) -> f32 {
    let [l, t, r, b] = shape.rect;
    if !(r > l && b > t) {
        return 0.0;
    }
    if sigma.is_infinite() && sigma.is_sign_positive() {
        return 0.0;
    }
    if sigma.is_nan() || sigma <= 1e-4 {
        return geometry::coverage(shape, p, 1.0);
    }

    let [px, py] = p;
    let reach = 0.5 + BLUR_OUTSET_SIGMAS * sigma;
    if px <= l - reach || px >= r + reach || py <= t - reach || py >= b + reach {
        return 0.0;
    }

    let s = sigma * SQRT_2;
    let inv_s = 1.0 / s;
    let ([tl, tr, br, bl], max_l_rx, max_r_rx) = active_corner_radii(shape);

    // Square rectangle: exact separable closed form (preserves bitwise diagonal
    // symmetry), with interior early-out when strictly inside both axes' reach.
    if max_l_rx == 0.0 && max_r_rx == 0.0 {
        if px >= l + reach && px <= r - reach && py >= t + reach && py <= b - reach {
            return 1.0;
        }
        return (cdf_interval_with(px, l, r, sigma, s, inv_s)
            * cdf_interval_with(py, t, b, sigma, s, inv_s))
        .clamp(0.0, 1.0);
    }
    // Exact full horizontal collapse for rounded rectangles when `px` lies
    // strictly beyond Gaussian reach of every curved corner on both sides.
    if px >= l + max_l_rx + reach && px <= r - max_r_rx - reach {
        if py >= t + reach && py <= b - reach {
            return 1.0;
        }
        return cdf_interval_with(py, t, b, sigma, s, inv_s);
    }

    let (top_end, bot_start) = curved_band_bounds(t, b, [tl, tr, br, bl]);
    let win_lo = py - reach;
    let win_hi = py + reach;
    let mut total = 0.0_f32;

    if bot_start > top_end && win_hi > top_end && win_lo < bot_start {
        let mid_y = cdf_interval_with(py, top_end, bot_start, sigma, s, inv_s);
        total += if px >= l + reach && px <= r - reach {
            mid_y
        } else {
            mid_y * cdf_interval_with(px, l, r, sigma, s, inv_s)
        };
    }

    let top_a = t.max(win_lo);
    let top_c = top_end.min(win_hi);
    if top_c > top_a {
        let top_l_rx = if top_c > b - bl[1] { max_l_rx } else { tl[0] };
        let top_r_rx = if top_c > b - br[1] { max_r_rx } else { tr[0] };
        total += integrate_top_band(
            shape,
            px,
            py,
            sigma,
            s,
            inv_s,
            reach,
            t,
            top_a,
            top_c,
            top_l_rx > 0.0 && px < l + top_l_rx + reach,
            top_r_rx > 0.0 && px > r - top_r_rx - reach,
        );
    }

    let bot_a = bot_start.max(win_lo);
    let bot_c = b.min(win_hi);
    if bot_c > bot_a {
        let bot_l_rx = if bot_a < t + tl[1] { max_l_rx } else { bl[0] };
        let bot_r_rx = if bot_a < t + tr[1] { max_r_rx } else { br[0] };
        total += integrate_bottom_band(
            shape,
            px,
            py,
            sigma,
            s,
            inv_s,
            reach,
            b,
            bot_a,
            bot_c,
            bot_l_rx > 0.0 && px < l + bot_l_rx + reach,
            bot_r_rx > 0.0 && px > r - bot_r_rx - reach,
        );
    }

    total.clamp(0.0, 1.0)
}

/// Evaluates the final alpha of a box shadow at pixel centre `p` (device
/// pixels), combining [`rounded_rect_shadow`] with the `border_box` knockout
/// (for outer shadows) or clip (for inset shadows).
///
/// - **Outer (`inset == false`)**: `rounded_rect_shadow(shape, p, sigma) * (1 - coverage(border_box))`,
///   or `0.0` when `shadow_shape` is `None`.
/// - **Inset (`inset == true`)**: `(1 - rounded_rect_shadow(cutout, p, sigma)) * coverage(border_box)`,
///   or `coverage(border_box)` when `shadow_shape` is `None` (cutout collapsed).
#[must_use]
pub fn box_shadow_alpha(
    border_box: &RoundedRect,
    shadow_shape: Option<&RoundedRect>,
    p: [f32; 2],
    sigma: f32,
    inset: bool,
) -> f32 {
    let box_cov = geometry::coverage(border_box, p, 1.0);
    if inset {
        if box_cov <= 0.0 {
            return 0.0;
        }
        let inner = match shadow_shape {
            Some(cutout) => (1.0 - rounded_rect_shadow(cutout, p, sigma)).clamp(0.0, 1.0),
            None => 1.0,
        };
        (inner * box_cov).clamp(0.0, 1.0)
    } else {
        let outside = 1.0 - box_cov;
        if outside <= 0.0 {
            return 0.0;
        }
        match shadow_shape {
            Some(shape) => (rounded_rect_shadow(shape, p, sigma) * outside).clamp(0.0, 1.0),
            None => 0.0,
        }
    }
}

/// One precomputed vertical quadrature sample along a curved corner band.
#[derive(Debug, Clone, Copy, Default)]
struct BandSample {
    /// Exact telescoping Gaussian vertical weight (`> 0.0`).
    w: f32,
    /// Left horizontal boundary `x_l(y_mid)` at this sample row.
    x_l: f32,
    /// Right horizontal boundary `x_r(y_mid)` at this sample row.
    x_r: f32,
}

/// Precomputed vertical state for one curved corner band on a single scanline.
#[derive(Debug, Clone, Copy)]
struct BandRowPlan {
    /// Total vertical Gaussian weight `cdf_interval(py, a, c, sigma)` used when
    /// `px` collapses horizontally outside both curved corners.
    y_total: f32,
    /// Maximum active left corner horizontal radius in `[a, c]` (`0.0` if square).
    left_rx: f32,
    /// Maximum active right corner horizontal radius in `[a, c]` (`0.0` if square).
    right_rx: f32,
    /// Number of active samples (`w > 0.0`) populated in `samples[..len]`.
    len: usize,
    /// Hoisted `(w_k, x_l_k, x_r_k)` quadrature samples.
    samples: [BandSample; MAX_CORNER_BAND_SAMPLES],
}

impl BandRowPlan {
    const EMPTY: Self = Self {
        y_total: 0.0,
        left_rx: 0.0,
        right_rx: 0.0,
        len: 0,
        samples: [BandSample {
            w: 0.0,
            x_l: 0.0,
            x_r: 0.0,
        }; MAX_CORNER_BAND_SAMPLES],
    };

    #[allow(clippy::too_many_arguments)]
    fn new_top(
        shape: &RoundedRect,
        py: f32,
        sigma: f32,
        s: f32,
        inv_s: f32,
        t: f32,
        a: f32,
        c: f32,
        left_rx: f32,
        right_rx: f32,
    ) -> Self {
        let mut plan = Self::EMPTY;
        if c <= a {
            return plan;
        }
        plan.y_total = cdf_interval_with(py, a, c, sigma, s, inv_s);
        plan.left_rx = left_rx;
        plan.right_rx = right_rx;
        let n = band_sample_count(shape, a, c, sigma);
        let s0 = (a - t).max(0.0).sqrt();
        let s1 = (c - t).max(0.0).sqrt();
        let ds = (s1 - s0) / n as f32;
        let mut cdf_prev = cdf_edge_with(py - a, sigma, s, inv_s);
        for k in 0..n {
            let sk = s0 + (k as f32) * ds;
            let sk1 = if k + 1 == n {
                s1
            } else {
                s0 + ((k + 1) as f32) * ds
            };
            let v_next = if k + 1 == n { c } else { t + sk1 * sk1 };
            let cdf_next = cdf_edge_with(py - v_next, sigma, s, inv_s);
            let w = cdf_prev - cdf_next;
            if w > 0.0 {
                let s_mid = 0.5 * (sk + sk1);
                let y_mid = t + s_mid * s_mid;
                let (x_l, x_r) = row_x_bounds(shape, y_mid);
                plan.samples[plan.len] = BandSample { w, x_l, x_r };
                plan.len += 1;
            }
            cdf_prev = cdf_next;
        }
        plan
    }

    #[allow(clippy::too_many_arguments)]
    fn new_bottom(
        shape: &RoundedRect,
        py: f32,
        sigma: f32,
        s: f32,
        inv_s: f32,
        b: f32,
        a: f32,
        c: f32,
        left_rx: f32,
        right_rx: f32,
    ) -> Self {
        let mut plan = Self::EMPTY;
        if c <= a {
            return plan;
        }
        plan.y_total = cdf_interval_with(py, a, c, sigma, s, inv_s);
        plan.left_rx = left_rx;
        plan.right_rx = right_rx;
        let n = band_sample_count(shape, a, c, sigma);
        let s0 = (b - c).max(0.0).sqrt();
        let s1 = (b - a).max(0.0).sqrt();
        let ds = (s1 - s0) / n as f32;
        let mut cdf_prev = cdf_edge_with(c - py, sigma, s, inv_s);
        for k in 0..n {
            let sk = s0 + (k as f32) * ds;
            let sk1 = if k + 1 == n {
                s1
            } else {
                s0 + ((k + 1) as f32) * ds
            };
            let v_next = if k + 1 == n { a } else { b - sk1 * sk1 };
            let cdf_next = cdf_edge_with(v_next - py, sigma, s, inv_s);
            let w = cdf_prev - cdf_next;
            if w > 0.0 {
                let s_mid = 0.5 * (sk + sk1);
                let y_mid = b - s_mid * s_mid;
                let (x_l, x_r) = row_x_bounds(shape, y_mid);
                plan.samples[plan.len] = BandSample { w, x_l, x_r };
                plan.len += 1;
            }
            cdf_prev = cdf_next;
        }
        plan
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_x(
        &self,
        px: f32,
        l: f32,
        r: f32,
        sigma: f32,
        s: f32,
        inv_s: f32,
        reach: f32,
        rect_x_cov: f32,
    ) -> f32 {
        if self.y_total <= 0.0 {
            return 0.0;
        }
        let left_curved = self.left_rx > 0.0 && px < l + self.left_rx + reach;
        let right_curved = self.right_rx > 0.0 && px > r - self.right_rx - reach;
        if !left_curved && !right_curved {
            return self.y_total * rect_x_cov;
        }
        let samples = &self.samples[..self.len];
        if sigma >= BOX_FILTER_MAX_SIGMA {
            if left_curved && !right_curved {
                let cdf_r = if px <= r - reach {
                    -0.5
                } else {
                    cdf_edge_large(px - r, inv_s)
                };
                let mut acc = 0.0_f32;
                for sample in samples {
                    acc +=
                        sample.w * (cdf_edge_large(px - sample.x_l, inv_s) - cdf_r).clamp(0.0, 1.0);
                }
                return acc;
            }
            if !left_curved && right_curved {
                let cdf_l = if px >= l + reach {
                    0.5
                } else {
                    cdf_edge_large(px - l, inv_s)
                };
                let mut acc = 0.0_f32;
                for sample in samples {
                    acc +=
                        sample.w * (cdf_l - cdf_edge_large(px - sample.x_r, inv_s)).clamp(0.0, 1.0);
                }
                return acc;
            }
            let mut acc = 0.0_f32;
            for sample in samples {
                if sample.x_r > sample.x_l {
                    let x_cov = (cdf_edge_large(px - sample.x_l, inv_s)
                        - cdf_edge_large(px - sample.x_r, inv_s))
                    .clamp(0.0, 1.0);
                    acc += sample.w * x_cov;
                }
            }
            acc
        } else {
            if left_curved && !right_curved {
                let cdf_r = if px <= r - reach {
                    -0.5
                } else {
                    cdf_edge_with(px - r, sigma, s, inv_s)
                };
                let mut acc = 0.0_f32;
                for sample in samples {
                    acc += sample.w
                        * (cdf_edge_with(px - sample.x_l, sigma, s, inv_s) - cdf_r).clamp(0.0, 1.0);
                }
                return acc;
            }
            if !left_curved && right_curved {
                let cdf_l = if px >= l + reach {
                    0.5
                } else {
                    cdf_edge_with(px - l, sigma, s, inv_s)
                };
                let mut acc = 0.0_f32;
                for sample in samples {
                    acc += sample.w
                        * (cdf_l - cdf_edge_with(px - sample.x_r, sigma, s, inv_s)).clamp(0.0, 1.0);
                }
                return acc;
            }
            let mut acc = 0.0_f32;
            for sample in samples {
                if sample.x_r > sample.x_l {
                    acc +=
                        sample.w * cdf_interval_with(px, sample.x_l, sample.x_r, sigma, s, inv_s);
                }
            }
            acc
        }
    }
}

/// Scanline-precomputed evaluator for [`rounded_rect_shadow`] along a fixed
/// horizontal row `py`.
///
/// Hoists all vertical `cdf_edge` evaluations, corner-band sample positions,
/// and ellipse `sqrt` calculations out of the horizontal pixel loop while
/// remaining mathematically equivalent (`<= 1e-6`) to [`rounded_rect_shadow`].
#[derive(Debug, Clone)]
pub struct ShadowRowPlan(RowPlanInner);

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum RowPlanInner {
    /// Scanline lies outside the shape's vertical Gaussian reach (`0.0` everywhere).
    Empty,
    /// Unblurred shape (`sigma <= 1e-4` or `NaN`): evaluates exact pixel coverage.
    Sharp {
        shape: RoundedRect,
        py: f32,
        straight_y: bool,
        rect_y_cov: f32,
        is_square: bool,
    },
    /// Scanline does not intersect any curved corner band (either all corners
    /// are square, or `py` lies strictly inside the middle straight section).
    Separable {
        l: f32,
        r: f32,
        max_l_rx: f32,
        max_r_rx: f32,
        y_cov: f32,
        full_y: f32,
        y_full: bool,
        sigma: f32,
        s: f32,
        inv_s: f32,
        reach: f32,
    },
    /// Scanline overlaps at least one curved corner band.
    Curved {
        l: f32,
        r: f32,
        max_l_rx: f32,
        max_r_rx: f32,
        full_y: f32,
        y_full: bool,
        mid_y: f32,
        top: BandRowPlan,
        bot: BandRowPlan,
        sigma: f32,
        s: f32,
        inv_s: f32,
        reach: f32,
    },
}

impl ShadowRowPlan {
    /// Builds a scanline plan for evaluating `rounded_rect_shadow(shape, [px, py], sigma)`
    /// across all `px` on row `py`.
    #[must_use]
    pub fn new(shape: &RoundedRect, py: f32, sigma: f32) -> Self {
        let [l, t, r, b] = shape.rect;
        if !(r > l && b > t) || (sigma.is_infinite() && sigma.is_sign_positive()) {
            return Self(RowPlanInner::Empty);
        }
        if sigma.is_nan() || sigma <= 1e-4 {
            return Self::new_sharp(shape, py);
        }

        let reach = 0.5 + BLUR_OUTSET_SIGMAS * sigma;
        if py <= t - reach || py >= b + reach {
            return Self(RowPlanInner::Empty);
        }

        let s = sigma * SQRT_2;
        let inv_s = 1.0 / s;
        let ([tl, tr, br, bl], max_l_rx, max_r_rx) = active_corner_radii(shape);
        let y_full = py >= t + reach && py <= b - reach;

        let make_separable = |max_l_rx, max_r_rx, y_cov, full_y| {
            Self(RowPlanInner::Separable {
                l,
                r,
                max_l_rx,
                max_r_rx,
                y_cov,
                full_y,
                y_full,
                sigma,
                s,
                inv_s,
                reach,
            })
        };

        if max_l_rx == 0.0 && max_r_rx == 0.0 {
            let full_y = cdf_interval_with(py, t, b, sigma, s, inv_s);
            if full_y <= 0.0 {
                return Self(RowPlanInner::Empty);
            }
            return make_separable(0.0, 0.0, full_y, full_y);
        }

        let full_y = if y_full {
            1.0
        } else {
            cdf_interval_with(py, t, b, sigma, s, inv_s)
        };
        let (top_end, bot_start) = curved_band_bounds(t, b, [tl, tr, br, bl]);
        let win_lo = py - reach;
        let win_hi = py + reach;

        let mid_y = if bot_start > top_end && win_hi > top_end && win_lo < bot_start {
            cdf_interval_with(py, top_end, bot_start, sigma, s, inv_s)
        } else {
            0.0
        };

        let top_a = t.max(win_lo);
        let top_c = top_end.min(win_hi);
        let bot_a = bot_start.max(win_lo);
        let bot_c = b.min(win_hi);

        if top_c <= top_a && bot_c <= bot_a {
            if mid_y <= 0.0 && full_y <= 0.0 {
                return Self(RowPlanInner::Empty);
            }
            return make_separable(max_l_rx, max_r_rx, mid_y, full_y);
        }

        let top = if top_c > top_a {
            let top_l_rx = if top_c > b - bl[1] { max_l_rx } else { tl[0] };
            let top_r_rx = if top_c > b - br[1] { max_r_rx } else { tr[0] };
            BandRowPlan::new_top(
                shape, py, sigma, s, inv_s, t, top_a, top_c, top_l_rx, top_r_rx,
            )
        } else {
            BandRowPlan::EMPTY
        };
        let bot = if bot_c > bot_a {
            let bot_l_rx = if bot_a < t + tl[1] { max_l_rx } else { bl[0] };
            let bot_r_rx = if bot_a < t + tr[1] { max_r_rx } else { br[0] };
            BandRowPlan::new_bottom(
                shape, py, sigma, s, inv_s, b, bot_a, bot_c, bot_l_rx, bot_r_rx,
            )
        } else {
            BandRowPlan::EMPTY
        };

        Self(RowPlanInner::Curved {
            l,
            r,
            max_l_rx,
            max_r_rx,
            full_y,
            y_full,
            mid_y,
            top,
            bot,
            sigma,
            s,
            inv_s,
            reach,
        })
    }

    fn new_sharp(shape: &RoundedRect, py: f32) -> Self {
        let [_, t, _, b] = shape.rect;
        if py + 0.5 <= t || py - 0.5 >= b {
            return Self(RowPlanInner::Empty);
        }
        let rect_y_cov = ((py + 0.5).min(b) - (py - 0.5).max(t)).clamp(0.0, 1.0);
        let is_square = shape.radii.iter().all(|rad| {
            !rad[0].is_finite()
                || !rad[1].is_finite()
                || rad[0].min(rad[1]) <= geometry::SQUARE_CORNER
        });
        let max_top_ry = shape.radii[0][1].max(shape.radii[1][1]);
        let max_bot_ry = shape.radii[2][1].max(shape.radii[3][1]);
        let straight_y = is_square || (py - 0.5 >= t + max_top_ry && py + 0.5 <= b - max_bot_ry);
        Self(RowPlanInner::Sharp {
            shape: *shape,
            py,
            straight_y,
            rect_y_cov,
            is_square,
        })
    }

    /// Evaluates [`rounded_rect_shadow`] at pixel centre `[px, py]` using this
    /// scanline plan.
    #[inline]
    #[must_use]
    pub fn eval_x(&self, px: f32) -> f32 {
        match &self.0 {
            RowPlanInner::Empty => 0.0,
            RowPlanInner::Sharp {
                shape,
                py,
                straight_y,
                rect_y_cov,
                is_square,
            } => {
                if *straight_y || *is_square {
                    let [l, _, r, _] = shape.rect;
                    let cx = ((px + 0.5).min(r) - (px - 0.5).max(l)).clamp(0.0, 1.0);
                    (cx * *rect_y_cov).clamp(0.0, 1.0)
                } else {
                    geometry::coverage(shape, [px, *py], 1.0)
                }
            }
            RowPlanInner::Separable {
                l,
                r,
                max_l_rx,
                max_r_rx,
                y_cov,
                full_y,
                y_full,
                sigma,
                s,
                inv_s,
                reach,
            } => {
                if px <= *l - *reach || px >= *r + *reach {
                    return 0.0;
                }
                if *max_l_rx == 0.0 && *max_r_rx == 0.0 {
                    if *y_full && px >= *l + *reach && px <= *r - *reach {
                        return 1.0;
                    }
                    let x_cov = if *sigma >= BOX_FILTER_MAX_SIGMA {
                        (cdf_edge_large(px - *l, *inv_s) - cdf_edge_large(px - *r, *inv_s))
                            .clamp(0.0, 1.0)
                    } else {
                        cdf_interval_with(px, *l, *r, *sigma, *s, *inv_s)
                    };
                    return (*y_cov * x_cov).clamp(0.0, 1.0);
                }
                if px >= *l + *max_l_rx + *reach && px <= *r - *max_r_rx - *reach {
                    return if *y_full { 1.0 } else { *full_y };
                }
                let x_cov = if px >= *l + *reach && px <= *r - *reach {
                    1.0
                } else if *sigma >= BOX_FILTER_MAX_SIGMA {
                    (cdf_edge_large(px - *l, *inv_s) - cdf_edge_large(px - *r, *inv_s))
                        .clamp(0.0, 1.0)
                } else {
                    cdf_interval_with(px, *l, *r, *sigma, *s, *inv_s)
                };
                (*y_cov * x_cov).clamp(0.0, 1.0)
            }
            RowPlanInner::Curved {
                l,
                r,
                max_l_rx,
                max_r_rx,
                full_y,
                y_full,
                mid_y,
                top,
                bot,
                sigma,
                s,
                inv_s,
                reach,
            } => {
                if px <= *l - *reach || px >= *r + *reach {
                    return 0.0;
                }
                if px >= *l + *max_l_rx + *reach && px <= *r - *max_r_rx - *reach {
                    return if *y_full { 1.0 } else { *full_y };
                }
                let rect_x_cov = if px >= *l + *reach && px <= *r - *reach {
                    1.0
                } else if *sigma >= BOX_FILTER_MAX_SIGMA {
                    (cdf_edge_large(px - *l, *inv_s) - cdf_edge_large(px - *r, *inv_s))
                        .clamp(0.0, 1.0)
                } else {
                    cdf_interval_with(px, *l, *r, *sigma, *s, *inv_s)
                };
                let mut total = *mid_y * rect_x_cov;
                if top.y_total > 0.0 {
                    total += top.eval_x(px, *l, *r, *sigma, *s, *inv_s, *reach, rect_x_cov);
                }
                if bot.y_total > 0.0 {
                    total += bot.eval_x(px, *l, *r, *sigma, *s, *inv_s, *reach, rect_x_cov);
                }
                total.clamp(0.0, 1.0)
            }
        }
    }

    /// Returns `true` when this scanline is guaranteed to evaluate to `0.0` at
    /// every horizontal position `px`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self.0, RowPlanInner::Empty)
    }

    /// Returns a conservative horizontal interval `[x_min, x_max]` on this
    /// scanline where [`eval_x`](Self::eval_x) is guaranteed to equal `1.0`,
    /// or `None` when no such interval exists.
    #[inline]
    #[must_use]
    pub fn full_interior_x_range(&self) -> Option<(f32, f32)> {
        match &self.0 {
            RowPlanInner::Empty => None,
            RowPlanInner::Sharp {
                shape,
                straight_y,
                rect_y_cov,
                is_square,
                ..
            } => {
                if *rect_y_cov < 1.0 {
                    return None;
                }
                let [l, _, r, _] = shape.rect;
                let (lo, hi) = if *straight_y || *is_square {
                    (l + 0.5, r - 0.5)
                } else {
                    let max_l = shape.radii[0][0].max(shape.radii[3][0]).max(0.0);
                    let max_r = shape.radii[1][0].max(shape.radii[2][0]).max(0.0);
                    (l + max_l + 0.5, r - max_r - 0.5)
                };
                (lo <= hi).then_some((lo, hi))
            }
            RowPlanInner::Separable {
                l,
                r,
                max_l_rx,
                max_r_rx,
                y_full,
                reach,
                ..
            }
            | RowPlanInner::Curved {
                l,
                r,
                max_l_rx,
                max_r_rx,
                y_full,
                reach,
                ..
            } => {
                if !*y_full {
                    return None;
                }
                let lo = *l + *max_l_rx + *reach;
                let hi = *r - *max_r_rx - *reach;
                (lo <= hi).then_some((lo, hi))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent `f64` rounded rectangle for the brute-force supersampled
    /// reference oracle (shares no spread or normalisation code with product
    /// `spread_shape` / `spread_radii_f64` / `normalise_radii_f64`).
    struct RefRoundedRect {
        rect: [f64; 4],
        radii: [[f64; 2]; 4],
    }

    /// Independent W3C CSS Backgrounds 3 §5.5 corner-radius overlap
    /// normalisation in `f64`.
    fn ref_normalise_radii_f64(width: f64, height: f64, raw: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
        let mut radii = raw.map(|corner| [corner[0].max(0.0), corner[1].max(0.0)]);
        if !(width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0) {
            return [[0.0; 2]; 4];
        }
        let top_sum = radii[0][0] + radii[1][0];
        let bottom_sum = radii[3][0] + radii[2][0];
        let left_sum = radii[0][1] + radii[3][1];
        let right_sum = radii[1][1] + radii[2][1];
        let mut factor = 1.0_f64;
        if top_sum > width {
            factor = factor.min(width / top_sum);
        }
        if bottom_sum > width {
            factor = factor.min(width / bottom_sum);
        }
        if left_sum > height {
            factor = factor.min(height / left_sum);
        }
        if right_sum > height {
            factor = factor.min(height / right_sum);
        }
        if factor < 1.0 {
            for corner in &mut radii {
                corner[0] *= factor;
                corner[1] *= factor;
            }
        }
        radii
    }

    /// Builds an independent `f64` [`RefRoundedRect`] from raw `RoundedRect`
    /// fields, normalising radii independently via W3C CSS Backgrounds 3 §5.5.
    fn ref_from_rounded_rect(shape: &RoundedRect) -> RefRoundedRect {
        let rect = shape.rect.map(f64::from);
        let width = rect[2] - rect[0];
        let height = rect[3] - rect[1];
        let raw_radii = shape.radii.map(|corner| corner.map(f64::from));
        RefRoundedRect {
            rect,
            radii: ref_normalise_radii_f64(width, height, raw_radii),
        }
    }

    /// Independent W3C CSS Backgrounds 3 §5.5 & §7.1.1 spread shape in `f64`
    /// (uses the cubic continuity formula `r + d * (1 + (r / d - 1)^3)` for
    /// `0 < r < d` when expanding).
    fn ref_spread_shape_f64(
        border: &RefRoundedRect,
        offset: [f64; 2],
        spread: f64,
        inset: bool,
    ) -> Option<RefRoundedRect> {
        let [left, top, right, bottom] = border.rect;
        let width = right - left;
        let height = bottom - top;
        if width <= 0.0 || height <= 0.0 {
            return None;
        }
        let delta = if inset { -spread } else { spread };
        let new_left = left + offset[0] - delta;
        let new_top = top + offset[1] - delta;
        let new_right = right + offset[0] + delta;
        let new_bottom = bottom + offset[1] + delta;
        let new_width = new_right - new_left;
        let new_height = new_bottom - new_top;
        if new_width <= 0.0 || new_height <= 0.0 {
            return None;
        }
        let base = ref_normalise_radii_f64(width, height, border.radii);
        let adjust = |radius: f64| -> f64 {
            if delta > 0.0 {
                if radius <= 0.0 {
                    0.0
                } else if radius < delta {
                    let t = radius / delta - 1.0;
                    radius + delta * (1.0 + t * t * t)
                } else {
                    radius + delta
                }
            } else {
                (radius + delta).max(0.0)
            }
        };
        let adjusted = base.map(|corner| corner.map(adjust));
        Some(RefRoundedRect {
            rect: [new_left, new_top, new_right, new_bottom],
            radii: ref_normalise_radii_f64(new_width, new_height, adjusted),
        })
    }

    /// Exact point-in-rounded-rectangle test in `f64` for the brute-force
    /// supersampled reference.
    fn point_in_rounded_rect_f64(shape: &RefRoundedRect, x: f64, y: f64) -> bool {
        let [l, t, r, b] = shape.rect;
        if x < l || x > r || y < t || y > b {
            return false;
        }
        let corners = [
            (l, t, shape.radii[0], true, true),
            (r, t, shape.radii[1], false, true),
            (r, b, shape.radii[2], false, false),
            (l, b, shape.radii[3], true, false),
        ];
        for (ex, ey, rad, left, top) in corners {
            let rx = rad[0];
            let ry = rad[1];
            if rx <= 0.0 || ry <= 0.0 {
                continue;
            }
            let cx = if left { ex + rx } else { ex - rx };
            let cy = if top { ey + ry } else { ey - ry };
            let in_x = if left { x < cx } else { x > cx };
            let in_y = if top { y < cy } else { y > cy };
            if in_x && in_y {
                let dx = (x - cx) / rx;
                let dy = (y - cy) / ry;
                if dx * dx + dy * dy > 1.0 {
                    return false;
                }
            }
        }
        true
    }

    /// Exact area coverage of `shape` over the square `[cx - half, cx + half] ×
    /// [cy - half, cy + half]` via `micro × micro` supersampling in `f64`, with
    /// fast corner-agreement rejection for wholly-inside / wholly-outside cells.
    fn reference_cell_coverage_f64(
        shape: &RefRoundedRect,
        cx: f64,
        cy: f64,
        half: f64,
        micro: usize,
    ) -> f64 {
        let c00 = point_in_rounded_rect_f64(shape, cx - half, cy - half);
        let c10 = point_in_rounded_rect_f64(shape, cx + half, cy - half);
        let c01 = point_in_rounded_rect_f64(shape, cx - half, cy + half);
        let c11 = point_in_rounded_rect_f64(shape, cx + half, cy + half);
        // Since a rounded rectangle is convex, all four corners inside implies
        // the entire cell is inside.
        if c00 && c10 && c01 && c11 {
            return 1.0;
        }
        // Wholly outside the bounding box implies zero coverage.
        let [l, t, r, b] = shape.rect;
        if cx + half <= l || cx - half >= r || cy + half <= t || cy - half >= b {
            return 0.0;
        }
        // Fast rejection for cells wholly outside a corner ellipse: the
        // closest point of the cell to the ellipse centre is outside.
        if !c00 && !c10 && !c01 && !c11 {
            let corners = [
                (l, t, shape.radii[0], true, true),
                (r, t, shape.radii[1], false, true),
                (r, b, shape.radii[2], false, false),
                (l, b, shape.radii[3], true, false),
            ];
            for (ex, ey, rad, left, top) in corners {
                let rx = rad[0];
                let ry = rad[1];
                if rx <= 0.0 || ry <= 0.0 {
                    continue;
                }
                let ecx = if left { ex + rx } else { ex - rx };
                let ecy = if top { ey + ry } else { ey - ry };
                // Closest corner of the cell to `(ecx, ecy)` in the corner quadrant:
                let qx = if left { cx + half } else { cx - half };
                let qy = if top { cy + half } else { cy - half };
                let in_x = if left { qx <= ecx } else { qx >= ecx };
                let in_y = if top { qy <= ecy } else { qy >= ecy };
                if in_x && in_y {
                    let dx = (qx - ecx) / rx;
                    let dy = (qy - ecy) / ry;
                    if dx * dx + dy * dy >= 1.0 {
                        return 0.0;
                    }
                }
            }
        }
        let step = (2.0 * half) / micro as f64;
        let x0 = cx - half;
        let y0 = cy - half;
        let mut inside = 0usize;
        for sy in 0..micro {
            let y = y0 + (sy as f64 + 0.5) * step;
            for sx in 0..micro {
                let x = x0 + (sx as f64 + 0.5) * step;
                if point_in_rounded_rect_f64(shape, x, y) {
                    inside += 1;
                }
            }
        }
        inside as f64 / (micro * micro) as f64
    }

    /// Supersampled `f64` area coverage of `shape` over the 1×1 pixel square
    /// centred at `(px, py)`.
    fn reference_coverage_f64(shape: &RefRoundedRect, px: f64, py: f64, sub: usize) -> f64 {
        reference_cell_coverage_f64(shape, px, py, 0.5, sub)
    }

    /// Brute-force supersampled `f64` 2D Gaussian convolution of `shape` over
    /// a grid of pixels `[x0..x0+w) × [y0..y0+h)` (pixel centres at
    /// `i + 0.5, j + 0.5`).
    ///
    /// Rasterises `shape` on an `M × M` sub-pixel grid (padded by `ceil(5σ)`
    /// pixels so Gaussian truncation is below `1e-6`), performs an exact
    /// separable 2D `f64` Gaussian convolution on the sub-pixel grid, and
    /// averages the `M × M` sub-pixels inside each pixel square.
    fn reference_shadow_grid_f64(
        shape: &RefRoundedRect,
        x0: i32,
        y0: i32,
        w: usize,
        h: usize,
        sigma: f64,
        sub: usize,
    ) -> Vec<f64> {
        if sigma <= 1e-4 {
            let mut out = vec![0.0; w * h];
            let cov_sub = sub.max(64);
            for j in 0..h {
                for i in 0..w {
                    out[j * w + i] = reference_coverage_f64(
                        shape,
                        f64::from(x0) + i as f64 + 0.5,
                        f64::from(y0) + j as f64 + 0.5,
                        cov_sub,
                    );
                }
            }
            return out;
        }

        let inv_sub = 1.0 / sub as f64;
        let sigma_sub = sigma * sub as f64;
        let radius_sub = (5.0 * sigma_sub).ceil() as usize;

        // 1D normalised f64 Gaussian kernel in sub-pixel units.
        let klen = 2 * radius_sub + 1;
        let mut kernel = vec![0.0_f64; klen];
        let mut ksum = 0.0_f64;
        for (idx, slot) in kernel.iter_mut().enumerate() {
            let d = idx as f64 - radius_sub as f64;
            let v = (-0.5 * (d / sigma_sub).powi(2)).exp();
            *slot = v;
            ksum += v;
        }
        for slot in &mut kernel {
            *slot /= ksum;
        }

        let sw = w * sub;
        let sh = h * sub;
        let pw = sw + 2 * radius_sub;
        let ph = sh + 2 * radius_sub;

        // 1. Sample cell-antialiased mask in f64 so curved and fractional edges
        //    have negligible quantisation bias at every `sigma`.
        let half_cell = 0.5 * inv_sub;
        let micro = 16;
        let mut mask = vec![0.0_f64; pw * ph];
        for py in 0..ph {
            let cy = f64::from(y0) + (py as f64 - radius_sub as f64 + 0.5) * inv_sub;
            let row_off = py * pw;
            for px in 0..pw {
                let cx = f64::from(x0) + (px as f64 - radius_sub as f64 + 0.5) * inv_sub;
                mask[row_off + px] = reference_cell_coverage_f64(shape, cx, cy, half_cell, micro);
            }
        }

        // 2. Horizontal 1D convolution (output width `sw`, height `ph`).
        let mut horiz = vec![0.0_f64; sw * ph];
        for py in 0..ph {
            let in_row = &mask[py * pw..(py + 1) * pw];
            let out_row = &mut horiz[py * sw..(py + 1) * sw];
            for (sx, dst) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (k, &kw) in kernel.iter().enumerate() {
                    acc += in_row[sx + k] * kw;
                }
                *dst = acc;
            }
        }

        // 3. Vertical 1D convolution + pixel box average over `sub × sub`.
        let inv_area = 1.0 / (sub * sub) as f64;
        let mut out = vec![0.0_f64; w * h];
        for j in 0..h {
            for i in 0..w {
                let mut sum = 0.0_f64;
                for sy in 0..sub {
                    let y_idx = j * sub + sy;
                    for sx in 0..sub {
                        let x_idx = i * sub + sx;
                        let mut acc = 0.0_f64;
                        for (k, &kw) in kernel.iter().enumerate() {
                            acc += horiz[(y_idx + k) * sw + x_idx] * kw;
                        }
                        sum += acc;
                    }
                }
                out[j * w + i] = sum * inv_area;
            }
        }
        out
    }

    /// Reference `box_shadow_alpha` grid in `f64`.
    #[allow(clippy::too_many_arguments)]
    fn reference_box_shadow_alpha_grid_f64(
        border_box: &RefRoundedRect,
        shadow_shape: Option<&RefRoundedRect>,
        x0: i32,
        y0: i32,
        w: usize,
        h: usize,
        sigma: f64,
        inset: bool,
        sub: usize,
    ) -> Vec<f64> {
        let shadow_grid =
            shadow_shape.map(|s| reference_shadow_grid_f64(s, x0, y0, w, h, sigma, sub));
        let mut out = vec![0.0_f64; w * h];
        for j in 0..h {
            for i in 0..w {
                let px = f64::from(x0) + i as f64 + 0.5;
                let py = f64::from(y0) + j as f64 + 0.5;
                let box_cov = reference_coverage_f64(border_box, px, py, sub.max(64));
                let idx = j * w + i;
                out[idx] = if inset {
                    let inner = match &shadow_grid {
                        Some(grid) => (1.0 - grid[idx]).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    (inner * box_cov).clamp(0.0, 1.0)
                } else {
                    match &shadow_grid {
                        Some(grid) => (grid[idx] * (1.0 - box_cov)).clamp(0.0, 1.0),
                        None => 0.0,
                    }
                };
            }
        }
        out
    }

    #[test]
    fn erf_approx_accuracy_and_symmetry() {
        assert_eq!(erf_approx(0.0), 0.0);
        assert_eq!(erf_approx(6.0), 1.0);
        assert_eq!(erf_approx(-6.0), -1.0);
        assert_eq!(erf_approx(100.0), 1.0);
        assert_eq!(erf_approx(-100.0), -1.0);
        assert_eq!(erf_approx(f32::NAN), 0.0);

        // Known reference values.
        let cases = [
            (0.5_f32, 0.520_499_9_f32),
            (1.0, 0.842_700_8),
            (1.5, 0.966_105_16),
            (2.0, 0.995_322_3),
            (3.0, 0.999_977_9),
        ];
        for (x, expected) in cases {
            let got = erf_approx(x);
            assert!(
                (got - expected).abs() < 2e-6,
                "erf({x}) = {got}, want {expected}"
            );
            assert_eq!(erf_approx(-x), -got, "exact odd symmetry at {x}");
        }
    }

    #[test]
    fn spread_shape_collapse_and_growth() {
        let box_rect = RoundedRect {
            rect: [10.0, 20.0, 110.0, 120.0],
            radii: [[12.0; 2]; 4],
        };

        // Positive outer spread expands and offsets.
        let grown = spread_shape(&box_rect, [5.0, -3.0], 10.0, false).expect("non-collapsed");
        assert_eq!(grown.rect, [5.0, 7.0, 125.0, 127.0]);
        assert_eq!(grown.radii, [[22.0; 2]; 4]);

        // Negative outer spread >= half-size collapses to None.
        assert!(spread_shape(&box_rect, [0.0, 0.0], -50.0, false).is_none());
        assert!(spread_shape(&box_rect, [0.0, 0.0], -60.0, false).is_none());

        // Positive inset spread >= half-size collapses cutout to None.
        assert!(spread_shape(&box_rect, [0.0, 0.0], 50.0, true).is_none());
        assert!(spread_shape(&box_rect, [0.0, 0.0], 60.0, true).is_none());
    }

    #[test]
    fn spread_shape_huge_expanding_spread_does_not_invert() {
        let border_box = RoundedRect {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[10.0; 2]; 4],
        };

        // Huge outer expanding spread must NOT overflow `nr - nl` to `None`
        // (which callers interpret as collapsed-to-empty `0.0` alpha).
        for spread in [2e38_f32, f32::MAX] {
            let outer = spread_shape(&border_box, [0.0, 0.0], spread, false)
                .expect("huge outer expanding spread must not collapse to None");
            assert!(outer.rect.iter().all(|v| v.is_finite()), "{:?}", outer.rect);
            assert!(
                outer.radii.iter().flatten().all(|v| v.is_finite()),
                "{:?}",
                outer.radii
            );
            let nw = outer.rect[2] - outer.rect[0];
            let nh = outer.rect[3] - outer.rect[1];
            assert!(nw.is_finite() && nw > 0.0 && nh.is_finite() && nh > 0.0);

            // Outside the border box, alpha must be 1.0 (not 0.0).
            assert_eq!(
                box_shadow_alpha(&border_box, Some(&outer), [-10.0, 50.0], 8.0, false),
                1.0
            );
            assert_eq!(
                box_shadow_alpha(&border_box, Some(&outer), [-10.0, 50.0], 0.0, false),
                1.0
            );
            // Inside the border box, outer shadow is knocked out to 0.0.
            assert_eq!(
                box_shadow_alpha(&border_box, Some(&outer), [50.0, 50.0], 8.0, false),
                0.0
            );
        }

        // Huge negative inset spread expands the inner cutout far past the
        // border box -> inset shadow alpha must be 0.0 (not solid 1.0!).
        for spread in [-2e38_f32, -f32::MAX] {
            let cutout = spread_shape(&border_box, [0.0, 0.0], spread, true)
                .expect("huge expanding inset cutout must not collapse to None");
            assert!(
                cutout.rect.iter().all(|v| v.is_finite()),
                "{:?}",
                cutout.rect
            );
            assert_eq!(
                box_shadow_alpha(&border_box, Some(&cutout), [50.0, 50.0], 8.0, true),
                0.0
            );
            assert_eq!(
                box_shadow_alpha(&border_box, Some(&cutout), [50.0, 50.0], 0.0, true),
                0.0
            );
        }

        // Huge shrinking spreads must still collapse genuinely to None.
        assert!(spread_shape(&border_box, [0.0, 0.0], -2e38, false).is_none());
        assert!(spread_shape(&border_box, [0.0, 0.0], 2e38, true).is_none());
    }

    #[test]
    fn spread_shape_wide_finite_box_does_not_overflow_to_none() {
        // Finite coordinates whose `f32` span (`4e38`) overflows `f32::MAX`
        // (`~3.4e38`) must not falsely collapse to `None`.
        let wide_square = RoundedRect {
            rect: [-2e38, -2e38, 2e38, 2e38],
            radii: [[0.0; 2]; 4],
        };
        for inset in [false, true] {
            let shape = spread_shape(&wide_square, [0.0, 0.0], 0.0, inset)
                .expect("valid wide finite box must not collapse to None");
            assert!(shape.rect.iter().all(|v| v.is_finite()), "{:?}", shape.rect);
            assert!(
                shape.radii.iter().flatten().all(|v| v.is_finite()),
                "{:?}",
                shape.radii
            );
            let nw = shape.rect[2] - shape.rect[0];
            let nh = shape.rect[3] - shape.rect[1];
            assert!(nw.is_finite() && nw > 0.0 && nh.is_finite() && nh > 0.0);
        }

        // Inset shadow at the centre of the wide box must be 0.0 (cutout covers
        // the interior), not inverted to 1.0 by a spurious `None`.
        let wide_cutout = spread_shape(&wide_square, [0.0, 0.0], 0.0, true);
        assert_eq!(
            box_shadow_alpha(&wide_square, wide_cutout.as_ref(), [0.0, 0.0], 8.0, true),
            0.0
        );
        assert_eq!(
            box_shadow_alpha(&wide_square, wide_cutout.as_ref(), [0.0, 0.0], 0.0, true),
            0.0
        );

        // Wide horizontal strip (`r - l = 4e38`, finite vertical edges `[0, 100]`)
        // with outer spread = 20 must paint solid 1.0 just below the bottom edge
        // rather than inverting to 0.0.
        let wide_strip = RoundedRect {
            rect: [-2e38, 0.0, 2e38, 100.0],
            radii: [[0.0; 2]; 4],
        };
        let outer = spread_shape(&wide_strip, [0.0, 0.0], 20.0, false)
            .expect("wide strip outer spread must not collapse to None");
        assert_eq!(
            box_shadow_alpha(&wide_strip, Some(&outer), [0.0, 110.0], 0.0, false),
            1.0
        );
        assert!(
            box_shadow_alpha(&wide_strip, Some(&outer), [0.0, 110.0], 4.0, false) > 0.9,
            "outer blurred shadow should remain visible below wide strip"
        );

        // Wide finite box with large or infinite corner radii must also produce
        // finite, normalised radii without `NaN` or `inf`.
        for radii in [
            [[10.0; 2]; 4],
            [[1e38; 2]; 4],
            [[f32::INFINITY; 2]; 4],
            [[f32::MAX; 2]; 4],
        ] {
            let wide_rounded = RoundedRect {
                rect: [-2e38, -2e38, 2e38, 2e38],
                radii,
            };
            let shape = spread_shape(&wide_rounded, [0.0, 0.0], 0.0, false)
                .expect("wide rounded box must not collapse to None");
            assert!(
                shape
                    .radii
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && *v >= 0.0),
                "{:?}",
                shape.radii
            );
            let nw = shape.rect[2] - shape.rect[0];
            let nh = shape.rect[3] - shape.rect[1];
            assert!(shape.radii[0][0] + shape.radii[1][0] <= nw * (1.0 + 1e-6));
            assert!(shape.radii[3][0] + shape.radii[2][0] <= nw * (1.0 + 1e-6));
            assert!(shape.radii[0][1] + shape.radii[3][1] <= nh * (1.0 + 1e-6));
            assert!(shape.radii[1][1] + shape.radii[2][1] <= nh * (1.0 + 1e-6));
        }
    }

    #[test]
    fn spread_shape_f64_extreme_combinations_without_premature_clamping() {
        let unit_box = RoundedRect {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[10.0; 2]; 4],
        };

        // 1. Outer: offset = 1e35, spread = 2e35 -> true left edge is -1e35,
        //    right edge is 3e35 (clamped to +1e35). Premature clamping of
        //    spread to 1e35 would misplace the left edge at 0.0.
        let outer = spread_shape_f64(
            [0.0, 0.0, 100.0, 100.0],
            [[10.0; 2]; 4],
            [1e35, 0.0],
            2e35,
            false,
        )
        .expect("outer offset=1e35 spread=2e35 must not collapse");
        assert_eq!(outer.rect, [-1e35, -1e35, 1e35, 1e35]);
        assert_eq!(
            box_shadow_alpha(&unit_box, Some(&outer), [-10.0, 50.0], 8.0, false),
            1.0
        );
        assert_eq!(
            box_shadow_alpha(&unit_box, Some(&outer), [50.0, 50.0], 8.0, false),
            0.0
        );

        // 2. Inset: offset = 2e35, spread = -1.5e35 -> d = +1.5e35, so true
        //    cutout left edge is +0.5e35 (far right of [0, 100]). Premature
        //    clamping of offset/spread to ±1e35 would place the cutout at 0.0
        //    and wrongly clear the inset shadow inside [0, 100].
        let shifted_cutout = spread_shape_f64(
            [0.0, 0.0, 100.0, 100.0],
            [[10.0; 2]; 4],
            [2e35, 0.0],
            -1.5e35,
            true,
        )
        .expect("inset offset=2e35 spread=-1.5e35 cutout remains non-empty");
        assert_eq!(shifted_cutout.rect, [0.5e35, -1e35, 1e35, 1e35]);
        assert_eq!(
            box_shadow_alpha(&unit_box, Some(&shifted_cutout), [50.0, 50.0], 8.0, true),
            1.0
        );
        assert_eq!(
            box_shadow_alpha(&unit_box, Some(&shifted_cutout), [50.0, 50.0], 0.0, true),
            1.0
        );

        // 3. Inset: border_rect = [-2e35, -2e35, 2e35, 2e35], spread = 1.5e35 ->
        //    true cutout is [-0.5e35, -0.5e35, 0.5e35, 0.5e35] (uncollapsed!).
        //    Premature clamping of border_rect and spread to ±1e35 would collapse
        //    the cutout to 0 and wrongly fill the box with solid 1.0.
        let wide_border = RoundedRect {
            rect: [-2e35, -2e35, 2e35, 2e35],
            radii: [[0.0; 2]; 4],
        };
        let wide_cutout = spread_shape_f64(
            [-2e35, -2e35, 2e35, 2e35],
            [[0.0; 2]; 4],
            [0.0, 0.0],
            1.5e35,
            true,
        )
        .expect("inset spread=1.5e35 on [-2e35..2e35] must not collapse");
        assert_eq!(wide_cutout.rect, [-0.5e35, -0.5e35, 0.5e35, 0.5e35]);
        assert_eq!(
            box_shadow_alpha(&wide_border, Some(&wide_cutout), [0.0, 0.0], 8.0, true),
            0.0
        );
        assert_eq!(
            box_shadow_alpha(&wide_border, Some(&wide_cutout), [0.0, 0.0], 0.0, true),
            0.0
        );

        // Same case with giant circular radii (`2e35` -> shrinks linearly by
        // `1.5e35` to `0.5e35`, fitting the `1e35` cutout cleanly).
        let wide_circle_cutout = spread_shape_f64(
            [-2e35, -2e35, 2e35, 2e35],
            [[2e35; 2]; 4],
            [0.0, 0.0],
            1.5e35,
            true,
        )
        .expect("wide circular inset cutout must not collapse");
        assert_eq!(wide_circle_cutout.rect, [-0.5e35, -0.5e35, 0.5e35, 0.5e35]);
        assert_eq!(wide_circle_cutout.radii, [[0.5e35; 2]; 4]);
    }

    #[test]
    fn spread_shape_f64_cancellation_and_invalid_inputs() {
        // Opposing huge offset and spread preserve small edge coordinates
        // exactly without catastrophic cancellation.
        let cancelled = spread_shape_f64(
            [50.0, 20.0, 150.0, 120.0],
            [[0.0; 2]; 4],
            [1e20, 0.0],
            1e20,
            false,
        )
        .expect("opposing offset and spread must not lose border left edge");
        assert_eq!(cancelled.rect[0], 50.0);

        // Invalid / non-finite / collapsed inputs return None cleanly.
        assert!(
            spread_shape_f64(
                [f64::NAN, 0.0, 100.0, 100.0],
                [[0.0; 2]; 4],
                [0.0, 0.0],
                0.0,
                false
            )
            .is_none()
        );
        assert!(
            spread_shape_f64(
                [-f64::INFINITY, 0.0, 100.0, 100.0],
                [[0.0; 2]; 4],
                [0.0, 0.0],
                0.0,
                false
            )
            .is_none()
        );
        assert!(
            spread_shape_f64(
                [-2e35, -2e35, 2e35, 2e35],
                [[0.0; 2]; 4],
                [0.0, 0.0],
                2e35,
                true
            )
            .is_none()
        );
    }

    #[test]
    fn rounded_rect_shadow_infinite_sigma_is_zero() {
        let sharp = RoundedRect {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[0.0; 2]; 4],
        };
        let rounded = RoundedRect {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[16.0; 2]; 4],
        };

        // Positive infinite blur diffuses a finite box to zero density everywhere.
        assert_eq!(
            rounded_rect_shadow(&sharp, [50.0, 50.0], f32::INFINITY),
            0.0
        );
        assert_eq!(
            rounded_rect_shadow(&rounded, [50.0, 50.0], f32::INFINITY),
            0.0
        );
        assert_eq!(
            rounded_rect_shadow(&rounded, [0.5, 0.5], f32::INFINITY),
            0.0
        );

        // NaN and non-positive sigma (including -inf) remain sharp coverage.
        assert_eq!(rounded_rect_shadow(&sharp, [50.0, 50.0], f32::NAN), 1.0);
        assert_eq!(rounded_rect_shadow(&sharp, [50.0, 50.0], -1.0), 1.0);
        assert_eq!(
            rounded_rect_shadow(&sharp, [50.0, 50.0], f32::NEG_INFINITY),
            1.0
        );
    }

    #[test]
    fn exact_symmetry_across_x_y_and_diagonal() {
        let shapes = [
            // Sharp square centred at origin so reflections have identical magnitude.
            RoundedRect {
                rect: [-40.0, -40.0, 40.0, 40.0],
                radii: [[0.0; 2]; 4],
            },
            // Uniform rounded square
            RoundedRect {
                rect: [-40.0, -40.0, 40.0, 40.0],
                radii: [[18.0, 18.0]; 4],
            },
            // Circle
            RoundedRect {
                rect: [-40.0, -40.0, 40.0, 40.0],
                radii: [[40.0, 40.0]; 4],
            },
        ];

        for shape in &shapes {
            for &sigma in &[0.0_f32, 0.25, 0.5, 1.0, 2.5, 6.0, 16.0] {
                for &x in &[-46.5_f32, -39.5, -35.5, -27.5, -14.5, -0.5] {
                    for &y in &[-46.5_f32, -39.5, -35.5, -27.5, -14.5, -0.5] {
                        let v0 = rounded_rect_shadow(shape, [x, y], sigma);
                        let vx = rounded_rect_shadow(shape, [-x, y], sigma);
                        let vy = rounded_rect_shadow(shape, [x, -y], sigma);
                        let vxy = rounded_rect_shadow(shape, [-x, -y], sigma);
                        let vd = rounded_rect_shadow(shape, [y, x], sigma);

                        assert!(
                            (v0 - vx).abs() < 1e-6,
                            "X symmetry broken at ({x},{y}) sigma={sigma}: {v0} vs {vx}"
                        );
                        assert!(
                            (v0 - vy).abs() < 1e-6,
                            "Y symmetry broken at ({x},{y}) sigma={sigma}: {v0} vs {vy}"
                        );
                        assert!(
                            (v0 - vxy).abs() < 1e-6,
                            "XY symmetry broken at ({x},{y}) sigma={sigma}: {v0} vs {vxy}"
                        );
                        // Diagonal symmetry: quadrature runs along Y, analytical erf along X,
                        // so on curved shapes diagonal error reflects the quadrature accuracy
                        // (still well below 1e-3, and exact on sharp rects).
                        let diag_tol = if shape.radii[0][0] == 0.0 || sigma <= 1e-4 {
                            1e-6
                        } else {
                            1e-3
                        };
                        assert!(
                            (v0 - vd).abs() < diag_tol,
                            "diagonal symmetry broken at ({x},{y}) sigma={sigma}: {v0} vs {vd}"
                        );

                        // Also check box_shadow_alpha symmetry (outer & inset).
                        for inset in [false, true] {
                            let a0 = box_shadow_alpha(shape, Some(shape), [x, y], sigma, inset);
                            let ax = box_shadow_alpha(shape, Some(shape), [-x, y], sigma, inset);
                            let ay = box_shadow_alpha(shape, Some(shape), [x, -y], sigma, inset);
                            assert!(
                                (a0 - ax).abs() < 1e-6 && (a0 - ay).abs() < 1e-6,
                                "box_shadow_alpha symmetry broken at ({x},{y}) sigma={sigma} inset={inset}: {a0}, {ax}, {ay}"
                            );
                        }
                    }
                }
            }
        }
    }

    struct AlphaCase {
        name: &'static str,
        border_box: RoundedRect,
        offset: [f32; 2],
        spread: f32,
        inset: bool,
        /// Test window `(x0, y0, w, h)` covering edges, corners, interior, and tails.
        window: (i32, i32, usize, usize),
    }

    fn sub_for_sigma(sigma: f32) -> usize {
        // Choose `sub` so `sigma * sub >= 2.0` and sharp 90° corners have
        // negligible discrete-grid error (< 0.1 levels).
        if sigma <= 0.5 {
            8
        } else if sigma <= 2.5 {
            4
        } else if sigma <= 6.0 {
            2
        } else {
            1
        }
    }

    fn check_alpha_case(case: &AlphaCase, sigmas: &[f32]) -> f64 {
        // Product spread geometry fed ONLY into product `box_shadow_alpha`.
        let shadow_shape = spread_shape(&case.border_box, case.offset, case.spread, case.inset);
        // Independent W3C CSS Backgrounds 3 §5.5 & §7.1.1 spread geometry fed
        // into the `f64` reference convolution oracle so bugs in `spread_shape`
        // or `spread_radii_f64` surface as genuine mismatches.
        let ref_border = ref_from_rounded_rect(&case.border_box);
        let ref_shadow_shape = ref_spread_shape_f64(
            &ref_border,
            case.offset.map(f64::from),
            f64::from(case.spread),
            case.inset,
        );
        let (x0, y0, w, h) = case.window;
        let mut max_levels = 0.0_f64;

        for &sigma in sigmas {
            let ref_grid = reference_box_shadow_alpha_grid_f64(
                &ref_border,
                ref_shadow_shape.as_ref(),
                x0,
                y0,
                w,
                h,
                f64::from(sigma),
                case.inset,
                sub_for_sigma(sigma),
            );
            let mut case_max_levels = 0.0_f64;
            let mut worst_p = [0.0_f32; 2];
            let mut worst_pair = (0.0_f32, 0.0_f64);

            for j in 0..h {
                for i in 0..w {
                    let p = [x0 as f32 + i as f32 + 0.5, y0 as f32 + j as f32 + 0.5];
                    let got = box_shadow_alpha(
                        &case.border_box,
                        shadow_shape.as_ref(),
                        p,
                        sigma,
                        case.inset,
                    );
                    let want = ref_grid[j * w + i];
                    let err_levels = (f64::from(got) - want).abs() * 255.0;
                    if err_levels > case_max_levels {
                        case_max_levels = err_levels;
                        worst_p = p;
                        worst_pair = (got, want);
                    }
                }
            }

            max_levels = max_levels.max(case_max_levels);
            assert!(
                case_max_levels <= 1.0,
                "case `{}` at sigma={sigma}: max error {case_max_levels:.3} levels (> 1.0) at p={worst_p:?} (got={:.5}, ref={:.5})",
                case.name,
                worst_pair.0,
                worst_pair.1
            );
        }
        max_levels
    }

    fn check_direct_shape(
        name: &str,
        shape: &RoundedRect,
        window: (i32, i32, usize, usize),
        sigmas: &[f32],
    ) -> f64 {
        let ref_shape = ref_from_rounded_rect(shape);
        let (x0, y0, w, h) = window;
        let mut max_levels = 0.0_f64;
        for &sigma in sigmas {
            let ref_grid = reference_shadow_grid_f64(
                &ref_shape,
                x0,
                y0,
                w,
                h,
                f64::from(sigma),
                sub_for_sigma(sigma),
            );
            let mut case_max_levels = 0.0_f64;
            let mut worst_p = [0.0_f32; 2];
            let mut worst_pair = (0.0_f32, 0.0_f64);
            for j in 0..h {
                for i in 0..w {
                    let p = [x0 as f32 + i as f32 + 0.5, y0 as f32 + j as f32 + 0.5];
                    let got = rounded_rect_shadow(shape, p, sigma);
                    let want = ref_grid[j * w + i];
                    let err_levels = (f64::from(got) - want).abs() * 255.0;
                    if err_levels > case_max_levels {
                        case_max_levels = err_levels;
                        worst_p = p;
                        worst_pair = (got, want);
                    }
                }
            }
            max_levels = max_levels.max(case_max_levels);
            assert!(
                case_max_levels <= 1.0,
                "case `{name}` at sigma={sigma}: max error {case_max_levels:.3} levels (> 1.0) at p={worst_p:?} (got={:.5}, ref={:.5})",
                worst_pair.0,
                worst_pair.1
            );
        }
        max_levels
    }

    const ALPHA_CASES: [AlphaCase; 10] = [
        // 1. Sharp rectangle (fractional edges too, to prove sigma -> 0+ continuity!)
        AlphaCase {
            name: "sharp_rect_outer",
            border_box: RoundedRect {
                rect: [20.25, 20.5, 60.75, 50.25],
                radii: [[0.0; 2]; 4],
            },
            offset: [3.0, 4.0],
            spread: 0.0,
            inset: false,
            window: (12, 12, 58, 50),
        },
        // 2. Uniform rounded corners (outer)
        AlphaCase {
            name: "uniform_rounded_outer",
            border_box: RoundedRect {
                rect: [20.0, 20.0, 68.0, 56.0],
                radii: [[12.0, 12.0]; 4],
            },
            offset: [2.0, 3.0],
            spread: 0.0,
            inset: false,
            window: (12, 12, 64, 54),
        },
        // 3. Pill / circle (outer)
        AlphaCase {
            name: "circle_outer",
            border_box: RoundedRect {
                rect: [20.0, 20.0, 60.0, 60.0],
                radii: [[20.0, 20.0]; 4],
            },
            offset: [0.0, 4.0],
            spread: 0.0,
            inset: false,
            window: (12, 12, 56, 60),
        },
        // 4. Elliptical corners (outer)
        AlphaCase {
            name: "elliptical_outer",
            border_box: RoundedRect {
                rect: [20.0, 20.0, 76.0, 56.0],
                radii: [[22.0, 10.0], [12.0, 18.0], [20.0, 14.0], [8.0, 16.0]],
            },
            offset: [0.0, 0.0],
            spread: 0.0,
            inset: false,
            window: (12, 12, 72, 52),
        },
        // 5. Asymmetric opposite large corners `[60, 0, 60, 0]` on 100×100
        //    where `tl_ry + br_ry = 120 > h = 100` (`y_top > y_bot`)!
        AlphaCase {
            name: "asymmetric_overlapping_opposite_corners",
            border_box: RoundedRect {
                rect: [0.0, 0.0, 100.0, 100.0],
                radii: [[60.0, 60.0], [0.0, 0.0], [60.0, 60.0], [0.0, 0.0]],
            },
            offset: [0.0, 0.0],
            spread: 0.0,
            inset: false,
            window: (-6, -6, 112, 112),
        },
        // 6. Positive spread (outer, with cubic ratio rule on small radius)
        AlphaCase {
            name: "positive_spread_outer",
            border_box: RoundedRect {
                rect: [24.0, 24.0, 64.0, 56.0],
                radii: [[6.0, 6.0]; 4],
            },
            offset: [0.0, 2.0],
            spread: 10.0,
            inset: false,
            window: (8, 8, 72, 66),
        },
        // 7. Negative spread (outer)
        AlphaCase {
            name: "negative_spread_outer",
            border_box: RoundedRect {
                rect: [20.0, 20.0, 70.0, 60.0],
                radii: [[14.0, 14.0]; 4],
            },
            offset: [0.0, 6.0],
            spread: -8.0,
            inset: false,
            window: (12, 12, 66, 64),
        },
        // 8. Collapsed spread (`spread = -60` on 100×100) — outer -> 0.0
        AlphaCase {
            name: "collapsed_spread_outer",
            border_box: RoundedRect {
                rect: [0.0, 0.0, 100.0, 100.0],
                radii: [[16.0, 16.0]; 4],
            },
            offset: [0.0, 0.0],
            spread: -60.0,
            inset: false,
            window: (-4, -4, 40, 40),
        },
        // 9. Inset shadow on rounded box
        AlphaCase {
            name: "inset_rounded",
            border_box: RoundedRect {
                rect: [20.0, 20.0, 72.0, 60.0],
                radii: [[14.0, 14.0]; 4],
            },
            offset: [3.0, 4.0],
            spread: 4.0,
            inset: true,
            window: (16, 16, 60, 52),
        },
        // 10. Inset shadow with collapsed cutout (`spread = 60` on 100×100) -> solid 1.0 inside
        AlphaCase {
            name: "inset_collapsed_cutout",
            border_box: RoundedRect {
                rect: [0.0, 0.0, 100.0, 100.0],
                radii: [[16.0, 16.0]; 4],
            },
            offset: [0.0, 0.0],
            spread: 60.0,
            inset: true,
            window: (-4, -4, 40, 40),
        },
    ];

    #[test]
    fn closed_form_matches_supersampled_f64_convolution_within_one_level() {
        let sigmas = [0.0_f32, 0.25, 0.5, 1.0, 2.5, 6.0, 16.0];
        let mut global_max_levels = 0.0_f64;

        for case in &ALPHA_CASES {
            global_max_levels = global_max_levels.max(check_alpha_case(case, &sigmas));
        }

        // Also test `rounded_rect_shadow` directly (without knockout) on the
        // circle and asymmetric `[60, 0, 60, 0]` shape across all sigmas.
        let direct_shapes = [
            (
                "direct_circle",
                RoundedRect {
                    rect: [10.0, 10.0, 60.0, 60.0],
                    radii: [[25.0, 25.0]; 4],
                },
                (2, 2, 66, 66),
            ),
            (
                "direct_asymmetric_60_0_60_0",
                RoundedRect {
                    rect: [0.0, 0.0, 100.0, 100.0],
                    radii: [[60.0, 60.0], [0.0, 0.0], [60.0, 60.0], [0.0, 0.0]],
                },
                (-4, -4, 108, 108),
            ),
        ];

        for (name, shape, window) in &direct_shapes {
            global_max_levels =
                global_max_levels.max(check_direct_shape(name, shape, *window, &sigmas));
        }

        eprintln!(
            "max f64 convolution error across all shadow cases: {global_max_levels:.4} / 255 levels"
        );
    }

    #[test]
    fn erf_approx_dense_accuracy_and_huge_saturation() {
        // Huge arguments must saturate cleanly to ±1.0 with zero NaN / inf.
        for x in [6.0_f32, 10.0, 100.0, 1e6, 1e30, f32::MAX, f32::INFINITY] {
            let pos = erf_approx(x);
            let neg = erf_approx(-x);
            assert!(pos.is_finite() && pos == 1.0, "erf({x}) = {pos}");
            assert!(neg.is_finite() && neg == -1.0, "erf(-{x}) = {neg}");
        }
        assert_eq!(erf_approx(0.0), 0.0);
        assert_eq!(erf_approx(-0.0), 0.0);
        assert_eq!(erf_approx(f32::NAN), 0.0);

        // Dense sweep against high-precision f64 Simpson integral of 2/√π exp(-t²).
        let erf_f64 = |x: f64| -> f64 {
            let n = 400_usize;
            let h = x / n as f64;
            let mut sum = 1.0 + (-x * x).exp();
            for i in 1..n {
                let t = i as f64 * h;
                let w = if i % 2 == 0 { 2.0 } else { 4.0 };
                sum += w * (-t * t).exp();
            }
            (2.0 / std::f64::consts::PI.sqrt()) * sum * (h / 3.0)
        };

        let mut worst = 0.0_f64;
        for step in 0..=600 {
            let x = step as f32 * 0.01;
            let got = erf_approx(x);
            let want = erf_f64(f64::from(x));
            let err = (f64::from(got) - want).abs();
            worst = worst.max(err);
            assert!(
                err < 2e-6,
                "erf_approx({x}) = {got}, ref = {want}, err = {err:e}"
            );
            assert_eq!(erf_approx(-x), -got, "odd symmetry at {x}");
        }
        eprintln!("max erf_approx error over [0, 6]: {worst:.3e}");
    }

    #[test]
    fn horizontal_collapse_seam_is_continuous_and_monotonic() {
        let cases = [
            (
                "uniform_r24_sigma8",
                RoundedRect {
                    rect: [0.0, 0.0, 400.0, 300.0],
                    radii: [[24.0, 24.0]; 4],
                },
                8.0_f32,
            ),
            (
                "uniform_r48_sigma16",
                RoundedRect {
                    rect: [0.0, 0.0, 500.0, 400.0],
                    radii: [[48.0, 48.0]; 4],
                },
                16.0_f32,
            ),
            (
                "elliptical_sigma32",
                RoundedRect {
                    rect: [0.0, 0.0, 600.0, 400.0],
                    radii: [[36.0, 14.0], [18.0, 32.0], [28.0, 20.0], [12.0, 24.0]],
                },
                32.0_f32,
            ),
            (
                "small_sigma2",
                RoundedRect {
                    rect: [0.0, 0.0, 200.0, 150.0],
                    radii: [[20.0, 20.0]; 4],
                },
                2.0_f32,
            ),
        ];

        for (name, shape, sigma) in cases {
            let reach = 0.5 + BLUR_OUTSET_SIGMAS * sigma;
            let [l, t, r, b] = shape.rect;
            let seams_x = [
                l + shape.radii[0][0] + reach,
                l + shape.radii[3][0] + reach,
                r - shape.radii[1][0] - reach,
                r - shape.radii[2][0] - reach,
            ];
            for &sx in &seams_x {
                for &py in &[t - 4.0, t + 0.5, t + 10.5, 0.5 * (t + b), b - 10.5, b - 0.5] {
                    let left_v = rounded_rect_shadow(&shape, [sx - 1e-3, py], sigma);
                    let mid_v = rounded_rect_shadow(&shape, [sx, py], sigma);
                    let right_v = rounded_rect_shadow(&shape, [sx + 1e-3, py], sigma);
                    let jump = (left_v - mid_v)
                        .abs()
                        .max((mid_v - right_v).abs())
                        .max((left_v - right_v).abs());
                    let jump_levels = jump * 255.0;
                    assert!(
                        jump_levels < 0.5,
                        "{name} at seam x={sx}, y={py}: jump={jump_levels:.4} levels ({left_v} -> {mid_v} -> {right_v})"
                    );
                }
            }
        }
    }

    #[test]
    fn high_blur_and_varied_radii_match_f64_convolution_within_one_level() {
        let sigmas: &[f32] = &[8.0, 16.0, 32.0];
        let cases = [
            AlphaCase {
                name: "outer_r12_high_blur",
                border_box: RoundedRect {
                    rect: [40.0, 40.0, 160.0, 120.0],
                    radii: [[12.0, 12.0]; 4],
                },
                offset: [0.0, 4.0],
                spread: 0.0,
                inset: false,
                window: (16, 16, 168, 132),
            },
            AlphaCase {
                name: "outer_r24_high_blur",
                border_box: RoundedRect {
                    rect: [40.0, 40.0, 160.0, 120.0],
                    radii: [[24.0, 24.0]; 4],
                },
                offset: [0.0, 4.0],
                spread: 0.0,
                inset: false,
                window: (16, 16, 168, 132),
            },
            AlphaCase {
                name: "outer_r48_high_blur",
                border_box: RoundedRect {
                    rect: [40.0, 40.0, 180.0, 148.0],
                    radii: [[48.0, 48.0]; 4],
                },
                offset: [0.0, 4.0],
                spread: 0.0,
                inset: false,
                window: (16, 16, 188, 160),
            },
            AlphaCase {
                name: "inset_r24_high_blur",
                border_box: RoundedRect {
                    rect: [20.0, 20.0, 140.0, 100.0],
                    radii: [[24.0, 24.0]; 4],
                },
                offset: [0.0, 4.0],
                spread: 0.0,
                inset: true,
                window: (16, 16, 128, 88),
            },
            AlphaCase {
                name: "elliptical_high_blur",
                border_box: RoundedRect {
                    rect: [30.0, 30.0, 150.0, 110.0],
                    radii: [[36.0, 12.0], [12.0, 36.0], [28.0, 16.0], [16.0, 28.0]],
                },
                offset: [2.0, 3.0],
                spread: 0.0,
                inset: false,
                window: (12, 12, 156, 120),
            },
            AlphaCase {
                name: "nonuniform_inset_high_blur",
                border_box: RoundedRect {
                    rect: [20.0, 20.0, 140.0, 110.0],
                    radii: [[8.0, 8.0], [16.0, 16.0], [24.0, 24.0], [32.0, 32.0]],
                },
                offset: [3.0, 2.0],
                spread: 2.0,
                inset: true,
                window: (16, 16, 128, 98),
            },
        ];

        let mut worst = 0.0_f64;
        for ac in &cases {
            let err = check_alpha_case(ac, sigmas);
            eprintln!("  high-blur `{}`: max error = {err:.4} / 255", ac.name);
            worst = worst.max(err);
        }
        eprintln!("max high-blur f64 convolution error: {worst:.4} / 255 levels");
        assert!(worst <= 1.0);
    }

    #[test]
    fn row_plan_matches_scalar_rounded_rect_shadow_within_1e6() {
        let shapes = [
            (
                "square",
                RoundedRect {
                    rect: [20.25, 18.5, 140.75, 96.25],
                    radii: [[0.0; 2]; 4],
                },
            ),
            (
                "uniform_r24",
                RoundedRect {
                    rect: [20.0, 20.0, 180.0, 120.0],
                    radii: [[24.0, 24.0]; 4],
                },
            ),
            (
                "circle",
                RoundedRect {
                    rect: [10.0, 10.0, 90.0, 90.0],
                    radii: [[40.0, 40.0]; 4],
                },
            ),
            (
                "nonuniform",
                RoundedRect {
                    rect: [15.0, 15.0, 155.0, 115.0],
                    radii: [[0.0, 0.0], [16.0, 16.0], [28.0, 28.0], [12.0, 12.0]],
                },
            ),
            (
                "elliptical",
                RoundedRect {
                    rect: [10.0, 10.0, 170.0, 110.0],
                    radii: [[36.0, 12.0], [14.0, 30.0], [24.0, 18.0], [10.0, 22.0]],
                },
            ),
            (
                "overlapping_60_0_60_0",
                RoundedRect {
                    rect: [0.0, 0.0, 100.0, 100.0],
                    radii: [[60.0, 60.0], [0.0, 0.0], [60.0, 60.0], [0.0, 0.0]],
                },
            ),
        ];

        let sigmas = [0.0_f32, 0.25, 1.0, 3.5, 4.0, 8.0, 16.0, 32.0];
        for (name, shape) in shapes {
            for &sigma in &sigmas {
                for y in -10..140 {
                    let py = y as f32 + 0.5;
                    let plan = ShadowRowPlan::new(&shape, py, sigma);
                    let interior = plan.full_interior_x_range();
                    for x in -10..200 {
                        let px = x as f32 + 0.5;
                        let scalar = rounded_rect_shadow(&shape, [px, py], sigma);
                        let planned = plan.eval_x(px);
                        assert!(
                            (scalar - planned).abs() <= 1e-6,
                            "RowPlan mismatch on `{name}` sigma={sigma} at ({px},{py}): scalar={scalar}, plan={planned}"
                        );
                        if let Some((lo, hi)) = interior
                            && px >= lo
                            && px <= hi
                        {
                            assert_eq!(
                                planned, 1.0,
                                "full_interior_x_range violated on `{name}` sigma={sigma} at ({px},{py}): got {planned}"
                            );
                        }
                    }
                }
            }
        }
    }
}
