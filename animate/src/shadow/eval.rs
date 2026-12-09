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

/// Number of vertical quadrature bins per curved corner band.
const CORNER_BAND_SAMPLES: usize = 20;

/// Fast `erf(x)` approximation (Abramowitz & Stegun 7.1.26, max error
/// `1.5e-7`), with exact odd symmetry (`erf(-x) == -erf(x)`, `erf(0) == 0`)
/// and saturation to `±1.0` for `|x| >= 6.0`.
#[must_use]
pub fn erf_approx(x: f32) -> f32 {
    const P: f32 = 0.327_591_1;
    const A1: f32 = 0.254_829_6;
    const A2: f32 = -0.284_496_74;
    const A3: f32 = 1.421_413_7;
    const A4: f32 = -1.453_152;
    const A5: f32 = 1.061_405_4;

    if x.is_nan() || x == 0.0 {
        return 0.0;
    }
    let a = x.abs();
    let y = if a >= 6.0 {
        1.0
    } else {
        let t = 1.0 / (1.0 + P * a);
        let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
        (1.0 - poly * (-a * a).exp()).clamp(0.0, 1.0)
    };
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
        a * erf_approx(a) + FRAC_1_SQRT_PI * (-a * a).exp()
    }
}

/// Signed 1D cumulative Gaussian edge value at offset `a = p - edge`:
///
/// - For `sigma < BOX_FILTER_MAX_SIGMA`: exact pixel-box average
///   `∫_{a - 0.5}^{a + 0.5} ½ erf(u / (σ√2)) du`, which converges smoothly to
///   exact 1D pixel coverage `a.clamp(-0.5, 0.5)` as `σ -> 0+`.
/// - For `sigma >= BOX_FILTER_MAX_SIGMA`: `½ erf(a / (σ√2))`.
///
/// Guaranteed odd-symmetric (`cdf_edge(-a, σ) == -cdf_edge(a, σ)`) and bounded
/// in `[-0.5, 0.5]`.
#[inline]
fn cdf_edge(a: f32, sigma: f32) -> f32 {
    if a == 0.0 {
        return 0.0;
    }
    let s = sigma * SQRT_2;
    let inv_s = 1.0 / s;
    let b = a.abs();
    let mag = if sigma < BOX_FILTER_MAX_SIGMA {
        let u_minus = (b - 0.5) * inv_s;
        if u_minus >= 6.0 {
            0.5
        } else {
            let u_plus = (b + 0.5) * inv_s;
            let f_plus = erf_antiderivative(u_plus);
            let f_minus = erf_antiderivative(u_minus);
            (0.5 * s * (f_plus - f_minus)).clamp(0.0, 0.5)
        }
    } else {
        0.5 * erf_approx(b * inv_s)
    };
    if a < 0.0 { -mag } else { mag }
}

/// Exact 1D (pixel-box-averaged for small `σ`) Gaussian integral over `[lo, hi]`
/// evaluated at `p`.
#[inline]
fn cdf_interval(p: f32, lo: f32, hi: f32, sigma: f32) -> f32 {
    if hi <= lo {
        return 0.0;
    }
    (cdf_edge(p - lo, sigma) - cdf_edge(p - hi, sigma)).clamp(0.0, 1.0)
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

/// Horizontal cross-section `[x_left, x_right]` of `shape` at row `y`
/// (`t <= y <= b`). Handles all four elliptical corners independently so even
/// asymmetric opposite corners whose vertical radii exceed the box height
/// evaluate without overlap.
#[inline]
fn row_x_bounds(shape: &RoundedRect, y: f32) -> (f32, f32) {
    let [l, t, r, b] = shape.rect;
    let [tl, tr, br, bl] = shape.radii;

    let x_l = if tl[0] > 0.0 && tl[1] > 0.0 && y < t + tl[1] {
        l + corner_x_inset(y - t, tl[0], tl[1])
    } else if bl[0] > 0.0 && bl[1] > 0.0 && y > b - bl[1] {
        l + corner_x_inset(b - y, bl[0], bl[1])
    } else {
        l
    };

    let x_r = if tr[0] > 0.0 && tr[1] > 0.0 && y < t + tr[1] {
        r - corner_x_inset(y - t, tr[0], tr[1])
    } else if br[0] > 0.0 && br[1] > 0.0 && y > b - br[1] {
        r - corner_x_inset(b - y, br[0], br[1])
    } else {
        r
    };

    (x_l, x_r)
}

/// Integrates a top-anchored curved band `[a, c]` (`t <= a < c`) using
/// [`CORNER_BAND_SAMPLES`] bins spaced uniformly in `s = √(y - t)` (which
/// removes the `√(y - t)` edge-tangent singularity at `y = t`) with exact
/// telescoping Gaussian bin weights.
fn integrate_top_band(
    shape: &RoundedRect,
    px: f32,
    py: f32,
    sigma: f32,
    t: f32,
    a: f32,
    c: f32,
) -> f32 {
    if c <= a {
        return 0.0;
    }
    let s0 = (a - t).max(0.0).sqrt();
    let s1 = (c - t).max(0.0).sqrt();
    let ds = (s1 - s0) / CORNER_BAND_SAMPLES as f32;
    let mut cdf_prev = cdf_edge(py - a, sigma);
    let mut acc = 0.0_f32;
    for k in 0..CORNER_BAND_SAMPLES {
        let sk = s0 + (k as f32) * ds;
        let sk1 = if k + 1 == CORNER_BAND_SAMPLES {
            s1
        } else {
            s0 + ((k + 1) as f32) * ds
        };
        let v_next = if k + 1 == CORNER_BAND_SAMPLES {
            c
        } else {
            t + sk1 * sk1
        };
        let cdf_next = cdf_edge(py - v_next, sigma);
        let w = cdf_prev - cdf_next;
        if w > 0.0 {
            // `x(y)` is linear in `s = sqrt(y - t)` near `y = t`, so the
            // midpoint in `s` avoids the first-bin RMS bias of `(v_k+v_{k+1})/2`.
            let s_mid = 0.5 * (sk + sk1);
            let y_mid = t + s_mid * s_mid;
            let (x_l, x_r) = row_x_bounds(shape, y_mid);
            if x_r > x_l {
                acc += w * cdf_interval(px, x_l, x_r, sigma);
            }
        }
        cdf_prev = cdf_next;
    }
    acc
}

/// Integrates a bottom-anchored curved band `[a, c]` (`a < c <= b`), iterating
/// from `c` down to `a` in `s = √(b - y)` so its arithmetic is the exact
/// vertical mirror of [`integrate_top_band`].
fn integrate_bottom_band(
    shape: &RoundedRect,
    px: f32,
    py: f32,
    sigma: f32,
    b: f32,
    a: f32,
    c: f32,
) -> f32 {
    if c <= a {
        return 0.0;
    }
    let s0 = (b - c).max(0.0).sqrt();
    let s1 = (b - a).max(0.0).sqrt();
    let ds = (s1 - s0) / CORNER_BAND_SAMPLES as f32;
    // Since `cdf_edge` is odd, `cdf(py - v_lo) - cdf(py - v_hi)` equals
    // `cdf(v_hi - py) - cdf(v_lo - py)`, making this bitwise symmetric with
    // `integrate_top_band` under vertical reflection.
    let mut cdf_prev = cdf_edge(c - py, sigma);
    let mut acc = 0.0_f32;
    for k in 0..CORNER_BAND_SAMPLES {
        let sk = s0 + (k as f32) * ds;
        let sk1 = if k + 1 == CORNER_BAND_SAMPLES {
            s1
        } else {
            s0 + ((k + 1) as f32) * ds
        };
        let v_next = if k + 1 == CORNER_BAND_SAMPLES {
            a
        } else {
            b - sk1 * sk1
        };
        let cdf_next = cdf_edge(v_next - py, sigma);
        let w = cdf_prev - cdf_next;
        if w > 0.0 {
            let s_mid = 0.5 * (sk + sk1);
            let y_mid = b - s_mid * s_mid;
            let (x_l, x_r) = row_x_bounds(shape, y_mid);
            if x_r > x_l {
                acc += w * cdf_interval(px, x_l, x_r, sigma);
            }
        }
        cdf_prev = cdf_next;
    }
    acc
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
///   cleanly at their midpoint so there is never double counting.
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
    let is_rect = shape.radii.iter().all(|rad| rad[0].min(rad[1]) <= 1e-4);
    if is_rect {
        return (cdf_interval(px, l, r, sigma) * cdf_interval(py, t, b, sigma)).clamp(0.0, 1.0);
    }

    let [tl, tr, br, bl] = shape.radii;
    let tl_ry = if tl[0] > 1e-4 && tl[1] > 1e-4 {
        tl[1]
    } else {
        0.0
    };
    let tr_ry = if tr[0] > 1e-4 && tr[1] > 1e-4 {
        tr[1]
    } else {
        0.0
    };
    let br_ry = if br[0] > 1e-4 && br[1] > 1e-4 {
        br[1]
    } else {
        0.0
    };
    let bl_ry = if bl[0] > 1e-4 && bl[1] > 1e-4 {
        bl[1]
    } else {
        0.0
    };

    let y_top = (t + tl_ry.max(tr_ry)).min(b);
    let y_bot = (b - bl_ry.max(br_ry)).max(t);
    let (top_end, bot_start) = if y_top <= y_bot {
        (y_top, y_bot)
    } else {
        let mid = 0.5 * (y_top + y_bot);
        (mid, mid)
    };

    let reach = 0.5 + BLUR_OUTSET_SIGMAS * sigma;
    let win_lo = py - reach;
    let win_hi = py + reach;

    let mut total = 0.0_f32;

    // Middle straight band: exact closed form, zero loops.
    if bot_start > top_end {
        total += cdf_interval(py, top_end, bot_start, sigma) * cdf_interval(px, l, r, sigma);
    }

    // Top curved band.
    let top_a = t.max(win_lo);
    let top_c = top_end.min(win_hi);
    if top_c > top_a {
        total += integrate_top_band(shape, px, py, sigma, t, top_a, top_c);
    }

    // Bottom curved band.
    let bot_a = bot_start.max(win_lo);
    let bot_c = b.min(win_hi);
    if bot_c > bot_a {
        total += integrate_bottom_band(shape, px, py, sigma, b, bot_a, bot_c);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact point-in-`RoundedRect` test in `f64` for the brute-force
    /// supersampled reference.
    fn point_in_rounded_rect_f64(shape: &RoundedRect, x: f64, y: f64) -> bool {
        let [l, t, r, b] = shape.rect.map(f64::from);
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
            let rx = f64::from(rad[0]);
            let ry = f64::from(rad[1]);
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
        shape: &RoundedRect,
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
        let [l, t, r, b] = shape.rect.map(f64::from);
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
                let rx = f64::from(rad[0]);
                let ry = f64::from(rad[1]);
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
    fn reference_coverage_f64(shape: &RoundedRect, px: f64, py: f64, sub: usize) -> f64 {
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
        shape: &RoundedRect,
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
        border_box: &RoundedRect,
        shadow_shape: Option<&RoundedRect>,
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
        let shadow_shape = spread_shape(&case.border_box, case.offset, case.spread, case.inset);
        let (x0, y0, w, h) = case.window;
        let mut max_levels = 0.0_f64;

        for &sigma in sigmas {
            let ref_grid = reference_box_shadow_alpha_grid_f64(
                &case.border_box,
                shadow_shape.as_ref(),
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
        let (x0, y0, w, h) = window;
        let mut max_levels = 0.0_f64;
        for &sigma in sigmas {
            let ref_grid = reference_shadow_grid_f64(
                shape,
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
}
