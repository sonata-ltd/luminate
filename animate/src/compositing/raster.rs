//! Zero-dependency analytic anti-aliased coverage rasteriser for
//! [`ResolvedClipPath`](super::clip_path::ResolvedClipPath).
//!
//! - Rounded rectangles (covering CSS `inset()`, `circle()`, and `ellipse()`)
//!   use [`crate::geometry::coverage`] with fast outer-AABB reject and
//!   inner-cross accept.
//! - Polygons and cubic Bézier paths use an exact analytic trapezoidal
//!   scanline rasteriser with 24-bit fixed-point (`i64`) telescoping
//!   accumulation, guaranteeing bit-identical results across arbitrary tile
//!   subdivisions.

use crate::geometry::{RoundedRect, coverage, normalise_radii_f64};

use super::clip_path::{FillRule, ResolvedRoundedRect, ResolvedSubpath};

/// Fractional bits of fixed-point coverage per unit pixel area.
///
/// 24 bits gives 65,536× finer precision than 8-bit `u8` alpha while allowing
/// up to ±2³⁹ accumulated windings in `i64` without overflow.
const FP_SHIFT: u32 = 24;
const FP_I64: i64 = 1_i64 << FP_SHIFT;
const FP_F64: f64 = FP_I64 as f64;

/// Maximum curve flattening error in device pixels (~0.5/255 coverage error).
const FLATTEN_TOLERANCE_DEV_PX: f32 = 0.002;

/// Quantises unit coverage `cov ∈ [0, 1]` to `[0, 255]` with round-to-nearest.
#[inline]
fn quantise_u8(cov: f64) -> u8 {
    (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Converts a logical-pixel [`ResolvedRoundedRect`] to device pixels at
/// `scale`, returning the `f64` bounds `[left, top, right, bottom]` and
/// normalised `f64` corner radii `[[rx, ry]; 4]`.
fn device_rounded_rect(rr: &ResolvedRoundedRect, scale: f64) -> ([f64; 4], [[f64; 2]; 4]) {
    let dl = rr.rect[0] * scale;
    let dt = rr.rect[1] * scale;
    let dr = rr.rect[2] * scale;
    let db = rr.rect[3] * scale;
    let dev_radii = normalise_radii_f64(
        dr - dl,
        db - dt,
        rr.radii.map(|c| [c[0] * scale, c[1] * scale]),
    );
    ([dl, dt, dr, db], dev_radii)
}

/// Deterministic 16×16 `f64` supersampled coverage of the unit square
/// `[0, 1] × [0, 1]` against a local rounded rectangle whose active corner
/// exceeds `f32` precision bounds.
fn supersample_rounded_rect_f64(rect: [f64; 4], radii: [[f64; 2]; 4]) -> f32 {
    const N: usize = 16;
    const INV_N: f64 = 1.0 / (N as f64);
    let [l, t, r, b] = rect;
    let corners = [
        (radii[0], l + radii[0][0], t + radii[0][1], true, true),
        (radii[1], r - radii[1][0], t + radii[1][1], false, true),
        (radii[2], r - radii[2][0], b - radii[2][1], false, false),
        (radii[3], l + radii[3][0], b - radii[3][1], true, false),
    ];
    let mut hits = 0_u32;
    for sy in 0..N {
        let py = (sy as f64 + 0.5) * INV_N;
        if py < t || py > b {
            continue;
        }
        for sx in 0..N {
            let px = (sx as f64 + 0.5) * INV_N;
            if px < l || px > r {
                continue;
            }
            let mut inside = true;
            for ([rx, ry], cx, cy, is_left, is_top) in corners {
                if rx <= 0.0 || ry <= 0.0 {
                    continue;
                }
                let in_x = if is_left { px < cx } else { px > cx };
                let in_y = if is_top { py < cy } else { py > cy };
                if in_x && in_y {
                    let dx = (px - cx) / rx;
                    let dy = (py - cy) / ry;
                    if dx * dx + dy * dy > 1.0 {
                        inside = false;
                        break;
                    }
                }
            }
            if inside {
                hits += 1;
            }
        }
    }
    (f64::from(hits) / ((N * N) as f64)) as f32
}

/// Evaluates analytic coverage of the unit device-pixel square
/// `[ox, ox + 1] × [oy, oy + 1]` against `edges = [dl, dt, dr, db]` and
/// normalised `dev_radii` in `f64`, rebasing into local `[0, 1]²` coordinates
/// so [`coverage`] retains full `f32` precision at arbitrarily large offsets
/// and box extents.
fn unit_box_coverage_rounded_rect(
    edges: [f64; 4],
    dev_radii: [[f64; 2]; 4],
    ox: f64,
    oy: f64,
) -> f32 {
    const LOCAL_F32_LIMIT: f64 = 1_000_000.0;

    let left_edge = edges[0] - ox;
    let top_edge = edges[1] - oy;
    let right_edge = edges[2] - ox;
    let bottom_edge = edges[3] - oy;
    if right_edge <= 0.0 || left_edge >= 1.0 || bottom_edge <= 0.0 || top_edge >= 1.0 {
        return 0.0;
    }

    let mut active = [false; 4];
    let mut local_radii = [[0.0_f32; 2]; 4];
    let mut needs_f64_fallback = false;

    for (i, &[rx, ry]) in dev_radii.iter().enumerate() {
        if rx <= 0.0 || ry <= 0.0 {
            continue;
        }
        let is_left = i == 0 || i == 3;
        let is_top = i < 2;
        let (cx, ix0, ix1, near_x, far_x) = if is_left {
            let centre = left_edge + rx;
            let x0 = left_edge.max(0.0);
            let x1 = centre.min(1.0);
            (centre, x0, x1, x1, x0)
        } else {
            let centre = right_edge - rx;
            let x0 = centre.max(0.0);
            let x1 = right_edge.min(1.0);
            (centre, x0, x1, x0, x1)
        };
        let (cy, iy0, iy1, near_y, far_y) = if is_top {
            let centre = top_edge + ry;
            let y0 = top_edge.max(0.0);
            let y1 = centre.min(1.0);
            (centre, y0, y1, y1, y0)
        } else {
            let centre = bottom_edge - ry;
            let y0 = centre.max(0.0);
            let y1 = bottom_edge.min(1.0);
            (centre, y0, y1, y0, y1)
        };
        if ix1 <= ix0 || iy1 <= iy0 {
            continue;
        }
        let fdx = (far_x - cx) / rx;
        let fdy = (far_y - cy) / ry;
        if fdx * fdx + fdy * fdy <= 1.0 {
            continue;
        }
        if ix0 == 0.0 && ix1 == 1.0 && iy0 == 0.0 && iy1 == 1.0 {
            let ndx = (near_x - cx) / rx;
            let ndy = (near_y - cy) / ry;
            if ndx * ndx + ndy * ndy >= 1.0 {
                return 0.0;
            }
        }
        active[i] = true;
        let edge_x = if is_left { left_edge } else { right_edge };
        let edge_y = if is_top { top_edge } else { bottom_edge };
        if rx > LOCAL_F32_LIMIT
            || ry > LOCAL_F32_LIMIT
            || edge_x.abs() > LOCAL_F32_LIMIT
            || edge_y.abs() > LOCAL_F32_LIMIT
        {
            needs_f64_fallback = true;
        } else {
            local_radii[i] = [rx as f32, ry as f32];
        }
    }

    if needs_f64_fallback {
        return supersample_rounded_rect_f64(
            [left_edge, top_edge, right_edge, bottom_edge],
            dev_radii,
        );
    }

    // Clamp edges that have no active corner touching them so far-off opposite
    // sides never overflow `f32` and inactive corners stay zeroed.
    let cl = if active[0] || active[3] {
        left_edge
    } else {
        left_edge.max(-1.0)
    };
    let ct = if active[0] || active[1] {
        top_edge
    } else {
        top_edge.max(-1.0)
    };
    let cr = if active[1] || active[2] {
        right_edge
    } else {
        right_edge.min(2.0)
    };
    let cb = if active[2] || active[3] {
        bottom_edge
    } else {
        bottom_edge.min(2.0)
    };

    let local_rr = RoundedRect {
        rect: [cl as f32, ct as f32, cr as f32, cb as f32],
        radii: local_radii,
    };
    coverage(&local_rr, [0.5, 0.5], 1.0)
}

/// Rasterises a resolved rounded rectangle into `out` over device-pixel
/// `rect = [x0, y0, x1, y1]`.
pub(crate) fn rasterise_rounded_rect(
    rr: &ResolvedRoundedRect,
    rect: [i32; 4],
    scale: f32,
    out: &mut [u8],
) {
    let [x0, y0, x1, y1] = rect;
    let width = (i64::from(x1) - i64::from(x0)) as usize;
    let (edges, dev_radii) = device_rounded_rect(rr, f64::from(scale));
    let [dl, dt, dr, db] = edges;

    if !(dl.is_finite() && dt.is_finite() && dr.is_finite() && db.is_finite())
        || dr <= dl
        || db <= dt
    {
        out.fill(0);
        return;
    }

    let max_l = dev_radii[0][0].max(dev_radii[3][0]);
    let max_r = dev_radii[1][0].max(dev_radii[2][0]);
    let max_t = dev_radii[0][1].max(dev_radii[1][1]);
    let max_b = dev_radii[2][1].max(dev_radii[3][1]);
    let inner_l = dl + max_l;
    let inner_r = dr - max_r;
    let inner_t = dt + max_t;
    let inner_b = db - max_b;

    for (row_idx, py) in (i64::from(y0)..i64::from(y1)).enumerate() {
        let py0 = py as f64;
        let py1 = (py + 1) as f64;
        let row_out = &mut out[row_idx * width..(row_idx + 1) * width];

        if py1 <= dt || py0 >= db {
            row_out.fill(0);
            continue;
        }
        let row_in_v = py0 >= dt && py1 <= db;
        let row_in_inner_v = py0 >= inner_t && py1 <= inner_b;

        for (px, pixel) in (i64::from(x0)..i64::from(x1)).zip(row_out.iter_mut()) {
            let px0 = px as f64;
            let px1 = (px + 1) as f64;

            if px1 <= dl || px0 >= dr {
                *pixel = 0;
            } else if (row_in_inner_v && px0 >= dl && px1 <= dr)
                || (row_in_v && px0 >= inner_l && px1 <= inner_r)
            {
                *pixel = 255;
            } else {
                let cov = unit_box_coverage_rounded_rect(edges, dev_radii, px0, py0);
                *pixel = quantise_u8(f64::from(cov));
            }
        }
    }
}

/// Evaluates analytic pixel coverage of `rr` at `device_point` for a 1×1
/// device-pixel square centred at `device_point`.
pub(crate) fn coverage_rounded_rect(
    rr: &ResolvedRoundedRect,
    device_point: [f32; 2],
    scale: f32,
) -> f32 {
    if !device_point[0].is_finite() || !device_point[1].is_finite() {
        return 0.0;
    }
    let (edges, dev_radii) = device_rounded_rect(rr, f64::from(scale));
    let [dl, dt, dr, db] = edges;
    if !(dl.is_finite() && dt.is_finite() && dr.is_finite() && db.is_finite())
        || dr <= dl
        || db <= dt
    {
        return 0.0;
    }
    let ox = f64::from(device_point[0]) - 0.5;
    let oy = f64::from(device_point[1]) - 0.5;
    unit_box_coverage_rounded_rect(edges, dev_radii, ox, oy)
}

/// A non-horizontal monotonic edge oriented top-to-bottom (`y_top < y_bot`)
/// in device coordinates.
#[derive(Debug, Clone, Copy)]
struct Edge {
    x_top: f64,
    y_top: f64,
    x_bot: f64,
    y_bot: f64,
    dx_dy: f64,
    /// `+1.0` if the authored edge ran downward (`ay < by`), `-1.0` if upward.
    dir: f64,
}

impl Edge {
    fn push_segment(edges: &mut Vec<Self>, a: [f64; 2], b: [f64; 2], clip_y0: f64, clip_y1: f64) {
        if a[1] == b[1]
            || !a[0].is_finite()
            || !a[1].is_finite()
            || !b[0].is_finite()
            || !b[1].is_finite()
        {
            return;
        }
        let (x_top, y_top, x_bot, y_bot, dir) = if a[1] < b[1] {
            (a[0], a[1], b[0], b[1], 1.0)
        } else {
            (b[0], b[1], a[0], a[1], -1.0)
        };
        if y_bot <= clip_y0 || y_top >= clip_y1 {
            return;
        }
        let dy = y_bot - y_top;
        if dy <= 0.0 || !dy.is_finite() {
            return;
        }
        let dx_dy = (x_bot - x_top) / dy;
        if !dx_dy.is_finite() {
            return;
        }
        edges.push(Self {
            x_top,
            y_top,
            x_bot,
            y_bot,
            dx_dy,
            dir,
        });
    }
}

/// Flattens `subpaths` at `scale` (with optional `offset` subtracted in device
/// pixels) into vertically culled monotonic edges.
fn collect_edges(
    subpaths: &[ResolvedSubpath],
    scale: f32,
    offset: [f64; 2],
    clip_y0: f64,
    clip_y1: f64,
) -> Vec<Edge> {
    let s = f64::from(scale);
    let tol = FLATTEN_TOLERANCE_DEV_PX / scale;
    let map = |p: [f64; 2]| [p[0] * s - offset[0], p[1] * s - offset[1]];
    let mut edges = Vec::new();

    for subpath in subpaths {
        match subpath {
            ResolvedSubpath::Polygon(pts) => {
                if pts.len() < 2 {
                    continue;
                }
                let mut prev = map(pts[pts.len() - 1]);
                for &pt in pts {
                    let next = map(pt);
                    Edge::push_segment(&mut edges, prev, next, clip_y0, clip_y1);
                    prev = next;
                }
            }
            ResolvedSubpath::Cubics(segments) => {
                let Some(first_seg) = segments.first() else {
                    continue;
                };
                let start = map([f64::from(first_seg.p0.x), f64::from(first_seg.p0.y)]);
                let mut pen = start;
                for seg in segments {
                    let steps = seg.steps_for_tolerance(tol);
                    if steps <= 1 {
                        let end = map([f64::from(seg.p3.x), f64::from(seg.p3.y)]);
                        Edge::push_segment(&mut edges, pen, end, clip_y0, clip_y1);
                        pen = end;
                    } else {
                        let inv = 1.0 / f64::from(steps);
                        for step in 1..steps {
                            let pt = map(seg.eval_f64(f64::from(step) * inv));
                            Edge::push_segment(&mut edges, pen, pt, clip_y0, clip_y1);
                            pen = pt;
                        }
                        let end = map([f64::from(seg.p3.x), f64::from(seg.p3.y)]);
                        Edge::push_segment(&mut edges, pen, end, clip_y0, clip_y1);
                        pen = end;
                    }
                }
                // SVG 2 / CSS Masking 1: filling/clipping implicitly closes
                // open subpaths back to their initial point.
                if pen != start {
                    Edge::push_segment(&mut edges, pen, start, clip_y0, clip_y1);
                }
            }
        }
    }

    edges
}

/// Accumulates one active edge's exact analytic signed area contribution into
/// scanline `py` (`[py, py + 1]`) for tile columns `[x0, x1)`.
///
/// Uses telescoping 24-bit fixed-point `i64` heights at integer column
/// boundaries so the accumulated coverage at every pixel `(px, py)` is
/// bit-for-bit independent of `[x0, x1)` and edge ordering.
fn accumulate_edge_row(
    edge: &Edge,
    py: i64,
    x0: i64,
    x1: i64,
    area: &mut [i64],
    delta: &mut [i64],
) {
    let sy0 = edge.y_top.max(py as f64);
    let sy1 = edge.y_bot.min((py + 1) as f64);
    let h = sy1 - sy0;
    if h <= 0.0 {
        return;
    }

    let sx0 = if sy0 == edge.y_top {
        edge.x_top
    } else {
        edge.x_top + (sy0 - edge.y_top) * edge.dx_dy
    };
    let sx1 = if sy1 == edge.y_bot {
        edge.x_bot
    } else {
        edge.x_top + (sy1 - edge.y_top) * edge.dx_dy
    };
    let (lx, rx) = if sx0 <= sx1 { (sx0, sx1) } else { (sx1, sx0) };
    let total_fp = (edge.dir * h * FP_F64).round() as i64;
    if total_fp == 0 {
        return;
    }

    let x0_f = x0 as f64;
    let x1_f = x1 as f64;

    if rx <= x0_f {
        delta[0] = delta[0].wrapping_add(total_fp);
        return;
    }
    if lx >= x1_f {
        return;
    }

    let col_l = lx.floor() as i64;
    let col_r = if rx > lx {
        (rx.ceil() as i64).saturating_sub(1).max(col_l)
    } else {
        col_l
    };

    if col_l == col_r {
        // Segment lies wholly within one in-bounds column `col_l ∈ [x0, x1)`.
        let ci = (col_l - x0) as usize;
        let xm = f64::midpoint(lx, rx);
        let cover_frac = ((col_l + 1) as f64 - xm).clamp(0.0, 1.0);
        let contrib = (total_fp as f64 * cover_frac).round() as i64;
        area[ci] = area[ci].wrapping_add(contrib);
        delta[ci + 1] = delta[ci + 1].wrapping_add(total_fp);
        return;
    }

    let span = rx - lx;
    let cum_fp = |x: f64| -> i64 {
        if x <= lx {
            0
        } else if x >= rx {
            total_fp
        } else if span.is_finite() && span > 0.0 {
            let frac = ((x - lx) / span).clamp(0.0, 1.0);
            (edge.dir * h * frac * FP_F64).round() as i64
        } else {
            let half_span = 0.5 * rx - 0.5 * lx;
            let frac = ((0.5 * x - 0.5 * lx) / half_span).clamp(0.0, 1.0);
            (edge.dir * h * frac * FP_F64).round() as i64
        }
    };

    if col_l < x0 {
        delta[0] = delta[0].wrapping_add(cum_fp(x0_f));
    }

    let c_start = col_l.max(x0);
    let c_end = col_r.min(x1 - 1);
    let mut y_prev = cum_fp(lx.max(c_start as f64));
    for col in c_start..=c_end {
        let xa = lx.max(col as f64);
        let xb = rx.min((col + 1) as f64);
        let y_next = cum_fp(xb);
        let sub_fp = y_next.wrapping_sub(y_prev);
        y_prev = y_next;

        if sub_fp != 0 {
            let xm = f64::midpoint(xa, xb);
            let cover_frac = ((col + 1) as f64 - xm).clamp(0.0, 1.0);
            let ci = (col - x0) as usize;
            let contrib = (sub_fp as f64 * cover_frac).round() as i64;
            area[ci] = area[ci].wrapping_add(contrib);
            delta[ci + 1] = delta[ci + 1].wrapping_add(sub_fp);
        }
    }
}

/// Converts a fixed-point signed winding value to unit coverage `[0.0, 1.0]`
/// according to `fill_rule`.
#[inline]
fn signed_to_coverage(signed: i64, fill_rule: FillRule) -> f64 {
    let abs = signed.unsigned_abs();
    let unit = FP_I64 as u64;
    match fill_rule {
        FillRule::NonZero => (abs.min(unit) as f64) / FP_F64,
        FillRule::EvenOdd => {
            let period = 2 * unit;
            let m = abs % period;
            let tri = if m <= unit { m } else { period - m };
            (tri as f64) / FP_F64
        }
    }
}

/// Rasterises a resolved path/polygon into `out` over device-pixel
/// `rect = [x0, y0, x1, y1]`.
pub(crate) fn rasterise_path(
    fill_rule: FillRule,
    subpaths: &[ResolvedSubpath],
    rect: [i32; 4],
    scale: f32,
    out: &mut [u8],
) {
    let [x0, y0, x1, y1] = rect;
    let x0_i64 = i64::from(x0);
    let x1_i64 = i64::from(x1);
    let width = (x1_i64 - x0_i64) as usize;

    let mut edges = collect_edges(subpaths, scale, [0.0, 0.0], f64::from(y0), f64::from(y1));
    if edges.is_empty() {
        out.fill(0);
        return;
    }

    edges.sort_by(|a, b| a.y_top.total_cmp(&b.y_top));

    let mut active: Vec<usize> = Vec::new();
    let mut next_edge = 0_usize;
    let mut area = vec![0_i64; width];
    let mut delta = vec![0_i64; width + 1];

    for (row_idx, py) in (i64::from(y0)..i64::from(y1)).enumerate() {
        let py_f = py as f64;
        let py_next_f = (py + 1) as f64;

        while next_edge < edges.len() && edges[next_edge].y_top < py_next_f {
            if edges[next_edge].y_bot > py_f {
                active.push(next_edge);
            }
            next_edge += 1;
        }
        active.retain(|&idx| edges[idx].y_bot > py_f);

        let row_out = &mut out[row_idx * width..(row_idx + 1) * width];
        if active.is_empty() {
            row_out.fill(0);
            continue;
        }

        area.fill(0);
        delta.fill(0);
        for &idx in &active {
            accumulate_edge_row(&edges[idx], py, x0_i64, x1_i64, &mut area, &mut delta);
        }

        let mut acc: i64 = 0;
        for col in 0..width {
            acc = acc.wrapping_add(delta[col]);
            let signed = acc.wrapping_add(area[col]);
            row_out[col] = quantise_u8(signed_to_coverage(signed, fill_rule));
        }
    }
}

/// Evaluates analytic 1×1 device-pixel coverage of a resolved path/polygon
/// centred at `device_point`.
pub(crate) fn coverage_path(
    fill_rule: FillRule,
    subpaths: &[ResolvedSubpath],
    device_point: [f32; 2],
    scale: f32,
) -> f32 {
    if !device_point[0].is_finite() || !device_point[1].is_finite() {
        return 0.0;
    }
    let offset = [
        f64::from(device_point[0]) - 0.5,
        f64::from(device_point[1]) - 0.5,
    ];
    let edges = collect_edges(subpaths, scale, offset, 0.0, 1.0);
    if edges.is_empty() {
        return 0.0;
    }
    let mut area = [0_i64; 1];
    let mut delta = [0_i64; 2];
    for edge in &edges {
        accumulate_edge_row(edge, 0, 0, 1, &mut area, &mut delta);
    }
    let signed = delta[0].wrapping_add(area[0]);
    signed_to_coverage(signed, fill_rule) as f32
}
