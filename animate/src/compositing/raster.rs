//! Zero-dependency analytic anti-aliased coverage rasteriser for
//! [`ResolvedClipPath`](super::clip_path::ResolvedClipPath).
//!
//! - Rounded rectangles (covering CSS `inset()`, `circle()`, and `ellipse()`)
//!   use [`crate::geometry::coverage`] with fast outer-AABB reject and
//!   inner-cross accept.
//! - Polygons and cubic Bézier paths use an exact analytic Y-slab scanline
//!   rasteriser with per-slab fill-rule transitions (`NonZero` and `EvenOdd`)
//!   and 24-bit fixed-point (`i64`) telescoping accumulation, guaranteeing
//!   bit-identical results across arbitrary tile subdivisions.

use crate::geometry::{RoundedRect, coverage, normalise_radii_f64};

use super::clip_path::{FillRule, ResolvedClipPath, ResolvedRoundedRect, ResolvedSubpath};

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

/// Maximum exact interior crossings collected per slab before falling back to
/// uniform vertical subdivision, keeping pathological starburst inputs bounded
/// at `O(k log k)` while remaining bit-exact tile-invariant.
const MAX_SLAB_CROSSINGS: usize = 256;

/// Uniform vertical sub-slab count used when a single slab exceeds
/// [`MAX_SLAB_CROSSINGS`].
const STARBURST_SUBSLABS: usize = 16;

/// A non-horizontal monotonic edge oriented top-to-bottom (`y_top < y_bot`)
/// in device coordinates.
#[derive(Debug, Clone, Copy)]
struct Edge {
    x_top: f64,
    y_top: f64,
    x_bot: f64,
    y_bot: f64,
    dx_dy: f64,
    /// `+1` if the authored edge ran downward (`ay < by`), `-1` if upward.
    dir: i32,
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
            (a[0], a[1], b[0], b[1], 1_i32)
        } else {
            (b[0], b[1], a[0], a[1], -1_i32)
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

    /// Evaluates the edge's horizontal coordinate at `y ∈ [y_top, y_bot]`,
    /// preserving exact endpoint equality.
    #[inline]
    fn x_at(&self, y: f64) -> f64 {
        if y == self.y_top {
            self.x_top
        } else if y == self.y_bot {
            self.x_bot
        } else {
            self.x_top + (y - self.y_top) * self.dx_dy
        }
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

/// A single edge evaluated across a vertical sub-slab `[s_0, s_1]`.
#[derive(Debug, Clone, Copy)]
struct SlabEdge {
    x_a: f64,
    x_b: f64,
    x_mid: f64,
    dir: i32,
}

/// Reusable per-row scratch buffers so [`rasterise_path`] performs zero
/// per-row heap allocations after warmup.
#[derive(Default)]
struct RowScratch {
    y_events: Vec<f64>,
    row_active: Vec<usize>,
    slab_active: Vec<usize>,
    slab_edges: Vec<SlabEdge>,
    sub_edges: Vec<SlabEdge>,
    cross_ys: Vec<f64>,
    sub_ys: Vec<f64>,
}

/// Row-local column bounds and telescoping 24-bit fixed-point accumulators.
struct RowAccum<'a> {
    x0: i64,
    x1: i64,
    area: &'a mut [i64],
    delta: &'a mut [i64],
}

/// Accumulates one fill-transitioning edge segment `(x_0, x_1)` with signed
/// 24-bit fixed-point slab height `total_fp` into tile columns `[x0, x1)`.
///
/// Uses telescoping 24-bit fixed-point `i64` heights at integer column
/// boundaries so the accumulated coverage at every pixel `(px, py)` is
/// bit-for-bit independent of `[x0, x1)`.
fn accumulate_slab_edge(x_0: f64, x_1: f64, total_fp: i64, out: &mut RowAccum<'_>) {
    if total_fp == 0 || !x_0.is_finite() || !x_1.is_finite() {
        return;
    }

    let (lx, rx) = if x_0 <= x_1 { (x_0, x_1) } else { (x_1, x_0) };
    let x0_f = out.x0 as f64;
    let x1_f = out.x1 as f64;

    if rx <= x0_f {
        out.delta[0] = out.delta[0].wrapping_add(total_fp);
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
        let ci = (col_l - out.x0) as usize;
        let xm = f64::midpoint(lx, rx);
        let cover_frac = ((col_l + 1) as f64 - xm).clamp(0.0, 1.0);
        let contrib = (total_fp as f64 * cover_frac).round() as i64;
        out.area[ci] = out.area[ci].wrapping_add(contrib);
        out.delta[ci + 1] = out.delta[ci + 1].wrapping_add(total_fp);
        return;
    }

    let span = rx - lx;
    let total_f64 = total_fp as f64;
    let cum_fp = |x: f64| -> i64 {
        if x <= lx {
            0
        } else if x >= rx {
            total_fp
        } else if span.is_finite() && span > 0.0 {
            let frac = ((x - lx) / span).clamp(0.0, 1.0);
            (total_f64 * frac).round() as i64
        } else {
            let half_span = 0.5 * rx - 0.5 * lx;
            let frac = ((0.5 * x - 0.5 * lx) / half_span).clamp(0.0, 1.0);
            (total_f64 * frac).round() as i64
        }
    };

    if col_l < out.x0 {
        out.delta[0] = out.delta[0].wrapping_add(cum_fp(x0_f));
    }

    let c_start = col_l.max(out.x0);
    let c_end = col_r.min(out.x1 - 1);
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
            let ci = (col - out.x0) as usize;
            let contrib = (sub_fp as f64 * cover_frac).round() as i64;
            out.area[ci] = out.area[ci].wrapping_add(contrib);
            out.delta[ci + 1] = out.delta[ci + 1].wrapping_add(sub_fp);
        }
    }
}

/// Walks a crossing-free sub-slab's left-to-right ordered edges, grouping
/// coincident `(x_a, x_b)` edges, evaluating per-slab fill-rule transitions,
/// and accumulating only edges where inside/outside parity actually flips.
fn integrate_ordered_slab(
    fill_rule: FillRule,
    ordered: &[SlabEdge],
    slab_h_fp: i64,
    out: &mut RowAccum<'_>,
) {
    let mut winding: i32 = 0;
    let mut inside = false;
    let mut i = 0;
    while i < ordered.len() {
        let x_0 = ordered[i].x_a;
        let x_1 = ordered[i].x_b;
        let mut group_dir = ordered[i].dir;
        i += 1;
        while i < ordered.len() && ordered[i].x_a == x_0 && ordered[i].x_b == x_1 {
            group_dir = group_dir.wrapping_add(ordered[i].dir);
            i += 1;
        }
        if group_dir == 0 {
            continue;
        }
        winding = winding.wrapping_add(group_dir);
        let next_inside = match fill_rule {
            FillRule::NonZero => winding != 0,
            FillRule::EvenOdd => (winding & 1) != 0,
        };
        let delta_f = i64::from(next_inside) - i64::from(inside);
        inside = next_inside;
        if delta_f != 0 {
            accumulate_slab_edge(x_0, x_1, delta_f * slab_h_fp, out);
        }
    }
}

/// Finds interior edge crossing heights within `[y_a, y_b]` via insertion sort
/// on `x_b` (assuming `slab_edges` starts sorted by `(x_a, x_b)`), writing the
/// resulting sorted sub-slab boundaries `[y_a, ..., y_b]` into `sub_ys`.
///
/// If more than [`MAX_SLAB_CROSSINGS`] inversions occur in one slab, falls back
/// to [`STARBURST_SUBSLABS`] uniform vertical subdivisions.
fn collect_slab_subdivisions(
    y_a: f64,
    y_b: f64,
    slab_edges: &mut [SlabEdge],
    cross_ys: &mut Vec<f64>,
    sub_ys: &mut Vec<f64>,
) {
    cross_ys.clear();
    let dy = y_b - y_a;
    let mut overflowed = false;

    for i in 1..slab_edges.len() {
        let v = slab_edges[i];
        let mut j = i;
        while j > 0 && slab_edges[j - 1].x_b > v.x_b {
            let u = slab_edges[j - 1];
            if cross_ys.len() >= MAX_SLAB_CROSSINGS {
                overflowed = true;
                break;
            }
            let d_a = v.x_a - u.x_a;
            let d_b = u.x_b - v.x_b;
            let denom = d_a + d_b;
            let t = if denom > 0.0 && denom.is_finite() {
                Some(d_a / denom)
            } else if d_a > 0.0 && d_b > 0.0 {
                let ha = 0.5 * v.x_a - 0.5 * u.x_a;
                let hb = 0.5 * u.x_b - 0.5 * v.x_b;
                let hdenom = ha + hb;
                (hdenom > 0.0 && hdenom.is_finite()).then(|| ha / hdenom)
            } else {
                None
            };
            if let Some(t) = t {
                let y_star = y_a + t * dy;
                if y_star > y_a && y_star < y_b {
                    cross_ys.push(y_star);
                }
            }
            slab_edges[j] = u;
            j -= 1;
        }
        slab_edges[j] = v;
        if overflowed {
            break;
        }
    }

    sub_ys.clear();
    sub_ys.push(y_a);
    if overflowed {
        for step in 1..STARBURST_SUBSLABS {
            let s = y_a + (step as f64 / STARBURST_SUBSLABS as f64) * dy;
            if s > y_a && s < y_b {
                sub_ys.push(s);
            }
        }
    } else {
        cross_ys.sort_by(f64::total_cmp);
        cross_ys.dedup();
        sub_ys.extend_from_slice(cross_ys);
    }
    sub_ys.push(y_b);
}

/// Integrates a single vertical slab `[y_a, y_b]` whose active edge set is
/// stored in `scratch.slab_active`, taking the `O(k)` fast path when no edges
/// cross inside `(y_a, y_b)` and subdividing at exact crossings otherwise.
fn integrate_slab(
    fill_rule: FillRule,
    edges: &[Edge],
    py_f: f64,
    y_a: f64,
    y_b: f64,
    out: &mut RowAccum<'_>,
    scratch: &mut RowScratch,
) {
    let y_fp = |y: f64| -> i64 { ((y - py_f) * FP_F64).round() as i64 };

    scratch.slab_edges.clear();
    for &idx in &scratch.slab_active {
        let e = &edges[idx];
        let x_a = e.x_at(y_a) + 0.0;
        let x_b = e.x_at(y_b) + 0.0;
        scratch.slab_edges.push(SlabEdge {
            x_a,
            x_b,
            x_mid: 0.0,
            dir: e.dir,
        });
    }
    scratch.slab_edges.sort_unstable_by(|a, b| {
        a.x_a
            .total_cmp(&b.x_a)
            .then_with(|| a.x_b.total_cmp(&b.x_b))
    });

    let has_crossing = scratch.slab_edges.windows(2).any(|w| w[0].x_b > w[1].x_b);
    if !has_crossing {
        let slab_h_fp = y_fp(y_b) - y_fp(y_a);
        if slab_h_fp > 0 {
            integrate_ordered_slab(fill_rule, &scratch.slab_edges, slab_h_fp, out);
        }
        return;
    }

    collect_slab_subdivisions(
        y_a,
        y_b,
        &mut scratch.slab_edges,
        &mut scratch.cross_ys,
        &mut scratch.sub_ys,
    );

    let sub_count = scratch.sub_ys.len();
    for si in 0..sub_count.saturating_sub(1) {
        let s_0 = scratch.sub_ys[si];
        let s_1 = scratch.sub_ys[si + 1];
        let slab_h_fp = y_fp(s_1) - y_fp(s_0);
        if slab_h_fp <= 0 {
            continue;
        }

        scratch.sub_edges.clear();
        for &idx in &scratch.slab_active {
            let e = &edges[idx];
            let x_0 = e.x_at(s_0) + 0.0;
            let x_1 = e.x_at(s_1) + 0.0;
            scratch.sub_edges.push(SlabEdge {
                x_a: x_0,
                x_b: x_1,
                x_mid: f64::midpoint(x_0, x_1) + 0.0,
                dir: e.dir,
            });
        }
        scratch.sub_edges.sort_unstable_by(|a, b| {
            a.x_mid
                .total_cmp(&b.x_mid)
                .then_with(|| a.x_a.total_cmp(&b.x_a))
                .then_with(|| a.x_b.total_cmp(&b.x_b))
        });

        integrate_ordered_slab(fill_rule, &scratch.sub_edges, slab_h_fp, out);
    }
}

/// Integrates all active edges on scanline `py` (`[py, py + 1]`) by decomposing
/// the row into crossing-free vertical slabs and applying `fill_rule` per slab.
///
/// Shared by both [`rasterise_path`] and [`coverage_path`].
fn rasterise_row_slabs(
    fill_rule: FillRule,
    edges: &[Edge],
    active: impl IntoIterator<Item = usize>,
    py: i64,
    out: &mut RowAccum<'_>,
    scratch: &mut RowScratch,
) {
    let py_f = py as f64;
    let py_next_f = (py + 1) as f64;

    scratch.row_active.clear();
    scratch.row_active.extend(active);
    if scratch.row_active.is_empty() {
        return;
    }
    scratch
        .row_active
        .sort_by(|&a, &b| edges[a].y_top.total_cmp(&edges[b].y_top));

    scratch.y_events.clear();
    scratch.y_events.push(py_f);
    scratch.y_events.push(py_next_f);
    for &idx in &scratch.row_active {
        let e = &edges[idx];
        if e.y_top > py_f && e.y_top < py_next_f {
            scratch.y_events.push(e.y_top);
        }
        if e.y_bot > py_f && e.y_bot < py_next_f {
            scratch.y_events.push(e.y_bot);
        }
    }
    scratch.y_events.sort_by(f64::total_cmp);
    scratch.y_events.dedup();

    scratch.slab_active.clear();
    let mut cursor = 0_usize;
    let y_count = scratch.y_events.len();

    for yi in 0..y_count.saturating_sub(1) {
        let y_a = scratch.y_events[yi];
        let y_b = scratch.y_events[yi + 1];
        if y_b <= y_a {
            continue;
        }

        while cursor < scratch.row_active.len() && edges[scratch.row_active[cursor]].y_top < y_b {
            let idx = scratch.row_active[cursor];
            if edges[idx].y_bot > y_a {
                scratch.slab_active.push(idx);
            }
            cursor += 1;
        }
        scratch.slab_active.retain(|&idx| edges[idx].y_bot > y_a);
        if scratch.slab_active.is_empty() {
            continue;
        }

        integrate_slab(fill_rule, edges, py_f, y_a, y_b, out, scratch);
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
    let mut scratch = RowScratch::default();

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
        let mut row_accum = RowAccum {
            x0: x0_i64,
            x1: x1_i64,
            area: &mut area,
            delta: &mut delta,
        };
        rasterise_row_slabs(
            fill_rule,
            &edges,
            active.iter().copied(),
            py,
            &mut row_accum,
            &mut scratch,
        );

        let mut acc: i64 = 0;
        for col in 0..width {
            acc = acc.wrapping_add(delta[col]);
            let cov_fp = acc.wrapping_add(area[col]).clamp(0, FP_I64);
            row_out[col] = quantise_u8((cov_fp as f64) / FP_F64);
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
    let mut scratch = RowScratch::default();
    let mut row_accum = RowAccum {
        x0: 0,
        x1: 1,
        area: &mut area,
        delta: &mut delta,
    };
    rasterise_row_slabs(
        fill_rule,
        &edges,
        0..edges.len(),
        0,
        &mut row_accum,
        &mut scratch,
    );
    let cov_fp = delta[0].wrapping_add(area[0]).clamp(0, FP_I64);
    ((cov_fp as f64) / FP_F64) as f32
}

/// Maximum coordinate/radius magnitude (in target-local device pixels)
/// evaluated directly in `f32` on the GPU before falling back to `f64` CPU
/// rasterisation.
const GPU_F32_LIMIT: f64 = 1_000_000.0;

/// A non-horizontal monotone flattened edge in target-local device pixels
/// (`0.0 <= y0 < y1 <= height`), extracted for GPU clip-path evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipPathGpuEdge {
    /// Horizontal coordinate at `y0`.
    pub x0: f32,
    /// Top vertical coordinate (`y0 < y1`).
    pub y0: f32,
    /// Horizontal coordinate at `y1`.
    pub x1: f32,
    /// Bottom vertical coordinate.
    pub y1: f32,
    /// Winding direction: `+1` for downward authored edges, `-1` for upward.
    pub dir: i32,
}

/// Target-local device-pixel geometry extracted from a [`ResolvedClipPath`] for
/// direct GPU coverage evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum ClipPathGpuData {
    /// No clipping applies over the target rectangle (coverage is `1.0`
    /// everywhere).
    None,
    /// The clip region is empty over the target rectangle (coverage is `0.0`
    /// everywhere).
    Empty,
    /// An analytic rounded rectangle rebased to target-local device pixels
    /// (`[0, width] × [0, height]`).
    RoundedRect {
        /// `[left, top, right, bottom]` in target-local device pixels.
        rect: [f32; 4],
        /// Normalised corner radii `[rx, ry]` (TL, TR, BR, BL) in device pixels.
        radii: [[f32; 2]; 4],
    },
    /// A flattened polygon or cubic Bézier path with monotone non-horizontal
    /// edges rebased to target-local device pixels and vertically clipped to
    /// `[0, height]`.
    Path {
        /// Winding fill rule (`NonZero` or `EvenOdd`).
        fill_rule: FillRule,
        /// Monotone non-horizontal edges (`y0 < y1`) affecting `[0, width] × [0, height]`.
        edges: Vec<ClipPathGpuEdge>,
    },
    /// Coordinates or radii exceed safe `f32` precision bounds; callers should
    /// fall back to `f64` CPU rasterisation.
    FallbackCpu,
}

/// Extracts target-local GPU clip-path geometry from `clip` over the device
/// rectangle `[offset[0], offset[0] + width] × [offset[1], offset[1] + height]`
/// at `scale` device pixels per logical pixel.
#[must_use]
pub fn extract_gpu_data(
    clip: &ResolvedClipPath,
    offset: [f64; 2],
    width: u32,
    height: u32,
    scale: f32,
) -> ClipPathGpuData {
    clip.extract_gpu_data(offset, width, height, scale)
}

/// Extracts target-local GPU rounded-rectangle parameters in `f64` so `f32`
/// evaluation retains full mantissa precision at arbitrary target offsets.
#[allow(clippy::too_many_lines)]
pub(crate) fn extract_rounded_rect_gpu(
    rr: &ResolvedRoundedRect,
    offset: [f64; 2],
    width: u32,
    height: u32,
    scale: f32,
) -> ClipPathGpuData {
    if width == 0 || height == 0 || !scale.is_finite() || scale <= 0.0 {
        return ClipPathGpuData::Empty;
    }
    if !offset[0].is_finite() || !offset[1].is_finite() {
        return ClipPathGpuData::Empty;
    }
    let (edges, dev_radii) = device_rounded_rect(rr, f64::from(scale));
    let [dl, dt, dr, db] = edges;
    if !(dl.is_finite() && dt.is_finite() && dr.is_finite() && db.is_finite())
        || dr <= dl
        || db <= dt
    {
        return ClipPathGpuData::Empty;
    }

    let l = dl - offset[0];
    let t = dt - offset[1];
    let r = dr - offset[0];
    let b = db - offset[1];
    if !(l.is_finite() && t.is_finite() && r.is_finite() && b.is_finite()) {
        return ClipPathGpuData::Empty;
    }
    let wf = f64::from(width);
    let hf = f64::from(height);
    if r <= 0.0 || l >= wf || b <= 0.0 || t >= hf {
        return ClipPathGpuData::Empty;
    }

    let max_l = dev_radii[0][0].max(dev_radii[3][0]);
    let max_r = dev_radii[1][0].max(dev_radii[2][0]);
    let max_t = dev_radii[0][1].max(dev_radii[1][1]);
    let max_b = dev_radii[2][1].max(dev_radii[3][1]);
    if (t <= 0.0 && b >= hf && l + max_l <= 0.0 && r - max_r >= wf)
        || (l <= 0.0 && r >= wf && t + max_t <= 0.0 && b - max_b >= hf)
    {
        return ClipPathGpuData::None;
    }

    let mut active = [false; 4];
    let mut local_radii = [[0.0_f32; 2]; 4];
    for (i, &[rx, ry]) in dev_radii.iter().enumerate() {
        if rx <= 0.0 || ry <= 0.0 {
            continue;
        }
        let is_left = i == 0 || i == 3;
        let is_top = i < 2;
        let (cx, ix0, ix1, near_x, far_x) = if is_left {
            let centre = l + rx;
            let x0 = l.max(0.0);
            let x1 = centre.min(wf);
            (centre, x0, x1, x1, x0)
        } else {
            let centre = r - rx;
            let x0 = centre.max(0.0);
            let x1 = r.min(wf);
            (centre, x0, x1, x0, x1)
        };
        let (cy, iy0, iy1, near_y, far_y) = if is_top {
            let centre = t + ry;
            let y0 = t.max(0.0);
            let y1 = centre.min(hf);
            (centre, y0, y1, y1, y0)
        } else {
            let centre = b - ry;
            let y0 = centre.max(0.0);
            let y1 = b.min(hf);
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
        if ix0 == 0.0 && ix1 == wf && iy0 == 0.0 && iy1 == hf {
            let ndx = (near_x - cx) / rx;
            let ndy = (near_y - cy) / ry;
            if ndx * ndx + ndy * ndy >= 1.0 {
                return ClipPathGpuData::Empty;
            }
        }
        let edge_x = if is_left { l } else { r };
        let edge_y = if is_top { t } else { b };
        if rx > GPU_F32_LIMIT
            || ry > GPU_F32_LIMIT
            || edge_x.abs() > GPU_F32_LIMIT
            || edge_y.abs() > GPU_F32_LIMIT
        {
            return ClipPathGpuData::FallbackCpu;
        }
        active[i] = true;
        local_radii[i] = [rx as f32, ry as f32];
    }

    let cl = if active[0] || active[3] {
        l
    } else {
        l.max(-1.0)
    };
    let ct = if active[0] || active[1] {
        t
    } else {
        t.max(-1.0)
    };
    let cr = if active[1] || active[2] {
        r
    } else {
        r.min(wf + 1.0)
    };
    let cb = if active[2] || active[3] {
        b
    } else {
        b.min(hf + 1.0)
    };
    if cl.abs() > GPU_F32_LIMIT
        || ct.abs() > GPU_F32_LIMIT
        || cr.abs() > GPU_F32_LIMIT
        || cb.abs() > GPU_F32_LIMIT
    {
        return ClipPathGpuData::FallbackCpu;
    }

    ClipPathGpuData::RoundedRect {
        rect: [cl as f32, ct as f32, cr as f32, cb as f32],
        radii: local_radii,
    }
}

/// Flattens `subpaths` in `f64` into target-local monotone edges for direct
/// GPU evaluation, preserving bit-identical coordinates for opposite-winding
/// abutting edges.
pub(crate) fn extract_path_gpu(
    fill_rule: FillRule,
    subpaths: &[ResolvedSubpath],
    bounds: [f64; 4],
    offset: [f64; 2],
    width: u32,
    height: u32,
    scale: f32,
) -> ClipPathGpuData {
    if width == 0 || height == 0 || !scale.is_finite() || scale <= 0.0 {
        return ClipPathGpuData::Empty;
    }
    if !offset[0].is_finite() || !offset[1].is_finite() {
        return ClipPathGpuData::Empty;
    }
    let wf = f64::from(width);
    let hf = f64::from(height);
    let s = f64::from(scale);
    let bx0 = bounds[0] * s - offset[0];
    let by0 = bounds[1] * s - offset[1];
    let bx1 = bounds[2] * s - offset[0];
    let by1 = bounds[3] * s - offset[1];
    if !(bx0.is_finite() && by0.is_finite() && bx1.is_finite() && by1.is_finite())
        || bx1 <= 0.0
        || bx0 >= wf
        || by1 <= 0.0
        || by0 >= hf
    {
        return ClipPathGpuData::Empty;
    }

    let raw = collect_edges(subpaths, scale, offset, 0.0, hf);
    if raw.is_empty() {
        return ClipPathGpuData::Empty;
    }

    let mut edges = Vec::with_capacity(raw.len());
    for e in raw {
        let (cy0, mut cx0) = if e.y_top < 0.0 {
            (0.0, e.x_at(0.0))
        } else {
            (e.y_top, e.x_top)
        };
        let (cy1, mut cx1) = if e.y_bot > hf {
            (hf, e.x_at(hf))
        } else {
            (e.y_bot, e.x_bot)
        };
        if !(cx0.is_finite() && cy0.is_finite() && cx1.is_finite() && cy1.is_finite()) {
            continue;
        }
        // Edges wholly to the right of the target never contribute to winding.
        if cx0 >= wf && cx1 >= wf {
            continue;
        }
        // Edges wholly to the left of the target contribute constant winding
        // across every column; clamping keeps their coordinates finite and
        // bit-identical for opposite-winding pairs.
        if cx0 <= 0.0 && cx1 <= 0.0 {
            cx0 = -1.0;
            cx1 = -1.0;
        } else if cx0.abs() > GPU_F32_LIMIT || cx1.abs() > GPU_F32_LIMIT {
            return ClipPathGpuData::FallbackCpu;
        }
        let y0 = cy0 as f32;
        let y1 = cy1 as f32;
        if y1 <= y0 {
            continue;
        }
        let x0 = cx0 as f32;
        let x1 = cx1 as f32;
        if !((x1 - x0) / (y1 - y0)).is_finite() {
            // Nearly-horizontal edge whose `f32` slope overflows: skip if
            // sub-picopixel in height, otherwise fall back to `f64` CPU.
            if (y1 - y0) < 1e-12 {
                continue;
            }
            return ClipPathGpuData::FallbackCpu;
        }
        edges.push(ClipPathGpuEdge {
            x0,
            y0,
            x1,
            y1,
            dir: e.dir,
        });
    }

    if edges.is_empty() {
        return ClipPathGpuData::Empty;
    }
    ClipPathGpuData::Path { fill_rule, edges }
}
