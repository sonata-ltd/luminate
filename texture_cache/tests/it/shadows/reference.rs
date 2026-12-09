//! Independent brute-force supersampled `f64` 2D Gaussian convolution and
//! compositing reference for CSS `box-shadow` scenes.
//!
//! Shares no geometry or shadow evaluation code with `iced_animate` or
//! `iced_texture_cache`: computes CSS Backgrounds 3 §7.1.1 spread radii,
//! supersampled rounded-rectangle coverage, separable `f64` Gaussian
//! convolution on a sub-pixel grid, border-box knockout / clipping, back-to-front
//! premultiplied stacking, and blending in `luminate_testkit::space::Space`.
#![allow(clippy::many_single_char_names, clippy::cast_possible_wrap)]

use iced::Color;
use iced_animate::__internal::dither::{self, Storage};
use iced_animate::Corners;
use iced_animate::shadow::BoxShadowList;
use luminate_testkit::space::Space;

/// Rounded rectangle in device pixels (`[left, top, right, bottom]`, radii
/// `[tl, tr, br, bl]` each `[rx, ry]`).
#[derive(Debug, Clone, Copy)]
pub(super) struct RefRect {
    pub(super) rect: [f64; 4],
    pub(super) radii: [[f64; 2]; 4],
}

/// CSS Backgrounds 3 §5.5 radius overlap normalisation in `f64`.
fn normalise_radii(w: f64, h: f64, raw: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    let mut r = raw.map(|c| [c[0].max(0.0), c[1].max(0.0)]);
    if w <= 0.0 || h <= 0.0 {
        return [[0.0; 2]; 4];
    }
    let ratios = [
        r[0][0] + r[1][0],
        r[3][0] + r[2][0],
        r[0][1] + r[3][1],
        r[1][1] + r[2][1],
    ];
    let mut factor = 1.0_f64;
    if ratios[0] > w {
        factor = factor.min(w / ratios[0]);
    }
    if ratios[1] > w {
        factor = factor.min(w / ratios[1]);
    }
    if ratios[2] > h {
        factor = factor.min(h / ratios[2]);
    }
    if ratios[3] > h {
        factor = factor.min(h / ratios[3]);
    }
    if factor < 1.0 {
        for c in &mut r {
            c[0] *= factor;
            c[1] *= factor;
        }
    }
    r
}

/// CSS Backgrounds 3 §7.1.1 spread shape in `f64`.
fn spread_shape(border: &RefRect, offset: [f64; 2], spread: f64, inset: bool) -> Option<RefRect> {
    let [l, t, r, b] = border.rect;
    let w = r - l;
    let h = b - t;
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let d = if inset { -spread } else { spread };
    let nl = l + offset[0] - d;
    let nt = t + offset[1] - d;
    let nr = r + offset[0] + d;
    let nb = b + offset[1] + d;
    let nw = nr - nl;
    let nh = nb - nt;
    if nw <= 0.0 || nh <= 0.0 {
        return None;
    }
    let base = normalise_radii(w, h, border.radii);
    let adjust = |rad: f64| -> f64 {
        if d > 0.0 {
            if rad <= 0.0 {
                0.0
            } else if rad < d {
                let t = rad / d - 1.0;
                rad + d * (1.0 + t * t * t)
            } else {
                rad + d
            }
        } else {
            (rad + d).max(0.0)
        }
    };
    let adjusted = base.map(|c| c.map(adjust));
    Some(RefRect {
        rect: [nl, nt, nr, nb],
        radii: normalise_radii(nw, nh, adjusted),
    })
}

/// Exact point-in-rounded-rectangle membership in `f64`.
fn point_in_rounded_rect(shape: &RefRect, x: f64, y: f64) -> bool {
    let [l, t, r, b] = shape.rect;
    if x < l || x > r || y < t || y > b {
        return false;
    }
    let [tl, tr, br, bl] = shape.radii;
    if tl[0] > 0.0 && tl[1] > 0.0 && x < l + tl[0] && y < t + tl[1] {
        let dx = (l + tl[0] - x) / tl[0];
        let dy = (t + tl[1] - y) / tl[1];
        if dx * dx + dy * dy > 1.0 {
            return false;
        }
    }
    if tr[0] > 0.0 && tr[1] > 0.0 && x > r - tr[0] && y < t + tr[1] {
        let dx = (x - (r - tr[0])) / tr[0];
        let dy = (t + tr[1] - y) / tr[1];
        if dx * dx + dy * dy > 1.0 {
            return false;
        }
    }
    if br[0] > 0.0 && br[1] > 0.0 && x > r - br[0] && y > b - br[1] {
        let dx = (x - (r - br[0])) / br[0];
        let dy = (y - (b - br[1])) / br[1];
        if dx * dx + dy * dy > 1.0 {
            return false;
        }
    }
    if bl[0] > 0.0 && bl[1] > 0.0 && x < l + bl[0] && y > b - bl[1] {
        let dx = (l + bl[0] - x) / bl[0];
        let dy = (y - (b - bl[1])) / bl[1];
        if dx * dx + dy * dy > 1.0 {
            return false;
        }
    }
    true
}

/// Horizontal cross-section `[x_left, x_right]` of `shape` at row `y`
/// (`shape.rect[1] <= y <= shape.rect[3]`) in `f64`.
fn row_span(shape: &RefRect, y: f64) -> (f64, f64) {
    let [l, t, r, b] = shape.rect;
    let [tl, tr, br, bl] = shape.radii;
    let inset = |dy: f64, rx: f64, ry: f64| -> f64 {
        if dy <= 0.0 {
            rx
        } else if dy >= ry {
            0.0
        } else {
            let u = (ry - dy) / ry;
            rx * (1.0 - (1.0 - u * u).max(0.0).sqrt())
        }
    };
    let xl = if tl[0] > 0.0 && tl[1] > 0.0 && y < t + tl[1] {
        l + inset(y - t, tl[0], tl[1])
    } else if bl[0] > 0.0 && bl[1] > 0.0 && y > b - bl[1] {
        l + inset(b - y, bl[0], bl[1])
    } else {
        l
    };
    let xr = if tr[0] > 0.0 && tr[1] > 0.0 && y < t + tr[1] {
        r - inset(y - t, tr[0], tr[1])
    } else if br[0] > 0.0 && br[1] > 0.0 && y > b - br[1] {
        r - inset(b - y, br[0], br[1])
    } else {
        r
    };
    (xl, xr)
}

/// High-accuracy `f64` area coverage of `shape` over square `[cx - half, cx + half] ×
/// [cy - half, cy + half]`, using exact fast paths for wholly inside/outside
/// cells and exact 1D horizontal-interval quadrature across `slices` rows for
/// boundary cells.
fn cell_coverage(shape: &RefRect, cx: f64, cy: f64, half: f64, slices: usize) -> f64 {
    let [l, t, r, b] = shape.rect;
    let x0 = cx - half;
    let x1 = cx + half;
    let y0 = cy - half;
    let y1 = cy + half;
    if x1 <= l || x0 >= r || y1 <= t || y0 >= b {
        return 0.0;
    }
    let c00 = point_in_rounded_rect(shape, x0, y0);
    let c10 = point_in_rounded_rect(shape, x1, y0);
    let c01 = point_in_rounded_rect(shape, x0, y1);
    let c11 = point_in_rounded_rect(shape, x1, y1);
    // Rounded rectangles are convex: if all four corners are inside, the whole
    // cell is inside.
    if c00 && c10 && c01 && c11 {
        return 1.0;
    }
    // If all four corners are outside and the cell sits strictly outside a
    // corner ellipse quadrant, the cell cannot intersect the convex shape.
    if !c00 && !c10 && !c01 && !c11 {
        let corners = [
            (l, t, shape.radii[0], true, true),
            (r, t, shape.radii[1], false, true),
            (r, b, shape.radii[2], false, false),
            (l, b, shape.radii[3], true, false),
        ];
        for (ex, ey, rad, left, top) in corners {
            if rad[0] <= 0.0 || rad[1] <= 0.0 {
                continue;
            }
            let ecx = if left { ex + rad[0] } else { ex - rad[0] };
            let ecy = if top { ey + rad[1] } else { ey - rad[1] };
            let qx = if left { x1 } else { x0 };
            let qy = if top { y1 } else { y0 };
            let in_x = if left { qx <= ecx } else { qx >= ecx };
            let in_y = if top { qy <= ecy } else { qy >= ecy };
            if in_x && in_y {
                let dx = (qx - ecx) / rad[0];
                let dy = (qy - ecy) / rad[1];
                if dx * dx + dy * dy >= 1.0 {
                    return 0.0;
                }
            }
        }
    }
    let ya = y0.max(t);
    let yb = y1.min(b);
    if yb <= ya {
        return 0.0;
    }
    let dy = (yb - ya) / slices as f64;
    let mut area = 0.0_f64;
    for sy in 0..slices {
        let y = ya + (sy as f64 + 0.5) * dy;
        let (xl, xr) = row_span(shape, y);
        let lo = xl.max(x0);
        let hi = xr.min(x1);
        if hi > lo {
            area += (hi - lo) * dy;
        }
    }
    (area / (4.0 * half * half)).clamp(0.0, 1.0)
}

fn sub_for_sigma(sigma: f64) -> usize {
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

/// Brute-force supersampled `f64` 2D Gaussian convolution of `shape` over
/// `[0..w) × [0..h)` (pixel centres at `i + 0.5, j + 0.5`).
fn convolve_shape_grid(shape: &RefRect, w: usize, h: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 1e-4 {
        let mut out = vec![0.0; w * h];
        for j in 0..h {
            for i in 0..w {
                out[j * w + i] = cell_coverage(shape, i as f64 + 0.5, j as f64 + 0.5, 0.5, 128);
            }
        }
        return out;
    }

    let sub = sub_for_sigma(sigma);
    let inv_sub = 1.0 / sub as f64;
    let sigma_sub = sigma * sub as f64;
    let radius_sub = (5.0 * sigma_sub).ceil() as usize;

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

    let half_cell = 0.5 * inv_sub;
    let mut mask = vec![0.0_f64; pw * ph];
    for py in 0..ph {
        let cy = (py as f64 - radius_sub as f64 + 0.5) * inv_sub;
        let row_off = py * pw;
        for px in 0..pw {
            let cx = (px as f64 - radius_sub as f64 + 0.5) * inv_sub;
            mask[row_off + px] = cell_coverage(shape, cx, cy, half_cell, 12);
        }
    }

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

fn color_in_space(color: Color, space: Space) -> [f64; 4] {
    [
        space.of_encoded(f64::from(color.r)),
        space.of_encoded(f64::from(color.g)),
        space.of_encoded(f64::from(color.b)),
        f64::from(color.a),
    ]
}

fn premul_over(src: [f64; 4], dst: [f64; 4]) -> [f64; 4] {
    let inv = 1.0 - src[3];
    [
        src[0] + dst[0] * inv,
        src[1] + dst[1] * inv,
        src[2] + dst[2] * inv,
        src[3] + dst[3] * inv,
    ]
}

fn quantise_shadow_pass(
    premul: [f64; 4],
    flat: bool,
    x: i32,
    y: i32,
    anchor: [i32; 2],
    space: Space,
) -> [f64; 4] {
    if premul[3] <= 0.0 {
        return [0.0; 4];
    }
    let noise = (!flat).then(|| {
        let u = (x - anchor[0]).rem_euclid(64);
        let v = (y - anchor[1]).rem_euclid(64);
        [0, 1, 2, 3].map(|ch| dither::noise(u, v, ch))
    });
    let storage = match space {
        Space::Encoded => Storage::AsComputed,
        Space::Linear => Storage::Srgb,
    };
    let q = dither::quantise(premul.map(|v| v as f32), noise, storage);
    [
        space.of_encoded(f64::from(q[0]) / 255.0),
        space.of_encoded(f64::from(q[1]) / 255.0),
        space.of_encoded(f64::from(q[2]) / 255.0),
        f64::from(q[3]) / 255.0,
    ]
}

fn composite_outer_pass(
    dst: [f64; 4],
    outer_grids: &[([f64; 4], Vec<f64>)],
    idx: usize,
    outer_mask: f64,
    pos: [i32; 2],
    anchor: [i32; 2],
    space: Space,
) -> [f64; 4] {
    if outer_mask <= 0.0 || outer_grids.is_empty() {
        return dst;
    }
    let mut acc = [0.0_f64; 4];
    let mut flat = (outer_mask - 1.0).abs() <= 1e-9;
    for (col, grid) in outer_grids {
        let a_sh = grid[idx].clamp(0.0, 1.0);
        if a_sh > 1e-6 && a_sh < 1.0 - 1e-6 {
            flat = false;
        }
        let src_a = (col[3] * a_sh).clamp(0.0, 1.0);
        if src_a > 0.0 {
            acc = premul_over([col[0] * src_a, col[1] * src_a, col[2] * src_a, src_a], acc);
        }
    }
    let masked = acc.map(|v| v * outer_mask);
    let stored = quantise_shadow_pass(masked, flat, pos[0], pos[1], anchor, space);
    premul_over(stored, dst)
}

fn composite_inset_pass(
    dst: [f64; 4],
    inset_grids: &[([f64; 4], Option<Vec<f64>>)],
    idx: usize,
    cov: f64,
    pos: [i32; 2],
    anchor: [i32; 2],
    space: Space,
) -> [f64; 4] {
    if cov <= 0.0 || inset_grids.is_empty() {
        return dst;
    }
    let mut acc = [0.0_f64; 4];
    let mut flat = (cov - 1.0).abs() <= 1e-9;
    for (col, grid) in inset_grids {
        let a_shadow = match grid {
            Some(g) => (1.0 - g[idx]).clamp(0.0, 1.0),
            None => 1.0,
        };
        if a_shadow > 1e-6 && a_shadow < 1.0 - 1e-6 {
            flat = false;
        }
        let src_a = (col[3] * a_shadow).clamp(0.0, 1.0);
        if src_a > 0.0 {
            acc = premul_over([col[0] * src_a, col[1] * src_a, col[2] * src_a, src_a], acc);
        }
    }
    let masked = acc.map(|v| v * cov);
    let stored = quantise_shadow_pass(masked, flat, pos[0], pos[1], anchor, space);
    premul_over(stored, dst)
}

/// Renders a complete `Layer` box-shadow scene in `f64`:
/// 1. Opaque `bg`,
/// 2. Outer shadows in reverse CSS order (first in list on top) masked by
///    `1 - box_cov`, quantised with the deterministic blue-noise dither,
/// 3. Optional `box_fill` (opaque or translucent) masked by `box_cov`,
/// 4. Inset shadows in reverse CSS order masked by `box_cov`, quantised with
///    the deterministic blue-noise dither.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_box_shadow_scene_f64(
    width: usize,
    height: usize,
    scale: f64,
    bg: Color,
    border_logical: iced::Rectangle,
    corners: Corners,
    box_fill: Option<Color>,
    shadows: &BoxShadowList,
    space: Space,
) -> Vec<u8> {
    let raw_radii = corners.radii().map(|c| [f64::from(c[0]), f64::from(c[1])]);
    let norm_logical = normalise_radii(
        f64::from(border_logical.width),
        f64::from(border_logical.height),
        raw_radii,
    );
    let border = RefRect {
        rect: [
            f64::from(border_logical.x) * scale,
            f64::from(border_logical.y) * scale,
            (f64::from(border_logical.x) + f64::from(border_logical.width)) * scale,
            (f64::from(border_logical.y) + f64::from(border_logical.height)) * scale,
        ],
        radii: norm_logical.map(|c| [c[0] * scale, c[1] * scale]),
    };
    let anchor = [
        (border.rect[0].round() as i64).rem_euclid(64) as i32,
        (border.rect[1].round() as i64).rem_euclid(64) as i32,
    ];

    let n = width * height;
    let mut box_cov = vec![0.0_f64; n];
    for j in 0..height {
        for i in 0..width {
            box_cov[j * width + i] =
                cell_coverage(&border, i as f64 + 0.5, j as f64 + 0.5, 0.5, 128);
        }
    }

    let mut outer_grids = Vec::new();
    let mut inset_grids = Vec::new();
    for s in shadows.shadows().iter().rev() {
        if s.is_invisible() {
            continue;
        }
        let offset = [
            f64::from(s.offset().x) * scale,
            f64::from(s.offset().y) * scale,
        ];
        let spread = f64::from(s.spread()) * scale;
        let sigma = f64::from(s.sigma()) * scale;
        let col = color_in_space(s.color(), space);
        let shape = spread_shape(&border, offset, spread, s.is_inset());
        if s.is_inset() {
            let grid = shape.map(|sh| convolve_shape_grid(&sh, width, height, sigma));
            inset_grids.push((col, grid));
        } else if let Some(sh) = shape {
            let grid = convolve_shape_grid(&sh, width, height, sigma);
            outer_grids.push((col, grid));
        }
    }

    let bg_col = color_in_space(bg, space);
    let bg_pre = [
        bg_col[0] * bg_col[3],
        bg_col[1] * bg_col[3],
        bg_col[2] * bg_col[3],
        bg_col[3],
    ];
    let fill_col = box_fill.map(|c| color_in_space(c, space));

    let mut rgba = Vec::with_capacity(n * 4);
    for (idx, &cov) in box_cov.iter().enumerate() {
        let pos = [(idx % width) as i32, (idx / width) as i32];
        let mut dst =
            composite_outer_pass(bg_pre, &outer_grids, idx, 1.0 - cov, pos, anchor, space);
        if let Some(fill) = fill_col
            && cov > 0.0
        {
            let src_a = (fill[3] * cov).clamp(0.0, 1.0);
            dst = premul_over(
                [fill[0] * src_a, fill[1] * src_a, fill[2] * src_a, src_a],
                dst,
            );
        }
        dst = composite_inset_pass(dst, &inset_grids, idx, cov, pos, anchor, space);

        let r = (space.to_encoded(dst[0].clamp(0.0, 1.0)) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        let g = (space.to_encoded(dst[1].clamp(0.0, 1.0)) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        let b = (space.to_encoded(dst[2].clamp(0.0, 1.0)) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        let a = (dst[3].clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba.extend_from_slice(&[r, g, b, a]);
    }
    rgba
}
