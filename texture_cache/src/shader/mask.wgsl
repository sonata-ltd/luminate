// Direct GPU CSS `clip-path` and `mask` single-channel (`R8Unorm`) coverage
// shader (`mask/gpu.rs`).
//
// Evaluates:
// - Analytic elliptical rounded-rectangle clip paths (`inset()`, `circle()`,
//   `ellipse()`), matching `iced_animate::geometry::coverage` operation for
//   operation.
// - Band-accelerated, seam-free `NonZero` and `EvenOdd` vector/polygon clip
//   paths with exact analytic fast paths for interior/exterior and simple
//   single-edge pixels, plus 32-slice coincident-merging scanline integration
//   for multi-edge, abutting, coincident, and self-intersecting pixels.
// - CSS `mask` stacks (`MaskLayer` gradients, `GradientMix`, `Image`, `None`,
//   `MaskMode::{Alpha, Luminance}`, `MaskClip::{BorderBox, NoClip}`,
//   `MaskRepeat::{Repeat, NoRepeat, Space, Round}`, and bottom-to-top
//   Porter-Duff `MaskComposite::{Add, Subtract, Intersect, Exclude}`).

struct MaskParams {
    // [clip_mode, fill_rule, band_count, band_table_offset]
    // clip_mode: 0 = None (1.0), 1 = Empty (0.0), 2 = RoundedRect, 3 = Path
    // fill_rule: 0 = NonZero, 1 = EvenOdd
    clip_info: vec4<u32>,
    // Rounded-rect bounds [left, top, right, bottom] in target-local device px.
    clip_rect: vec4<f32>,
    // Rounded-rect corner radii [tl_x, tl_y, tr_x, tr_y] in device px.
    clip_radii01: vec4<f32>,
    // Rounded-rect corner radii [br_x, br_y, bl_x, bl_y] in device px.
    clip_radii23: vec4<f32>,
    // Border-box bounds [min_x, min_y, max_x, max_y] in target-local device px.
    border_box_dev: vec4<f32>,
    // [inv_scale, 0.0, 0.0, 0.0]
    scale_info: vec4<f32>,
    // [layer_count, layer_table_offset, prev_mode, 0]
    // prev_mode:
    //   0 = start fresh (bottommost layer ignores its composite op)
    //   1 = fold onto `prev_mask` accumulator
    mask_info: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: MaskParams;
@group(0) @binding(1) var<storage, read> data: array<vec4<f32>>;

@group(1) @binding(0) var mask_image: texture_2d<f32>;
@group(1) @binding(1) var prev_mask: texture_2d<f32>;

const CLIP_NONE: u32 = 0u;
const CLIP_EMPTY: u32 = 1u;
const CLIP_ROUNDED_RECT: u32 = 2u;
const CLIP_PATH: u32 = 3u;

const BAND_HEIGHT: u32 = 16u;
const LAYER_STRIDE: u32 = 3u;
const TERM_HEADER_LEN: u32 = 6u;
const SEG_LEN: u32 = 4u;

const LAYER_NONE: u32 = 0u;
const LAYER_GRADIENT: u32 = 1u;
const LAYER_IMAGE: u32 = 2u;

const DIAGONAL: f32 = 0.70710677;
const SQUARE_CORNER: f32 = 0.00000095367431640625;
const DEGREES: f32 = 57.29577951308232;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

// --- Analytic elliptical rounded-rect coverage (matches iced_animate::geometry) ---

fn band_area(along: vec2<f32>, centre: f32, ra: f32, across: vec2<f32>, edge: f32, rb: f32) -> f32 {
    let start = max(along.x, centre - ra * DIAGONAL);
    let end = min(along.y, centre);
    let w0 = max(across.x, edge);
    let w1 = across.y;
    if end <= start || w1 <= w0 {
        return 0.0;
    }
    let us = (centre - start) / ra;
    let deepest = edge + rb * us * us / (1.0 + sqrt(max(1.0 - us * us, 0.0)));
    if deepest <= w0 {
        return 0.0;
    }
    var outer = start;
    if deepest > w1 {
        let b1 = clamp((w1 - edge) / rb, 0.0, 2.0);
        outer = clamp(centre - ra * sqrt(max(b1 * (2.0 - b1), 0.0)), start, end);
    }
    let b0 = clamp((w0 - edge) / rb, 0.0, 2.0);
    let inner = min(centre - ra * sqrt(max(b0 * (2.0 - b0), 0.0)), end);
    var area = (w1 - w0) * (outer - start);
    if inner > outer {
        let mid = 0.5 * (outer + inner);
        let half = 0.5 * (inner - outer);
        let nodes = vec3<f32>(-0.7745967, 0.0, 0.7745967);
        let weights = vec3<f32>(0.5555556, 0.8888889, 0.5555556);
        var sum = 0.0;
        for (var k = 0; k < 3; k = k + 1) {
            let u = (centre - (mid + half * nodes[k])) / ra;
            let arc = clamp(edge + rb * u * u / (1.0 + sqrt(max(1.0 - u * u, 0.0))), w0, w1);
            sum += weights[k] * (arc - w0);
        }
        area += half * sum;
    }
    return area;
}

fn corner_cut(x: vec2<f32>, y: vec2<f32>, edge: vec2<f32>, rad: vec2<f32>) -> f32 {
    let centre = edge + rad;
    if x.y <= edge.x || x.x >= centre.x || y.y <= edge.y || y.x >= centre.y {
        return 0.0;
    }
    let k = centre - rad * DIAGONAL;
    let sx = max(min(x.y, k.x) - max(x.x, edge.x), 0.0);
    let sy = max(min(y.y, k.y) - max(y.x, edge.y), 0.0);
    return sx * sy
        + band_area(x, centre.x, rad.x, y, edge.y, rad.y)
        + band_area(y, centre.y, rad.y, x, edge.x, rad.x);
}

fn clip_rounded_rect_coverage(px: f32, py: f32) -> f32 {
    let r = params.clip_rect;
    let x0 = px;
    let y0 = py;
    let x1 = px + 1.0;
    let y1 = py + 1.0;
    if x1 <= r.x || x0 >= r.z || y1 <= r.y || y0 >= r.w {
        return 0.0;
    }
    var cover = clamp(min(x1, r.z) - max(x0, r.x), 0.0, 1.0)
        * clamp(min(y1, r.w) - max(y0, r.y), 0.0, 1.0);
    if cover <= 0.0 {
        return 0.0;
    }
    let tl = params.clip_radii01.xy;
    let tr = params.clip_radii01.zw;
    let br = params.clip_radii23.xy;
    let bl = params.clip_radii23.zw;
    let max_l = max(tl.x, bl.x);
    let max_r = max(tr.x, br.x);
    let max_t = max(tl.y, tr.y);
    let max_b = max(br.y, bl.y);
    if (y0 >= r.y + max_t && y1 <= r.w - max_b && x0 >= r.x && x1 <= r.z)
        || (x0 >= r.x + max_l && x1 <= r.z - max_r && y0 >= r.y && y1 <= r.w) {
        return 1.0;
    }
    let xp = vec2<f32>(x0, x1);
    let xn = vec2<f32>(-x1, -x0);
    let yp = vec2<f32>(y0, y1);
    let yn = vec2<f32>(-y1, -y0);
    if min(tl.x, tl.y) > SQUARE_CORNER {
        cover -= corner_cut(xp, yp, vec2<f32>(r.x, r.y), tl);
    }
    if min(tr.x, tr.y) > SQUARE_CORNER {
        cover -= corner_cut(xn, yp, vec2<f32>(-r.z, r.y), tr);
    }
    if min(br.x, br.y) > SQUARE_CORNER {
        cover -= corner_cut(xn, yn, vec2<f32>(-r.z, -r.w), br);
    }
    if min(bl.x, bl.y) > SQUARE_CORNER {
        cover -= corner_cut(xp, yn, vec2<f32>(r.x, -r.w), bl);
    }
    return clamp(cover, 0.0, 1.0);
}

// --- Band-accelerated seam-free polygon / vector path coverage ---

fn inside_winding(w: i32, fill_rule: u32) -> bool {
    if fill_rule == 0u {
        return w != 0;
    }
    return (w & 1) != 0;
}

fn clip_path_coverage(px: f32, py: f32) -> f32 {
    let band_count = params.clip_info.z;
    if band_count == 0u {
        return 0.0;
    }
    let band_idx = min(u32(max(py, 0.0)) / BAND_HEIGHT, band_count - 1u);
    let band = data[params.clip_info.w + band_idx];
    let edge_offset = u32(band.x + 0.5);
    let edge_count = u32(band.y + 0.5);
    if edge_count == 0u {
        return 0.0;
    }

    let fill_rule = params.clip_info.y;
    let py1 = py + 1.0;
    let px1 = px + 1.0;

    var w_full_left: i32 = 0;
    var crossing_count: u32 = 0u;
    var partial_left_count: u32 = 0u;
    var single_dir: i32 = 0;
    var single_h: f32 = 0.0;
    var single_area: f32 = 0.0;
    var single_left_dir: i32 = 0;
    var single_left_h: f32 = 0.0;
    var split_y: f32 = 0.0;
    var split_w_top: i32 = 0;
    var split_w_bot: i32 = 0;
    var split_ok: bool = false;

    for (var i = 0u; i < edge_count; i = i + 1u) {
        let e = data[edge_offset + i];
        let down = e.y < e.w;
        let xa = select(e.z, e.x, down);
        let ya = select(e.w, e.y, down);
        let xb = select(e.x, e.z, down);
        let yb = select(e.y, e.w, down);
        let dir = select(-1, 1, down);

        if yb <= py || ya >= py1 {
            continue;
        }
        if min(xa, xb) >= px1 {
            continue;
        }

        let y0 = max(ya, py);
        let y1 = min(yb, py1);
        let slope = (xb - xa) / (yb - ya);
        let x0 = select(xa + (y0 - ya) * slope, xa, y0 == ya);
        let x1 = select(xa + (y1 - ya) * slope, xb, y1 == yb);
        let sx_min = min(x0, x1);
        let sx_max = max(x0, x1);
        if sx_min >= px1 {
            continue;
        }

        let has_top_break = ya > py && ya < py1;
        let has_bot_break = yb > py && yb < py1;
        let has_y_break = has_top_break || has_bot_break;
        if sx_max <= px {
            if !has_y_break {
                w_full_left += dir;
            } else {
                if !has_top_break && has_bot_break {
                    if partial_left_count == 0u {
                        split_y = yb;
                        split_w_top = dir;
                        split_w_bot = 0;
                        split_ok = true;
                    } else if split_ok && yb == split_y {
                        split_w_top += dir;
                    } else {
                        split_ok = false;
                    }
                } else if has_top_break && !has_bot_break {
                    if partial_left_count == 0u {
                        split_y = ya;
                        split_w_top = 0;
                        split_w_bot = dir;
                        split_ok = true;
                    } else if split_ok && ya == split_y {
                        split_w_bot += dir;
                    } else {
                        split_ok = false;
                    }
                } else {
                    split_ok = false;
                }
                partial_left_count += 1u;
                single_left_dir = dir;
                single_left_h = y1 - y0;
            }
            continue;
        }

        crossing_count += 1u;
        single_dir = dir;
        if crossing_count == 1u {
            single_h = y1 - y0;
            let dx = sx_max - sx_min;
            if dx <= 1e-7 {
                single_area = clamp(px1 - 0.5 * (sx_min + sx_max), 0.0, 1.0);
            } else {
                let t_l = clamp((px - sx_min) / dx, 0.0, 1.0);
                let t_r = clamp((px1 - sx_min) / dx, 0.0, 1.0);
                let cx_a = max(sx_min, px);
                let cx_b = min(sx_max, px1);
                single_area = t_l + (t_r - t_l) * (px1 - 0.5 * (cx_a + cx_b));
            }
        }
    }

    // Fast Path 1: constant winding across the entire pixel.
    if crossing_count == 0u && partial_left_count == 0u {
        return select(0.0, 1.0, inside_winding(w_full_left, fill_rule));
    }

    // Fast Path 2a: single crossing edge (full or partial height), no partial left edges.
    if crossing_count == 1u && partial_left_count == 0u {
        let in_left = inside_winding(w_full_left, fill_rule);
        let in_right = inside_winding(w_full_left + single_dir, fill_rule);
        let right_area = single_h * single_area;
        return clamp(
            select(0.0, 1.0 - right_area, in_left) + select(0.0, right_area, in_right),
            0.0,
            1.0,
        );
    }

    // Fast Path 2b: no crossing edges and all partial left edges share one Y split
    // (covers cubic vertices, hole horizontal edges, and abutting horizontal seams)
    // or a single interior partial-Y left edge.
    if crossing_count == 0u {
        if split_ok {
            let h_top = clamp(split_y - py, 0.0, 1.0);
            let in_top = inside_winding(w_full_left + split_w_top, fill_rule);
            let in_bot = inside_winding(w_full_left + split_w_bot, fill_rule);
            return clamp(
                select(0.0, h_top, in_top) + select(0.0, 1.0 - h_top, in_bot),
                0.0,
                1.0,
            );
        }
        if partial_left_count == 1u {
            let in_base = inside_winding(w_full_left, fill_rule);
            let in_part = inside_winding(w_full_left + single_left_dir, fill_rule);
            return clamp(
                select(0.0, 1.0 - single_left_h, in_base) + select(0.0, single_left_h, in_part),
                0.0,
                1.0,
            );
        }
    }

    // Exact Path 3: 32 horizontal scanline slices with exact coincident merging.
    // Guarantees zero seams on abutting opposite-winding edges and zero phantom
    // bars on coincident EvenOdd edges.
    var total_cov: f32 = 0.0;
    for (var s = 0u; s < 32u; s = s + 1u) {
        let sy = py + (f32(s) + 0.5) * 0.03125;
        var w_left: i32 = 0;
        var k: u32 = 0u;
        var overflow: bool = false;
        var xs: array<f32, 16>;
        var ds: array<i32, 16>;

        for (var i = 0u; i < edge_count; i = i + 1u) {
            let e = data[edge_offset + i];
            let down = e.y < e.w;
            let xa = select(e.z, e.x, down);
            let ya = select(e.w, e.y, down);
            let xb = select(e.x, e.z, down);
            let yb = select(e.y, e.w, down);
            let dir = select(-1, 1, down);

            if sy < ya || sy >= yb {
                continue;
            }
            if min(xa, xb) >= px1 {
                continue;
            }
            let ix = xa + (sy - ya) * (xb - xa) / (yb - ya);
            if ix <= px {
                w_left += dir;
            } else if ix < px1 {
                var merged = false;
                for (var j = 0u; j < k; j = j + 1u) {
                    if xs[j] == ix {
                        ds[j] += dir;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    if k < 16u {
                        var pos = k;
                        while pos > 0u && xs[pos - 1u] > ix {
                            xs[pos] = xs[pos - 1u];
                            ds[pos] = ds[pos - 1u];
                            pos = pos - 1u;
                        }
                        xs[pos] = ix;
                        ds[pos] = dir;
                        k += 1u;
                    } else {
                        overflow = true;
                    }
                }
            }
        }

        if !overflow {
            var w = w_left;
            var cur_x = px;
            var slice_cov: f32 = 0.0;
            for (var j = 0u; j < k; j = j + 1u) {
                let next_x = xs[j];
                if inside_winding(w, fill_rule) {
                    slice_cov += next_x - cur_x;
                }
                w += ds[j];
                cur_x = next_x;
            }
            if inside_winding(w, fill_rule) {
                slice_cov += px1 - cur_x;
            }
            total_cov += slice_cov;
        } else {
            // Extreme stress fallback: 16 horizontal point-in-polygon samples.
            var hits: f32 = 0.0;
            for (var m = 0u; m < 16u; m = m + 1u) {
                let sx = px + (f32(m) + 0.5) * 0.0625;
                var w: i32 = 0;
                for (var i = 0u; i < edge_count; i = i + 1u) {
                    let e = data[edge_offset + i];
                    let down = e.y < e.w;
                    let xa = select(e.z, e.x, down);
                    let ya = select(e.w, e.y, down);
                    let xb = select(e.x, e.z, down);
                    let yb = select(e.y, e.w, down);
                    let dir = select(-1, 1, down);
                    if sy < ya || sy >= yb || min(xa, xb) > sx {
                        continue;
                    }
                    let ix = xa + (sy - ya) * (xb - xa) / (yb - ya);
                    if ix <= sx {
                        w += dir;
                    }
                }
                if inside_winding(w, fill_rule) {
                    hits += 1.0;
                }
            }
            total_cov += hits * 0.0625;
        }
    }
    return clamp(total_cov * 0.03125, 0.0, 1.0);
}

// --- Point-sampled baked CSS gradient ramp evaluation (ramp.rs layout) ---

fn conic_angle(rel: vec2<f32>, from_deg: f32) -> f32 {
    let deg = atan2(rel.x, -rel.y) * DEGREES - from_deg;
    let w = deg - 360.0 * floor(deg / 360.0);
    return select(w, 0.0, w >= 360.0 || w < 0.0);
}

fn find_seg(seg_base: u32, seg_count: u32, t: f32) -> u32 {
    var lo = 0u;
    var hi = seg_count - 1u;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if t >= data[seg_base + mid * SEG_LEN].y {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn eval_gradient_term(term_base: u32, q: vec2<f32>) -> vec4<f32> {
    let h0 = data[term_base];
    let kind = u32(h0.x + 0.5);
    let seg_count = u32(h0.y + 0.5);
    let seg_base = u32(h0.z + 0.5);
    let geom = data[term_base + 1u];
    let span = data[term_base + 2u];
    let before = data[term_base + 3u];
    let after = data[term_base + 4u];

    if kind == 3u {
        // SOLID
        return before;
    }

    var u: f32 = 0.0;
    if kind == 0u {
        // LINEAR
        u = dot(q, geom.xy);
    } else if kind == 1u {
        // RADIAL (measured relative to reference radius r0 = geom.w)
        let d = vec2<f32>(geom.x, geom.y * geom.z);
        let p = vec2<f32>(q.x, q.y * geom.z);
        u = max((2.0 * dot(d, p) + dot(p, p)) / max(length(d + p) + geom.w, 1e-30), -geom.w);
    } else if kind == 2u {
        // ZERO_WIDTH
        u = abs(geom.x + q.x);
    } else {
        // CONIC (kind == 4u)
        let rel = geom.xy + q * geom.w;
        if rel.x == 0.0 && rel.y == 0.0 {
            u = 0.0;
        } else {
            u = conic_angle(rel, geom.z);
        }
    }

    let first = span.x;
    let last = span.y;
    if span.w > 0.5 {
        let period = span.z;
        if period > 0.0 {
            u = u - period * floor((u - first) / period);
            if u >= last || u < first {
                u = first;
            }
        }
    }

    if u < first {
        return before;
    }
    if seg_count == 0u || u > last || (u >= last && span.w <= 0.5) {
        return after;
    }
    let k = find_seg(seg_base, seg_count, u);
    let sb = seg_base + k * SEG_LEN;
    let s0 = data[sb];
    let c0 = data[sb + 1u];
    let c1 = data[sb + 2u];
    return mix(c0, c1, clamp((u - s0.x) * s0.z, 0.0, 1.0));
}

// --- CSS MaskList evaluation (tile mapping, bilinear image, Rec. 709, Porter-Duff) ---

fn map_axis(coord: f32, tile: f32, step: f32) -> f32 {
    if step <= 0.0 {
        if coord >= 0.0 && coord < tile {
            return clamp(coord / tile, 0.0, 1.0);
        }
        return -1.0;
    }
    var rem = coord - step * floor(coord / step);
    if rem >= step || rem < 0.0 {
        rem = 0.0;
    }
    if rem < tile {
        return clamp(rem / tile, 0.0, 1.0);
    }
    return -1.0;
}

fn sample_mask_image(uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(mask_image));
    let last = max(dims - vec2<i32>(1), vec2<i32>(0));
    let u = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let c = clamp(u * vec2<f32>(dims) - vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(last));
    let p0 = vec2<i32>(floor(c));
    let p1 = min(p0 + vec2<i32>(1), last);
    let f = c - vec2<f32>(p0);
    let c00 = textureLoad(mask_image, p0, 0);
    let c10 = textureLoad(mask_image, vec2<i32>(p1.x, p0.y), 0);
    let c01 = textureLoad(mask_image, vec2<i32>(p0.x, p1.y), 0);
    let c11 = textureLoad(mask_image, p1, 0);
    return clamp(mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn mask_value_srgb_premul(rgba: vec4<f32>, mode: u32) -> f32 {
    let a = clamp(rgba.a, 0.0, 1.0);
    if mode == 0u {
        return a;
    }
    let r = min(clamp(rgba.r, 0.0, 1.0), a);
    let g = min(clamp(rgba.g, 0.0, 1.0), a);
    let b = min(clamp(rgba.b, 0.0, 1.0), a);
    return clamp(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0, a);
}

fn combine_mask(op: u32, src: f32, dst: f32) -> f32 {
    let s = clamp(src, 0.0, 1.0);
    let d = clamp(dst, 0.0, 1.0);
    if op == 0u {
        // Add (source-over)
        return clamp(s + d * (1.0 - s), 0.0, 1.0);
    } else if op == 1u {
        // Subtract (source-out)
        return clamp(s * (1.0 - d), 0.0, 1.0);
    } else if op == 2u {
        // Intersect (source-in)
        return clamp(s * d, 0.0, 1.0);
    } else {
        // Exclude (xor)
        return clamp(s * (1.0 - d) + d * (1.0 - s), 0.0, 1.0);
    }
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) f32 {
    let px = floor(position.x);
    let py = floor(position.y);

    // 1. Evaluate clip-path coverage first so clipped-out pixels skip mask math.
    var clip_cov: f32 = 1.0;
    let clip_mode = params.clip_info.x;
    if clip_mode == CLIP_EMPTY {
        return 0.0;
    } else if clip_mode == CLIP_ROUNDED_RECT {
        clip_cov = clip_rounded_rect_coverage(px, py);
    } else if clip_mode == CLIP_PATH {
        clip_cov = clip_path_coverage(px, py);
    }
    if clip_cov <= 0.0 {
        return 0.0;
    }

    // 2. Evaluate MaskList stack (bottom-to-top).
    let layer_count = params.mask_info.x;
    let layer_table = params.mask_info.y;
    let prev_mode = params.mask_info.z;

    if layer_count == 0u && prev_mode == 0u {
        return clip_cov;
    }

    var acc: f32 = 0.0;
    if prev_mode != 0u {
        acc = textureLoad(prev_mask, vec2<i32>(i32(px), i32(py)), 0).r;
    }

    let p_dev = vec2<f32>(px + 0.5, py + 0.5);
    let inv_scale = params.scale_info.x;
    let bb = params.border_box_dev;
    let in_border_box = p_dev.x >= bb.x && p_dev.x < bb.z && p_dev.y >= bb.y && p_dev.y < bb.w;

    for (var i = 0u; i < layer_count; i = i + 1u) {
        let lb = layer_table + i * LAYER_STRIDE;
        let l0 = data[lb];
        let l1 = data[lb + 1u];
        let l2 = data[lb + 2u];

        let kind = u32(l0.x + 0.5);
        let mode = u32(l0.y + 0.5);
        let composite = u32(l0.z + 0.5);
        let clip_border = l0.w < 0.5;

        var src: f32 = 0.0;
        if kind != LAYER_NONE && (!clip_border || in_border_box) {
            let u = map_axis(l1.x + p_dev.x * inv_scale, l1.z, l2.x);
            let v = map_axis(l1.y + p_dev.y * inv_scale, l1.w, l2.y);
            if u >= 0.0 && v >= 0.0 {
                if kind == LAYER_IMAGE {
                    let rgba = sample_mask_image(vec2<f32>(u, v));
                    src = mask_value_srgb_premul(rgba, mode);
                } else {
                    // LAYER_GRADIENT (single Gradient or multi-term GradientMix)
                    let term_count = u32(l2.z + 0.5);
                    let term_offset = u32(l2.w + 0.5);
                    let tile_p = vec2<f32>(u * l1.z, v * l1.w);
                    var rgba = vec4<f32>(0.0);
                    for (var ti = 0u; ti < term_count; ti = ti + 1u) {
                        let tb = term_offset + ti * TERM_HEADER_LEN;
                        let weight = data[tb].w;
                        rgba += eval_gradient_term(tb, tile_p) * weight;
                    }
                    rgba = clamp(rgba, vec4<f32>(0.0), vec4<f32>(1.0));
                    src = mask_value_srgb_premul(rgba, mode);
                }
            }
        }

        if i == 0u && prev_mode == 0u {
            acc = src;
        } else {
            acc = combine_mask(composite, src, acc);
        }
    }

    return clamp(acc * clip_cov, 0.0, 1.0);
}
