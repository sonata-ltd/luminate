// Analytic rounded-rectangle box-shadow shader: mirrors
// `iced_animate::__internal::shadow` (`animate/src/shadow/eval.rs`) and
// `iced_animate::__internal::geometry` (`animate/src/geometry.rs`) operation
// for operation.
//
// Evaluates an arbitrary-length back-to-front list of `ShadowTerm`s in a
// single render-pass draw using hardware `PREMULTIPLIED_ALPHA_BLENDING`, with
// border-box knockout (outer shadows) or border-box clip (inset shadows) and
// target-aware blue-noise dithering.

struct Params {
    quad: vec4<f32>,         // tight quad in device px: [l, t, r, b]
    hole: vec4<f32>,         // conservative opaque/empty inner hole: [l, t, r, b]
    ref_target: vec4<f32>,   // [ref_x, ref_y, 2.0 / target_w, 2.0 / target_h]
    border_rect: vec4<f32>,  // border_box relative to ref: [l, t, r, b]
    border_r01: vec4<f32>,   // border_box radii: [tl.x, tl.y, tr.x, tr.y]
    border_r23: vec4<f32>,   // border_box radii: [br.x, br.y, bl.x, bl.y]
    anchor_pad: vec4<f32>,   // [dither_ax, dither_ay, 0.0, 0.0]
    info: vec4<u32>,         // [term_count, term_base, flags, 0]
}

struct ShadowTerm {
    rect: vec4<f32>,         // spread_shape rect relative to ref: [l, t, r, b]
    r01: vec4<f32>,          // spread_shape radii: [tl.x, tl.y, tr.x, tr.y]
    r23: vec4<f32>,          // spread_shape radii: [br.x, br.y, bl.x, bl.y]
    color: vec4<f32>,        // unpremultiplied [r, g, b, a] in target blend space
    sigma: f32,              // Gaussian sigma in device pixels
    flags: u32,              // bit 0: collapsed, bit 1: sharp, bit 2: square
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;

@group(1) @binding(0) var<storage, read> terms: array<ShadowTerm>;
@group(1) @binding(1) var blue_noise: texture_2d<f32>;

const SQRT_2: f32 = 1.41421356;
const FRAC_1_SQRT_PI: f32 = 0.5641896;
const BOX_FILTER_MAX_SIGMA: f32 = 4.0;
const BLUR_OUTSET_SIGMAS: f32 = 3.5;
const MAX_CORNER_BAND_SAMPLES: u32 = 20u;
const DIAGONAL: f32 = 0.70710677;
const SQUARE_CORNER: f32 = 0.00000095367431640625;
const OPAQUE: f32 = 0.999755859375;

const FLAG_DITHER: u32 = 1u;
const FLAG_SRGB8: u32 = 2u;
const FLAG_UNORM8: u32 = 4u;
const FLAG_BORDER_CORNERS: u32 = 8u;
const FLAG_INSET: u32 = 16u;
const FLAG_HOLLOW: u32 = 32u;

const TERM_COLLAPSED: u32 = 1u;
const TERM_SHARP: u32 = 2u;
const TERM_SQUARE: u32 = 4u;

struct VertexOut { @builtin(position) position: vec4<f32> }

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    var q = params.quad;
    if (params.info.z & FLAG_HOLLOW) != 0u {
        let strip = vid / 6u;
        if strip == 0u {
            q = vec4<f32>(params.quad.x, params.quad.y, params.quad.z, params.hole.y);
        } else if strip == 1u {
            q = vec4<f32>(params.quad.x, params.hole.w, params.quad.z, params.quad.w);
        } else if strip == 2u {
            q = vec4<f32>(params.quad.x, params.hole.y, params.hole.x, params.hole.w);
        } else {
            q = vec4<f32>(params.hole.z, params.hole.y, params.quad.z, params.hole.w);
        }
    }
    let v = vid % 6u;
    let x = select(q.x, q.z, v == 1u || v == 3u || v == 4u);
    let y = select(q.y, q.w, v == 2u || v == 4u || v == 5u);
    return VertexOut(vec4<f32>(
        x * params.ref_target.z - 1.0,
        1.0 - y * params.ref_target.w,
        0.0,
        1.0,
    ));
}

// --- Analytic elliptical rounded-rect coverage (matches animate/src/geometry.rs) ---

fn band_area(along: vec2<f32>, centre: f32, ra: f32, across: vec2<f32>, edge: f32, rb: f32) -> f32 {
    let start = max(along.x, centre - ra * DIAGONAL);
    let end = min(along.y, centre);
    let w0 = max(across.x, edge);
    let w1 = across.y;
    if end <= start || w1 <= w0 { return 0.0; }
    let us = (centre - start) / ra;
    let deepest = edge + rb * us * us / (1.0 + sqrt(max(1.0 - us * us, 0.0)));
    if deepest <= w0 { return 0.0; }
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
    if x.y <= edge.x || x.x >= centre.x || y.y <= edge.y || y.x >= centre.y { return 0.0; }
    let k = centre - rad * DIAGONAL;
    let sx = max(min(x.y, k.x) - max(x.x, edge.x), 0.0);
    let sy = max(min(y.y, k.y) - max(y.x, edge.y), 0.0);
    return sx * sy
        + band_area(x, centre.x, rad.x, y, edge.y, rad.y)
        + band_area(y, centre.y, rad.y, x, edge.x, rad.x);
}

fn rect_coverage_unit(p: vec2<f32>, r: vec4<f32>) -> f32 {
    return clamp(min(p.x + 0.5, r.z) - max(p.x - 0.5, r.x), 0.0, 1.0)
        * clamp(min(p.y + 0.5, r.w) - max(p.y - 0.5, r.y), 0.0, 1.0);
}

fn rounded_rect_coverage(p: vec2<f32>, cr: vec4<f32>, r01: vec4<f32>, r23: vec4<f32>) -> f32 {
    var cover = rect_coverage_unit(p, cr);
    if cover <= 0.0 { return 0.0; }
    let max_l_rx = max(r01.x, r23.z);
    let max_r_rx = max(r01.z, r23.x);
    let max_t_ry = max(r01.y, r01.w);
    let max_b_ry = max(r23.y, r23.w);
    if (p.x - 0.5 >= cr.x + max_l_rx && p.x + 0.5 <= cr.z - max_r_rx)
        || (p.y - 0.5 >= cr.y + max_t_ry && p.y + 0.5 <= cr.w - max_b_ry) {
        return cover;
    }
    let xp = vec2<f32>(p.x - 0.5, p.x + 0.5);
    let xn = vec2<f32>(-(p.x + 0.5), -(p.x - 0.5));
    let yp = vec2<f32>(p.y - 0.5, p.y + 0.5);
    let yn = vec2<f32>(-(p.y + 0.5), -(p.y - 0.5));
    let tl = r01.xy;
    if min(tl.x, tl.y) > SQUARE_CORNER { cover -= corner_cut(xp, yp, vec2<f32>(cr.x, cr.y), tl); }
    let tr = r01.zw;
    if min(tr.x, tr.y) > SQUARE_CORNER { cover -= corner_cut(xn, yp, vec2<f32>(-cr.z, cr.y), tr); }
    let br = r23.xy;
    if min(br.x, br.y) > SQUARE_CORNER { cover -= corner_cut(xn, yn, vec2<f32>(-cr.z, -cr.w), br); }
    let bl = r23.zw;
    if min(bl.x, bl.y) > SQUARE_CORNER { cover -= corner_cut(xp, yn, vec2<f32>(cr.x, -cr.w), bl); }
    return clamp(cover, 0.0, 1.0);
}

// --- Closed-form Gaussian rounded-rect shadow (matches animate/src/shadow/eval.rs) ---

// Abramowitz & Stegun 7.1.28: zero exp(), max error 3e-7, exact saturation at a >= 6.0.
fn erf_approx_nonneg(a: f32) -> f32 {
    const C1: f32 = 0.07052308;
    const C2: f32 = 0.042282014;
    const C3: f32 = 0.009270527;
    const C4: f32 = 0.0001520143;
    const C5: f32 = 0.0002765672;
    const C6: f32 = 0.0000430638;
    let x = min(a, 6.0);
    let t = 1.0 + x * (C1 + x * (C2 + x * (C3 + x * (C4 + x * (C5 + x * C6)))));
    let t2 = t * t;
    let t4 = t2 * t2;
    let t8 = t4 * t4;
    let t16 = t8 * t8;
    return 1.0 - 1.0 / t16;
}

fn erf_antiderivative(u: f32) -> f32 {
    let a = abs(u);
    if a >= 6.0 { return a; }
    return a * erf_approx_nonneg(a) + FRAC_1_SQRT_PI * exp(-a * a);
}

fn cdf_edge_large(a: f32, inv_s: f32) -> f32 {
    let mag = 0.5 * erf_approx_nonneg(abs(a) * inv_s);
    return select(mag, -mag, a < 0.0);
}

fn cdf_edge_with(a: f32, sigma: f32, s: f32, inv_s: f32) -> f32 {
    if sigma < BOX_FILTER_MAX_SIGMA {
        if a == 0.0 { return 0.0; }
        let b = abs(a);
        let u_minus = (b - 0.5) * inv_s;
        var mag: f32 = 0.5;
        if u_minus < 6.0 {
            let u_plus = (b + 0.5) * inv_s;
            let f_plus = erf_antiderivative(u_plus);
            let f_minus = erf_antiderivative(u_minus);
            mag = clamp(0.5 * s * (f_plus - f_minus), 0.0, 0.5);
        }
        return select(mag, -mag, a < 0.0);
    }
    return cdf_edge_large(a, inv_s);
}

fn cdf_interval_with(p: f32, lo: f32, hi: f32, sigma: f32, s: f32, inv_s: f32) -> f32 {
    if hi <= lo { return 0.0; }
    return clamp(cdf_edge_with(p - lo, sigma, s, inv_s) - cdf_edge_with(p - hi, sigma, s, inv_s), 0.0, 1.0);
}

fn corner_x_inset(dy: f32, rx: f32, ry: f32) -> f32 {
    if dy <= 0.0 { return rx; }
    if dy >= ry { return 0.0; }
    let w = dy / ry;
    if w < 0.5 {
        return rx * (1.0 - sqrt(max(w * (2.0 - w), 0.0)));
    }
    let u = (ry - dy) / ry;
    return rx * (u * u) / (1.0 + sqrt(max(1.0 - u * u, 0.0)));
}

fn row_x_left(rect: vec4<f32>, r01: vec4<f32>, r23: vec4<f32>, y: f32) -> f32 {
    let l = rect.x;
    let t = rect.y;
    let b = rect.w;
    let tl = r01.xy;
    let bl = r23.zw;
    if tl.x > 0.0 && tl.y > 0.0 && y < t + tl.y {
        return l + corner_x_inset(y - t, tl.x, tl.y);
    } else if bl.x > 0.0 && bl.y > 0.0 && y > b - bl.y {
        return l + corner_x_inset(b - y, bl.x, bl.y);
    }
    return l;
}

fn row_x_right(rect: vec4<f32>, r01: vec4<f32>, r23: vec4<f32>, y: f32) -> f32 {
    let t = rect.y;
    let r = rect.z;
    let b = rect.w;
    let tr = r01.zw;
    let br = r23.xy;
    if tr.x > 0.0 && tr.y > 0.0 && y < t + tr.y {
        return r - corner_x_inset(y - t, tr.x, tr.y);
    } else if br.x > 0.0 && br.y > 0.0 && y > b - br.y {
        return r - corner_x_inset(b - y, br.x, br.y);
    }
    return r;
}

fn band_sample_count(rect: vec4<f32>, r01: vec4<f32>, r23: vec4<f32>, a: f32, c: f32, sigma: f32) -> u32 {
    let xl_a = row_x_left(rect, r01, r23, a);
    let xr_a = row_x_right(rect, r01, r23, a);
    let xl_c = row_x_left(rect, r01, r23, c);
    let xr_c = row_x_right(rect, r01, r23, c);
    let dx = max(abs(xl_a - xl_c), abs(xr_c - xr_a));
    let dy = c - a;
    let scale = max(sigma, 0.5);
    let metric = max(dx / scale, 0.5 * dy / scale);
    return u32(clamp(ceil(2.0 + 1.5 * metric), 3.0, f32(MAX_CORNER_BAND_SAMPLES)));
}

fn integrate_band(
    rect: vec4<f32>,
    r01: vec4<f32>,
    r23: vec4<f32>,
    p: vec2<f32>,
    sigma: f32,
    s: f32,
    inv_s: f32,
    reach: f32,
    is_top: bool,
    a: f32,
    c: f32,
    left_curved: bool,
    right_curved: bool,
) -> f32 {
    if c <= a { return 0.0; }
    let l = rect.x;
    let r = rect.z;
    if !left_curved && !right_curved {
        let y_cov = cdf_interval_with(p.y, a, c, sigma, s, inv_s);
        if p.x >= l + reach && p.x <= r - reach {
            return y_cov;
        }
        return y_cov * cdf_interval_with(p.x, l, r, sigma, s, inv_s);
    }

    let n = band_sample_count(rect, r01, r23, a, c, sigma);
    let y_sign = select(-1.0, 1.0, is_top);
    let anchor = select(rect.w, rect.y, is_top);
    let v_start = select(c, a, is_top);
    let v_end = select(a, c, is_top);
    let s0 = sqrt(max((v_start - anchor) * y_sign, 0.0));
    let s1 = sqrt(max((v_end - anchor) * y_sign, 0.0));
    let ds = (s1 - s0) / f32(n);

    let cdf_l_const = select(cdf_edge_with(p.x - l, sigma, s, inv_s), 0.5, p.x >= l + reach);
    let cdf_r_const = select(cdf_edge_with(p.x - r, sigma, s, inv_s), -0.5, p.x <= r - reach);

    var cdf_prev = cdf_edge_with((p.y - v_start) * y_sign, sigma, s, inv_s);
    var acc: f32 = 0.0;
    for (var k = 0u; k < n; k = k + 1u) {
        let sk = s0 + f32(k) * ds;
        let is_last = k + 1u == n;
        let sk1 = select(s0 + f32(k + 1u) * ds, s1, is_last);
        let v_next = select(anchor + y_sign * sk1 * sk1, v_end, is_last);
        let cdf_next = cdf_edge_with((p.y - v_next) * y_sign, sigma, s, inv_s);
        let w = cdf_prev - cdf_next;
        if w > 0.0 {
            let s_mid = 0.5 * (sk + sk1);
            let y_mid = anchor + y_sign * s_mid * s_mid;
            var cdf_l = cdf_l_const;
            if left_curved {
                let x_l = row_x_left(rect, r01, r23, y_mid);
                cdf_l = cdf_edge_with(p.x - x_l, sigma, s, inv_s);
            }
            var cdf_r = cdf_r_const;
            if right_curved {
                let x_r = row_x_right(rect, r01, r23, y_mid);
                cdf_r = cdf_edge_with(p.x - x_r, sigma, s, inv_s);
            }
            acc += w * clamp(cdf_l - cdf_r, 0.0, 1.0);
        }
        cdf_prev = cdf_next;
    }
    return acc;
}

fn rounded_rect_shadow(term: ShadowTerm, p: vec2<f32>) -> f32 {
    let l = term.rect.x;
    let t = term.rect.y;
    let r = term.rect.z;
    let b = term.rect.w;
    if !(r > l && b > t) { return 0.0; }
    if (term.flags & TERM_SHARP) != 0u {
        return rounded_rect_coverage(p, term.rect, term.r01, term.r23);
    }
    let sigma = term.sigma;
    // Defensive guard mirroring `eval.rs`: an infinitely diffused finite shape
    // has zero density everywhere (`gpu.rs` clamps finite sigmas to `1e35`).
    if !(sigma <= 1e35) { return 0.0; }

    let reach = 0.5 + BLUR_OUTSET_SIGMAS * sigma;
    if p.x <= l - reach || p.x >= r + reach || p.y <= t - reach || p.y >= b + reach {
        return 0.0;
    }

    let s = sigma * SQRT_2;
    let inv_s = 1.0 / s;

    if (term.flags & TERM_SQUARE) != 0u {
        if p.x >= l + reach && p.x <= r - reach && p.y >= t + reach && p.y <= b - reach {
            return 1.0;
        }
        return clamp(
            cdf_interval_with(p.x, l, r, sigma, s, inv_s)
                * cdf_interval_with(p.y, t, b, sigma, s, inv_s),
            0.0,
            1.0,
        );
    }

    let tl = term.r01.xy;
    let tr = term.r01.zw;
    let br = term.r23.xy;
    let bl = term.r23.zw;
    let tl_active = tl.x > 1e-4 && tl.y > 1e-4;
    let tr_active = tr.x > 1e-4 && tr.y > 1e-4;
    let br_active = br.x > 1e-4 && br.y > 1e-4;
    let bl_active = bl.x > 1e-4 && bl.y > 1e-4;
    let tl_rx = select(0.0, tl.x, tl_active);
    let tl_ry = select(0.0, tl.y, tl_active);
    let tr_rx = select(0.0, tr.x, tr_active);
    let tr_ry = select(0.0, tr.y, tr_active);
    let br_rx = select(0.0, br.x, br_active);
    let br_ry = select(0.0, br.y, br_active);
    let bl_rx = select(0.0, bl.x, bl_active);
    let bl_ry = select(0.0, bl.y, bl_active);

    let max_l_rx = max(tl_rx, bl_rx);
    let max_r_rx = max(tr_rx, br_rx);
    if p.x >= l + max_l_rx + reach && p.x <= r - max_r_rx - reach {
        if p.y >= t + reach && p.y <= b - reach {
            return 1.0;
        }
        return cdf_interval_with(p.y, t, b, sigma, s, inv_s);
    }

    let y_top = min(t + max(tl_ry, tr_ry), b);
    let y_bot = max(b - max(bl_ry, br_ry), t);
    var top_end = y_top;
    var bot_start = y_bot;
    if y_top > y_bot {
        let mid = 0.5 * (y_top + y_bot);
        top_end = mid;
        bot_start = mid;
    }

    let win_lo = p.y - reach;
    let win_hi = p.y + reach;

    var total: f32 = 0.0;
    if bot_start > top_end && win_hi > top_end && win_lo < bot_start {
        let mid_y = cdf_interval_with(p.y, top_end, bot_start, sigma, s, inv_s);
        if p.x >= l + reach && p.x <= r - reach {
            total += mid_y;
        } else {
            total += mid_y * cdf_interval_with(p.x, l, r, sigma, s, inv_s);
        }
    }
    for (var band = 0u; band < 2u; band = band + 1u) {
        let is_top = band == 0u;
        let ba = select(max(bot_start, win_lo), max(t, win_lo), is_top);
        let bc = select(min(b, win_hi), min(top_end, win_hi), is_top);
        if bc > ba {
            let bl_active_rx = select(
                select(bl_rx, max(bl_rx, tl_rx), ba < t + tl_ry),
                select(tl_rx, max(tl_rx, bl_rx), bc > b - bl_ry),
                is_top,
            );
            let br_active_rx = select(
                select(br_rx, max(br_rx, tr_rx), ba < t + tr_ry),
                select(tr_rx, max(tr_rx, br_rx), bc > b - br_ry),
                is_top,
            );
            let left_curved = bl_active_rx > 0.0 && p.x < l + bl_active_rx + reach;
            let right_curved = br_active_rx > 0.0 && p.x > r - br_active_rx - reach;
            total += integrate_band(
                term.rect, term.r01, term.r23, p, sigma, s, inv_s, reach, is_top, ba, bc,
                left_curved, right_curved,
            );
        }
    }
    return clamp(total, 0.0, 1.0);
}

// --- Blue-noise dithering & target-aware output (matches shader/gradient.wgsl) ---

fn encode_srgb(l: f32) -> f32 {
    return select(1.055 * pow(l, 1.0 / 2.4) - 0.055, l * 12.92, l <= 0.0031308);
}

fn decode_srgb(e: f32) -> f32 {
    return select(pow((e + 0.055) / 1.055, 2.4), e / 12.92, e <= 0.04045);
}

fn noise_ch(uv: vec2<i32>, ch: i32) -> f32 {
    let a = textureLoad(blue_noise, (uv + vec2<i32>(13 * ch, 7 * ch)) & vec2<i32>(63), 0).r * 255.0;
    let b = textureLoad(blue_noise, (uv + vec2<i32>(13 * ch + 19, 7 * ch + 32)) & vec2<i32>(63), 0).r * 255.0;
    return (a + b + 1.0) / 256.0 - 1.0;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let flags = params.info.z;
    let p_rel = floor(in.position.xy) + vec2<f32>(0.5) - params.ref_target.xy;

    var box_cov: f32;
    if (flags & FLAG_BORDER_CORNERS) != 0u {
        box_cov = rounded_rect_coverage(p_rel, params.border_rect, params.border_r01, params.border_r23);
    } else {
        box_cov = rect_coverage_unit(p_rel, params.border_rect);
    }

    let is_inset = (flags & FLAG_INSET) != 0u;
    let mask = select(1.0 - box_cov, box_cov, is_inset);
    if mask <= 0.0 { discard; }

    var acc = vec4<f32>(0.0);
    var flat = mask == 1.0;
    let count = params.info.x;
    let base = params.info.y;

    for (var i = 0u; i < count; i = i + 1u) {
        let term = terms[base + i];
        var a_shadow: f32;
        if is_inset {
            if (term.flags & TERM_COLLAPSED) != 0u {
                a_shadow = 1.0;
            } else {
                a_shadow = clamp(1.0 - rounded_rect_shadow(term, p_rel), 0.0, 1.0);
            }
        } else {
            if (term.flags & TERM_COLLAPSED) != 0u {
                a_shadow = 0.0;
            } else {
                a_shadow = rounded_rect_shadow(term, p_rel);
            }
        }
        if a_shadow > 0.0 && a_shadow < 1.0 {
            flat = false;
        }
        let src_a = clamp(term.color.a * a_shadow, 0.0, 1.0);
        if src_a > 0.0 {
            let inv = 1.0 - src_a;
            acc = vec4<f32>(term.color.rgb * src_a + acc.rgb * inv, src_a + acc.a * inv);
        }
    }

    let c = acc * mask;
    let a_raw = clamp(c.a, 0.0, 1.0);
    if a_raw <= 0.0 { discard; }

    let do_dither = (flags & FLAG_DITHER) != 0u && !flat;
    let is_srgb8 = (flags & FLAG_SRGB8) != 0u;
    let is_unorm8 = (flags & FLAG_UNORM8) != 0u;
    var n = vec4<f32>(0.0);
    if do_dither && (is_srgb8 || is_unorm8) {
        let uv = vec2<i32>(floor(in.position.xy)) - vec2<i32>(params.anchor_pad.xy);
        n = vec4<f32>(noise_ch(uv, 0), noise_ch(uv, 1), noise_ch(uv, 2), noise_ch(uv, 3));
    }
    if is_srgb8 || is_unorm8 {
        let qa = select(clamp(floor(a_raw * 255.0 + n.a + 0.5), 0.0, 255.0), 255.0, a_raw >= OPAQUE);
        if qa <= 0.0 { discard; }
        let a_out = qa / 255.0;
        let rgb = clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        if is_srgb8 {
            let cap = select(floor(encode_srgb(a_out) * 255.0), 255.0, qa >= 255.0);
            let enc = vec3<f32>(encode_srgb(rgb.r), encode_srgb(rgb.g), encode_srgb(rgb.b));
            let q = clamp(floor(enc * 255.0 + n.rgb + 0.5), vec3<f32>(0.0), vec3<f32>(cap));
            return vec4<f32>(decode_srgb(q.r / 255.0), decode_srgb(q.g / 255.0), decode_srgb(q.b / 255.0), a_out);
        }
        let q = clamp(floor(rgb * 255.0 + n.rgb + 0.5), vec3<f32>(0.0), vec3<f32>(qa));
        return vec4<f32>(q / 255.0, a_out);
    }
    let a_out = select(a_raw, 1.0, a_raw >= OPAQUE);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(a_out)), a_out);
}
