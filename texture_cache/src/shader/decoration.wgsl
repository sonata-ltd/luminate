// Analytic device-space SDF decoration stroke shader: mirrors
// `iced_animate::__internal::decoration` (`animate/src/decoration/eval.rs`)
// operation for operation.
//
// Evaluates Solid, Double, Dotted, Dashed (up to 16 even-expanded segments),
// and G^2 sinusoidal Wavy lines with Butt, Round, and Square caps plus
// optional end-clipping in a single uniform-only render-pass draw using
// hardware `PREMULTIPLIED_ALPHA_BLENDING`. Zero storage buffers and zero
// textures are bound so this shader runs cleanly under WebGL2 / GLES 3.0
// downlevel limits.

struct Params {
    quad: vec4<f32>,       // tight quad in device px: [l, t, r, b]
    ref_target: vec4<f32>, // [ref_x, ref_y, 2.0 / target_w, 2.0 / target_h]
    origin_dir: vec4<f32>, // [proj_rel.x, proj_rel.y, dir.x, dir.y]
    geom0: vec4<f32>,      // [x_lo, x_hi, half_t, param0]
    geom1: vec4<f32>,      // [param1, phase, 0.0, 0.0]
    color: vec4<f32>,      // unpremultiplied [r, g, b, a_effective] in target blend space
    dash0: vec4<f32>,      // dash[0..4] in device pixels
    dash1: vec4<f32>,      // dash[4..8] in device pixels
    dash2: vec4<f32>,      // dash[8..12] in device pixels
    dash3: vec4<f32>,      // dash[12..16] in device pixels
    info: vec4<u32>,       // [style, cap, dash_len, flags]
}

@group(0) @binding(0) var<uniform> params: Params;

const STYLE_SOLID: u32 = 0u;
const STYLE_DOUBLE: u32 = 1u;
const STYLE_DOTTED: u32 = 2u;
const STYLE_DASHED: u32 = 3u;
const STYLE_WAVY: u32 = 4u;

const CAP_BUTT: u32 = 0u;
const CAP_ROUND: u32 = 1u;
const CAP_SQUARE: u32 = 2u;

const FLAG_CLIP_ENDS: u32 = 1u;

const WAVY_SEEDS: u32 = 9u;
const WAVY_NEWTON_ITERS: u32 = 3u;
const SQRT_2: f32 = 1.41421356;
const TAU: f32 = 6.283185307179586;
const OPAQUE: f32 = 0.999755859375;

struct VertexOut { @builtin(position) position: vec4<f32> }

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    let x = select(params.quad.x, params.quad.z, vid == 1u || vid == 3u || vid == 4u);
    let y = select(params.quad.y, params.quad.w, vid == 2u || vid == 4u || vid == 5u);
    return VertexOut(vec4<f32>(
        x * params.ref_target.z - 1.0,
        1.0 - y * params.ref_target.w,
        0.0,
        1.0,
    ));
}

fn stroke_coverage(dist: f32, half_t: f32) -> f32 {
    return clamp(min(dist + 0.5, half_t) - max(dist - 0.5, -half_t), 0.0, 1.0);
}

fn box_1d(x: f32, lo: f32, hi: f32) -> f32 {
    return clamp(min(x + 0.5, hi) - max(x - 0.5, lo), 0.0, 1.0);
}

fn segment_coverage(x: f32, y: f32, a: f32, b: f32, half_t: f32, cap: u32) -> f32 {
    if cap == CAP_BUTT {
        return box_1d(x, a, b) * stroke_coverage(abs(y), half_t);
    }
    if cap == CAP_SQUARE {
        return box_1d(x, a - half_t, b + half_t) * stroke_coverage(abs(y), half_t);
    }
    let cx = clamp(x, a, b);
    let dist = length(vec2<f32>(x - cx, y));
    return stroke_coverage(dist, half_t);
}

fn dash_pair(idx: u32) -> vec2<f32> {
    switch idx {
        case 0u: { return params.dash0.xy; }
        case 1u: { return params.dash0.zw; }
        case 2u: { return params.dash1.xy; }
        case 3u: { return params.dash1.zw; }
        case 4u: { return params.dash2.xy; }
        case 5u: { return params.dash2.zw; }
        case 6u: { return params.dash3.xy; }
        case 7u: { return params.dash3.zw; }
        default: { return vec2<f32>(0.0, 0.0); }
    }
}

fn dotted_coverage(
    x: f32,
    y: f32,
    x_lo: f32,
    x_hi: f32,
    half_t: f32,
    pitch: f32,
    phase: f32,
    cap: u32,
    clip_ends: bool,
) -> f32 {
    const EPS: f32 = 0.0001;
    if pitch <= 0.0 || cap == CAP_BUTT || abs(y) > half_t + 0.5 {
        return 0.0;
    }
    if clip_ends {
        let k = round((x + phase) / pitch);
        let dot_x = k * pitch - phase;
        let c0 = segment_coverage(x, y, dot_x, dot_x, half_t, cap);
        let k_nbr = select(k - 1.0, k + 1.0, x > dot_x);
        let nbr_x = k_nbr * pitch - phase;
        let c1 = segment_coverage(x, y, nbr_x, nbr_x, half_t, cap);
        return min(c0 + c1, 1.0);
    }
    let inset_lo = x_lo + half_t;
    let inset_hi = x_hi - half_t;
    if inset_hi <= inset_lo {
        let mid = 0.5 * (x_lo + x_hi);
        return segment_coverage(x, y, mid, mid, half_t, cap);
    }
    let k_min = ceil((inset_lo + phase) / pitch - EPS);
    let k_max = floor((inset_hi + phase) / pitch + EPS);
    if k_min > k_max {
        return 0.0;
    }
    let k = clamp(round((x + phase) / pitch), k_min, k_max);
    let dot_x = k * pitch - phase;
    let c0 = segment_coverage(x, y, dot_x, dot_x, half_t, cap);
    let k_nbr = select(k - 1.0, k + 1.0, x > dot_x);
    if k_nbr >= k_min && k_nbr <= k_max {
        let nbr_x = k_nbr * pitch - phase;
        let c1 = segment_coverage(x, y, nbr_x, nbr_x, half_t, cap);
        return min(c0 + c1, 1.0);
    }
    return c0;
}

fn dashed_coverage(
    x: f32,
    y: f32,
    x_lo: f32,
    x_hi: f32,
    half_t: f32,
    period: f32,
    phase: f32,
    dash_len: u32,
    cap: u32,
    clip_ends: bool,
) -> f32 {
    if period <= 0.0 || abs(y) > half_t + 0.5 {
        return 0.0;
    }
    let pair_count = min(dash_len, 16u) / 2u;

    if cap == CAP_BUTT {
        if x < x_lo - 0.5 || x > x_hi + 0.5 {
            return 0.0;
        }
        let sy = stroke_coverage(abs(y), half_t);
        if period < 0.25 {
            var on_sum: f32 = 0.0;
            for (var p: u32 = 0u; p < pair_count; p = p + 1u) {
                on_sum += dash_pair(p).x;
            }
            let duty = clamp(on_sum / period, 0.0, 1.0);
            return duty * box_1d(x, x_lo, x_hi) * sy;
        }
        let cyc_lo = floor((x - 0.5 + phase) / period);
        let cyc_hi = floor((x + 0.5 + phase) / period);
        var x_cov: f32 = 0.0;
        for (var step: u32 = 0u; step < 6u; step = step + 1u) {
            let cyc = cyc_lo + f32(step);
            if cyc > cyc_hi {
                break;
            }
            var cursor = cyc * period - phase;
            for (var p: u32 = 0u; p < pair_count; p = p + 1u) {
                let seg = dash_pair(p);
                let on_len = seg.x;
                let off_len = seg.y;
                let raw_a = cursor;
                let raw_b = cursor + on_len;
                cursor += on_len + off_len;
                if on_len > 0.0 {
                    let a = max(raw_a, x_lo);
                    let b = min(raw_b, x_hi);
                    if b > a {
                        x_cov += box_1d(x, a, b);
                    }
                }
            }
        }
        return min(x_cov, 1.0) * sy;
    }

    let x_anchor = select(clamp(x, x_lo, x_hi), x, clip_ends);
    let cyc0 = floor((x_anchor + phase) / period);
    var acc: f32 = 0.0;

    for (var dc_i: i32 = -1; dc_i <= 1; dc_i = dc_i + 1) {
        let dc = f32(dc_i);
        var cursor = (cyc0 + dc) * period - phase;
        for (var p: u32 = 0u; p < pair_count; p = p + 1u) {
            let seg = dash_pair(p);
            let on_len = seg.x;
            let off_len = seg.y;
            let raw_a = cursor;
            let raw_b = cursor + on_len;
            cursor += on_len + off_len;

            if clip_ends {
                let c = segment_coverage(x, y, raw_a, raw_b, half_t, cap);
                acc = max(acc, c);
            } else if on_len == 0.0 {
                if raw_a >= x_lo - 0.0001 && raw_a <= x_hi + 0.0001 {
                    let c = segment_coverage(x, y, raw_a, raw_a, half_t, cap);
                    acc = max(acc, c);
                }
            } else {
                let a = max(raw_a, x_lo);
                let b = min(raw_b, x_hi);
                if b > a {
                    let c = segment_coverage(x, y, a, b, half_t, cap);
                    acc = max(acc, c);
                }
            }
        }
    }
    return acc;
}

fn wavy_dist_sq(t: f32, x: f32, y: f32, amp: f32, omega: f32, phi: f32) -> f32 {
    let dx = t - x;
    let dy = amp * sin(omega * t + phi) - y;
    return dx * dx + dy * dy;
}

fn wavy_closest(
    x: f32,
    y: f32,
    amp: f32,
    omega: f32,
    phi: f32,
    w_lo: f32,
    w_hi: f32,
    max_step: f32,
) -> vec2<f32> {
    if w_hi <= w_lo {
        let d2 = wavy_dist_sq(w_lo, x, y, amp, omega, phi);
        return vec2<f32>(w_lo, d2);
    }

    var best_t = w_lo;
    var best_d2 = wavy_dist_sq(w_lo, x, y, amp, omega, phi);
    let span = w_hi - w_lo;
    let inv_intervals = 1.0 / f32(WAVY_SEEDS - 1u);

    for (var i: u32 = 0u; i < WAVY_SEEDS; i = i + 1u) {
        var t = w_lo + f32(i) * inv_intervals * span;
        var d2 = wavy_dist_sq(t, x, y, amp, omega, phi);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }

        for (var iter: u32 = 0u; iter < WAVY_NEWTON_ITERS; iter = iter + 1u) {
            let theta = omega * t + phi;
            let s = sin(theta);
            let c = cos(theta);
            let ft = amp * s;
            let df = amp * omega * c;
            let dy = ft - y;
            let dx = t - x;
            let g1 = dx + dy * df;
            let g2 = 1.0 + df * df - omega * omega * dy * ft;

            var accepted = false;
            if g2 > 0.0001 {
                let step = clamp(g1 / g2, -max_step, max_step);
                let cand = clamp(t - step, w_lo, w_hi);
                let cand_d2 = wavy_dist_sq(cand, x, y, amp, omega, phi);
                if cand_d2 < d2 {
                    t = cand;
                    d2 = cand_d2;
                    accepted = true;
                }
            }
            if !accepted {
                let gn_step = clamp(g1 / (1.0 + df * df), -max_step, max_step);
                let cand = clamp(t - gn_step, w_lo, w_hi);
                let cand_d2 = wavy_dist_sq(cand, x, y, amp, omega, phi);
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

    return vec2<f32>(best_t, best_d2);
}

fn wavy_endpoint_frame(
    x: f32,
    y: f32,
    t_e: f32,
    out_sign: f32,
    amp: f32,
    omega: f32,
    phi: f32,
) -> vec2<f32> {
    let theta = omega * t_e + phi;
    let s = sin(theta);
    let c = cos(theta);
    let ce_y = amp * s;
    let slope = amp * omega * c;
    let inv_len = 1.0 / sqrt(1.0 + slope * slope);
    let tx = inv_len;
    let ty = slope * inv_len;
    let ox = out_sign * tx;
    let oy = out_sign * ty;
    let nx = -ty;
    let ny = tx;
    let dx = x - t_e;
    let dy = y - ce_y;
    let along_out = dx * ox + dy * oy;
    let perp_d = abs(dx * nx + dy * ny);
    return vec2<f32>(along_out, perp_d);
}

fn wavy_near_endpoint(best_t: f32, t_e: f32, amp: f32, omega: f32, phi: f32) -> bool {
    let dx = abs(best_t - t_e);
    if dx <= 0.00001 {
        return true;
    }
    if dx >= 0.75 {
        return false;
    }
    let dy = amp * sin(omega * best_t + phi) - amp * sin(omega * t_e + phi);
    return dx * dx + dy * dy < 0.5625;
}

fn wavy_coverage(
    x: f32,
    y: f32,
    x_lo: f32,
    x_hi: f32,
    half_t: f32,
    amp: f32,
    omega: f32,
    phi: f32,
    cap: u32,
    clip_ends: bool,
) -> f32 {
    let y_margin = select(
        amp + half_t + 1.0,
        amp + half_t * SQRT_2 + 1.0,
        cap == CAP_SQUARE && !clip_ends,
    );
    var x_margin: f32;
    if clip_ends {
        x_margin = 0.5;
    } else if cap == CAP_SQUARE {
        x_margin = half_t * SQRT_2 + 0.5;
    } else {
        x_margin = half_t + 0.5;
    }

    if omega <= 0.0 || abs(y) > y_margin || x < x_lo - x_margin || x > x_hi + x_margin {
        return 0.0;
    }

    let lambda = TAU / omega;
    let r_full = half_t + 0.75;
    let max_step = 0.25 * lambda;

    var has_curve = false;
    var best_t = x_lo;
    var best_d2: f32 = 0.0;
    if clip_ends {
        let r = min(r_full, 0.5 * lambda);
        let closest = wavy_closest(x, y, amp, omega, phi, x - r, x + r, max_step);
        has_curve = true;
        best_t = closest.x;
        best_d2 = closest.y;
    } else {
        let a = max(x - r_full, x_lo);
        let b = min(x + r_full, x_hi);
        if b >= a {
            var w_lo = a;
            var w_hi = b;
            if b - a > lambda {
                w_lo = clamp(x - 0.5 * lambda, a, b - lambda);
                w_hi = w_lo + lambda;
            }
            let closest = wavy_closest(x, y, amp, omega, phi, w_lo, w_hi, max_step);
            has_curve = true;
            best_t = closest.x;
            best_d2 = closest.y;
        }
    }

    var cov = select(0.0, stroke_coverage(sqrt(best_d2), half_t), has_curve);

    if clip_ends || cap == CAP_ROUND {
        return cov;
    }

    if cap == CAP_SQUARE {
        let cap_reach = half_t * SQRT_2 + 0.5;
        if x >= x_lo - cap_reach && x <= x_lo + cap_reach {
            let frame = wavy_endpoint_frame(x, y, x_lo, -1.0, amp, omega, phi);
            let cap_cov = box_1d(frame.x, 0.0, half_t) * stroke_coverage(frame.y, half_t);
            cov = max(cov, cap_cov);
        }
        if x >= x_hi - cap_reach && x <= x_hi + cap_reach {
            let frame = wavy_endpoint_frame(x, y, x_hi, 1.0, amp, omega, phi);
            let cap_cov = box_1d(frame.x, 0.0, half_t) * stroke_coverage(frame.y, half_t);
            cov = max(cov, cap_cov);
        }
        return cov;
    }

    if !has_curve {
        return 0.0;
    }

    if wavy_near_endpoint(best_t, x_lo, amp, omega, phi) {
        let frame = wavy_endpoint_frame(x, y, x_lo, -1.0, amp, omega, phi);
        cov *= clamp(0.5 - frame.x, 0.0, 1.0);
    }
    if wavy_near_endpoint(best_t, x_hi, amp, omega, phi) {
        let frame = wavy_endpoint_frame(x, y, x_hi, 1.0, amp, omega, phi);
        cov *= clamp(0.5 - frame.x, 0.0, 1.0);
    }
    return cov;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let x_lo = params.geom0.x;
    let x_hi = params.geom0.y;
    let half_t = params.geom0.z;
    if half_t <= 0.0 || x_hi <= x_lo {
        discard;
    }

    let p_rel = floor(in.position.xy) + vec2<f32>(0.5) - params.ref_target.xy;
    let q = p_rel - params.origin_dir.xy;
    let dir = params.origin_dir.zw;
    let x = q.x * dir.x + q.y * dir.y;
    let y = -q.x * dir.y + q.y * dir.x;

    let param0 = params.geom0.w;
    let param1 = params.geom1.x;
    let phase = params.geom1.y;
    let style = params.info.x;
    let cap = params.info.y;
    let dash_len = params.info.z;
    let clip_ends = (params.info.w & FLAG_CLIP_ENDS) != 0u;

    var cov: f32 = 0.0;
    switch style {
        case STYLE_SOLID: {
            if clip_ends {
                cov = stroke_coverage(abs(y), half_t);
            } else {
                cov = segment_coverage(x, y, x_lo, x_hi, half_t, cap);
            }
        }
        case STYLE_DOUBLE: {
            let sep = param0;
            var c0: f32;
            var c1: f32;
            if clip_ends {
                c0 = stroke_coverage(abs(y - sep), half_t);
                c1 = stroke_coverage(abs(y + sep), half_t);
            } else {
                c0 = segment_coverage(x, y - sep, x_lo, x_hi, half_t, cap);
                c1 = segment_coverage(x, y + sep, x_lo, x_hi, half_t, cap);
            }
            cov = min(c0 + c1, 1.0);
        }
        case STYLE_DOTTED: {
            cov = dotted_coverage(x, y, x_lo, x_hi, half_t, param0, phase, cap, clip_ends);
        }
        case STYLE_DASHED: {
            cov = dashed_coverage(x, y, x_lo, x_hi, half_t, param1, phase, dash_len, cap, clip_ends);
        }
        case STYLE_WAVY: {
            cov = wavy_coverage(x, y, x_lo, x_hi, half_t, param0, param1, phase, cap, clip_ends);
        }
        default: {
            cov = 0.0;
        }
    }

    if clip_ends {
        cov = min(cov, box_1d(x, x_lo, x_hi));
    }

    let src_a = clamp(params.color.a * clamp(cov, 0.0, 1.0), 0.0, 1.0);
    if src_a <= 0.0 {
        discard;
    }
    let a_out = select(src_a, 1.0, src_a >= OPAQUE);
    return vec4<f32>(params.color.rgb * a_out, a_out);
}
