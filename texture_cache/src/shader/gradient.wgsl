// Static GPU gradient shader for CPU-baked premultiplied ramps (linear-sRGB
// under gamma correction, sRGB-encoded under `iced/web-colors`).
//
// Single-call-site structure: one `eval_all` call in `fs_main`, one
// `integrate_line` call in `eval_term`, and one `integral_clamped` call in
// `integrate_line` so driver compilers (ANV/RADV/LLVM) compile in milliseconds.

struct Params {
    quad: vec4<f32>,              // tight quad in device px: [l, t, r, b]
    ref_scale_opacity: vec4<f32>, // [ref_x, ref_y, inv_scale, opacity]
    target_anchor: vec4<f32>,     // [2/target_w, 2/target_h, dither_ax, dither_ay]
    rect: vec4<f32>,              // shape ∩ box relative to ref: [l, t, r, b]
    corners_rect: vec4<f32>,      // shape own edges relative to ref: [l, t, r, b]
    radii01: vec4<f32>,           // [tl.x, tl.y, tr.x, tr.y] in device px
    radii23: vec4<f32>,           // [br.x, br.y, bl.x, bl.y] in device px
    info: vec4<u32>,              // [term_count, term_headers_offset, flags, 0]
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var snapshot_tex: texture_2d<f32>;

//@STORE_BINDING
@group(1) @binding(1) var blue_noise: texture_2d<f32>;

const TEXTURE_WIDTH: u32 = 1024u;
const TERM_HEADER_LEN: u32 = 6u;
const SEG_LEN: u32 = 4u;
const DEGREES: f32 = 57.29577951308232;
const OPAQUE: f32 = 0.999755859375;
const DIAGONAL: f32 = 0.70710677;
const SQUARE_CORNER: f32 = 0.00000095367431640625;

fn fetch(index: u32) -> vec4<f32> {
    //@STORE_FETCH
}

struct VertexOut { @builtin(position) position: vec4<f32> }

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    let x = select(params.quad.x, params.quad.z, vid == 1u || vid == 3u || vid == 4u);
    let y = select(params.quad.y, params.quad.w, vid == 2u || vid == 4u || vid == 5u);
    return VertexOut(vec4<f32>(x * params.target_anchor.x - 1.0, 1.0 - y * params.target_anchor.y, 0.0, 1.0));
}

// --- Analytic elliptical rounded-rect coverage (matches iced_animate::geometry) ---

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

fn shape_coverage(p: vec2<f32>, half: vec2<f32>) -> f32 {
    let dims = 2.0 * half;
    let r = params.rect;
    let straight = clamp((min(p.x + half.x, r.z) - max(p.x - half.x, r.x)) / dims.x, 0.0, 1.0)
        * clamp((min(p.y + half.y, r.w) - max(p.y - half.y, r.y)) / dims.y, 0.0, 1.0);
    if straight <= 0.0 || (params.info.z & 8u) == 0u { return straight; }
    let cr = params.corners_rect;
    var cover = clamp((min(p.x + half.x, cr.z) - max(p.x - half.x, cr.x)) / dims.x, 0.0, 1.0)
        * clamp((min(p.y + half.y, cr.w) - max(p.y - half.y, cr.y)) / dims.y, 0.0, 1.0);
    if cover <= 0.0 { return 0.0; }
    let min_dim = min(dims.x, dims.y) * SQUARE_CORNER;
    let inv_area = 1.0 / (dims.x * dims.y);
    let xp = vec2<f32>(p.x - half.x, p.x + half.x);
    let xn = vec2<f32>(-(p.x + half.x), -(p.x - half.x));
    let yp = vec2<f32>(p.y - half.y, p.y + half.y);
    let yn = vec2<f32>(-(p.y + half.y), -(p.y - half.y));
    let tl = params.radii01.xy;
    if min(tl.x, tl.y) > min_dim { cover -= corner_cut(xp, yp, vec2<f32>(cr.x, cr.y), tl) * inv_area; }
    let tr = params.radii01.zw;
    if min(tr.x, tr.y) > min_dim { cover -= corner_cut(xn, yp, vec2<f32>(-cr.z, cr.y), tr) * inv_area; }
    let br = params.radii23.xy;
    if min(br.x, br.y) > min_dim { cover -= corner_cut(xn, yn, vec2<f32>(-cr.z, -cr.w), br) * inv_area; }
    let bl = params.radii23.zw;
    if min(bl.x, bl.y) > min_dim { cover -= corner_cut(xp, yn, vec2<f32>(cr.x, -cr.w), bl) * inv_area; }
    return min(straight, clamp(cover, 0.0, 1.0));
}

// --- 1D piecewise-linear ramp evaluation & analytic box-filter integration ---

struct Term {
    kind: u32,
    seg_count: u32,
    seg_base: u32,
    weight: f32,
    geom: vec4<f32>,
    span: vec4<f32>, // [first, last, period_len, has_period]
    before: vec4<f32>,
    after: vec4<f32>,
    avg: vec4<f32>,
}

struct Eval { color: vec4<f32>, flat: bool }

fn load_term(idx: u32) -> Term {
    let b = params.info.y + idx * TERM_HEADER_LEN;
    let h0 = fetch(b);
    return Term(
        u32(h0.x + 0.5), u32(h0.y + 0.5), u32(h0.z + 0.5), h0.w,
        fetch(b + 1u), fetch(b + 2u), fetch(b + 3u), fetch(b + 4u), fetch(b + 5u),
    );
}

fn find_seg(seg_base: u32, seg_count: u32, t: f32) -> u32 {
    var lo = 0u;
    var hi = seg_count - 1u;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if t >= fetch(seg_base + mid * SEG_LEN).y { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

fn seg_color(seg_base: u32, k: u32, u: f32) -> vec4<f32> {
    let b = seg_base + k * SEG_LEN;
    let s0 = fetch(b);
    return mix(fetch(b + 1u), fetch(b + 2u), clamp((u - s0.x) * s0.z, 0.0, 1.0));
}

// Average colour over [a, b] (clamped at [first, last]). Always returns a
// normalised average colour (never multiplied by width), so degenerate pieces
// with b - a <= 1e-7 never inject unscaled weights into repeating sums.
fn avg_clamped(t: Term, a: f32, b: f32) -> Eval {
    let first = t.span.x;
    let last = t.span.y;
    let w = b - a;
    if w <= 1e-7 {
        let u = 0.5 * (a + b);
        if u < first { return Eval(t.before, true); }
        if t.seg_count == 0u || u > last || (u >= last && t.span.w <= 0.5) { return Eval(t.after, true); }
        let base = t.seg_base + find_seg(t.seg_base, t.seg_count, u) * SEG_LEN;
        let s0 = fetch(base);
        let c0 = fetch(base + 1u);
        let c1 = fetch(base + 2u);
        return Eval(mix(c0, c1, clamp((u - s0.x) * s0.z, 0.0, 1.0)), all(c0 == c1));
    }
    if b <= first { return Eval(t.before, true); }
    if a >= last { return Eval(t.after, true); }
    var sum = vec4<f32>(0.0);
    if a < first { sum += t.before * (first - a); }
    if b > last { sum += t.after * (b - last); }
    let u0 = max(a, first);
    let u1 = min(b, last);
    if u1 > u0 && t.seg_count > 0u {
        let ka = find_seg(t.seg_base, t.seg_count, u0);
        let kb = find_seg(t.seg_base, t.seg_count, u1);
        if ka == kb {
            let base = t.seg_base + ka * SEG_LEN;
            let s0 = fetch(base);
            let c0 = fetch(base + 1u);
            let c1 = fetch(base + 2u);
            sum += mix(c0, c1, clamp((0.5 * (u0 + u1) - s0.x) * s0.z, 0.0, 1.0)) * (u1 - u0);
            return Eval(sum / w, a >= first && b <= last && all(c0 == c1));
        } else if kb - ka <= 8u {
            for (var k = ka; k <= kb; k = k + 1u) {
                let base = t.seg_base + k * SEG_LEN;
                let s0 = fetch(base);
                let lo = max(u0, s0.x);
                let hi = min(u1, s0.y);
                if hi > lo {
                    let f = clamp((0.5 * (lo + hi) - s0.x) * s0.z, 0.0, 1.0);
                    sum += mix(fetch(base + 1u), fetch(base + 2u), f) * (hi - lo);
                }
            }
        } else {
            let sa = fetch(t.seg_base + ka * SEG_LEN);
            if sa.y > u0 { sum += seg_color(t.seg_base, ka, 0.5 * (u0 + sa.y)) * (sa.y - u0); }
            let sb = fetch(t.seg_base + kb * SEG_LEN);
            let p_hi = fetch(t.seg_base + kb * SEG_LEN + 3u);
            let p_lo = fetch(t.seg_base + (ka + 1u) * SEG_LEN + 3u);
            let p_mag = abs(p_hi) + abs(p_lo);
            let max_p = max(max(p_mag.x, p_mag.y), max(p_mag.z, p_mag.w));
            if max_p * 2e-4 > max(sb.x - sa.y, 0.0) {
                for (var k = ka + 1u; k < kb; k = k + 1u) {
                    let base = t.seg_base + k * SEG_LEN;
                    let s0 = fetch(base);
                    let seg_w = s0.y - s0.x;
                    if seg_w > 0.0 { sum += 0.5 * (fetch(base + 1u) + fetch(base + 2u)) * seg_w; }
                }
            } else {
                sum += p_hi - p_lo;
            }
            if u1 > sb.x { sum += seg_color(t.seg_base, kb, 0.5 * (sb.x + u1)) * (u1 - sb.x); }
        }
    }
    return Eval(sum / w, false);
}

fn integrate_line(t: Term, a: f32, b: f32) -> Eval {
    let w = b - a;
    if t.span.w <= 0.5 {
        return avg_clamped(t, a, b);
    }
    let period = t.span.z;
    if w >= 1024.0 * period { return Eval(t.avg, false); }
    if w <= 1e-7 {
        let u0 = 0.5 * (a + b);
        let u = clamp(u0 - period * floor((u0 - t.span.x) / period), t.span.x, t.span.y);
        return avg_clamped(t, u, u);
    }
    let n_full = floor(w / period);
    let rem = w - n_full * period;
    var sum = t.avg * (n_full * period);
    var flat = n_full == 0.0;
    if rem > 0.0 {
        let ka = floor((a - t.span.x) / period);
        let a0 = clamp(a - period * ka, t.span.x, t.span.y);
        let dist = max(select(select(t.span.y - a0, t.span.y - a, ka == 0.0), t.span.x - a, ka == -1.0), 0.0);
        let wraps = rem > dist;
        let w0 = select(rem, dist, wraps);
        let n_pieces = select(1u, 2u, wraps);
        for (var p = 0u; p < n_pieces; p = p + 1u) {
            let start = select(a0, t.span.x, p == 1u);
            let want = select(w0, rem - w0, p == 1u);
            if want > 0.0 {
                let hi = clamp(start + want, start, t.span.y);
                let e = avg_clamped(t, start, hi);
                sum += e.color * want;
                flat = flat && !wraps && e.flat;
            }
        }
    }
    return Eval(sum / w, flat);
}

fn conic_angle(rel: vec2<f32>, from_deg: f32) -> f32 {
    let deg = atan2(rel.x, -rel.y) * DEGREES - from_deg;
    let w = deg - 360.0 * floor(deg / 360.0);
    return select(w, 0.0, w >= 360.0 || w < 0.0);
}

fn sample_snapshot(t: Term, p_rel: vec2<f32>) -> vec4<f32> {
    let uv = p_rel * t.geom.xy + t.geom.zw;
    let last = vec2<i32>(textureDimensions(snapshot_tex)) - vec2<i32>(1);
    let base = vec2<i32>(floor(uv));
    let f = uv - vec2<f32>(base);
    let c00 = textureLoad(snapshot_tex, clamp(base, vec2<i32>(0), last), 0);
    let c10 = textureLoad(snapshot_tex, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), last), 0);
    let c01 = textureLoad(snapshot_tex, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), last), 0);
    let c11 = textureLoad(snapshot_tex, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), last), 0);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn eval_term(t: Term, p_rel: vec2<f32>, half_dev: vec2<f32>) -> Eval {
    if t.kind == 3u { return Eval(t.before, true); }
    if t.kind == 5u { return Eval(sample_snapshot(t, p_rel), false); }
    let inv_scale = params.ref_scale_opacity.z;
    let p_box = p_rel * inv_scale;
    let h_box = half_dev * inv_scale;
    let full_px = half_dev.x > 0.25;

    var tc = 0.0;
    var major = 0.0;
    var minor = 0.0;
    var n_slices = 1u;
    var clamp_zero = false;
    var is_conic = false;
    var is_fold = false;

    if t.kind == 0u {
        let dir = t.geom.xy;
        tc = dot(p_box, dir);
        let gx = abs(dir.x) * (2.0 * h_box.x);
        let gy = abs(dir.y) * (2.0 * h_box.y);
        major = max(gx, gy);
        minor = min(gx, gy);
        if full_px && minor > 1e-4 * max(major, 1e-6) { n_slices = 4u; }
    } else if t.kind == 2u {
        tc = t.geom.x + p_box.x;
        major = 2.0 * h_box.x;
        is_fold = true;
    } else if t.kind == 1u {
        let ratio = t.geom.z;
        let rel = t.geom.xy + p_box;
        let e = vec2<f32>(rel.x, rel.y * ratio);
        let r = length(e);
        let g = select(vec2<f32>(1.0, 0.0), vec2<f32>(e.x, e.y * ratio) / r, r > 1e-12);
        let gx = abs(g.x) * (2.0 * h_box.x);
        let gy = abs(g.y) * (2.0 * h_box.y);
        tc = r;
        major = max(gx, gy);
        minor = min(gx, gy);
        clamp_zero = true;
        if full_px && minor > 1e-4 * max(major, 1e-6) { n_slices = 4u; }
    } else {
        // kind == 4u: Conic
        is_conic = true;
        let cscale = t.geom.w;
        let rel = t.geom.xy + p_box * cscale;
        let hb = h_box * cscale;
        let r2 = dot(rel, rel);
        if r2 <= 1e-12 {
            tc = 180.0;
            major = 360.0;
        } else {
            tc = conic_angle(rel, t.geom.z);
            let g = vec2<f32>(-rel.y, rel.x) * (DEGREES / r2);
            let gx = abs(g.x) * (2.0 * hb.x);
            let gy = abs(g.y) * (2.0 * hb.y);
            major = max(gx, gy);
            minor = min(gx, gy);
            if major + minor >= 360.0 {
                tc = 180.0;
                major = 360.0;
                minor = 0.0;
            } else if full_px && minor > 1e-4 * max(major, 1e-6) {
                n_slices = 4u;
            }
        }
    }

    // Fast affine shortcut for non-repeating linear/radial inside a single segment.
    if n_slices > 1u && !is_conic && t.span.w <= 0.5 {
        let lo = tc - 0.5 * (major + minor);
        let hi = tc + 0.5 * (major + minor);
        if hi <= t.span.x { return Eval(t.before, true); }
        if lo >= t.span.y { return Eval(t.after, true); }
        if lo >= t.span.x && hi <= t.span.y && t.seg_count > 0u {
            let ka = find_seg(t.seg_base, t.seg_count, lo);
            if hi <= fetch(t.seg_base + ka * SEG_LEN).y {
                n_slices = 1u;
                major = 0.0;
            }
        }
    }

    let inv_slices = 1.0 / f32(n_slices);
    var acc = vec4<f32>(0.0);
    var flat = true;

    for (var s = 0u; s < n_slices; s = s + 1u) {
        let off = select(0.0, (f32(s) + 0.5 - 0.5 * f32(n_slices)) * inv_slices * minor, n_slices > 1u);
        var center = tc + off;
        if is_conic && n_slices > 1u {
            center = center - 360.0 * floor(center / 360.0);
            if center >= 360.0 || center < 0.0 { center = 0.0; }
        }
        var lo0 = center - 0.5 * major;
        var hi0 = center + 0.5 * major;
        var w0 = 1.0;
        var lo1 = 0.0;
        var hi1 = 0.0;
        var w1 = 0.0;
        var n_parts = 1u;

        if is_fold {
            if lo0 >= 0.0 {
                // strictly positive side
            } else if hi0 <= 0.0 {
                let tmp = -hi0; hi0 = -lo0; lo0 = tmp;
            } else {
                let inv_w = 1.0 / max(hi0 - lo0, 1e-12);
                let neg = -lo0;
                let pos = hi0;
                lo0 = 0.0; hi0 = neg; w0 = neg * inv_w;
                lo1 = 0.0; hi1 = pos; w1 = pos * inv_w;
                n_parts = 2u;
            }
        } else if clamp_zero {
            lo0 = max(lo0, 0.0);
            hi0 = max(hi0, lo0);
        } else if is_conic {
            if major >= 360.0 {
                lo0 = 0.0; hi0 = 360.0;
            } else if lo0 < 0.0 {
                let s1 = -lo0;
                let s2 = hi0;
                let inv_w = 1.0 / max(major, 1e-12);
                lo0 = 360.0 - s1; hi0 = 360.0; w0 = s1 * inv_w;
                lo1 = 0.0;        hi1 = s2;    w1 = s2 * inv_w;
                n_parts = 2u;
            } else if hi0 > 360.0 {
                let s1 = 360.0 - lo0;
                let s2 = hi0 - 360.0;
                let inv_w = 1.0 / max(major, 1e-12);
                lo0 = lo0; hi0 = 360.0; w0 = s1 * inv_w;
                lo1 = 0.0; hi1 = s2;    w1 = s2 * inv_w;
                n_parts = 2u;
            }
        }

        for (var p = 0u; p < n_parts; p = p + 1u) {
            let a = select(lo0, lo1, p == 1u);
            let b = select(hi0, hi1, p == 1u);
            let wt = select(w0, w1, p == 1u);
            let e = integrate_line(t, a, b);
            acc += e.color * (wt * inv_slices);
            flat = flat && n_parts == 1u && e.flat;
        }
    }
    return Eval(acc, flat);
}

fn needs_supersample(p_rel: vec2<f32>, cover: f32) -> bool {
    if cover < 1.0 { return true; }
    let inv_scale = params.ref_scale_opacity.z;
    let p_box = p_rel * inv_scale;
    for (var i = 0u; i < params.info.x; i = i + 1u) {
        let t = load_term(i);
        if t.kind == 1u {
            let ratio = t.geom.z;
            let rel = t.geom.xy + p_box;
            let r = length(vec2<f32>(rel.x, rel.y * ratio));
            let step_r = length(vec2<f32>(0.5 * inv_scale, 0.5 * inv_scale * ratio));
            if r < 8.0 * step_r { return true; }
        } else if t.kind == 4u {
            let cscale = t.geom.w;
            let rel = t.geom.xy + p_box * cscale;
            if length(rel) < 8.0 * 0.70710677 * inv_scale * cscale { return true; }
        }
    }
    return false;
}

// --- Blue-noise dithering & target-aware output ---

fn encode_srgb(l: f32) -> f32 { return select(1.055 * pow(l, 1.0 / 2.4) - 0.055, l * 12.92, l <= 0.0031308); }
fn decode_srgb(e: f32) -> f32 { return select(pow((e + 0.055) / 1.055, 2.4), e / 12.92, e <= 0.04045); }

fn noise_ch(uv: vec2<i32>, ch: i32) -> f32 {
    let a = textureLoad(blue_noise, (uv + vec2<i32>(13 * ch, 7 * ch)) & vec2<i32>(63), 0).r * 255.0;
    let b = textureLoad(blue_noise, (uv + vec2<i32>(13 * ch + 19, 7 * ch + 32)) & vec2<i32>(63), 0).r * 255.0;
    return (a + b + 1.0) / 256.0 - 1.0;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let p_rel = floor(in.position.xy) + vec2<f32>(0.5) - params.ref_scale_opacity.xy;
    let cover = shape_coverage(p_rel, vec2<f32>(0.5));
    if cover <= 0.0 { discard; }

    let grid = select(1u, 4u, needs_supersample(p_rel, cover));
    let total = grid * grid;
    let inv_grid = 1.0 / f32(grid);
    let sub_half = vec2<f32>(0.5 * inv_grid);
    let sub_area = inv_grid * inv_grid;

    var acc = vec4<f32>(0.0);
    var flat = true;
    for (var idx = 0u; idx < total; idx = idx + 1u) {
        let sx = f32(idx % grid);
        let sy = f32(idx / grid);
        let sp = p_rel + (vec2<f32>(sx, sy) + vec2<f32>(0.5) - vec2<f32>(0.5 * f32(grid))) * inv_grid;
        let sc = select(1.0, shape_coverage(sp, sub_half), cover < 1.0);
        if sc > 0.0 {
            var sample_col = vec4<f32>(0.0);
            for (var ti = 0u; ti < params.info.x; ti = ti + 1u) {
                let term = load_term(ti);
                let eval_pos = select(sp, p_rel, term.kind == 5u && cover >= 1.0);
                let e = eval_term(term, eval_pos, sub_half);
                sample_col += e.color * term.weight;
                flat = flat && e.flat;
            }
            acc += sample_col * (sc * sub_area);
        }
    }

    let c = acc * params.ref_scale_opacity.w;
    let a_raw = clamp(c.a, 0.0, 1.0);
    if a_raw <= 0.0 { return vec4<f32>(0.0); }
    let flags = params.info.z;
    let do_dither = (flags & 1u) != 0u && !flat;
    let is_srgb8 = (flags & 2u) != 0u;
    let is_unorm8 = (flags & 4u) != 0u;
    var n = vec4<f32>(0.0);
    if do_dither && (is_srgb8 || is_unorm8) {
        let uv = vec2<i32>(floor(in.position.xy)) - vec2<i32>(params.target_anchor.zw);
        n = vec4<f32>(noise_ch(uv, 0), noise_ch(uv, 1), noise_ch(uv, 2), noise_ch(uv, 3));
    }
    if is_srgb8 || is_unorm8 {
        let qa = select(clamp(floor(a_raw * 255.0 + n.a + 0.5), 0.0, 255.0), 255.0, a_raw >= OPAQUE);
        if qa <= 0.0 { return vec4<f32>(0.0); }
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
