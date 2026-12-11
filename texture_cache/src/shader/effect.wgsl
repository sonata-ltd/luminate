// CSS filters on wgpu (`effect/gpu.rs`): 4-channel intermediates and
// 1-channel shadow blur intermediates, half or full floats.
//
// Working space is CSS Filter Effects' premultiplied encoded-sRGB RGBA.
// `fs_load` and `fs_store` convert analytically between sRGB cache textures
// (hardware-decoded linear premultiplied) and working space without lookup
// tables, preserving full half-float precision at low alphas.

const FLAG_CLAMP: u32 = 1u;
const FLAG_GAMMA: u32 = 2u;
const FLAG_MASKED: u32 = 4u;
const FLAG_FROM_ALPHA: u32 = 8u;
const FLAG_ALPHA_MASK: u32 = 16u;
const FLAG_ACCUM: u32 = 32u;
const DIAGONAL: f32 = 0.70710677;

struct Params {
    rel: vec2<i32>,
    rel2: vec2<i32>,
    src_size: vec2<i32>,
    src2_size: vec2<i32>,
    axis: u32,
    count: u32,
    flags: u32,
    wrap: u32,
    period: u32,
    // Offset of `input`'s first texel along `axis` relative to the mirror box's
    // origin (`src_lo - mirror_lo`), subtracted after reflecting into `0..period`.
    mirror_offset: i32,
    // Added to an output texel to place it in `mask_rect`'s frame, a fixed
    // lattice texel (`CornerMask::relative_to`): a tile and the whole picture
    // cut the same texel with the same numbers.
    mask_origin: vec2<i32>,
    color: vec4<f32>,
    mask_rect: vec4<f32>,
    mask_radii: vec4<f32>,
    // The vertical radii beside `mask_radii` (equal for a circle).
    mask_radii_y: vec4<f32>,
}

// One draw's slot of the uniform ring (`effect/gpu.rs`): its parameters, then
// its data (matrix coefficients or taps), four floats to a vector.
struct Slot {
    params: Params,
    data: array<vec4<f32>, 256>,
}

@group(0) @binding(0) var input: texture_2d<f32>;
@group(0) @binding(1) var second: texture_2d<f32>;
@group(1) @binding(0) var<uniform> slot: Slot;

// Float `i` of the slot's data.
fn datum(i: u32) -> f32 {
    return slot.data[i >> 2u][i & 3u];
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn out_texel(position: vec4<f32>) -> vec2<i32> {
    return vec2<i32>(position.xy);
}

fn texel_in(t: texture_2d<f32>, bounds: vec2<i32>, at: vec2<i32>) -> vec4<f32> {
    if (at.x < 0 || at.y < 0 || at.x >= bounds.x || at.y >= bounds.y) {
        return vec4<f32>(0.0);
    }
    return textureLoad(t, at, 0);
}

fn scalar_in(t: texture_2d<f32>, bounds: vec2<i32>, at: vec2<i32>) -> f32 {
    let v = texel_in(t, bounds, at);
    return select(v.r, v.a, (slot.params.flags & FLAG_FROM_ALPHA) != 0u);
}

// --- Analytic IEC 61966-2-1 sRGB transfer ---

fn linear_to_srgb_channel(l: f32) -> f32 {
    let c = clamp(l, 0.0, 1.0);
    let hi = 1.055 * pow(max(c, 0.0031308), 1.0 / 2.4) - 0.055;
    return select(hi, c * 12.92, c <= 0.0031308);
}

fn srgb_to_linear_channel(e: f32) -> f32 {
    let c = clamp(e, 0.0, 1.0);
    let hi = pow((c + 0.055) / 1.055, 2.4);
    return select(hi, c / 12.92, c <= 0.04045);
}

// Hardware-decoded linear premultiplied -> encoded-sRGB premultiplied working space.
fn to_working(texel: vec4<f32>) -> vec4<f32> {
    let a = clamp(texel.a, 0.0, 1.0);
    if (a <= 0.0) {
        return vec4<f32>(0.0);
    }
    let s = clamp(texel.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let enc = vec3<f32>(
        linear_to_srgb_channel(s.r),
        linear_to_srgb_channel(s.g),
        linear_to_srgb_channel(s.b),
    );
    return vec4<f32>(enc * a, a);
}

// Encoded-sRGB premultiplied working space -> linear premultiplied for sRGB target.
// Alpha values below half an 8-bit step round to alpha = 0 in RGBA8; zero their
// RGB so the 12.92x sRGB toe never writes non-zero colour bytes at alpha = 0.
fn to_cache(texel: vec4<f32>) -> vec4<f32> {
    let a = clamp(texel.a, 0.0, 1.0);
    if (a < 0.5 / 255.0) {
        return vec4<f32>(0.0);
    }
    let s = clamp(texel.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let lin = vec3<f32>(
        srgb_to_linear_channel(s.r),
        srgb_to_linear_channel(s.g),
        srgb_to_linear_channel(s.b),
    );
    return vec4<f32>(lin * a, a);
}

// --- Rounded-rect area coverage: the corner bands' arc integrals by 3-node
// Gauss-Legendre, so within a hair of `CornerMask`'s exact disc area, not
// equal to it ---

fn band_area(along: vec2<f32>, centre: f32, across: vec2<f32>, edge: f32, rad: f32) -> f32 {
    let start = max(along.x, centre - rad * DIAGONAL);
    let end = min(along.y, centre);
    let w0 = max(across.x, edge);
    let w1 = across.y;
    if (end <= start || w1 <= w0) {
        return 0.0;
    }
    let us = (centre - start) / rad;
    let deepest = edge + rad * us * us / (1.0 + sqrt(max(1.0 - us * us, 0.0)));
    if (deepest <= w0) {
        return 0.0;
    }
    var outer = start;
    if (deepest > w1) {
        let b1 = clamp((w1 - edge) / rad, 0.0, 2.0);
        outer = clamp(centre - rad * sqrt(max(b1 * (2.0 - b1), 0.0)), start, end);
    }
    let b0 = clamp((w0 - edge) / rad, 0.0, 2.0);
    let inner = min(centre - rad * sqrt(max(b0 * (2.0 - b0), 0.0)), end);
    var area = (w1 - w0) * (outer - start);
    if (inner > outer) {
        let mid = 0.5 * (outer + inner);
        let half = 0.5 * (inner - outer);
        let nodes = vec3<f32>(-0.7745967, 0.0, 0.7745967);
        let weights = vec3<f32>(0.5555556, 0.8888889, 0.5555556);
        var sum = 0.0;
        for (var k = 0; k < 3; k++) {
            let u = (centre - (mid + half * nodes[k])) / rad;
            let arc = clamp(edge + rad * u * u / (1.0 + sqrt(max(1.0 - u * u, 0.0))), w0, w1);
            sum += weights[k] * (arc - w0);
        }
        area += half * sum;
    }
    return area;
}

fn corner_cut(x: vec2<f32>, y: vec2<f32>, edge: vec2<f32>, rad: f32) -> f32 {
    let centre = edge + vec2<f32>(rad);
    if (x.y <= edge.x || x.x >= centre.x || y.y <= edge.y || y.x >= centre.y) {
        return 0.0;
    }
    let k = centre - vec2<f32>(rad * DIAGONAL);
    let sx = max(min(x.y, k.x) - max(x.x, edge.x), 0.0);
    let sy = max(min(y.y, k.y) - max(y.x, edge.y), 0.0);
    return sx * sy
        + band_area(x, centre.x, y, edge.y, rad)
        + band_area(y, centre.y, x, edge.x, rad);
}

// `corner_cut` for a corner `rx` wide and `ry` tall: the ellipse is a
// circle of radius `ry` stretched along x by `rx / ry`, so its cut is the
// circle's over x scaled by `ry / rx`, divided back (`CornerMask::area`).
// A circle takes `corner_cut` as is.
fn ellipse_cut(x: vec2<f32>, y: vec2<f32>, edge: vec2<f32>, rx: f32, ry: f32) -> f32 {
    if (rx == ry) {
        return corner_cut(x, y, edge, rx);
    }
    let s = ry / rx;
    return corner_cut(x * s, y, vec2<f32>(edge.x * s, edge.y), ry) / s;
}

fn corner_mask(at: vec2<i32>) -> f32 {
    let r = slot.params.mask_rect;
    let p = at + slot.params.mask_origin;
    let x0 = f32(p.x);
    let y0 = f32(p.y);
    let x1 = x0 + 1.0;
    let y1 = y0 + 1.0;
    var cover = clamp(min(x1, r.z) - max(x0, r.x), 0.0, 1.0)
        * clamp(min(y1, r.w) - max(y0, r.y), 0.0, 1.0);
    if (cover <= 0.0) {
        return 0.0;
    }
    let rad = slot.params.mask_radii;
    let rad_y = slot.params.mask_radii_y;
    let xp = vec2<f32>(x0, x1);
    let xn = vec2<f32>(-x1, -x0);
    let yp = vec2<f32>(y0, y1);
    let yn = vec2<f32>(-y1, -y0);
    if (rad.x > 1e-6 && rad_y.x > 1e-6) { cover -= ellipse_cut(xp, yp, vec2<f32>(r.x, r.y), rad.x, rad_y.x); }
    if (rad.y > 1e-6 && rad_y.y > 1e-6) { cover -= ellipse_cut(xn, yp, vec2<f32>(-r.z, r.y), rad.y, rad_y.y); }
    if (rad.z > 1e-6 && rad_y.z > 1e-6) { cover -= ellipse_cut(xn, yn, vec2<f32>(-r.z, -r.w), rad.z, rad_y.z); }
    if (rad.w > 1e-6 && rad_y.w > 1e-6) { cover -= ellipse_cut(xp, yn, vec2<f32>(r.x, -r.w), rad.w, rad_y.w); }
    return clamp(cover, 0.0, 1.0);
}

// --- Axis addressing & B-spline helpers ---

fn wrapped(i: i32) -> i32 {
    let p = i32(slot.params.period);
    if (slot.params.wrap == 1u) {
        let two_p = 2 * p;
        let r = i % two_p;
        let m = select(r, r + two_p, r < 0);
        let reflected = select(m, two_p - 1 - m, m >= p);
        return reflected - slot.params.mirror_offset;
    }
    if (slot.params.wrap == 2u) {
        let r = i % p;
        return select(r, r + p, r < 0);
    }
    return i;
}

fn along_coord(start: vec2<i32>, step: i32) -> vec2<i32> {
    var p = start + select(vec2<i32>(step, 0), vec2<i32>(0, step), slot.params.axis == 1u);
    if (slot.params.wrap != 0u) {
        if (slot.params.axis == 0u) {
            p.x = wrapped(p.x);
        } else {
            p.y = wrapped(p.y);
        }
    }
    return p;
}

fn finish4(sum: vec4<f32>) -> vec4<f32> {
    return select(sum, clamp(sum, vec4<f32>(0.0), vec4<f32>(1.0)), (slot.params.flags & FLAG_CLAMP) != 0u);
}

fn finish1(sum: f32) -> f32 {
    return select(sum, clamp(sum, 0.0, 1.0), (slot.params.flags & FLAG_CLAMP) != 0u);
}

struct Reconstruct {
    origin: vec2<i32>,
    along: vec2<i32>,
    w: vec4<f32>,
}

fn reconstruct_info(at: vec2<i32>) -> Reconstruct {
    let idx = select(at.x, at.y, slot.params.axis == 1u);
    let d = i32(slot.params.count);
    var block = 0;
    var phase = idx;
    if (d > 0) {
        block = idx / d;
        phase = idx - block * d;
    }
    let q = slot.params.color.x + f32(phase) * slot.params.color.y;
    let whole = i32(floor(q));
    let first = block + whole;
    let f = q - f32(whole);
    let omf = 1.0 - f;
    let f2 = f * f;
    let f3 = f2 * f;
    let w = vec4<f32>(
        omf * omf * omf,
        3.0 * f3 - 6.0 * f2 + 4.0,
        -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0,
        f3,
    ) * (1.0 / 6.0);
    let along = select(vec2<i32>(1, 0), vec2<i32>(0, 1), slot.params.axis == 1u);
    let origin = select(
        vec2<i32>(first, at.y + slot.params.rel.y),
        vec2<i32>(at.x + slot.params.rel.x, first),
        slot.params.axis == 1u,
    );
    return Reconstruct(origin, along, w);
}

// --- Fragment passes (4-channel Rgba16Float) ---

@fragment
fn fs_load(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var texel = texel_in(input, slot.params.src_size, at + slot.params.rel);
    if ((slot.params.flags & FLAG_GAMMA) != 0u) {
        texel = to_working(texel);
    }
    if ((slot.params.flags & FLAG_MASKED) != 0u) {
        texel *= corner_mask(at);
    }
    return texel;
}

@fragment
fn fs_matrix(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = texel_in(input, slot.params.src_size, out_texel(position) + slot.params.rel);
    let alpha = clamp(texel.a, 0.0, 1.0);
    var c = vec4<f32>(0.0);
    if (alpha > 0.0) {
        c = vec4<f32>(clamp(texel.rgb / alpha, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    }
    for (var s = 0u; s < slot.params.count; s++) {
        let base = s * 20u;
        var next = vec4<f32>(0.0);
        for (var row = 0u; row < 4u; row++) {
            let m = base + row * 5u;
            let k = vec4<f32>(datum(m), datum(m + 1u), datum(m + 2u), datum(m + 3u));
            next[row] = clamp(dot(k, c) + datum(m + 4u), 0.0, 1.0);
        }
        c = next;
    }
    return vec4<f32>(c.rgb * c.a, c.a);
}

@fragment
fn fs_taps(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    let start = at + slot.params.rel;
    var sum = vec4<f32>(0.0);
    if ((slot.params.flags & FLAG_ACCUM) != 0u) {
        sum = texel_in(second, slot.params.src2_size, at + slot.params.rel2);
    }
    for (var i = 0u; i < slot.params.count; i++) {
        sum += datum(i) * texel_in(input, slot.params.src_size, along_coord(start, i32(i)));
    }
    return finish4(sum);
}

@fragment
fn fs_halve(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    let base = select(vec2<i32>(at.x * 2, at.y), vec2<i32>(at.x, at.y * 2), slot.params.axis == 1u);
    let start = base + slot.params.rel;
    let sum = 0.125 * texel_in(input, slot.params.src_size, along_coord(start, 0))
        + 0.375 * texel_in(input, slot.params.src_size, along_coord(start, 1))
        + 0.375 * texel_in(input, slot.params.src_size, along_coord(start, 2))
        + 0.125 * texel_in(input, slot.params.src_size, along_coord(start, 3));
    return sum;
}

@fragment
fn fs_reconstruct(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let r = reconstruct_info(out_texel(position));
    let sum = r.w.x * texel_in(input, slot.params.src_size, r.origin)
        + r.w.y * texel_in(input, slot.params.src_size, r.origin + r.along)
        + r.w.z * texel_in(input, slot.params.src_size, r.origin + 2 * r.along)
        + r.w.w * texel_in(input, slot.params.src_size, r.origin + 3 * r.along);
    return finish4(sum);
}

@fragment
fn fs_line(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < slot.params.count; i++) {
        let p = slot.params.rel + select(vec2<i32>(i32(i), at.y), vec2<i32>(at.x, i32(i)), slot.params.axis == 1u);
        sum += texel_in(input, slot.params.src_size, p);
    }
    return finish4(sum * slot.params.color.x);
}

@fragment
fn fs_broadcast(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let last = max(slot.params.src_size - vec2<i32>(1), vec2<i32>(0));
    return texel_in(input, slot.params.src_size, min(out_texel(position), last));
}

// --- Fragment passes (1-channel R16Float for shadow blur) ---

@fragment
fn fs_taps_r(@builtin(position) position: vec4<f32>) -> @location(0) f32 {
    let at = out_texel(position);
    let start = at + slot.params.rel;
    var sum = 0.0;
    if ((slot.params.flags & FLAG_ACCUM) != 0u) {
        sum = texel_in(second, slot.params.src2_size, at + slot.params.rel2).r;
    }
    for (var i = 0u; i < slot.params.count; i++) {
        sum += datum(i) * scalar_in(input, slot.params.src_size, along_coord(start, i32(i)));
    }
    return finish1(sum);
}

@fragment
fn fs_halve_r(@builtin(position) position: vec4<f32>) -> @location(0) f32 {
    let at = out_texel(position);
    let base = select(vec2<i32>(at.x * 2, at.y), vec2<i32>(at.x, at.y * 2), slot.params.axis == 1u);
    let start = base + slot.params.rel;
    return 0.125 * scalar_in(input, slot.params.src_size, along_coord(start, 0))
        + 0.375 * scalar_in(input, slot.params.src_size, along_coord(start, 1))
        + 0.375 * scalar_in(input, slot.params.src_size, along_coord(start, 2))
        + 0.125 * scalar_in(input, slot.params.src_size, along_coord(start, 3));
}

@fragment
fn fs_reconstruct_r(@builtin(position) position: vec4<f32>) -> @location(0) f32 {
    let r = reconstruct_info(out_texel(position));
    let sum = r.w.x * texel_in(input, slot.params.src_size, r.origin).r
        + r.w.y * texel_in(input, slot.params.src_size, r.origin + r.along).r
        + r.w.z * texel_in(input, slot.params.src_size, r.origin + 2 * r.along).r
        + r.w.w * texel_in(input, slot.params.src_size, r.origin + 3 * r.along).r;
    return finish1(sum);
}

// --- Shadow merge & cache store ---

@fragment
fn fs_shadow(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    let content = texel_in(input, slot.params.src_size, at + slot.params.rel);
    let s = texel_in(second, slot.params.src2_size, at + slot.params.rel2).r;
    let shadow = slot.params.color * (s * (1.0 - content.a));
    return clamp(content + shadow, vec4<f32>(0.0), vec4<f32>(1.0));
}

@fragment
fn fs_store(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var texel = texel_in(input, slot.params.src_size, at + slot.params.rel);
    if ((slot.params.flags & FLAG_ALPHA_MASK) != 0u) {
        let mask = texel_in(second, slot.params.src2_size, at + slot.params.rel2).r;
        texel *= mask;
    }
    if ((slot.params.flags & FLAG_GAMMA) != 0u) {
        return to_cache(texel);
    }
    return clamp(texel, vec4<f32>(0.0), vec4<f32>(1.0));
}

// Single-pass clip-path/mask (and optional corner-cut) directly from cache
// format into cache format with zero float intermediates. Premultiplied scalar
// multiplication commutes identically in both hardware-decoded linear sRGB and
// encoded sRGB (`web-colors`).
@fragment
fn fs_mask_direct(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var texel = texel_in(input, slot.params.src_size, at + slot.params.rel);
    if ((slot.params.flags & FLAG_MASKED) != 0u) {
        texel *= corner_mask(at);
    }
    if ((slot.params.flags & FLAG_ALPHA_MASK) != 0u) {
        let mask = texel_in(second, slot.params.src2_size, at + slot.params.rel2).r;
        texel *= mask;
    }
    if ((slot.params.flags & FLAG_GAMMA) != 0u && texel.a < 0.5 / 255.0) {
        return vec4<f32>(0.0);
    }
    return clamp(texel, vec4<f32>(0.0), vec4<f32>(1.0));
}
