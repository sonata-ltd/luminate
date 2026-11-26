// CSS gradients, filtered per pixel. Mirrors `iced_animate::gradient`
// (field.rs, filter.rs, resolve.rs, color.rs, paint.rs) operation for
// operation; see docs/design/gradient.md. Built-ins with loose WGSL
// accuracy bounds (atan2: 4096 ULP) are replaced by the same polynomial
// the CPU uses.

struct Params {
    // The device placement.
    origin_scale: vec4<f32>,  // box origin (device px, f32: unused, see `fields`), 1/scale, opacity
    rect: vec4<f32>,          // painted straight edges [l, t, r, b]
    corners_rect: vec4<f32>,  // the shape's own rectangle
    radii01: vec4<f32>,       // (rx, ry) top-left, top-right
    radii23: vec4<f32>,       // bottom-right, bottom-left
    anchor_dither: vec4<f32>, // anchor x, y, dither, unused
    counts: vec4<u32>,        // terms, unused, unused, 0 (`opaque`'s key)
    box_size: vec4<f32>,      // the gradient box, logical px; the snapshot's extent, texels
    snapshot: vec4<u32>,      // the uploaded texels' first column, row; the grid's width, height
    // Per cross-fade term: x the store offset of its header (its segments
    // follow), y its weight's bits, z 1 for the snapshot.
    terms: array<vec4<u32>, 8>,
    // Per gradient term: xy the device position of its field's origin
    // (`Field::origin`), computed in f64 on the CPU, so a point's offset
    // from it keeps f32's precision however far the box's corner is.
    fields: array<vec4<f32>, 8>,
}

@group(0) @binding(0) var<uniform> params: Params;
//@BINDING
@group(0) @binding(1) var snapshot: texture_2d<f32>;

// The term being evaluated: its header
// (`iced_animate::gradient::Packed::header`) and where its segments start.
var<private> header: array<vec4<f32>, 16>;
var<private> seg_base: u32;

fn load_term(t: u32) {
    let base = params.terms[t].x;
    for (var i = 0u; i < 16u; i += 1u) {
        header[i] = fetch(base + i);
    }
    seg_base = base + 16u;
}

fn is_snapshot(t: u32) -> bool { return params.terms[t].z == 1u; }
fn term_weight(t: u32) -> f32 { return bitcast<f32>(params.terms[t].y); }

// As `Grid::sample_device`: bilinear, clamped to the edge texels, the
// raster stretched over the current gradient box; `point` a device point, term
// `t`'s `fields` the device position of the first uploaded texel's centre
// (from the CPU's f64), so a texel index far into a large grid keeps its
// fraction (review round 6).
fn snapshot_sample(point: vec2<f32>, t: u32) -> vec4<f32> {
    // Clamped to the grid's edge (as `Grid::sample`), then into the texels
    // this draw uploaded, which hold every one it samples.
    let grid = vec2<i32>(params.snapshot.zw);
    let first = vec2<i32>(params.snapshot.xy);
    let dims = vec2<i32>(textureDimensions(snapshot));
    // Texels per device pixel.
    let k = params.box_size.zw / params.box_size.xy * params.origin_scale.z;
    let u = (point - params.fields[t].xy) * k;
    let x0l = floor(u.x);
    let y0l = floor(u.y);
    let fx = u.x - x0l;
    let fy = u.y - y0l;
    let x0 = i32(x0l) + first.x;
    let y0 = i32(y0l) + first.y;
    let hi = grid - vec2(1);
    let last = dims - vec2(1);
    let ix0 = clamp(clamp(x0, 0, hi.x) - first.x, 0, last.x);
    let ix1 = clamp(clamp(x0 + 1, 0, hi.x) - first.x, 0, last.x);
    let iy0 = clamp(clamp(y0, 0, hi.y) - first.y, 0, last.y);
    let iy1 = clamp(clamp(y0 + 1, 0, hi.y) - first.y, 0, last.y);
    let a = textureLoad(snapshot, vec2(ix0, iy0), 0);
    let b = textureLoad(snapshot, vec2(ix1, iy0), 0);
    let c = textureLoad(snapshot, vec2(ix0, iy1), 0);
    let d = textureLoad(snapshot, vec2(ix1, iy1), 0);
    let top = a + (b - a) * fx;
    let bottom = c + (d - c) * fx;
    return top + (bottom - top) * fy;
}

//@CONSTANTS

const SEGMENT_LEN: u32 = 6u;
const TEXTURE_WIDTH: u32 = 1024u;

fn fetch(index: u32) -> vec4<f32> {
    //@FETCH
}

struct Segment {
    start: f32,
    end: f32,
    inv_len: f32,
    hint: f32,
    // Where the stop pair's parameter starts (filter.rs `split`).
    origin: f32,
    c0: vec4<f32>,
    c1: vec4<f32>,
    m0: vec4<f32>,
    m1: vec4<f32>,
}

fn segment(k: u32) -> Segment {
    let base = seg_base + k * SEGMENT_LEN;
    let head = fetch(base);
    var s: Segment;
    s.start = head.x;
    s.end = head.y;
    s.inv_len = head.z;
    s.hint = head.w;
    s.c0 = fetch(base + 1u);
    s.c1 = fetch(base + 2u);
    s.m0 = fetch(base + 3u);
    s.m1 = fetch(base + 4u);
    s.origin = fetch(base + 5u).x;
    return s;
}

fn segment_start(k: u32) -> f32 {
    return fetch(seg_base + k * SEGMENT_LEN).x;
}

fn constant(s: Segment) -> bool {
    return all(s.c0 == s.c1);
}

fn count() -> u32 { return u32(header[6].x); }
fn has_period() -> bool { return header[6].y != 0.0; }
fn period_first() -> f32 { return header[6].z; }
fn period_length() -> f32 { return header[6].w; }
fn is_solid() -> bool { return header[7].x != 0.0; }
fn field_kind() -> u32 { return u32(header[0].x); }
fn is_conic() -> bool { return field_kind() == 4u; }

// ---- colour (color.rs) ------------------------------------------------

fn sign_pow(v: f32, e: f32) -> f32 {
    if v == 0.0 { return 0.0; }
    return sign(v) * pow(abs(v), e);
}

fn decode_srgb(v: f32) -> f32 {
    let a = abs(v);
    if a <= 0.04045 { return v / 12.92; }
    return sign(v) * pow((a + 0.055) / 1.055, 2.4);
}

fn encode_srgb(v: f32) -> f32 {
    let a = abs(v);
    if a > 0.0031308 { return sign(v) * (1.055 * pow(a, INV_2_4) - 0.055); }
    return 12.92 * v;
}

fn mul3(m: array<f32, 9>, v: vec3<f32>) -> vec3<f32> {
    return vec3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z,
    );
}

fn mat(v: vec3<f32>) -> vec3<f32> {
    let m0 = header[3];
    let m1 = header[4];
    let m2 = header[5];
    return vec3(
        m0.x * v.x + m0.y * v.y + m0.z * v.z,
        m1.x * v.x + m1.y * v.y + m1.z * v.z,
        m2.x * v.x + m2.y * v.y + m2.z * v.z,
    );
}

fn polar_to_rect(c: vec3<f32>) -> vec3<f32> {
    let h = c.z * RADIANS;
    return vec3(c.x, c.y * cos(h), c.y * sin(h));
}

fn lab_to_xyz_d50(lab: vec3<f32>) -> vec3<f32> {
    let kappa = KAPPA;
    let epsilon = EPSILON;
    let l116 = lab.x / 116.0;
    let a500 = lab.y / 500.0;
    let b200 = lab.z / 200.0;
    let f1 = l116 + SIXTEEN_116;
    let f0 = f1 + a500;
    let f2 = f1 - b200;
    var x = (l116 + a500) * K116;
    if f0 * f0 * f0 > epsilon { x = f0 * f0 * f0; }
    var y = lab.x / kappa;
    if lab.x > kappa * epsilon { y = f1 * f1 * f1; }
    var z = (l116 - b200) * K116;
    if f2 * f2 * f2 > epsilon { z = f2 * f2 * f2; }
    return vec3(x, y, z) * D50_WHITE;
}

fn oklab_to_lms_cubed(lab: vec3<f32>) -> vec3<f32> {
    let lms = mul3(OKLAB_TO_LMS, lab);
    return lms * lms * lms;
}

fn hsl_to_srgb(h: f32, s0: f32, l0: f32) -> vec3<f32> {
    let s = s0 / 100.0;
    let l = l0 / 100.0;
    var out: vec3<f32>;
    for (var i = 0u; i < 3u; i += 1u) {
        let n = select(select(4.0, 8.0, i == 1u), 0.0, i == 0u);
        let x = n + h / 30.0;
        let k = x - 12.0 * floor(x / 12.0);
        let a = s * min(l, 1.0 - l);
        out[i] = l - a * max(min(min(k - 3.0, 9.0 - k), 1.0), -1.0);
    }
    return out;
}

fn hwb_to_srgb(h: f32, w0: f32, b0: f32) -> vec3<f32> {
    let w = w0 / 100.0;
    let b = b0 / 100.0;
    if w + b >= 1.0 {
        let gray = w / (w + b);
        return vec3(gray);
    }
    return hsl_to_srgb(h, 100.0, 50.0) * (1.0 - w - b) + vec3(w);
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    switch u32(header[2].x) {
        case 0u: { return mat(vec3(decode_srgb(c.x), decode_srgb(c.y), decode_srgb(c.z))); }
        case 1u: { return mat(c); }
        case 2u: {
            let e = A98_GAMMA;
            return mat(vec3(sign_pow(c.x, e), sign_pow(c.y, e), sign_pow(c.z, e)));
        }
        case 3u: {
            var v = c;
            for (var i = 0u; i < 3u; i += 1u) {
                if abs(c[i]) <= PROPHOTO_KNEE { v[i] = c[i] / 16.0; } else { v[i] = sign_pow(c[i], 1.8); }
            }
            return mat(v);
        }
        case 4u: { return mat(vec3(sign_pow(c.x, 2.4), sign_pow(c.y, 2.4), sign_pow(c.z, 2.4))); }
        case 5u: { return mat(lab_to_xyz_d50(c)); }
        case 6u: { return mat(lab_to_xyz_d50(polar_to_rect(c))); }
        case 7u: { return mat(oklab_to_lms_cubed(c)); }
        case 8u: { return mat(oklab_to_lms_cubed(polar_to_rect(c))); }
        case 9u: {
            let s = hsl_to_srgb(c.x, c.y, c.z);
            return mat(vec3(decode_srgb(s.x), decode_srgb(s.y), decode_srgb(s.z)));
        }
        default: {
            let s = hwb_to_srgb(c.x, c.y, c.z);
            return mat(vec3(decode_srgb(s.x), decode_srgb(s.y), decode_srgb(s.z)));
        }
    }
}

fn hue_index() -> i32 {
    let kind = u32(header[2].x);
    if kind == 6u || kind == 8u { return 2; }
    if kind == 9u || kind == 10u { return 0; }
    return -1;
}

fn cbrt(v: f32) -> f32 {
    if v == 0.0 { return 0.0; }
    let y = sign(v) * pow(abs(v), THIRD);
    return y - (y * y * y - v) / (3.0 * y * y);
}

fn srgb_to_oklab(rgb: vec3<f32>) -> vec3<f32> {
    let lms = mul3(SRGB_TO_LMS, rgb);
    return mul3(LMS_TO_OKLAB, vec3(cbrt(lms.x), cbrt(lms.y), cbrt(lms.z)));
}

fn oklab_to_srgb(lab: vec3<f32>) -> vec3<f32> {
    return mul3(LMS_TO_SRGB, oklab_to_lms_cubed(lab));
}

struct Ray {
    found: bool,
    point: vec3<f32>,
}

fn cast_ray(start: vec3<f32>, end: vec3<f32>) -> Ray {
    var tfar = 3.4e38;
    var tnear = -3.4e38;
    var length = 0.0;
    var magnitude = 0.0;
    var out: Ray;
    out.found = false;
    let direction = end - start;
    for (var i = 0u; i < 3u; i += 1u) {
        let a = start[i];
        let d = direction[i];
        length = max(length, abs(d));
        magnitude = max(max(magnitude, abs(a)), abs(end[i]));
        if d != 0.0 {
            let t1 = (0.0 - a) / d;
            let t2 = (1.0 - a) / d;
            tnear = max(min(t1, t2), tnear);
            tfar = min(max(t1, t2), tfar);
        } else if a < 0.0 || a > 1.0 {
            return out;
        }
    }
    if length <= magnitude * 1e-5 { return out; }
    if tnear > tfar || tfar < 0.0 { return out; }
    if tnear < 0.0 { tnear = tfar; }
    if !finite(tnear) || abs(tnear) >= 3.4e38 { return out; }
    out.found = true;
    out.point = start + direction * tnear;
    return out;
}

fn in_unit(v: vec3<f32>) -> bool {
    return all(v >= vec3(0.0)) && all(v <= vec3(1.0));
}

fn gamut_map(rgb: vec3<f32>) -> vec3<f32> {
    if in_unit(rgb) { return rgb; }
    let lab = srgb_to_oklab(rgb);
    let lightness = lab.x;
    if lightness >= 1.0 { return vec3(1.0); }
    if lightness <= 0.0 { return vec3(0.0); }
    let chroma = length(lab.yz);
    if chroma == 0.0 { return clamp(rgb, vec3(0.0), vec3(1.0)); }
    let hue = lab.yz / chroma;
    var anchor = clamp(oklab_to_srgb(vec3(lightness, 0.0, 0.0)), vec3(0.0), vec3(1.0));
    let low = 1e-5;
    let high = 1.0 - 1e-5;
    var current = rgb;
    var last = rgb;
    for (var i = 0u; i < 4u; i += 1u) {
        if i > 0u {
            let here = srgb_to_oklab(current);
            let c = length(here.yz);
            current = oklab_to_srgb(vec3(lightness, c * hue.x, c * hue.y));
        }
        let ray = cast_ray(anchor, current);
        if !ray.found {
            current = last;
            break;
        }
        if i > 0u && all(current > vec3(low)) && all(current < vec3(high)) {
            anchor = current;
        }
        current = ray.point;
        last = ray.point;
    }
    return clamp(current, vec3(0.0), vec3(1.0));
}

fn decode(sample: vec4<f32>) -> vec4<f32> {
    let alpha = sample.w;
    if alpha <= 0.0 { return vec4(0.0); }
    if header[2].z != 0.0 && alpha <= 1.0
        && all(sample.xyz >= vec3(0.0)) && all(sample.xyz <= vec3(alpha)) {
        return sample;
    }
    var c = sample.xyz;
    let h = hue_index();
    for (var i = 0; i < 3; i += 1) {
        if i != h { c[i] = c[i] / alpha; }
    }
    let linear = gamut_map(to_linear(c));
    let a = min(alpha, 1.0);
    var out = linear;
    if header[2].y != 0.0 {
        out = vec3(encode_srgb(linear.x), encode_srgb(linear.y), encode_srgb(linear.z));
    }
    return vec4(out * a, a);
}

// ---- segments (resolve.rs) --------------------------------------------

fn ease(p: f32, exponent: f32) -> f32 {
    if exponent == 1.0 { return p; }
    if exponent == 0.0 { return select(0.0, 1.0, p > 0.0); }
    if exponent < 0.0 { return select(0.0, 1.0, p >= 1.0); }
    if p <= 0.0 { return 0.0; }
    return pow(p, exponent);
}

fn sample_in(s: Segment, u: f32) -> vec4<f32> {
    var c = s.c0;
    if !constant(s) {
        let p = clamp((u - s.origin) * s.inv_len, 0.0, 1.0);
        c = s.c0 + (s.c1 - s.c0) * ease(p, s.hint);
    }
    return decode(c);
}

fn find(t: f32) -> u32 {
    var lo = 0u;
    var hi = count();
    loop {
        if lo >= hi { break; }
        let mid = (lo + hi) / 2u;
        if segment_start(mid) <= t { lo = mid + 1u; } else { hi = mid; }
    }
    return max(lo, 1u) - 1u;
}

fn sample_line(t0: f32) -> vec4<f32> {
    if is_solid() { return header[8]; }
    var t = t0;
    if has_period() {
        let first = period_first();
        let length = period_length();
        let x = opaque(t - first);
        t = first + (x - length * floor(x / length));
    }
    let n = count();
    if n == 0u { return header[9]; }
    if t < segment_start(0u) { return header[9]; }
    let last = segment(n - 1u);
    if t >= last.end { return header[10]; }
    return sample_in(segment(find(t)), t);
}

// ---- integration (filter.rs) ------------------------------------------

struct Weight {
    w0: f32,
    w1: f32,
    origin: f32,
}

fn weight_at(w: Weight, u: f32) -> f32 {
    return w.w0 + w.w1 * (u - w.origin);
}

fn weight_over(w: Weight, x0: f32, y0: f32) -> f32 {
    let x = x0 - w.origin;
    let y = y0 - w.origin;
    return w.w0 * (y - x) + w.w1 * 0.5 * (y - x) * (y + x);
}

fn shifted(w: Weight, shift: f32) -> Weight {
    return Weight(w.w0, w.w1, opaque(w.origin - shift));
}

const G3X: f32 = 0.7745966692414834;
const G3W0: f32 = 0.5555555555555556;
const G3W1: f32 = 0.8888888888888888;

// Every function below calls the next from one site only (in a loop where
// there are several pieces), so drivers that inline do not multiply the
// colour decoding.
// As filter.rs `grading`: halvings toward a steep hint's end, from the
// exponent's binary exponent (exact on both paths).
fn grading_levels(e: f32) -> u32 {
    // -1 is how the header stores an infinite exponent (a step), as 0 is.
    if e == 1.0 || e <= 0.0 || !finite(e) { return 0u; }
    let e2 = frexp(e).exp;
    return min(u32(abs(e2)) + 4u, 16u);
}

// As filter.rs `graded_piece`.
fn graded_piece(k: u32, levels: u32, toward_end: bool) -> vec2<f32> {
    if levels == 0u { return vec2(0.0, 1.0); }
    // Exact powers of two (as filter.rs halves).
    var far = 1.0;
    for (var j = 0u; j < k; j += 1u) { far = far * 0.5; }
    var near = far * 0.5;
    if k == levels { near = 0.0; }
    if toward_end { return vec2(1.0 - far, 1.0 - near); }
    return vec2(near, far);
}

// As filter.rs `partial`: a whole segment from its moments; a part by
// 3-point Gauss–Legendre on pieces graded toward a steep hint's end.
fn partial(s: Segment, a: f32, b: f32, w: Weight) -> vec4<f32> {
    if b <= a { return vec4(0.0); }
    if constant(s) { return decode(s.c0) * weight_over(w, a, b); }
    let whole = a <= s.start && b >= s.end;
    if whole && header[7].z != 0.0 {
        return weight_at(w, s.start) * s.m0 + w.w1 * s.m1;
    }
    // As filter.rs `quadrature`: graded over the stop pair's own interval.
    let levels = grading_levels(s.hint);
    let toward_end = s.hint > 1.0;
    var origin = s.start;
    var length = s.end - s.start;
    if s.inv_len > 0.0 {
        origin = s.origin;
        length = 1.0 / s.inv_len;
    }
    var nodes = array<f32, 3>(-G3X, 0.0, G3X);
    var weights = array<f32, 3>(G3W0, G3W1, G3W0);
    var out = vec4(0.0);
    for (var k = 0u; k <= levels; k += 1u) {
        let piece = graded_piece(k, levels, toward_end);
        // The pair's own ends are [a, b]'s, as filter.rs `quadrature`.
        var pa = a;
        if piece.x != 0.0 { pa = max(origin + piece.x * length, a); }
        var pb = b;
        if piece.y != 1.0 { pb = min(origin + piece.y * length, b); }
        if pb <= pa { continue; }
        let mid = 0.5 * (pa + pb);
        let half = 0.5 * (pb - pa);
        for (var i = 0u; i < 3u; i += 1u) {
            let u = mid + half * nodes[i];
            out += sample_in(s, u) * (weights[i] * half * weight_at(w, u));
        }
    }
    return out;
}

// As filter.rs `whole`: Σ m0 and Σ (m1 + (start − r)·m0) over the whole
// segments lo .. hi, r segment lo's start, from the moment tree's nodes
// (each local to its own first segment, shifted by its distance from r),
// in the CPU's order. The tree follows the segments: node v's two vectors
// at 2v, 2v + 1; header[7].w its leaf count.
fn whole(lo: u32, hi: u32) -> array<vec4<f32>, 2> {
    let size = u32(header[7].w);
    let tree = seg_base + count() * SEGMENT_LEN;
    let r = segment_start(lo);
    var d0 = vec4(0.0);
    var d1 = vec4(0.0);
    var l = lo + size;
    var h = hi + size;
    var level = 0u;
    loop {
        if l >= h { break; }
        if (l & 1u) == 1u {
            let shift = segment_start((l << level) - size) - r;
            let m0 = fetch(tree + 2u * l);
            d0 += m0;
            d1 += fetch(tree + 2u * l + 1u) + shift * m0;
            l += 1u;
        }
        if (h & 1u) == 1u {
            h -= 1u;
            let shift = segment_start((h << level) - size) - r;
            let m0 = fetch(tree + 2u * h);
            d0 += m0;
            d1 += fetch(tree + 2u * h + 1u) + shift * m0;
        }
        l = l >> 1u;
        h = h >> 1u;
        level += 1u;
    }
    return array<vec4<f32>, 2>(d0, d1);
}

fn line_integral(a0: f32, b0: f32, w: Weight) -> vec4<f32> {
    var out = vec4(0.0);
    if b0 <= a0 { return out; }
    let n = count();
    if n == 0u {
        return header[9] * weight_over(w, a0, b0);
    }
    let lo = segment_start(0u);
    let hi = segment(n - 1u).end;
    if a0 < lo { out += header[9] * weight_over(w, a0, min(b0, lo)); }
    if b0 > hi { out += header[10] * weight_over(w, max(a0, hi), b0); }
    let a = max(a0, lo);
    let b = min(b0, hi);
    if b <= a { return out; }
    let i = find(a);
    let j = find(b);
    var which = array<u32, 2>(i, j);
    var lows = array<f32, 2>(a, segment_start(j));
    var highs = array<f32, 2>(b, b);
    var pieces = 1u;
    if i != j {
        highs[0] = segment(i).end;
        pieces = 2u;
        if j > i + 1u {
            let r = segment_start(i + 1u);
            let sums = whole(i + 1u, j);
            let k0 = weight_at(w, r);
            out += k0 * sums[0] + w.w1 * sums[1];
        }
    }
    for (var k = 0u; k < pieces; k += 1u) {
        out += partial(segment(which[k]), lows[k], highs[k], w);
    }
    return out;
}

fn repeated_integral(a: f32, b: f32, w: Weight) -> vec4<f32> {
    var lows = array<f32, 2>(a, 0.0);
    var highs = array<f32, 2>(b, 0.0);
    var shift = array<f32, 2>(0.0, 0.0);
    var pieces = 1u;
    var out = vec4(0.0);
    if has_period() {
        let origin = period_first();
        let length = period_length();
        let ja = floor((a - origin) / length);
        let jb = floor((b - origin) / length);
        shift[0] = ja * length;
        lows[0] = opaque(a - shift[0]);
        highs[0] = opaque(b - shift[0]);
        if ja != jb {
            highs[0] = origin + length;
            shift[1] = jb * length;
            lows[1] = origin;
            highs[1] = opaque(b - shift[1]);
            pieces = 2u;
            let n = jb - ja - 1.0;
            if n > 0.0 {
                let mean_j = 0.5 * (ja + jb);
                let k0 = n * weight_at(w, origin + mean_j * length);
                out += k0 * header[11] + n * w.w1 * header[13];
            }
        }
    }
    for (var k = 0u; k < pieces; k += 1u) {
        out += line_integral(lows[k], highs[k], shifted(w, shift[k]));
    }
    return out;
}

fn integral(a: f32, b: f32, w: Weight) -> vec4<f32> {
    if is_solid() { return header[8] * weight_over(w, a, b); }
    var lows = array<f32, 2>(a, 0.0);
    var highs = array<f32, 2>(b, 0.0);
    var shift = array<f32, 2>(0.0, 0.0);
    var pieces = 1u;
    var out = vec4(0.0);
    if is_conic() {
        let length = 360.0;
        let ja = floor(a / length);
        let jb = floor(b / length);
        shift[0] = ja * length;
        lows[0] = opaque(a - shift[0]);
        highs[0] = opaque(b - shift[0]);
        if ja != jb {
            highs[0] = length;
            shift[1] = jb * length;
            lows[1] = 0.0;
            highs[1] = opaque(b - shift[1]);
            pieces = 2u;
            let n = jb - ja - 1.0;
            if n > 0.0 {
                let mean_j = 0.5 * (ja + jb);
                let k0 = n * weight_at(w, mean_j * length);
                out += k0 * header[14] + n * w.w1 * header[15];
            }
        }
    }
    for (var k = 0u; k < pieces; k += 1u) {
        out += repeated_integral(lows[k], highs[k], shifted(w, shift[k]));
    }
    return out;
}

fn reduce(s: f32) -> f32 {
    if is_conic() { return s - 360.0 * floor(s / 360.0); }
    if has_period() {
        let first = period_first();
        let length = period_length();
        let x = opaque(s - first);
        return first + (x - length * floor(x / length));
    }
    return s;
}

// `x` as computed, hidden from the compiler's algebra: a GPU compiler may
// treat f32 arithmetic as real (the test machine's Vulkan driver turned
// `(s + h) − (s − h)` into
// `2h`, so a footprint `f32` had rounded to nothing far along the line
// kept its width and integrated to nothing — transparent pixels 1e8 along
// it, review round 6). The CPU's rounding is the point wherever a large
// value is subtracted from a sum or difference with it, so each such sum
// passes through here: an XOR with a uniform that is always 0, which a
// compiler cannot fold without knowing the uniform's value.
fn opaque(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ params.counts.w); }

// Finiteness by bit pattern (the exponent field all ones: an infinity or a
// NaN), which WGSL guarantees; comparisons with infinities and NaNs it
// does not (an implementation may assume neither occurs).

fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn is_nan(x: f32) -> bool {
    let bits = bitcast<u32>(x);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
fn sign_bit(x: f32) -> bool { return (bitcast<u32>(x) & 0x80000000u) != 0u; }
// `|s| + a` is finite, decided without forming the sum (which could
// overflow): both finite, and |s| at most the largest float less `a`.
fn reach_finite(s: f32, a: f32) -> bool {
    return finite(s) && finite(a) && abs(s) <= 3.4028235e38 - a;
}

// `hit`: a limit applies; `sample`: it is the point sample at `s` (taken
// by `filtered`'s one call, not here).
struct Limit {
    hit: bool,
    sample: bool,
    value: vec4<f32>,
}

// As filter.rs `limit`: a centre or footprint past f32, a footprint over a
// million periods or turns, and integrals past f32.
fn limit(s: f32, a: f32, wild: bool) -> Limit {
    let moments = header[7].z != 0.0;
    if is_conic() || has_period() {
        var length = 360.0;
        var average = header[14] / 360.0;
        if !is_conic() {
            length = period_length();
            average = header[11] / length;
        }
        if !moments {
            if finite(s) { return Limit(true, true, vec4(0.0)); }
            return Limit(true, false, average);
        }
        if wild || !reach_finite(s, a) || a * 1e-6 >= length { return Limit(true, false, average); }
        return Limit(false, false, vec4(0.0));
    }
    let middle = 0.5 * header[9] + 0.5 * header[10];
    if is_nan(s) || (finite(s) && (wild || !reach_finite(s, a))) { return Limit(true, false, middle); }
    if !finite(s) && !sign_bit(s) { return Limit(true, false, header[10]); }
    if !finite(s) { return Limit(true, false, header[9]); }
    if !moments { return Limit(true, true, vec4(0.0)); }
    return Limit(false, false, vec4(0.0));
}

// `fold`: a zero-width field's footprint across its cusp (filter.rs
// `crosses_cusp`), `s0` the signed u = x − c: as filter.rs `folded`, the
// trapezoid's pieces folded at 0, here so the integrals keep one call site
// (the driver inlines every call: a second site, in a separate zero-width
// function, made a test's first pipeline compile take 65 s and 3 GB on
// this machine's default adapter, against 10 s and 0.5 GB).
fn filtered(s0: f32, alpha: f32, beta: f32, fold: bool) -> vec4<f32> {
    let a = max(abs(alpha), abs(beta));
    let b = min(abs(alpha), abs(beta));
    var s = s0;
    if fold {
        if a < 1e-6 { return sample_line(abs(s0)); }
    } else {
        s = reduce(s0);
        // A footprint that is not a number reaches past f32 (filter.rs).
        let wild = !finite(alpha) || !finite(beta);
        let limited = limit(s, a, wild);
        if limited.hit && !limited.sample { return limited.value; }
        if a < 1e-6 || limited.hit { return sample_line(s); }
    }
    let n = count();
    // As filter.rs: a footprint wholly in a pad, from the distances to the
    // line's ends, before any endpoint is built.
    if !fold && !has_period() && !is_conic() && n > 0u {
        let reach = 0.5 * a + 0.5 * b;
        if segment(n - 1u).end - s <= -reach { return header[10]; }
        if segment_start(0u) - s >= reach { return header[9]; }
    }
    // Within one segment (one smooth piece): the centre value, or the
    // trapezoid in the footprint's own coordinate (filter.rs `local`).
    if !fold && !is_solid() && n > 0u {
        let half = 0.5 * a + 0.5 * b;
        let lo = s - half;
        let hi = s + half;
        let first = segment_start(0u);
        let last_end = segment(n - 1u).end;
        let conic_ok = !is_conic() || (lo >= 0.0 && hi < 360.0);
        if lo >= first && hi < last_end && conic_ok {
            let k = find(lo);
            if find(hi) == k {
                let seg = segment(k);
                if !steep_end_in(seg) && half < (seg.end - seg.start) / 128.0 {
                    return sample_in(seg, s);
                }
                return local(seg, s, a, b);
            }
        }
    }
    // The ends as f32 rounds them, kept from the compiler's algebra (see
    // `opaque`): their difference, and each one's from s, is what the
    // mass is normalised by.
    var lows = array<f32, 3>(opaque(s - 0.5 * a), 0.0, 0.0);
    var highs = array<f32, 3>(opaque(s + 0.5 * a), 0.0, 0.0);
    let width = highs[0] - lows[0];
    var weights = array<Weight, 3>(
        Weight(1.0 / width, 0.0, s), Weight(0.0, 0.0, s), Weight(0.0, 0.0, s),
    );
    var pieces = 1u;
    var divisors = array<f32, 3>(1.0, 1.0, 1.0);
    if b >= 1e-4 * a {
        let outer = 0.5 * a + 0.5 * b;
        let inner = 0.5 * a - 0.5 * b;
        // As filter.rs: the ramps against (v ± outer)/a, then divided by b,
        // so neither a·b nor 1/(a·b) is formed.
        let ramp = 1.0 / a;
        let ends = array<f32, 4>(opaque(s - outer), opaque(s - inner), opaque(s + inner), opaque(s + outer));
        lows = array<f32, 3>(ends[0], ends[1], ends[2]);
        highs = array<f32, 3>(ends[1], ends[2], ends[3]);
        weights = array<Weight, 3>(
            Weight(outer * ramp, ramp, s), Weight(1.0 / a, 0.0, s), Weight(outer * ramp, -ramp, s),
        );
        divisors = array<f32, 3>(b, 1.0, b);
        pieces = 3u;
    } else if !(width > 0.0) {
        return sample_line(select(s, abs(s), fold));
    }
    // Normalised by the weights' own mass over what f32 represents (but
    // not one box, as filter.rs). Folded: each piece twice, u ≥ 0 as it
    // is, u < 0 as v = −u in [−min(hi, 0), −lo] with the weight mirrored.
    var out = vec4(0.0);
    var mass = 0.0;
    var sides = 1u;
    if fold { sides = 2u; }
    for (var k = 0u; k < pieces * sides; k += 1u) {
        let i = k / sides;
        var w = weights[i];
        var x = lows[i];
        var y = highs[i];
        if fold {
            if k % 2u == 0u {
                x = max(x, 0.0);
            } else {
                w = Weight(w.w0, -w.w1, -w.origin);
                let lo = x;
                x = -min(y, 0.0);
                y = -lo;
            }
            if !(y > x) { continue; }
        }
        mass += weight_over(w, x, y) / divisors[i];
        out += integral(x, y, w) / divisors[i];
    }
    if pieces == 1u && !fold { return out; }
    if !(mass > 0.0) || !finite(mass) { return sample_line(select(s, abs(s), fold)); }
    return out / mass;
}

// As filter.rs `steep_end_in`.
fn steep_end_in(s: Segment) -> bool {
    if s.hint == 1.0 || s.inv_len == 0.0 { return false; }
    let levels = grading_levels(s.hint);
    if levels == 0u { return false; }
    // Within 2^-21 of the pair's end, as filter.rs `STEEP_END`.
    if s.hint > 1.0 { return (s.end - s.origin) * s.inv_len >= 1.0 - 1.0 / 2097152.0; }
    return s.start <= s.origin;
}

const G5X0: f32 = 0.906179845938664;
const G5X1: f32 = 0.5384693101056831;
const G5W0: f32 = 0.2369268850561891;
const G5W1: f32 = 0.4786286704993665;
const G5W2: f32 = 0.5688888888888889;

// As filter.rs `local`: the trapezoid in v = u − s, 5-point Gauss–Legendre.
fn local(seg: Segment, s: f32, a: f32, b: f32) -> vec4<f32> {
    let base = (s - seg.origin) * seg.inv_len;
    var los = array<f32, 3>(-0.5 * a, 0.0, 0.0);
    var his = array<f32, 3>(0.5 * a, 0.0, 0.0);
    var wlos = array<f32, 3>(1.0, 0.0, 0.0);
    var whis = array<f32, 3>(1.0, 0.0, 0.0);
    if !(b < 1e-4 * a) {
        let outer = 0.5 * a + 0.5 * b;
        let inner = 0.5 * a - 0.5 * b;
        los = array<f32, 3>(-outer, -inner, inner);
        his = array<f32, 3>(-inner, inner, outer);
        wlos = array<f32, 3>(0.0, 1.0, 1.0);
        whis = array<f32, 3>(1.0, 1.0, 0.0);
    }
    var xs = array<f32, 5>(-G5X0, -G5X1, 0.0, G5X1, G5X0);
    var ws = array<f32, 5>(G5W0, G5W1, G5W2, G5W1, G5W0);
    var out = vec4(0.0);
    var mass = 0.0;
    for (var k = 0u; k < 3u; k += 1u) {
        let lo = los[k];
        let hi = his[k];
        if !(hi > lo) { continue; }
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for (var i = 0u; i < 5u; i += 1u) {
            let x = xs[i];
            let v = mid + half * x;
            let weight = ws[i] * half * (wlos[k] + (whis[k] - wlos[k]) * 0.5 * (x + 1.0));
            var c = seg.c0;
            if !constant(seg) {
                let p = clamp(base + v * seg.inv_len, 0.0, 1.0);
                c = seg.c0 + (seg.c1 - seg.c0) * ease(p, seg.hint);
            }
            out += decode(c) * weight;
            mass += weight;
        }
    }
    if !(mass > 0.0) { return sample_in(seg, s); }
    return out / mass;
}

// ---- the field (field.rs) ---------------------------------------------

fn atan2_degrees(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let big = max(ax, ay);
    if big == 0.0 { return 0.0; }
    let a = min(ax, ay) / big;
    let s = a * a;
    var h = ATAN7;
    h = h * s + ATAN6;
    h = h * s + ATAN5;
    h = h * s + ATAN4;
    h = h * s + ATAN3;
    h = h * s + ATAN2;
    h = h * s + ATAN1;
    h = h * s + ATAN0;
    var r = h * a;
    if ay > ax { r = HALF_PI - r; }
    if x < 0.0 { r = PI - r; }
    if y < 0.0 { r = -r; }
    return r * DEGREES;
}

// As field.rs `t_at` / `gradient_at` / `singular_distance_at`: at the point
// `p` relative to the field's origin (a linear line's point at its first
// stop, moved by whole periods for a repeating one; a centre), which
// the CPU's header keeps (h0.yz) but the shader never needs: every point it
// is handed is relative to it already (review round 6, finding 3).
fn field_t(p: vec2<f32>) -> f32 {
    let h0 = header[0];
    switch field_kind() {
        case 0u: {
            let d = header[1].xy;
            return p.x * d.x + p.y * d.y;
        }
        case 1u: {
            let dx = p.x;
            let dy = p.y * h0.w;
            return sqrt(dx * dx + dy * dy);
        }
        case 2u: { return abs(p.x); }
        case 3u: { return 0.0; }
        default: {
            let angle = atan2_degrees(p.x, -p.y);
            let x = angle - h0.w;
            return x - 360.0 * floor(x / 360.0);
        }
    }
}

fn field_gradient(p: vec2<f32>) -> vec2<f32> {
    let h0 = header[0];
    switch field_kind() {
        case 0u: { return header[1].xy; }
        case 1u: {
            let dx = p.x;
            let dy = p.y;
            let ratio = h0.w;
            let t = sqrt(dx * dx + dy * ratio * dy * ratio);
            if t == 0.0 { return vec2(0.0); }
            return vec2(dx / t, dy * ratio * ratio / t);
        }
        case 2u: { return vec2(select(1.0, -1.0, p.x < 0.0), 0.0); }
        case 3u: { return vec2(0.0); }
        default: {
            let dx = p.x;
            let dy = p.y;
            let r2 = dx * dx + dy * dy;
            if r2 == 0.0 { return vec2(0.0); }
            let k = DEGREES / r2;
            return vec2(-dy * k, dx * k);
        }
    }
}

// The distance to where t is not smooth; negative where it is smooth.
fn singular_distance(p: vec2<f32>) -> f32 {
    let h0 = header[0];
    switch field_kind() {
        case 1u: {
            let dx = p.x;
            let dy = p.y;
            let ratio = h0.w;
            return sqrt(dx * dx + dy * ratio * dy * ratio) / max(ratio, 1.0);
        }
        case 2u: { return abs(p.x); }
        case 4u: { return sqrt(p.x * p.x + p.y * p.y); }
        default: { return -1.0; }
    }
}

// As filter.rs `crosses_cusp`.
fn crosses_cusp(u: f32, alpha: f32, beta: f32) -> bool {
    if !finite(u) || !finite(alpha) || !finite(beta) { return false; }
    let a = max(abs(alpha), abs(beta));
    let b = min(abs(alpha), abs(beta));
    if !reach_finite(u, a) { return false; }
    var outer = 0.5 * a;
    if !(b < 1e-4 * a) { outer = 0.5 * a + 0.5 * b; }
    return abs(u) < outer;
}

fn affine_pixel(p: vec2<f32>, delta: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>) -> vec4<f32> {
    let q = p + delta;
    var s = field_t(q);
    let g = field_gradient(q);
    var alpha = g.x * j0.x + g.y * j0.y;
    var beta = g.x * j1.x + g.y * j1.y;
    var fold = false;
    if field_kind() == 2u {
        // As filter.rs `affine_pixel_at`: t = |u| from the x extent alone;
        // across the cusp, folded.
        let u = p.x + delta.x;
        alpha = j0.x;
        beta = j1.x;
        fold = crosses_cusp(u, alpha, beta);
        s = select(abs(u), u, fold);
    }
    return filtered(s, alpha, beta, fold);
}

// As filter.rs `Resolved::far`: a non-repeating radial gradient under a
// footprint a million times wider than where its line lies from `p` is the
// last pad's colour. Not a zero-width one: its `t` does not vary along y,
// so the whole footprint's reach says nothing (filter.rs `folded`).
fn far(p: vec2<f32>, reach: f32) -> bool {
    if field_kind() != 1u || has_period() || !finite(reach) { return false; }
    let ratio = header[0].w;
    let n = count();
    var end = 0.0;
    if n > 0u { end = max(segment(n - 1u).end, 0.0); }
    let extent = max(abs(p.x), abs(p.y)) + end * max(1.0 / ratio, 1.0);
    return reach * 1e-6 >= extent;
}

fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 { return a.x * b.y - a.y * b.x; }

// As filter.rs `curves_across`: the footprint (in the disk's metric,
// `rel` from the centre) within 16 of its reaches of the centre, or the
// level circles bowing across it by more than a small part of t's spread.
fn curves_across(rel: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>) -> bool {
    let reach = 0.5 * (length(j0) + length(j1));
    let r = length(rel);
    if reach * 16.0 > r { return true; }
    if !(r > 0.0) || !finite(r) { return false; }
    let u = rel / r;
    let spread = abs(dot(j0, u)) + abs(dot(j1, u));
    let along = abs(j0.x * u.y - j0.y * u.x) + abs(j1.x * u.y - j1.y * u.x);
    return along * along * 32.0 > r * spread;
}

// As filter.rs `Resolved::piece`.
fn piece(lo: f32, hi: f32, w: Weight) -> vec4<f32> {
    // Every step of the resolution test as f32 rounds it (`opaque`): left
    // to the compiler, `((r + w) − r) − w` reassociates to
    // `(r + w) − (r + w)`, 0 (this machine's NVIDIA adapter; review round
    // 7, `tests/shader_algebra.rs`), and an unresolved piece is integrated
    // over ends that coincide: nothing, its weight still counted.
    let width = opaque(hi - lo);
    var reduced = lo;
    if is_conic() {
        reduced = lo - 360.0 * floor(lo / 360.0);
    } else if has_period() {
        let first = period_first();
        let length = period_length();
        let x = opaque(lo - first);
        reduced = first + (x - length * floor(x / length));
    }
    if abs(opaque(opaque(reduced + width) - reduced) - width) > 1e-3 * width {
        return sample_line(0.5 * (lo + hi)) * weight_over(w, lo, hi);
    }
    return integral(lo, hi, w);
}

fn sort_cuts(cuts: ptr<function, array<f32, 256>>, n: u32) {
    for (var i = 1u; i < n; i += 1u) {
        let x = (*cuts)[i];
        var j = i;
        loop {
            if j == 0u || (*cuts)[j - 1u] <= x { break; }
            (*cuts)[j] = (*cuts)[j - 1u];
            j -= 1u;
        }
        (*cuts)[j] = x;
    }
}

const FAN_PIECES: u32 = 32u;

fn conic_angle(x: vec2<f32>) -> f32 {
    let a = atan2_degrees(x.x, -x.y) - header[0].w;
    return a - 360.0 * floor(a / 360.0);
}

// As filter.rs `Resolved::conic_fan`. Returns w < 0 for "none".
fn conic_fan(p: vec2<f32>, j0w: vec2<f32>, j1w: vec2<f32>, reach: f32) -> vec4<f32> {
    if !(reach > 0.0) || !finite(reach) { return vec4(-1.0); }
    let k = 1.0 / reach;
    let rel = p * k;
    let j0 = j0w * k;
    let j1 = j1w * k;
    var v = array<vec2<f32>, 4>(
        rel + j0 * -0.5 + j1 * -0.5,
        rel + j0 * 0.5 + j1 * -0.5,
        rel + j0 * 0.5 + j1 * 0.5,
        rel + j0 * -0.5 + j1 * 0.5,
    );
    var area = 0.0;
    var out = vec4(0.0);
    for (var i = 0u; i < 4u; i += 1u) {
        let a = v[i];
        let b = v[(i + 1u) % 4u];
        let e = b - a;
        let big_k = cross2(a, e);
        if big_k == 0.0 || !finite(big_k) { continue; }
        area += big_k;
        let start = conic_angle(a);
        let end = conic_angle(b);
        var sweep = end - start;
        if sweep > 180.0 { sweep -= 360.0; } else if sweep < -180.0 { sweep += 360.0; }
        var cuts: array<f32, 256>;
        var n = 0u;
        for (var c = 0u; c <= FAN_PIECES; c += 1u) {
            cuts[n] = f32(c) / f32(FAN_PIECES);
            n += 1u;
        }
        for (var c = 1u; c < FAN_PIECES; c += 1u) {
            let r = radians(start + sweep * f32(c) / f32(FAN_PIECES));
            let dir = vec2(sin(r), -cos(r));
            let denom = cross2(dir, e);
            if denom != 0.0 {
                cuts[n] = clamp(-cross2(dir, a) / denom, 0.0, 1.0);
                n += 1u;
            }
        }
        let length2 = dot(e, e);
        if length2 > 0.0 {
            let foot = clamp(-dot(a, e) / length2, 0.0, 1.0);
            let h = abs(big_k) / sqrt(length2);
            cuts[n] = foot;
            n += 1u;
            var step = h / sqrt(length2);
            var count = 0u;
            loop {
                if !(step < 1.0) || count >= 60u { break; }
                let lo = foot - step;
                let hi = foot + step;
                if lo >= 0.0 && lo <= 1.0 { cuts[n] = lo; n += 1u; }
                if hi >= 0.0 && hi <= 1.0 { cuts[n] = hi; n += 1u; }
                step *= 1.25;
                count += 1u;
            }
        }
        sort_cuts(&cuts, n);
        var edge = vec4(0.0);
        var mass = 0.0;
        var l0 = 0.0;
        let x0 = a;
        var d0 = dot(x0, x0) * (PI / 180.0) / abs(big_k);
        var unwrapped = start;
        var t0 = unwrapped;
        for (var c = 1u; c < n; c += 1u) {
            let l1 = cuts[c];
            if l1 <= l0 { continue; }
            let x = a + e * l1;
            let raw = conic_angle(x);
            let d1 = dot(x, x) * (PI / 180.0) / abs(big_k);
            var st = raw - (unwrapped - 360.0 * floor(unwrapped / 360.0));
            if st > 180.0 { st -= 360.0; } else if st < -180.0 { st += 360.0; }
            let t1 = unwrapped + st;
            var lo = t0; var hi = t1; var dlo = d0; var dhi = d1;
            if t1 < t0 { lo = t1; hi = t0; dlo = d1; dhi = d0; }
            let dl = l1 - l0;
            if hi > lo {
                let linear = 0.5 * (dlo + dhi) * (hi - lo);
                var scale = 0.0;
                if linear > 0.0 { scale = dl / linear; }
                let w = Weight(dlo * scale, (dhi - dlo) / (hi - lo) * scale, lo);
                mass += dl;
                edge += piece(lo, hi, w);
            } else if dl > 0.0 {
                mass += dl;
                edge += sample_line(lo) * dl;
            }
            unwrapped = t1;
            l0 = l1; t0 = t1; d0 = d1;
        }
        if mass > 0.0 { out += edge * (big_k / mass); }
    }
    if area == 0.0 || !finite(area) || !finite(out.x) || !finite(out.y) || !finite(out.z) || !finite(out.w) {
        return vec4(-1.0);
    }
    return out / area;
}

const DISK_PIECES: u32 = 16u;

struct Disk {
    v: array<vec2<f32>, 4>,
    inside: bool,
}

// As filter.rs `angle_of`: atan2 in radians by the shared polynomial.
fn angle_of(y: f32, x: f32) -> f32 {
    return atan2_degrees(y, x) * 0.017453292;
}

// As filter.rs `radial_disk`'s `disk_area`: per edge, in its own frame
// (x along it from the foot of the perpendicular from the centre, d that
// perpendicular's signed length), the crossings at x = ±√(r² − d²).
fn disk_area(d: Disk, r: f32) -> f32 {
    var total = 0.0;
    for (var i = 0u; i < 4u; i += 1u) {
        let a = d.v[i];
        let b = d.v[(i + 1u) % 4u];
        let e = b - a;
        let len = length(e);
        if !(len > 0.0) { continue; }
        let u = e / len;
        let dd = cross2(u, a);
        let xa = dot(a, u);
        let xb = dot(b, u);
        let crosses = r > abs(dd);
        var h = 0.0;
        if crosses { h = sqrt((r - abs(dd)) * (r + abs(dd))); }
        var stops = array<f32, 4>(xa, xb, xb, xb);
        var n = 1u;
        if crosses && -h > xa && -h < xb { stops[n] = -h; n += 1u; }
        if crosses && h > xa && h < xb { stops[n] = h; n += 1u; }
        stops[n] = xb;
        for (var k = 0u; k < n; k += 1u) {
            let x1 = stops[k];
            let x2 = stops[k + 1u];
            let inside = crosses && abs(0.5 * (x1 + x2)) <= h;
            let turn = dd * (x1 - x2);
            if inside {
                total += 0.5 * turn;
            } else if turn != 0.0 {
                total += 0.5 * r * r * angle_of(turn, x1 * x2 + dd * dd);
            }
        }
    }
    return total;
}

// As filter.rs `Resolved::radial_disk`. Returns w < 0 for "none".
fn radial_disk(p: vec2<f32>, j0w: vec2<f32>, j1w: vec2<f32>) -> vec4<f32> {
    let ratio = header[0].w;
    let rel = vec2(p.x, p.y * ratio);
    let j0 = vec2(j0w.x, j0w.y * ratio);
    let j1 = vec2(j1w.x, j1w.y * ratio);
    let scale = max(max(abs(rel.x), abs(rel.y)), max(abs(j0.x) + abs(j1.x), abs(j0.y) + abs(j1.y)));
    if !(scale > 0.0) || !finite(scale) { return vec4(-1.0); }
    let k = 1.0 / scale;
    var d: Disk;
    d.v = array<vec2<f32>, 4>(
        (rel + j0 * -0.5 + j1 * -0.5) * k,
        (rel + j0 * 0.5 + j1 * -0.5) * k,
        (rel + j0 * 0.5 + j1 * 0.5) * k,
        (rel + j0 * -0.5 + j1 * 0.5) * k,
    );
    var area = 0.0;
    for (var i = 0u; i < 4u; i += 1u) { area += cross2(d.v[i], d.v[(i + 1u) % 4u]); }
    if area == 0.0 || !finite(area) { return vec4(-1.0); }
    if area < 0.0 {
        let t = d.v[1]; d.v[1] = d.v[3]; d.v[3] = t;
    }
    var cuts: array<f32, 256>;
    var n = 0u;
    cuts[n] = 0.0; n += 1u;
    var feet = array<f32, 5>(-1.0, -1.0, -1.0, -1.0, -1.0);
    var nf = 0u;
    d.inside = true;
    for (var i = 0u; i < 4u; i += 1u) {
        let a = d.v[i];
        let e = d.v[(i + 1u) % 4u] - a;
        if cross2(e, -a) < 0.0 { d.inside = false; }
    }
    var nearest = 0.0;
    if !d.inside { nearest = 3.0e38; }
    var farthest = 0.0;
    for (var i = 0u; i < 4u; i += 1u) {
        let a = d.v[i];
        let e = d.v[(i + 1u) % 4u] - a;
        let len = length(e);
        if len == 0.0 { continue; }
        farthest = max(farthest, length(a));
        cuts[n] = length(a); n += 1u;
        let l = clamp(-dot(a, e) / (len * len), 0.0, 1.0);
        let q = a + e * l;
        let dq = length(q);
        if !d.inside { nearest = min(nearest, dq); }
        if l > 0.0 && l < 1.0 {
            feet[nf] = dq; nf += 1u;
            cuts[n] = dq; n += 1u;
        }
    }
    if !d.inside {
        cuts[n] = nearest; n += 1u;
        feet[nf] = nearest; nf += 1u;
    }
    if !finite(farthest * scale) { return vec4(-1.0); }
    cuts[n] = farthest; n += 1u;
    sort_cuts(&cuts, n);
    // The fine cuts, in a second array.
    var fine: array<f32, 256>;
    var m = 0u;
    var prev = -1.0;
    for (var c = 0u; c + 1u < n; c += 1u) {
        let lo = cuts[c];
        let hi = cuts[c + 1u];
        if !(hi > lo) || lo == prev { continue; }
        prev = lo;
        for (var q = 0u; q < DISK_PIECES; q += 1u) {
            if m < 254u { fine[m] = lo + (hi - lo) * f32(q) / f32(DISK_PIECES); m += 1u; }
        }
        var lo_foot = false;
        var hi_foot = false;
        for (var f = 0u; f < nf; f += 1u) {
            if feet[f] == lo { lo_foot = true; }
            if feet[f] == hi { hi_foot = true; }
        }
        if lo_foot {
            var step = (hi - lo) / f32(DISK_PIECES);
            for (var g = 0u; g < 8u; g += 1u) {
                step *= 0.5;
                if m < 254u { fine[m] = lo + step; m += 1u; }
            }
        }
        if hi_foot {
            var step = (hi - lo) / f32(DISK_PIECES);
            for (var g = 0u; g < 8u; g += 1u) {
                step *= 0.5;
                if m < 254u { fine[m] = hi - step; m += 1u; }
            }
        }
    }
    fine[m] = farthest; m += 1u;
    sort_cuts(&fine, m);
    // As filter.rs: dA/dt linear on each piece, fitted to the exact areas
    // of its two halves.
    var out = vec4(0.0);
    var mass = 0.0;
    // A(0) = 0 (fine[0] is radius 0). Half pieces, one area each: one call
    // site of `disk_area` (the driver inlines every call).
    var below = 0.0;
    var left = 0.0;
    for (var q = 0u; q + 2u < 2u * m; q += 1u) {
        let c = q / 2u;
        let lo = fine[c];
        let hi = fine[c + 1u];
        if !(hi > lo) { continue; }
        let area = disk_area(d, select(hi, 0.5 * (lo + hi), q % 2u == 0u));
        if q % 2u == 0u {
            left = area - below;
            below = area;
            continue;
        }
        let right = area - below;
        below = area;
        let pc = max(left + right, 0.0);
        if pc == 0.0 { continue; }
        let tlo = lo * scale;
        let thi = hi * scale;
        if !(thi > tlo) {
            // Distinct radii that are one t once scaled back (filter.rs).
            mass += pc * scale;
            out += sample_line(tlo) * (pc * scale);
            continue;
        }
        // The density per unit τ; in t its slope divided by the scale.
        let half = 0.5 * (hi - lo);
        var w1 = (right - left) / half / half;
        var w0 = left / half - 0.5 * w1 * half;
        if !finite(w1) || !finite(w0) {
            w0 = 0.5 * pc / half;
            w1 = 0.0;
        }
        let w = Weight(w0, w1 / scale, tlo);
        mass += weight_over(w, tlo, thi);
        out += piece(tlo, thi, w);
    }
    if !(mass > 0.0) || !finite(mass) || !finite(out.x) || !finite(out.y) || !finite(out.z) || !finite(out.w) {
        return vec4(-1.0);
    }
    return out / mass;
}

// As filter.rs `conic_bend`: how far the conic angle is from affine over
// the footprint (`rel` from the centre), times `|rel|`: the largest share
// of it an edge's ray can be misplaced by, from the columns across (τ) and
// along (h) the radius.
fn conic_bend(rel: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>) -> f32 {
    let r = length(rel);
    if !(r > 0.0) || !finite(r) { return 0.0; }
    let u = rel / r;
    var c0 = vec2(j0.x * u.y - j0.y * u.x, j0.x * u.x + j0.y * u.y);
    var c1 = vec2(j1.x * u.y - j1.y * u.x, j1.x * u.x + j1.y * u.y);
    if c0.x < 0.0 { c0 = -c0; }
    if c1.x < 0.0 { c1 = -c1; }
    var big = c1;
    var small = c0;
    if c0.x >= c1.x { big = c0; small = c1; }
    let tb = big.x;
    let hb = big.y;
    let ts = small.x;
    let hs = small.y;
    if !(tb > 0.0) || !finite(tb) || !finite(hb) || !finite(hs) { return 0.0; }
    let plateau = 0.5 * tb - 0.5 * ts;
    var most = plateau * plateau * (abs(hb) / tb) / tb;
    if ts > 0.0 {
        let k = hs - hb * (ts / tb);
        for (var i = 0u; i <= 16u; i += 1u) {
            let d = plateau + ts * (f32(i) / 16.0);
            let a1 = (d - 0.5 * tb) / ts;
            let m = d * (hb / tb) + k * (0.5 * a1 + 0.25);
            most = max(most, abs(d * m * (0.5 - a1) / tb));
        }
    }
    return most;
}

// As filter.rs `conic_split`: the pieces along each column a conic
// footprint is cut into so each piece bends by at most a third of a step
// at its nearest point to the centre; (1, 1) where the whole one does.
fn conic_split(rel: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>, reach: f32) -> vec2<u32> {
    let limit = (length(rel) - reach) * (1.0 / 768.0);
    if conic_bend(rel, j0, j1) <= limit { return vec2(1u); }
    let l0 = length(j0);
    let l1 = length(j1);
    let longest = max(l0, l1);
    var n = 2u;
    loop {
        let split = vec2(
            clamp(u32(ceil(f32(n) * l0 / longest)), 1u, n),
            clamp(u32(ceil(f32(n) * l1 / longest)), 1u, n),
        );
        if n >= 32u || conic_bend(rel, j0 / f32(split.x), j1 / f32(split.y)) <= limit { return split; }
        n = n * 2u;
    }
    return vec2(1u);
}

fn pixel(p: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>) -> vec4<f32> {
    if is_solid() { return header[8]; }
    let reach = 0.5 * (length(j0) + length(j1));
    if far(p, reach) { return header[10]; }
    let kind = field_kind();
    let d = singular_distance(p);
    var n = vec2(1u);
    if kind != 2u {
        // (A zero-width field: exact in `affine_pixel`, never subdivided.)
        // As filter.rs: near a centre, a conic pixel over its angles and a
        // radial one over its radii; a radial one also near its centre in
        // the disk's metric, or where the circles bow across it.
        let near = d >= 0.0 && reach * 16.0 > d;
        var disk = near && kind == 1u;
        if kind == 1u && !near {
            let ratio = header[0].w;
            let rel = vec2(p.x, p.y * ratio);
            disk = curves_across(rel, vec2(j0.x, j0.y * ratio), vec2(j1.x, j1.y * ratio));
        }
        var exact = vec4(-1.0);
        if near && is_conic() { exact = conic_fan(p, j0, j1, reach); }
        else if disk { exact = radial_disk(p, j0, j1); }
        if exact.w >= 0.0 { return exact; }
        if d >= 0.0 && reach > d { n = vec2(8u); } else if near { n = vec2(4u); }
        // As filter.rs: a conic footprint cut where its rays tilt across it.
        else if is_conic() { n = conic_split(p, j0, j1, reach); }
    }
    let nf = vec2<f32>(n);
    let s0 = j0 / nf.x;
    let s1 = j1 / nf.y;
    var out = vec4(0.0);
    for (var j = 0u; j < n.y; j += 1u) {
        for (var i = 0u; i < n.x; i += 1u) {
            let x = (f32(i) + 0.5) / nf.x - 0.5;
            let y = (f32(j) + 0.5) / nf.y - 0.5;
            var delta = vec2(0.0);
            if n.x > 1u || n.y > 1u { delta = j0 * x + j1 * y; }
            out += affine_pixel(p, delta, s0, s1);
        }
    }
    return out / (nf.x * nf.y);
}

fn is_flat(p: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>) -> bool {
    if is_solid() { return true; }
    let reach = 0.5 * (length(j0) + length(j1));
    let d = singular_distance(p);
    // As filter.rs: no exclusion for a zero-width field (its t over the
    // footprint stays within the interval tested), and none past the
    // circles bowing across the footprint.
    if field_kind() != 2u && d >= 0.0 && reach * 16.0 > d { return false; }
    if field_kind() == 1u {
        let ratio = header[0].w;
        let rel = vec2(p.x, p.y * ratio);
        if curves_across(rel, vec2(j0.x, j0.y * ratio), vec2(j1.x, j1.y * ratio)) { return false; }
    }
    // Nor where a conic footprint's rays tilt across it.
    if is_conic() && any(conic_split(p, j0, j1, reach) != vec2(1u)) { return false; }
    let s0 = field_t(p);
    let g = field_gradient(p);
    let alpha = g.x * j0.x + g.y * j0.y;
    let beta = g.x * j1.x + g.y * j1.y;
    let half = 0.5 * abs(alpha) + 0.5 * abs(beta);
    // Not flat where the centre or the reach is past f32 (as filter.rs).
    if !finite(s0) || !finite(half) { return false; }
    var s = s0;
    var end = 3.4e38;
    var start = -3.4e38;
    if is_conic() {
        s = s0 - 360.0 * floor(s0 / 360.0);
        end = 360.0;
        start = 0.0;
    } else if has_period() {
        s = reduce(s0);
        end = period_first() + period_length();
        start = period_first();
    }
    let lo = s - half;
    let hi = s + half;
    if lo < start || hi >= end { return false; }
    let n = count();
    if n == 0u { return true; }
    let first = segment_start(0u);
    let last_end = segment(n - 1u).end;
    if hi < first || lo >= last_end { return true; }
    if lo < first || hi >= last_end { return false; }
    let k = find(lo);
    return find(hi) == k && constant(segment(k));
}

// ---- painting (paint.rs) ----------------------------------------------

fn coverage_rect(rect: vec4<f32>, p: vec2<f32>, size: f32) -> f32 {
    let h = 0.5 * size;
    let cx = clamp((min(p.x + h, rect.z) - max(p.x - h, rect.x)) / size, 0.0, 1.0);
    let cy = clamp((min(p.y + h, rect.w) - max(p.y - h, rect.y)) / size, 0.0, 1.0);
    return cx * cy;
}

// `x / y`, as the CPU's division, for a `y` past 2^126 too: a GPU may
// divide as `x · (1 / y)`, and `1 / y` is then subnormal, which it may
// flush to zero (a corner of radius 1.7e38 measured `q = 0` and was
// dropped). Both scaled by 2^-64 first, which is exact.
fn ratio(x: f32, y: f32) -> f32 {
    if abs(y) > 1.8446744e19 { return (x * 5.421011e-20) / (y * 5.421011e-20); }
    return x / y;
}

// `paint::SQUARE_CORNER`.
const SQUARE_CORNER: f32 = 1.0 / 1048576.0;
// `paint::DIAGONAL`: 1/√2.
const DIAGONAL: f32 = 0.70710677;
// `paint::GAUSS`: three-point Gauss–Legendre on [−1, 1].
const GAUSS_NODE: array<f32, 3> = array<f32, 3>(-0.7745967, 0.0, 0.7745967);
const GAUSS_WEIGHT: array<f32, 3> = array<f32, 3>(0.5555556, 0.8888889, 0.5555556);

// `paint::band`: the square `along × across` in one band of a top-left
// corner's cut-away, between the edge and the arc where the arc is
// within 45° of that edge.
fn band(along: vec2<f32>, centre: f32, ra: f32, across: vec2<f32>, edge: f32, rb: f32) -> f32 {
    let start = max(along.x, centre - ra * DIAGONAL);
    let end = min(along.y, centre);
    let w0 = max(across.x, edge);
    let w1 = across.y;
    if end <= start || w1 <= w0 { return 0.0; }
    let deepest = edge + band_depth(start, centre, ra, rb);
    if deepest <= w0 { return 0.0; }
    var outer = start;
    if deepest > w1 { outer = clamp(centre - band_reach(w1, edge, ra, rb), start, end); }
    let inner = min(centre - band_reach(w0, edge, ra, rb), end);
    var area = (w1 - w0) * (outer - start);
    if inner > outer {
        let mid = 0.5 * (outer + inner);
        let half = 0.5 * (inner - outer);
        var sum = 0.0;
        for (var k = 0u; k < 3u; k += 1u) {
            let arc = clamp(edge + band_depth(mid + half * GAUSS_NODE[k], centre, ra, rb), w0, w1);
            sum += GAUSS_WEIGHT[k] * (arc - w0);
        }
        area += half * sum;
    }
    return area;
}

// How far in from the edge the arc is at `z`: `rb·u² / (1 + √(1 − u²))`.
fn band_depth(z: f32, centre: f32, ra: f32, rb: f32) -> f32 {
    let u = ratio(centre - z, ra);
    return rb * u * u / (1.0 + sqrt(1.0 - u * u));
}

// How far out from the centre the arc is at `w`: `ra·√(β·(2 − β))`.
fn band_reach(w: f32, edge: f32, ra: f32, rb: f32) -> f32 {
    let beta = ratio(w - edge, rb);
    return ra * sqrt(beta * (2.0 - beta));
}

// `paint::cut_away`: the area of the square `x × y` a top-left corner
// cuts away.
fn cut_away(x: vec2<f32>, y: vec2<f32>, edge: vec2<f32>, centre: vec2<f32>, radius: vec2<f32>) -> f32 {
    let k = vec2(centre.x - radius.x * DIAGONAL, centre.y - radius.y * DIAGONAL);
    let sx = max(min(x.y, k.x) - max(x.x, edge.x), 0.0);
    let sy = max(min(y.y, k.y) - max(y.x, edge.y), 0.0);
    return sx * sy
        + band(x, centre.x, radius.x, y, edge.y, radius.y)
        + band(y, centre.y, radius.y, x, edge.x, radius.x);
}

// `paint::coverage`: the square's area within the rectangle, less what
// each corner cuts away, formed as there.
fn coverage(p: vec2<f32>, size: f32) -> f32 {
    let cover = coverage_rect(params.rect, p, size);
    if cover <= 0.0 { return 0.0; }
    let r = params.corners_rect;
    var corner_cover = coverage_rect(r, p, size);
    if corner_cover <= 0.0 { return 0.0; }
    let h = 0.5 * size;
    var radii = array<vec2<f32>, 4>(params.radii01.xy, params.radii01.zw, params.radii23.xy, params.radii23.zw);
    for (var i = 0u; i < 4u; i += 1u) {
        let rad = radii[i];
        if !finite(rad.x) || !finite(rad.y) { continue; }
        let m = min(rad.x, rad.y);
        if !(m > SQUARE_CORNER * size) { continue; }
        let left = i == 0u || i == 3u;
        let top = i < 2u;
        // Mirrored (exactly) so the corner is a top-left one.
        let x = select(vec2(-(p.x + h), -(p.x - h)), vec2(p.x - h, p.x + h), left);
        let y = select(vec2(-(p.y + h), -(p.y - h)), vec2(p.y - h, p.y + h), top);
        let edge = vec2(select(-r.z, r.x, left), select(-r.w, r.y, top));
        let centre = vec2(edge.x + rad.x, edge.y + rad.y);
        if x.y <= edge.x || x.x >= centre.x || y.y <= edge.y || y.x >= centre.y { continue; }
        corner_cover -= cut_away(x, y, edge, centre, rad) / (size * size);
    }
    return min(cover, clamp(corner_cover, 0.0, 1.0));
}

const NOISE: array<u32, 1024> = array<u32, 1024>(
//@NOISE
);

fn noise_at(u: i32, v: i32) -> f32 {
    let x = ((u % 64) + 64) % 64;
    let y = ((v % 64) + 64) % 64;
    let index = u32(y * 64 + x);
    let word = NOISE[index / 4u];
    return f32((word >> ((index % 4u) * 8u)) & 255u);
}

fn noise(x: i32, y: i32, channel: i32) -> f32 {
    let first = noise_at(x + 13 * channel, y + 7 * channel);
    let second = noise_at(x + 13 * channel + 19, y + 7 * channel + 32);
    return (first + second + 1.0) / 256.0 - 1.0;
}

fn quantise(color0: vec4<f32>, n: vec4<f32>) -> vec4<f32> {
    // A NaN (which no path should produce) quantises as 0, as on the CPU.
    var color = color0;
    for (var i = 0u; i < 4u; i += 1u) {
        if is_nan(color0[i]) { color[i] = 0.0; }
    }
    let a = clamp(color.w, 0.0, 1.0);
    if a == 0.0 { return vec4(0.0); }
    // As paint.rs `OPAQUE`: within 2^-12 of 1 is opaque, kept from the
    // dither (a fully covered opaque pixel's normalised alpha can come out
    // up to 5.1e-5 under 1).
    var qa = 255.0;
    if a < 0.999755859375 { qa = clamp(round(a * 255.0 + n.w), 0.0, 255.0); }
    let q = clamp(round(clamp(color.xyz, vec3(0.0), vec3(1.0)) * 255.0 + n.xyz), vec3(0.0), vec3(qa));
    return vec4(q, qa) / 255.0;
}

struct Vertex {
    @builtin(position) position: vec4<f32>,
}

@vertex fn vs_main(@builtin(vertex_index) index: u32) -> Vertex {
    let positions = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var out: Vertex;
    out.position = vec4(positions[index], 0.0, 1.0);
    return out;
}

@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {
    let pixel_index = floor(in.position.xy);
    let centre = pixel_index + vec2(0.5);
    let cover = coverage(centre, 1.0);
    if cover <= 0.0 { return vec4(0.0); }
    let inverse = params.origin_scale.z;
    let j0 = vec2(inverse, 0.0);
    let j1 = vec2(0.0, inverse);
    let terms = params.counts.x;
    // A pixel covered in part: sub-pixels, each its own colour times its
    // own coverage (as `Device::shade`): 4×4, finer while a sub-pixel
    // spans more than a quarter of a term's period (`edge_subdivisions`).
    var n = 1u;
    var sub = 1.0;
    if cover < 1.0 {
        n = 4u;
        for (var t = 0u; t < terms; t += 1u) {
            if is_snapshot(t) { continue; }
            load_term(t);
            if has_period() {
                var m = 4u;
                let g = field_gradient((centre - params.fields[t].xy) * inverse);
                let span = (abs(g.x) + abs(g.y)) * inverse;
                loop {
                    if m >= 32u || span / f32(m) <= 0.25 * period_length() { break; }
                    m = m * 2u;
                }
                n = max(n, m);
            }
        }
        sub = 1.0 / f32(n);
    }
    // Terms outside, sub-pixels inside: the CPU's order.
    var color = vec4(0.0);
    var flat = true;
    for (var t = 0u; t < terms; t += 1u) {
        let snap = is_snapshot(t);
        if !snap { load_term(t); }
        var sum = vec4(0.0);
        for (var j = 0u; j < n; j += 1u) {
            for (var i = 0u; i < n; i += 1u) {
                var c = centre;
                var k = 1.0;
                if n > 1u {
                    c = pixel_index + (vec2(f32(i), f32(j)) + vec2(0.5)) * sub;
                    k = coverage(c, sub);
                }
                if k > 0.0 {
                    var value: vec4<f32>;
                    if snap {
                        value = snapshot_sample(c, t);
                    } else {
                        value = pixel((c - params.fields[t].xy) * inverse, j0 * sub, j1 * sub);
                    }
                    sum += value * (k * sub * sub);
                }
            }
        }
        color += sum * term_weight(t);
        if snap {
            flat = false;
        } else if flat && !is_flat((centre - params.fields[t].xy) * inverse, j0, j1) {
            flat = false;
        }
    }
    color = color * params.origin_scale.w;
    var noise_value = vec4(0.0);
    if params.anchor_dither.z != 0.0 && !flat {
        let x = i32(pixel_index.x) - i32(params.anchor_dither.x);
        let y = i32(pixel_index.y) - i32(params.anchor_dither.y);
        noise_value = vec4(noise(x, y, 0), noise(x, y, 1), noise(x, y, 2), noise(x, y, 3));
    }
    return quantise(color, noise_value);
}
