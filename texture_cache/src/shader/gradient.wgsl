// CSS gradients, filtered per pixel: the FAST PATH of `iced_animate::gradient`
// (field.rs, filter.rs, resolve.rs, color.rs, paint.rs), mirrored operation
// for operation; see docs/design/gradient.md. Built-ins with loose WGSL
// accuracy bounds (atan2: 4096 ULP) are replaced by the same polynomial
// the CPU uses.
//
// Build round (2026-12-02, the release blocker): every pixel the exact
// algorithm takes anywhere but its fast path — a pixel the painted shape
// covers in part (its sub-pixels, D89's refinement), a conic or radial
// pixel near its centre, a conic pixel over a jump of the colour (its
// sweep), a radial one over a jump or where the circles bow across it (its
// disk) — is computed on the CPU, with the very algorithm the CPU raster
// runs (`gradient/edges.rs`), and handed to this shader as stored bytes in
// the draw's store: per shown row, the columns the fast path draws and the
// CPU's pixels, sorted. What is left here is the wholly covered pixel's
// footprint filter (`Resolved::pixel_local` past its exact branches),
// dithering and quantisation.
//
// Specialised (2026-12-01): `gpu.rs` builds one pipeline per `Variant`, the
// features its draw's terms use, from this text with the lines between
// `//#if a | b` and `//#endif` (`//#else` the alternative) kept only when
// one of the features named is on. Each block left out is code a runtime
// test of a term's header keeps every term of that draw from reaching
// (its field kind, its period, its colour space, a snapshot term); an
// `//#else` stands where the language needs a value or a block for it,
// unreached. With every feature on, the text is the shader `gpu.rs`'s
// hash pins.

struct Params {
    // The device placement.
    origin_scale: vec4<f32>,  // box origin (device px, f32: unused, see `fields`), 1/scale, opacity
    rect: vec4<f32>,          // painted straight edges [l, t, r, b] (unused: the CPU's rows)
    corners_rect: vec4<f32>,  // the shape's own rectangle (unused: the CPU's rows)
    radii01: vec4<f32>,       // (rx, ry) top-left, top-right (unused: the CPU's rows)
    radii23: vec4<f32>,       // bottom-right, bottom-left (unused: the CPU's rows)
    anchor_dither: vec4<f32>, // anchor x, y, dither, 1 for an sRGB target (D68)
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
    // The CPU's pixels (`edges.rs`): x the store offset of the rows'
    // table, y the first row (framebuffer), z the rows, w the store offset
    // of the listed pixels.
    edges: vec4<u32>,
    // Per gradient term, its header (`iced_animate::gradient::Packed::
    // header`, 16 vectors; also in the store, before its segments): read
    // here, where every pixel reads the same vectors, as uniforms.
    headers: array<vec4<f32>, 128>,
    // The shader's tables (`gpu.rs` `tables`), as words: the blue noise's
    // 4 096 bytes (1 024 words, four bytes each), the 256 `CAPS` levels (64
    // words), `DECODED`'s 256 values (their bits), then padding.
    tables: array<vec4<u32>, 512>,
}

@group(0) @binding(0) var<uniform> params: Params;
//@BINDING
@group(0) @binding(1) var snapshot: texture_2d<f32>;

// The term being evaluated: its index, and where its segments start in
// the store. Its header is read where it is used, not copied into a
// private array a thread would hold throughout.
var<private> term_index: u32;
var<private> seg_base: u32;

fn load_term(t: u32) {
    term_index = t;
    seg_base = params.terms[t].x + 16u;
}

fn hdr(i: u32) -> vec4<f32> { return params.headers[term_index * 16u + i]; }

fn is_snapshot(t: u32) -> bool { return params.terms[t].z == 1u; }
fn term_weight(t: u32) -> f32 { return bitcast<f32>(params.terms[t].y); }

//#if snapshot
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
//#endif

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

// The last segment's end.
fn segment_end(k: u32) -> f32 {
    return fetch(seg_base + k * SEGMENT_LEN).y;
}

fn constant(s: Segment) -> bool {
    return all(s.c0 == s.c1);
}

fn count() -> u32 { return u32(hdr(6u).x); }
fn has_period() -> bool { return hdr(6u).y != 0.0; }
fn period_first() -> f32 { return hdr(6u).z; }
fn period_length() -> f32 { return hdr(6u).w; }
fn is_solid() -> bool { return hdr(7u).x != 0.0; }
fn field_kind() -> u32 { return u32(hdr(0u).x); }
fn is_conic() -> bool { return field_kind() == 4u; }

// ---- colour (color.rs) ------------------------------------------------

//#if a98 | prophoto | rec2020
fn sign_pow(v: f32, e: f32) -> f32 {
    if v == 0.0 { return 0.0; }
    return sign(v) * pow(abs(v), e);
}
//#endif

//#if srgb_curve | hsl | hwb
fn decode_srgb(v: f32) -> f32 {
    let a = abs(v);
    if a <= 0.04045 { return v / 12.92; }
    return sign(v) * pow((a + 0.055) / 1.055, 2.4);
}
//#endif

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
    let m0 = hdr(3u);
    let m1 = hdr(4u);
    let m2 = hdr(5u);
    return vec3(
        m0.x * v.x + m0.y * v.y + m0.z * v.z,
        m1.x * v.x + m1.y * v.y + m1.z * v.z,
        m2.x * v.x + m2.y * v.y + m2.z * v.z,
    );
}

//#if lch | oklch
fn polar_to_rect(c: vec3<f32>) -> vec3<f32> {
    let h = c.z * RADIANS;
    return vec3(c.x, c.y * cos(h), c.y * sin(h));
}
//#endif

//#if lab | lch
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
//#endif

fn oklab_to_lms_cubed(lab: vec3<f32>) -> vec3<f32> {
    let lms = mul3(OKLAB_TO_LMS, lab);
    return lms * lms * lms;
}

//#if hsl | hwb
fn hsl_to_srgb(h: f32, s0: f32, l0: f32) -> vec3<f32> {
    let s = s0 / 100.0;
    let l = l0 / 100.0;
    var out: vec3<f32>;
    for (var i = 0u; i < kept(3u); i += 1u) {
        let n = select(select(4.0, 8.0, i == 1u), 0.0, i == 0u);
        let x = n + h / 30.0;
        let k = x - 12.0 * floor(divide(x, 12.0));
        let a = s * min(l, 1.0 - l);
        out[i] = l - a * max(min(min(k - 3.0, 9.0 - k), 1.0), -1.0);
    }
    return out;
}
//#endif

//#if hwb
fn hwb_to_srgb(h: f32, w0: f32, b0: f32) -> vec3<f32> {
    let w = w0 / 100.0;
    let b = b0 / 100.0;
    if w + b >= 1.0 {
        let gray = w / (w + b);
        return vec3(gray);
    }
    return hsl_to_srgb(h, 100.0, 50.0) * (1.0 - w - b) + vec3(w);
}
//#endif

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    switch u32(hdr(2u).x) {
//#if srgb_curve
        case 0u: { return mat(vec3(decode_srgb(c.x), decode_srgb(c.y), decode_srgb(c.z))); }
//#endif
//#if linear_rgb
        case 1u: { return mat(c); }
//#endif
//#if a98
        case 2u: {
            let e = A98_GAMMA;
            return mat(vec3(sign_pow(c.x, e), sign_pow(c.y, e), sign_pow(c.z, e)));
        }
//#endif
//#if prophoto
        case 3u: {
            var v = c;
            for (var i = 0u; i < 3u; i += 1u) {
                if abs(c[i]) <= PROPHOTO_KNEE { v[i] = c[i] / 16.0; } else { v[i] = sign_pow(c[i], 1.8); }
            }
            return mat(v);
        }
//#endif
//#if rec2020
        case 4u: { return mat(vec3(sign_pow(c.x, 2.4), sign_pow(c.y, 2.4), sign_pow(c.z, 2.4))); }
//#endif
//#if lab
        case 5u: { return mat(lab_to_xyz_d50(c)); }
//#endif
//#if lch
        case 6u: { return mat(lab_to_xyz_d50(polar_to_rect(c))); }
//#endif
//#if oklab
        case 7u: { return mat(oklab_to_lms_cubed(c)); }
//#endif
//#if oklch
        case 8u: { return mat(oklab_to_lms_cubed(polar_to_rect(c))); }
//#endif
//#if hsl
        case 9u: {
            let s = hsl_to_srgb(c.x, c.y, c.z);
            return mat(vec3(decode_srgb(s.x), decode_srgb(s.y), decode_srgb(s.z)));
        }
//#endif
        default: {
//#if hwb
            let s = hwb_to_srgb(c.x, c.y, c.z);
            return mat(vec3(decode_srgb(s.x), decode_srgb(s.y), decode_srgb(s.z)));
//#else
            // No term of this draw is in a space left out (unreached).
            return c;
//#endif
        }
    }
}

fn hue_index() -> i32 {
    let kind = u32(hdr(2u).x);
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
    for (var i = 0u; i < kept(3u); i += 1u) {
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
    for (var i = 0u; i < kept(4u); i += 1u) {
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
    let flags = hdr(2u);
    if flags.z != 0.0 && alpha <= 1.0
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
    if flags.y != 0.0 {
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

// As resolve.rs `sample` at `t0` (`given` false), or `sample_in` of
// segment `k` at `t0` (`given` true): the colour at one point, from one
// call site (`filtered`'s), so the colour decoding is inlined once.
fn sample_point(t0: f32, k_given: u32, given: bool) -> vec4<f32> {
    var t = t0;
    var k = k_given;
    if !given {
        if is_solid() { return hdr(8u); }
//#if period
        if has_period() {
            let first = period_first();
            let length = period_length();
            let x = opaque(t - first);
            t = first + (x - length * floor(divide(x, length)));
        }
//#endif
        let n = count();
        if n == 0u { return hdr(9u); }
        if t < segment_start(0u) { return hdr(9u); }
        if t >= segment_end(n - 1u) { return hdr(10u); }
        k = find(t);
    }
    return sample_in(segment(k), t);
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

// As filter.rs `partial`: a constant segment's colour times the weight's
// mass; a whole segment from its moments; a part by 3-point
// Gauss–Legendre on pieces graded toward a steep hint's end. One decoding
// site, in a loop the compiler cannot unroll (`kept`): the constant's one
// value, or each piece's three nodes in turn.
fn partial(s: Segment, a: f32, b: f32, w: Weight) -> vec4<f32> {
    if b <= a { return vec4(0.0); }
    let flat = constant(s);
    if !flat {
        let whole = a <= s.start && b >= s.end;
        if whole && hdr(7u).z != 0.0 {
            return weight_at(w, s.start) * s.m0 + w.w1 * s.m1;
        }
    }
    // As filter.rs `quadrature`: graded over the stop pair's own interval.
    var levels = 0u;
    if !flat { levels = grading_levels(s.hint); }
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
    var steps = 3u * (levels + 1u);
    if flat { steps = 1u; }
    for (var q = 0u; q < kept(steps); q += 1u) {
        var c = s.c0;
        var factor = 0.0;
        if flat {
            factor = weight_over(w, a, b);
        } else {
            let k = q / 3u;
            let i = q % 3u;
            let piece = graded_piece(k, levels, toward_end);
            // The pair's own ends are [a, b]'s, as filter.rs `quadrature`.
            var pa = a;
            if piece.x != 0.0 { pa = max(origin + piece.x * length, a); }
            var pb = b;
            if piece.y != 1.0 { pb = min(origin + piece.y * length, b); }
            if pb <= pa { continue; }
            let mid = 0.5 * (pa + pb);
            let half = 0.5 * (pb - pa);
            let u = mid + half * nodes[i];
            // As `sample_in` (the segment is not constant).
            let p = clamp((u - s.origin) * s.inv_len, 0.0, 1.0);
            c = s.c0 + (s.c1 - s.c0) * ease(p, s.hint);
            factor = weights[i] * half * weight_at(w, u);
        }
        out += decode(c) * factor;
    }
    return out;
}

// As filter.rs `whole`: Σ m0 and Σ (m1 + (start − r)·m0) over the whole
// segments lo .. hi, r segment lo's start, from the moment tree's nodes
// (each local to its own first segment, shifted by its distance from r),
// in the CPU's order. The tree follows the segments: node v's two vectors
// at 2v, 2v + 1; header[7].w its leaf count.
fn whole(lo: u32, hi: u32) -> array<vec4<f32>, 2> {
    let size = u32(hdr(7u).w);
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
        return hdr(9u) * weight_over(w, a0, b0);
    }
    let lo = segment_start(0u);
    let hi = segment_end(n - 1u);
    if a0 < lo { out += hdr(9u) * weight_over(w, a0, min(b0, lo)); }
    if b0 > hi { out += hdr(10u) * weight_over(w, max(a0, hi), b0); }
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
        highs[0] = segment_end(i);
        pieces = 2u;
        if j > i + 1u {
            let r = segment_start(i + 1u);
            let sums = whole(i + 1u, j);
            let k0 = weight_at(w, r);
            out += k0 * sums[0] + w.w1 * sums[1];
        }
    }
    for (var k = 0u; k < kept(pieces); k += 1u) {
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
//#if period
    if has_period() {
        let origin = period_first();
        let length = period_length();
        let ja = floor(divide(a - origin, length));
        let jb = floor(divide(b - origin, length));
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
                out += k0 * hdr(11u) + n * w.w1 * hdr(13u);
            }
        }
    }
//#endif
    for (var k = 0u; k < kept(pieces); k += 1u) {
        out += line_integral(lows[k], highs[k], shifted(w, shift[k]));
    }
    return out;
}

fn integral(a: f32, b: f32, w: Weight) -> vec4<f32> {
    if is_solid() { return hdr(8u) * weight_over(w, a, b); }
    var lows = array<f32, 2>(a, 0.0);
    var highs = array<f32, 2>(b, 0.0);
    var shift = array<f32, 2>(0.0, 0.0);
    var pieces = 1u;
    var out = vec4(0.0);
//#if conic
    if is_conic() {
        let length = 360.0;
        let ja = floor(divide(a, length));
        let jb = floor(divide(b, length));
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
                out += k0 * hdr(14u) + n * w.w1 * hdr(15u);
            }
        }
    }
//#endif
    for (var k = 0u; k < kept(pieces); k += 1u) {
        out += repeated_integral(lows[k], highs[k], shifted(w, shift[k]));
    }
    return out;
}

fn reduce(s: f32) -> f32 {
//#if conic
    if is_conic() { return s - 360.0 * floor(divide(s, 360.0)); }
//#endif
//#if period
    if has_period() {
        let first = period_first();
        let length = period_length();
        let x = opaque(s - first);
        return first + (x - length * floor(divide(x, length)));
    }
//#endif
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

// A loop bound the compiler cannot see (`counts.w` is 0): a small loop
// around the colour decoding stays a loop, not unrolled into copies of it
// (Mesa inlines every call and unrolls every loop it can count).
fn kept(n: u32) -> u32 { return n | params.counts.w; }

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
    let moments = hdr(7u).z != 0.0;
//#if conic | period
    if is_conic() || has_period() {
        var length = 360.0;
        var average = hdr(14u) / 360.0;
        if !is_conic() {
            length = period_length();
            average = hdr(11u) / length;
        }
        if !moments {
            if finite(s) { return Limit(true, true, vec4(0.0)); }
            return Limit(true, false, average);
        }
        if wild || !reach_finite(s, a) || a * 1e-6 >= length { return Limit(true, false, average); }
        return Limit(false, false, vec4(0.0));
    }
//#endif
    let middle = 0.5 * hdr(9u) + 0.5 * hdr(10u);
    if is_nan(s) || (finite(s) && (wild || !reach_finite(s, a))) { return Limit(true, false, middle); }
    if !finite(s) && !sign_bit(s) { return Limit(true, false, hdr(10u)); }
    if !finite(s) { return Limit(true, false, hdr(9u)); }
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
    // How the pixel ends where it is not the value computed (`ending` 0):
    // the line's point sample at `point` (1), or segment `seg_k`'s at it
    // (2): taken after the block, from one site.
    var ending = 0u;
    var point = 0.0;
    var seg_k = 0u;
    var value = vec4(0.0);
    loop {
//#if zero_width
        if fold {
            if a < 1e-6 {
                ending = 1u;
                point = abs(s0);
                break;
            }
        } else {
//#else
        {
//#endif
            s = reduce(s0);
            // A footprint that is not a number reaches past f32 (filter.rs).
            let wild = !finite(alpha) || !finite(beta);
            let limited = limit(s, a, wild);
            if limited.hit && !limited.sample {
                value = limited.value;
                break;
            }
            if a < 1e-6 || limited.hit {
                ending = 1u;
                point = s;
                break;
            }
        }
        let n = count();
        // As filter.rs: a footprint wholly in a pad, from the distances to
        // the line's ends, before any endpoint is built.
        if !fold && !has_period() && !is_conic() && n > 0u {
            let reach = 0.5 * a + 0.5 * b;
            if segment_end(n - 1u) - s <= -reach {
                value = hdr(10u);
                break;
            }
            if segment_start(0u) - s >= reach {
                value = hdr(9u);
                break;
            }
        }
        // Within one segment (one smooth piece): the centre value, or the
        // trapezoid in the footprint's own coordinate (filter.rs `local`).
        if !fold && !is_solid() && n > 0u {
            let half = 0.5 * a + 0.5 * b;
            let lo = s - half;
            let hi = s + half;
            let first = segment_start(0u);
            let last_end = segment_end(n - 1u);
            let conic_ok = !is_conic() || (lo >= 0.0 && hi < 360.0);
            if lo >= first && hi < last_end && conic_ok {
                let k = find(lo);
                if find(hi) == k {
                    let seg = segment(k);
                    ending = 2u;
                    point = s;
                    seg_k = k;
                    if !steep_end_in(seg) && half < (seg.end - seg.start) / 128.0 {
                        break;
                    }
                    let l = local(seg, s, a, b);
                    if l.found {
                        ending = 0u;
                        value = l.value;
                    }
                    break;
                }
            }
        }
        // The ends as f32 rounds them, kept from the compiler's algebra
        // (see `opaque`): their difference, and each one's from s, is what
        // the mass is normalised by.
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
            // As filter.rs: the ramps against (v ± outer)/a, then divided by
            // b, so neither a·b nor 1/(a·b) is formed.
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
            ending = 1u;
            point = select(s, abs(s), fold);
            break;
        }
        // Normalised by the weights' own mass over what f32 represents
        // (but not one box, as filter.rs). Folded: each piece twice, u ≥ 0
        // as it is, u < 0 as v = −u in [−min(hi, 0), −lo] with the weight
        // mirrored.
        var out = vec4(0.0);
        var mass = 0.0;
        var sides = 1u;
        if fold { sides = 2u; }
        for (var k = 0u; k < kept(pieces * sides); k += 1u) {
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
        if pieces == 1u && !fold {
            value = out;
            break;
        }
        if !(mass > 0.0) || !finite(mass) {
            ending = 1u;
            point = select(s, abs(s), fold);
            break;
        }
        value = out / mass;
        break;
    }
    if ending == 0u { return value; }
    return sample_point(point, seg_k, ending == 2u);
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

struct Found {
    found: bool,
    value: vec4<f32>,
}

// As filter.rs `local`: the trapezoid in v = u − s, 5-point Gauss–Legendre
// (in loops the compiler cannot unroll: one decoding site). Not `found`
// where the weights have no mass: the caller takes the centre's value.
fn local(seg: Segment, s: f32, a: f32, b: f32) -> Found {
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
    for (var k = 0u; k < kept(3u); k += 1u) {
        let lo = los[k];
        let hi = his[k];
        if !(hi > lo) { continue; }
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for (var i = 0u; i < kept(5u); i += 1u) {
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
    if !(mass > 0.0) { return Found(false, vec4(0.0)); }
    return Found(true, out / mass);
}

// ---- the field (field.rs) ---------------------------------------------

//#if conic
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
//#endif

// As field.rs `t_at` / `gradient_at` / `singular_distance_at`: at the point
// `p` relative to the field's origin (a linear line's point at its first
// stop, moved by whole periods for a repeating one; a centre), which
// the CPU's header keeps (h0.yz) but the shader never needs: every point it
// is handed is relative to it already (review round 6, finding 3).
fn field_t(p: vec2<f32>) -> f32 {
    let h0 = hdr(0u);
    switch field_kind() {
        case 0u: {
            let d = hdr(1u).xy;
            return p.x * d.x + p.y * d.y;
        }
//#if radial
        case 1u: {
            let dx = p.x;
            let dy = p.y * h0.w;
            return sqrt(dx * dx + dy * dy);
        }
        case 5u: {
            let frame = hdr(1u);
            let d = vec2(p.x, p.y * h0.w);
            let scaled = d * frame.z;
            return dot(d, 2.0 * frame.xy + scaled) / (1.0 + length(frame.xy + scaled));
        }
//#endif
//#if zero_width
        case 2u: { return abs(p.x); }
//#endif
        case 3u: { return 0.0; }
        default: {
//#if conic
            let angle = atan2_degrees(p.x, -p.y);
            let x = angle - h0.w;
            return x - 360.0 * floor(divide(x, 360.0));
//#else
            return 0.0;
//#endif
        }
    }
}

fn field_gradient(p: vec2<f32>) -> vec2<f32> {
    let h0 = hdr(0u);
    switch field_kind() {
        case 0u: { return hdr(1u).xy; }
//#if radial
        case 1u: {
            let dx = p.x;
            let dy = p.y;
            let ratio = h0.w;
            let t = sqrt(dx * dx + dy * ratio * dy * ratio);
            if t == 0.0 { return vec2(0.0); }
            return vec2(dx / t, dy * ratio * ratio / t);
        }
        case 5u: {
            let frame = hdr(1u);
            let radial = frame.xy + vec2(p.x, p.y * h0.w) * frame.z;
            return normalize(radial) * vec2(1.0, h0.w);
        }
//#endif
//#if zero_width
        case 2u: { return vec2(select(1.0, -1.0, p.x < 0.0), 0.0); }
//#endif
        case 3u: { return vec2(0.0); }
        default: {
//#if conic
            let dx = p.x;
            let dy = p.y;
            let r2 = dx * dx + dy * dy;
            if r2 == 0.0 { return vec2(0.0); }
            let k = DEGREES / r2;
            return vec2(-dy * k, dx * k);
//#else
            return vec2(0.0);
//#endif
        }
    }
}

// The distance to where t is not smooth; negative where it is smooth.
fn singular_distance(p: vec2<f32>) -> f32 {
    let h0 = hdr(0u);
    switch field_kind() {
//#if radial
        case 1u: {
            let dx = p.x;
            let dy = p.y;
            let ratio = h0.w;
            return sqrt(dx * dx + dy * ratio * dy * ratio) / max(ratio, 1.0);
        }
//#endif
//#if zero_width
        case 2u: { return abs(p.x); }
//#endif
//#if conic
        case 4u: { return sqrt(p.x * p.x + p.y * p.y); }
//#endif
        default: { return -1.0; }
    }
}

//#if zero_width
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
//#endif

fn affine_pixel(p: vec2<f32>, delta: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>) -> vec4<f32> {
    let q = p + delta;
    var s = field_t(q);
    let g = field_gradient(q);
    var alpha = g.x * j0.x + g.y * j0.y;
    var beta = g.x * j1.x + g.y * j1.y;
    var fold = false;
//#if zero_width
    if field_kind() == 2u {
        // As filter.rs `affine_pixel_at`: t = |u| from the x extent alone;
        // across the cusp, folded.
        let u = p.x + delta.x;
        alpha = j0.x;
        beta = j1.x;
        fold = crosses_cusp(u, alpha, beta);
        s = select(abs(u), u, fold);
    }
//#endif
    return filtered(s, alpha, beta, fold);
}

//#if radial
// As filter.rs `Resolved::far`: a non-repeating radial gradient under a
// footprint a million times wider than where its line lies from `p` is the
// last pad's colour. Not a zero-width one: its `t` does not vary along y,
// so the whole footprint's reach says nothing (filter.rs `folded`).
fn far(p: vec2<f32>, reach: f32) -> bool {
    if field_kind() != 1u || has_period() || !finite(reach) { return false; }
    let ratio = hdr(0u).w;
    let n = count();
    var end = 0.0;
    if n > 0u { end = max(segment_end(n - 1u), 0.0); }
    let extent = max(abs(p.x), abs(p.y)) + end * max(1.0 / ratio, 1.0);
    return reach * 1e-6 >= extent;
}

// As filter.rs `curves_across` (here only for `is_flat`: a pixel where it
// holds is the CPU's).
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
//#endif

//#if conic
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
        for (var i = 0u; i < kept(17u); i += 1u) {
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
// The whole footprint first (n 1), then n = 2, 4, … 32, from one
// `conic_bend` site.
fn conic_split(rel: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>, reach: f32) -> vec2<u32> {
    let limit = (length(rel) - reach) * (1.0 / 768.0);
    let l0 = length(j0);
    let l1 = length(j1);
    let longest = max(l0, l1);
    var n = 1u;
    loop {
        var split = vec2(1u);
        if n > 1u {
            split = vec2(
                clamp(u32(ceil(f32(n) * l0 / longest)), 1u, n),
                clamp(u32(ceil(f32(n) * l1 / longest)), 1u, n),
            );
        }
        if conic_bend(rel, j0 / f32(split.x), j1 / f32(split.y)) <= limit || n >= 32u { return split; }
        n = n * 2u;
    }
    return vec2(1u);
}
//#endif

// As filter.rs `Resolved::pixel_local` for a pixel it takes by its fast
// path (`takes_exact_path` false; every other pixel is the CPU's): a
// solid, the far pad, the affine footprint, or a conic footprint cut where
// its rays tilt across it (`n`, `conic_split`'s, from the caller).
fn pixel(p: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>, n: vec2<u32>) -> vec4<f32> {
    if is_solid() { return hdr(8u); }
//#if radial
    let reach = 0.5 * (length(j0) + length(j1));
    if far(p, reach) { return hdr(10u); }
//#endif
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

// `split`: `conic_split`'s, from the caller.
fn is_flat(p: vec2<f32>, j0: vec2<f32>, j1: vec2<f32>, split: vec2<u32>) -> bool {
    if is_solid() { return true; }
    let reach = 0.5 * (length(j0) + length(j1));
    let d = singular_distance(p);
    // As filter.rs: no exclusion for a zero-width field (its t over the
    // footprint stays within the interval tested), and none past the
    // circles bowing across the footprint.
    if field_kind() != 2u && d >= 0.0 && reach * 16.0 > d { return false; }
//#if radial
    if field_kind() == 1u {
        let ratio = hdr(0u).w;
        let rel = vec2(p.x, p.y * ratio);
        if curves_across(rel, vec2(j0.x, j0.y * ratio), vec2(j1.x, j1.y * ratio)) { return false; }
    }
//#endif
//#if conic
    // Nor where a conic footprint's rays tilt across it.
    if is_conic() && any(split != vec2(1u)) { return false; }
//#endif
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
//#if conic
        s = s0 - 360.0 * floor(divide(s0, 360.0));
        end = 360.0;
        start = 0.0;
//#endif
    } else if has_period() {
//#if period
        s = reduce(s0);
        end = period_first() + period_length();
        start = period_first();
//#endif
    }
    let lo = s - half;
    let hi = s + half;
    if lo < start || hi >= end { return false; }
    let n = count();
    if n == 0u { return true; }
    let first = segment_start(0u);
    let last_end = segment_end(n - 1u);
    if hi < first || lo >= last_end { return true; }
    if lo < first || hi >= last_end { return false; }
    let k = find(lo);
    return find(hi) == k && constant(segment(k));
}

// ---- dithering and quantisation (paint.rs) ----------------------------

// Word `index` of the tables (`Params::tables`). Uniforms, not WGSL `const`
// arrays: indexed by a runtime value, llvmpipe built such an array on the
// stack for every pixel (a full-frame linear gradient 590 ms there, 69 ms
// read from memory).
fn table_word(index: u32) -> u32 {
    return params.tables[index / 4u][index % 4u];
}

// Byte `index` of the tables' words from word `first` on.
fn table_byte(first: u32, index: u32) -> f32 {
    return f32((table_word(first + index / 4u) >> ((index % 4u) * 8u)) & 255u);
}

fn noise_at(u: i32, v: i32) -> f32 {
    let x = ((u % 64) + 64) % 64;
    let y = ((v % 64) + 64) % 64;
    return table_byte(0u, u32(y * 64 + x));
}

fn noise(x: i32, y: i32, channel: i32) -> f32 {
    let first = noise_at(x + 13 * channel, y + 7 * channel);
    let second = noise_at(x + 13 * channel + 19, y + 7 * channel + 32);
    return (first + second + 1.0) / 256.0 - 1.0;
}

// D68 (paint.rs `Storage`, `srgb_decoded`, `srgb_cap`): an sRGB target
// (`anchor_dither.w` 1) is given linear values and stores each colour
// channel sRGB-encoded, so a colour is dithered and quantised as its
// ENCODED level and written as that level decoded: `DECODED[k]`, the f32
// nearest decode(k/255), which the target stores back as k. `CAPS` (four
// levels a word): the largest colour level whose linear value is at most
// alpha level qa's. Both in the tables (`table`).
fn decoded(k: u32) -> f32 { return bitcast<f32>(table_word(1088u + k)); }

fn srgb_cap(qa: u32) -> f32 { return table_byte(1024u, qa); }

// To nearest, an exact half away from zero, as the CPU's `f32::round`
// (WGSL's `round` takes a half to even).
fn round_away(x: f32) -> f32 {
    let f = floor(x);
    if x - f == 0.5 { return select(f + 1.0, f, x < 0.0); }
    return round(x);
}

// The stored levels `q` (colour, alpha; 0..255) as the target is handed
// them: on an sRGB target each colour level decoded (`DECODED`).
fn stored(q: vec4<f32>) -> vec4<f32> {
    if params.anchor_dither.w != 0.0 {
        return vec4(decoded(u32(q.x)), decoded(u32(q.y)), decoded(u32(q.z)), q.w / 255.0);
    }
    return q / 255.0;
}

// The stored levels (colour, alpha; 0..255) of `color0` dithered by `n`,
// as paint.rs `quantise`: handed to the target by `stored`.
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
    if a < 0.999755859375 { qa = clamp(round_away(a * 255.0 + n.w), 0.0, 255.0); }
    // The colour in the stored encoding, and its cap.
    var v = clamp(color.xyz, vec3(0.0), vec3(1.0));
    var cap = qa;
    let srgb = params.anchor_dither.w != 0.0;
    if srgb {
        v = vec3(encode_srgb(v.x), encode_srgb(v.y), encode_srgb(v.z));
        cap = srgb_cap(u32(qa));
    }
    let s = v * 255.0 + n.xyz;
    let q = clamp(vec3(round_away(s.x), round_away(s.y), round_away(s.z)), vec3(0.0), vec3(cap));
    return vec4(q, qa);
}

// ---- the fast path (mod.rs `Device::shade_local`, wholly covered) ------

// A pixel the painted shape covers wholly and every term takes by its fast
// path: each term's footprint-filtered colour, weighted (terms in order),
// dithered unless every term is flat there, quantised: its stored levels.
fn shade(pixel_index: vec2<f32>) -> vec4<f32> {
    let centre = pixel_index + vec2(0.5);
    let inverse = params.origin_scale.z;
    let j0 = vec2(inverse, 0.0);
    let j1 = vec2(0.0, inverse);
    var flat = true;
    var colour = vec4(0.0);
    for (var t = 0u; t < params.counts.x; t += 1u) {
        var value = vec4(0.0);
        if is_snapshot(t) {
            flat = false;
//#if snapshot
            value = snapshot_sample(centre, t);
//#endif
        } else {
            load_term(t);
            let rel = (centre - params.fields[t].xy) * inverse;
            // Where a conic footprint is cut (once for both uses).
            var split = vec2(1u);
//#if conic
            if is_conic() { split = conic_split(rel, j0, j1, 0.5 * (length(j0) + length(j1))); }
//#endif
            if flat && !is_flat(rel, j0, j1, split) { flat = false; }
            value = pixel(rel, j0, j1, split);
        }
        colour += value * term_weight(t);
    }
    var noise_value = vec4(0.0);
    if params.anchor_dither.z != 0.0 && !flat {
        let x = i32(pixel_index.x) - i32(params.anchor_dither.x);
        let y = i32(pixel_index.y) - i32(params.anchor_dither.y);
        noise_value = vec4(noise(x, y, 0), noise(x, y, 1), noise(x, y, 2), noise(x, y, 3));
    }
    return quantise(colour * params.origin_scale.w, noise_value);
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

// Per pixel: a row outside the shown rows, nothing; a pixel the CPU
// listed, its stored bytes (`edges.rs`: row k of the table is (first
// column of the fast path, its end, first listed pixel, count); a listed
// pixel is (column, r·256 + g, b·256 + a, 0), by column); a column within
// the row's fast span, the fast path; else nothing (the shape does not
// cover it).
@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {
    let pixel_index = floor(in.position.xy);
    let row_index = i32(pixel_index.y) - i32(params.edges.y);
    if row_index < 0 || row_index >= i32(params.edges.z) { return vec4(0.0); }
    let row = fetch(params.edges.x + u32(row_index));
    let x = pixel_index.x;
    let first = u32(row.z);
    let end = first + u32(row.w);
    var lo = first;
    var hi = end;
    loop {
        if lo >= hi { break; }
        let mid = (lo + hi) / 2u;
        if fetch(params.edges.w + mid).x < x { lo = mid + 1u; } else { hi = mid; }
    }
    var listed = vec4(-1.0);
    if lo < end { listed = fetch(params.edges.w + lo); }
    var levels = vec4(0.0);
    if listed.x == x {
        let rg = u32(listed.y);
        let ba = u32(listed.z);
        levels = vec4(f32(rg >> 8u), f32(rg & 255u), f32(ba >> 8u), f32(ba & 255u));
    } else if x >= row.x && x < row.y {
        levels = shade(pixel_index);
    } else {
        return vec4(0.0);
    }
    // One site hands either to the target.
    return stored(levels);
}
