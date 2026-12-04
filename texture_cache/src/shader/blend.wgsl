// D67: the ONE blend of every composite on wgpu, flat and 3D alike (see
// `blend.rs`, which builds the tables, and its `over`, the same arithmetic
// on the CPU for the unit tests). Storage: 8-bit sRGB-encoded colour and
// linear alpha, premultiplied (`encode(c·a)`, `a`): an `Rgba8UnormSrgb`
// texture's bytes. Blending: source-over in linear light (D62), integers
// only, so no compiler or driver can contract or reorder it; every store
// the nearest encoded byte, ties up, of the colours VALID at the stored
// alpha (D85: decoded colour at most the alpha, `blend_store_colour`).
//
// Fixed point: 2^24 units of linear light.

struct BlendTables {
    // decode(k / 255) · 2^24, rounded to nearest: `linear[k / 4][k % 4]`.
    linear: array<vec4<u32>, 64>,
    // ceil(decode((k + ½) / 255) · 2^24) for k in 0..255: a linear value
    // `v` encodes to byte `k + 1` or above iff `v >= midpoint[k]`.
    midpoint: array<vec4<u32>, 64>,
    // D85: the largest colour byte whose decode is at most alpha byte a's
    // a / 255 (`iced_animate::premultiplied::srgb_cap`): `cap[a / 4][a % 4]`.
    cap: array<vec4<u32>, 64>,
}

const BLEND_ONE: u32 = 16777216u;
const BLEND_HALF: u32 = 8388608u;

fn blend_linear(k: u32) -> u32 {
    return blend_tables.linear[k >> 2u][k & 3u];
}

fn blend_midpoint(k: u32) -> u32 {
    return blend_tables.midpoint[k >> 2u][k & 3u];
}

// D85, the one validity invariant of an arithmetic store: of the colour
// bytes valid at the final stored alpha byte `alpha` (a prefix, `0..=cap`),
// the one nearest the exact result, whose nearest byte is `nearest`.
fn blend_store_colour(nearest: u32, alpha: u32) -> u32 {
    return min(nearest, blend_tables.cap[alpha >> 2u][alpha & 3u]);
}

// The nearest encoded byte of the linear value `v` (2^24 units), ties up:
// how many midpoints lie at or below it.
fn blend_encode(v: u32) -> u32 {
    var b = 0u;
    for (var step = 128u; step > 0u; step = step >> 1u) {
        if (v >= blend_midpoint(b + step - 1u)) {
            b = b + step;
        }
    }
    return b;
}

// round(x · y / 2^24), half up, for x, y <= 2^24: the 48-bit product in
// 12-bit pieces.
fn blend_scale(x: u32, y: u32) -> u32 {
    let xh = x >> 12u;
    let xl = x & 4095u;
    let yh = y >> 12u;
    let yl = y & 4095u;
    let cross = xh * yl + xl * yh;
    let low = (cross & 4095u) * 4096u + xl * yl + BLEND_HALF;
    return xh * yh + (cross >> 12u) + (low >> 24u);
}

// A value in 0..=1 in 2^24 units: exact in f32 (`x · 2^24` is, and adding
// ½ is below 2^23, where it is exact too; at or above, `x · 2^24` is whole).
fn blend_fixed(x: f32) -> u32 {
    return u32(floor(clamp(x, 0.0, 1.0) * 16777216.0 + 0.5));
}

// Stored bytes (each 0..=255) read from a texture viewed WITHOUT its sRGB
// transfer: `textureLoad` gives `k / 255`.
fn blend_bytes(raw: vec4<f32>) -> vec4<u32> {
    return vec4<u32>(floor(raw * 255.0 + vec4<f32>(0.5)));
}

// `source` (premultiplied, linear, held to a premultiplied colour first)
// over the stored bytes `under`: the stored bytes of the result.
fn blend_over(source: vec4<f32>, under: vec4<u32>) -> vec4<u32> {
    let a = clamp(source.a, 0.0, 1.0);
    return blend_over_fixed(
        vec4<u32>(
            blend_fixed(clamp(source.r, 0.0, a)),
            blend_fixed(clamp(source.g, 0.0, a)),
            blend_fixed(clamp(source.b, 0.0, a)),
            blend_fixed(a),
        ),
        under,
    );
}

// The operation itself, on a source in 2^24 units (each colour channel at
// most its alpha, alpha at most 2^24): alpha stored first, to nearest; each
// colour then the nearest valid at it (D85).
fn blend_over_fixed(source: vec4<u32>, under: vec4<u32>) -> vec4<u32> {
    let keep = BLEND_ONE - source.a;
    var out: vec4<u32>;
    out.a = (source.a * 255u + under.a * keep + BLEND_HALF) >> 24u;
    for (var i = 0; i < 3; i = i + 1) {
        out[i] = blend_store_colour(
            blend_encode(source[i] + blend_scale(blend_linear(under[i]), keep)),
            out.a,
        );
    }
    return out;
}

// Stored bytes as a source in 2^24 units, exactly: colour by the table,
// alpha `round(a · 2^24 / 255)` (never a tie: `a · 2^24 ≡ a` mod 255).
fn blend_fixed_bytes(stored: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(
        blend_linear(stored.r),
        blend_linear(stored.g),
        blend_linear(stored.b),
        (stored.a * BLEND_ONE + 127u) / 255u,
    );
}

// The storage boundary on read: a texel read through an sRGB view (the
// hardware's decode, which need not be exact: Intel's misses the exact
// decode by up to ~0.3 % near 37/255) snapped to the stored byte it decoded
// (the nearest encode bucket; `blend.rs` proves per adapter that every
// byte's hardware decode lies inside its own bucket) and decoded again by the
// table: exact. Alpha is stored linear (unorm) and read as it is.
fn blend_exact_decode(read: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        f32(blend_linear(blend_encode(blend_fixed(read.r)))) / 16777216.0,
        f32(blend_linear(blend_encode(blend_fixed(read.g)))) / 16777216.0,
        f32(blend_linear(blend_encode(blend_fixed(read.b)))) / 16777216.0,
        read.a,
    );
}

// D72: the stored bytes of a texel as `blend_exact_decode` read it (each
// colour channel the exact decode of its byte, alpha `k / 255`): each colour
// byte found by the encode table (exact: `LINEAR[k]` lies inside its own
// bucket, `blend.rs` proves it for every byte), alpha `k / 255 · 255` to
// nearest (within 2^-16 of `k`). No arithmetic on the colour: its bytes,
// recovered, for an identity to store unchanged.
fn blend_stored_bytes(read: vec4<f32>) -> vec4<u32> {
    return vec4<u32>(
        blend_encode(blend_fixed(read.r)),
        blend_encode(blend_fixed(read.g)),
        blend_encode(blend_fixed(read.b)),
        u32(floor(clamp(read.a, 0.0, 1.0) * 255.0 + 0.5)),
    );
}

// Four stored samples resolved: alpha averaged as it is stored (linear),
// half up; each colour their linear average (half up), the nearest valid
// at that alpha (D85).
fn blend_resolve(s0: vec4<u32>, s1: vec4<u32>, s2: vec4<u32>, s3: vec4<u32>) -> vec4<u32> {
    var out: vec4<u32>;
    out.a = (s0.a + s1.a + s2.a + s3.a + 2u) >> 2u;
    for (var i = 0; i < 3; i = i + 1) {
        let sum = blend_linear(s0[i]) + blend_linear(s1[i]) + blend_linear(s2[i])
            + blend_linear(s3[i]);
        out[i] = blend_store_colour(blend_encode((sum + 2u) >> 2u), out.a);
    }
    return out;
}

// Stored bytes as a premultiplied linear colour: what a composite of them
// reads (alpha as stored).
fn blend_source(stored: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(
        f32(blend_linear(stored.r)) / 16777216.0,
        f32(blend_linear(stored.g)) / 16777216.0,
        f32(blend_linear(stored.b)) / 16777216.0,
        f32(stored.a) / 255.0,
    );
}

// The value that stores `bytes` exactly through an sRGB attachment: each
// colour byte's exact decode (the centre of its encode bucket, which any
// conforming encode returns to that byte; `blend.rs` tests it per adapter),
// alpha as is.
fn blend_store_srgb(bytes: vec4<u32>) -> vec4<f32> {
    return blend_source(bytes);
}

// The value that stores `bytes` exactly through a unorm view.
fn blend_store_unorm(bytes: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(bytes) / 255.0;
}
