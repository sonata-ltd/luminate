// One halving step of `reduce.rs`: every target texel the 2×2 area average,
// in linear light and premultiplied, of the four source texels under it.
//
// On an sRGB-typed cache (the default) the loads come decoded, linear and
// premultiplied, and the store encodes: the average is a plain mean. On a
// UNORM cache (`web-colors`) a texel holds iced's encoded colour
// premultiplied after encoding, as on the software backend, so each texel
// is taken to linear light (un-premultiply, decode, premultiply), averaged
// and taken back: `reduce::average` in floating point.

struct Params {
    // Where the step writes in its target, in texels: the viewport's origin.
    origin: vec2<i32>,
    // The source's size in texels; a texel past it is transparent.
    source: vec2<u32>,
    // 1 when the pass writes only if `gate`'s changed flag is set: an area
    // whose new hash equals its kept one keeps its old reduction.
    gated: u32,
    // 1 when texels are encoded colour premultiplied after encoding.
    encoded: u32,
    pad2: u32,
    pad3: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
// A hash slot (`shader/hash.wgsl`): word 8 (`gate[2].x`) is its changed flag.
@group(0) @binding(2) var<uniform> gate: array<vec4<u32>, 3>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn decode(e: vec3<f32>) -> vec3<f32> {
    return select(pow((e + 0.055) / 1.055, vec3<f32>(2.4)), e / 12.92, e <= vec3<f32>(0.04045));
}

fn encode(l: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(l, vec3<f32>(1.0 / 2.4)) - 0.055, l * 12.92, l <= vec3<f32>(0.0031308));
}

fn read(at: vec2<u32>) -> vec4<f32> {
    if (at.x >= params.source.x || at.y >= params.source.y) {
        return vec4<f32>(0.0);
    }
    let texel = textureLoad(source, vec2<i32>(at), 0);
    if (params.encoded == 0u || texel.a <= 0.0) {
        return texel;
    }
    let straight = clamp(texel.rgb / texel.a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(decode(straight) * texel.a, texel.a);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    if (params.gated == 1u && gate[2].x == 0u) {
        discard;
    }
    let base = 2u * vec2<u32>(vec2<i32>(position.xy) - params.origin);
    let mean = 0.25 * (read(base) + read(base + vec2<u32>(1u, 0u))
        + read(base + vec2<u32>(0u, 1u)) + read(base + vec2<u32>(1u, 1u)));
    if (params.encoded == 0u || mean.a <= 0.0) {
        return mean;
    }
    let straight = clamp(mean.rgb / mean.a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(encode(straight) * mean.a, mean.a);
}
