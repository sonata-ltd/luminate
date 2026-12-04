// Each scissored pixel is fully covered by exactly one native identity
// texel. Reproduce the sample's stored operand and decide its whole Over
// directly. Integer midpoint comparisons only require the product's floor.
struct Levels {
    linear: array<u32, 256>,
    midpoint: array<u32, 256>,
    cap: array<u32, 256>,
    bucket: array<u32, 4096>,
}
struct Region {
    source_origin: vec2<i32>,
    size: vec2<u32>,
    pitch: u32,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> region: Region;
@group(0) @binding(2) var<storage, read> levels: Levels;
@group(0) @binding(3) var<storage, read_write> pixels: array<u32>;
override BGRA: bool = false;

fn channel(src: u32, dst: u32, alpha: f32, keep: u32, cap: u32) -> u32 {
    let s = u32(floor(min(f32(levels.linear[src]), alpha * 16777216.0) + 0.5));
    let x = levels.linear[dst];
    let cross = (x >> 12u) * (keep & 4095u) + (keep >> 12u) * (x & 4095u);
    let low = ((cross & 4095u) << 12u) + (x & 4095u) * (keep & 4095u);
    let value = s + (x >> 12u) * (keep >> 12u) + (cross >> 12u) + (low >> 24u);
    let base = levels.bucket[min(value >> 12u, 4095u)];
    return min(cap, base + u32(value >= levels.midpoint[base]));
}

@compute @workgroup_size(8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= region.size.x { return; }
    let coords = clamp(region.source_origin + vec2<i32>(id.xy), vec2<i32>(0),
                       vec2<i32>(textureDimensions(source)) - 1);
    let raw = textureLoad(source, coords, 0);
    var out = vec4<u32>(floor(raw * 255.0 + 0.5));
    let idx = id.y * region.pitch + id.x;
    let packed = pixels[idx];
    let native = (vec4<u32>(packed) >> vec4<u32>(0, 8, 16, 24)) & vec4<u32>(255);
    let d = select(native, native.bgra, BGRA);
    if any(d != vec4<u32>(0u)) {
        let a = u32(floor(raw.a * 16777216.0 + 0.5));
        let k = 16777216u - a;
        out.a = (255u * a + d.a * k + 8388608u) >> 24u;
        let cap = levels.cap[out.a];
        out.r = channel(out.r, d.r, raw.a, k, cap);
        out.g = channel(out.g, d.g, raw.a, k, cap);
        out.b = channel(out.b, d.b, raw.a, k, cap);
    }
    let result = select(out, out.bgra, BGRA);
    pixels[idx] = result.r | (result.g << 8u) | (result.b << 16u) | (result.a << 24u);
}
