// One native identity texel per pixel. Decide whole and empty pixels here.
// For an edge, export the canonical Stage S operand and the original
// destination to the bounded coverage decision.
struct Levels {
    linear: array<u32, 256>,
    midpoint: array<u32, 256>,
    cap: array<u32, 256>,
    bucket: array<u32, 4096>,
    coverage: array<u32>,
}
struct Region {
    source_origin: vec2<i32>,
    size: vec2<u32>,
    pitch: u32,
    edges: u32,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> region: Region;
@group(0) @binding(2) var<storage, read> levels: Levels;
@group(0) @binding(3) var<storage, read_write> pixels: array<u32>;
override BGRA: bool = false;

fn channel(s: u32, dst: u32, keep: u32, cap: u32) -> u32 {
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
    let idx = id.y * region.pitch + id.x;
    let packed = pixels[idx];
    let native = (vec4<u32>(packed) >> vec4<u32>(0, 8, 16, 24)) & vec4<u32>(255);
    let d = select(native, native.bgra, BGRA);
    var kind = 0u;
    if region.edges != 0u {
        kind = levels.coverage[id.y * region.size.x + id.x];
        if kind == 1u {
            let capped = vec4<u32>(min(native.rgb, vec3<u32>(levels.cap[native.a])), native.a);
            pixels[idx] = capped.r | (capped.g << 8u) | (capped.b << 16u) | (capped.a << 24u);
            return;
        }
    }
    let coords = clamp(region.source_origin + vec2<i32>(id.xy), vec2<i32>(0),
                       vec2<i32>(textureDimensions(source)) - 1);
    let raw = textureLoad(source, coords, 0);
    var out = vec4<u32>(floor(raw * 255.0 + 0.5));
    if kind >= 2u || packed != 0u {
        let linear = vec3<u32>(levels.linear[out.r], levels.linear[out.g], levels.linear[out.b]);
        let rgb = vec3<u32>(floor(min(vec3<f32>(linear), vec3<f32>(raw.a * 16777216.0)) + 0.5));
        let a = u32(floor(raw.a * 16777216.0 + 0.5));
        if kind >= 2u {
            // A whole-coverage identity copy was already classified above
            // as kind 0; an edge needs only the fixed colour and prefix.
            let base = region.edges + (kind - 2u) * 5u;
            pixels[base] = rgb.r;
            pixels[base + 1u] = rgb.g;
            pixels[base + 2u] = rgb.b;
            pixels[base + 3u] = a;
            pixels[base + 4u] = d.r | (d.g << 8u) | (d.b << 16u) | (d.a << 24u);
            return;
        }
        let k = 16777216u - a;
        out.a = (255u * a + d.a * k + 8388608u) >> 24u;
        let cap = levels.cap[out.a];
        out.r = channel(rgb.r, d.r, k, cap);
        out.g = channel(rgb.g, d.g, k, cap);
        out.b = channel(rgb.b, d.b, k, cap);
    }
    let result = select(out, out.bgra, BGRA);
    pixels[idx] = result.r | (result.g << 8u) | (result.b << 16u) | (result.a << 24u);
}
