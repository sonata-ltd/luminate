// One halving step of `reduce.rs`: every target texel the 2×2 area average,
// in linear light and premultiplied, of the four source texels under it.
// Integer arithmetic, step for step as `reduce::average`, so that both
// backends produce the same bytes.

struct Params {
    // Where the step writes in its target, in texels: the viewport's origin.
    origin: vec2<i32>,
    // The source's size in texels; a texel past it is transparent.
    source: vec2<u32>,
    // 1 when the textures are sRGB-typed (a gamma-corrected build): the
    // hardware then decodes premultiplied linear values on read and encodes
    // on write, and the average is of those, in 16-bit fixed point.
    gamma: u32,
    // 1 when the pass writes only if `gate`'s changed flag is set: an area
    // whose new hash equals its kept one keeps its old reduction.
    gated: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> linear: array<u32, 256>;
@group(0) @binding(2) var<uniform> params: Params;
// A hash slot (`shader/hash.wgsl`): word 8 is its changed flag.
@group(0) @binding(3) var<storage, read> gate: array<u32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn read(at: vec2<u32>) -> vec4<f32> {
    if (at.x >= params.source.x || at.y >= params.source.y) {
        return vec4<f32>(0.0);
    }
    return textureLoad(source, vec2<i32>(at), 0);
}

fn byte(v: f32) -> u32 {
    return u32(round(clamp(v, 0.0, 1.0) * 255.0));
}

// The byte whose linear value times `scale` is nearest `wanted`, the lower
// of two equally near: `reduce::nearest`.
fn nearest(scale: u32, wanted: u32) -> u32 {
    var low = 0u;
    var high = 255u;
    loop {
        if (low >= high) {
            break;
        }
        let middle = (low + high) / 2u;
        if (linear[middle] * scale < wanted) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if (low > 0u) {
        let below = wanted - linear[low - 1u] * scale;
        let above = select(0u, linear[low] * scale - wanted, linear[low] * scale > wanted);
        if (below <= above) {
            return low - 1u;
        }
    }
    return low;
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    if (params.gated == 1u && gate[8] == 0u) {
        discard;
    }
    let out = vec2<u32>(vec2<i32>(position.xy) - params.origin);
    let base = out * 2u;
    let texels = array<vec4<f32>, 4>(
        read(base),
        read(base + vec2<u32>(1u, 0u)),
        read(base + vec2<u32>(0u, 1u)),
        read(base + vec2<u32>(1u, 1u)),
    );

    if (params.gamma == 1u) {
        var sum = vec4<u32>(0u);
        for (var i = 0; i < 4; i++) {
            sum = sum + vec4<u32>(round(clamp(texels[i], vec4<f32>(0.0), vec4<f32>(1.0)) * 65535.0));
        }
        return vec4<f32>((sum + vec4<u32>(2u)) / 4u) / 65535.0;
    }

    var alpha_sum = 0u;
    for (var i = 0; i < 4; i++) {
        alpha_sum = alpha_sum + byte(texels[i].a);
    }
    let alpha = (alpha_sum + 2u) / 4u;
    if (alpha == 0u) {
        return vec4<f32>(0.0);
    }
    var colour = vec3<f32>(0.0);
    for (var channel = 0; channel < 3; channel++) {
        var sum = 0u;
        for (var i = 0; i < 4; i++) {
            let a = byte(texels[i].a);
            if (a == 0u) {
                continue;
            }
            let straight = min((byte(texels[i][channel]) * 255u + a / 2u) / a, 255u);
            sum = sum + linear[straight] * a;
        }
        let straight = nearest(alpha * 4u, sum);
        colour[channel] = f32((straight * alpha + 127u) / 255u) / 255.0;
    }
    return vec4<f32>(colour, f32(alpha) / 255.0);
}
