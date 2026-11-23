@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;

// `taps` is fixed at eight entries: `blur::gaussian::plan` adds passes
// rather than taps so this bound always holds, and a `vec4` per tap keeps
// the array's stride at the 16 bytes every backend accepts for a uniform.
// x is the offset in source texels, y the weight, z and w are padding.
struct Params {
    // Size of one source texel in normalised coordinates.
    texel: vec2<f32>,
    // (1, 0) for the horizontal pass, (0, 1) for the vertical one.
    direction: vec2<f32>,
    tap_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    taps: array<vec4<f32>, 8>,
}
@group(0) @binding(2) var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    // The same oversized triangle the composite pass uses.
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

// One texel by its integer coordinate, clamped to the edge (the
// specification's duplicated edge row).
fn texel(at: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(source_texture));
    return textureLoad(source_texture, clamp(at, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

// The destination texel's index, from its pixel centre.
fn here(position: vec4<f32>) -> vec2<i32> {
    return vec2<i32>(floor(position.xy));
}

// Every read here is by integer texel coordinate with weights in `f32`,
// never the sampler's: hardware filtering rounds its weights to the
// adapter's sub-texel precision at a coordinate normalised by the
// texture's size, so the same point of a layer blurred in two textures of
// different sizes — two glass inputs cut from one tiled layer, or one of
// them and the layer in one texture — came out a level apart. Read this
// way, a texel's result depends only on the texels around it.

// The resolution reduction, not the blur: the 2×2 box under each
// destination texel, texels `2j` and `2j + 1` on each axis. Past an odd
// edge the clamp repeats the last texel, which averages a partial block
// over the texels it has, as `blur::cpu::downsample` does.
@fragment
fn fs_halve(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = here(in.position) * 2;
    return (texel(at) + texel(at + vec2<i32>(1, 0)) + texel(at + vec2<i32>(0, 1))
        + texel(at + vec2<i32>(1, 1))) * 0.25;
}

// The read at `offset` texels from `at` along the pass's direction: the
// linear blend of the two texels either side, as a bilinear fetch there
// would give with exact weights.
fn along(at: vec2<i32>, offset: f32) -> vec4<f32> {
    let direction = vec2<i32>(params.direction);
    let base = floor(offset);
    let fraction = offset - base;
    let first = at + direction * i32(base);
    return mix(texel(first), texel(first + direction), fraction);
}

// One separable Gaussian pass. The first tap is the centre and stands
// alone; every other is mirrored, so a kernel of `2n - 1` texels costs `n`
// pairs of reads (each tap's offset falls between two texels: the linear
// read merges two of the kernel's weights).
//
// The texture is premultiplied and no channel is ever un- or
// re-premultiplied here — the sum is a plain weighted sum of what the
// texels hold.
//
// Which space that sum happens in depends on the build. Every target
// carries the recording format: sRGB-typed when
// `iced_graphics::color::GAMMA_CORRECTION` is on, in which case the
// hardware linearises on read and re-encodes on write and the sum is in
// linear light; plain `Rgba8Unorm` under the crate's default `web-colors`,
// in which case it sums the stored bytes exactly as the software chain
// does. See the "Colour space" section of `blur/gpu.rs` for what that
// costs, and for why premultiplied channels make the sRGB case a third
// space rather than true linear light.
@fragment
fn fs_blur(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = here(in.position);
    var color = texel(at) * params.taps[0].y;

    for (var i = 1u; i < params.tap_count; i = i + 1u) {
        let tap = params.taps[i];
        color = color + along(at, tap.x) * tap.y + along(at, -tap.x) * tap.y;
    }

    return color;
}
