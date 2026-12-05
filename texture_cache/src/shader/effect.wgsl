// CSS filters on wgpu (`effect/gpu.rs`): the passes of an
// `iced_animate::filter` plan, step for step as its `f32` executor
// (`iced_animate::filter::run`), on Rgba32Float intermediates. Every
// intermediate holds the executor's working values, premultiplied ENCODED
// RGBA (`encode(c)·a`); a store of the caches' sRGB format holds linear
// light premultiplied, then encoded (`encode(c·a)`), and `fs_load` and
// `fs_store` convert between the two (`to_working`, `to_cache`: D64,
// `effect/boundary.rs`). A texel past a texture's edge is transparent. Index arithmetic (i64 on the CPU) arrives as i32
// offsets relative to each texture: `rel` maps an output texel to the
// first input texel it reads.

struct Params {
    // The output texel → input texel offset along the pass's axis (and
    // the other axis's, which is the identity but for the origins).
    rel: vec2<i32>,
    // The second input's offset (a shadow's blurred alpha).
    rel2: vec2<i32>,
    // 0: x, 1: y.
    axis: u32,
    // Taps or stages in `data` (a load's mask: its row stride).
    count: u32,
    // 1: clamp the result to 0..1 (a blur's last step, §9.1).
    clamp_out: u32,
    // The store's textures are sRGB-typed (a gamma-corrected build).
    gamma: u32,
    // 1: cut by the corner mask.
    masked: u32,
    // Always 0: what `guard` XORs in, unknown to the compiler.
    key: u32,
    // How `fs_taps` and `fs_halve` read along the axis (`wrapped`): 0
    // directly, 1 a box `period` long mirrored at its ends, 2 one period of
    // a periodic level.
    wrap: u32,
    period: u32,
    // A shadow's premultiplied colour.
    color: vec4<f32>,
}

@group(0) @binding(0) var input: texture_2d<f32>;
@group(0) @binding(1) var second: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> data: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
// First 256 entries retain the inverse-sRGB table. The appended entries
// are the exact f32 bits of each integer byte divided by 255 on the CPU.
@group(0) @binding(4) var<storage, read> linear: array<u32, 512>;
// `effect::boundary::table`: entry `alpha·256 + x` holds `to_cache(x,
// alpha)` in its low byte, `to_working(x, alpha)` in the next.
@group(0) @binding(5) var<storage, read> boundary: array<u32, 65536>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

// A value the compiler cannot see through (its bits XOR `params.key`,
// always 0): what keeps a product from being contracted into a fused
// multiply-add with the sum it enters, and a sum from being reassociated,
// so every sum rounds as the executor's (`pairwise.wgsl`).
// @filter for taps,halve,reconstruct,shadow,line,short_taps
fn guard(x: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(params.key));
}
// @filter end

// @filter for matrix,store
fn guard1(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.key);
}
// @filter end

fn texel_of(t: texture_2d<f32>, at: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(t));
    if (at.x < 0 || at.y < 0 || at.x >= size.x || at.y >= size.y) {
        return vec4<f32>(0.0);
    }
    return textureLoad(t, at, 0);
}

fn out_texel(position: vec4<f32>) -> vec2<i32> {
    return vec2<i32>(position.xy);
}

// The stored byte of a texel read through an sRGB view (decoded to linear
// by the hardware): the byte whose table value is nearest.
// @filter for load,load_units
fn stored(v: f32) -> u32 {
    let wanted = u32(round(clamp(v, 0.0, 1.0) * 65535.0));
    var low = 0u;
    var high = 255u;
    loop {
        if (low >= high) {
            break;
        }
        let middle = (low + high) / 2u;
        if (linear[middle] < wanted) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if (low > 0u && wanted - linear[low - 1u] <= linear[low] - wanted) {
        low = low - 1u;
    }
    return low;
}
// @filter end

// @filter for load_units,load_native
fn to_working_units(b: vec3<u32>, alpha: u32) -> vec4<f32> {
    let row = alpha * 256u;
    let p = (vec3<u32>(boundary[row + b.x], boundary[row + b.y], boundary[row + b.z]) >> vec3<u32>(8u)) & vec3<u32>(255u);
    return bitcast<vec4<f32>>(vec4<u32>(linear[256u + p.x], linear[256u + p.y], linear[256u + p.z], linear[256u + alpha]));
}
// @filter end

// D64, the one conversion of every wgpu filter path (`effect/boundary.rs`
// has the definitions and builds the table). A cache texel's bytes (colour
// `b`, alpha `alpha`) to the executor's working value: the working bytes
// (linear un-premultiplied by alpha, encoded, premultiplied by alpha,
// rounded; none without alpha) divided by 255 as the CPU divides them.
// @filter for load
fn to_working(b: vec3<u32>, alpha: u32) -> vec4<f32> {
    let row = alpha * 256u;
    let p = (vec3<u32>(boundary[row + b.x], boundary[row + b.y], boundary[row + b.z]) >> vec3<u32>(8u)) & vec3<u32>(255u);
    return vec4<f32>(
        divide(f32(p.x), 255.0),
        divide(f32(p.y), 255.0),
        divide(f32(p.z), 255.0),
        divide(f32(alpha), 255.0),
    );
}
// @filter end

// Stored working bytes (colour `p`, alpha `alpha`, as the software backend
// rounds them) to a cache texel's colour bytes: encoded un-premultiplied by
// alpha, decoded, premultiplied by alpha in linear light, rounded.
// @filter for store
fn to_cache(p: vec3<u32>, alpha: u32) -> vec3<u32> {
    let row = alpha * 256u;
    return vec3<u32>(boundary[row + p.x], boundary[row + p.y], boundary[row + p.z]) & vec3<u32>(255u);
}
// @filter end

// The corner mask at output texel `at`, from `CornerMask::gpu_data`: the
// column's overlap (`count` of them), the row's (`rel2.x`), then per corner
// square its texels and their coverages, computed on the CPU exactly as
// the software backend computes them — WGSL's `asin` is too loose for the
// arcs — so the two cut alike.
// @filter for load,load_units,load_native
fn mask(at: vec2<i32>) -> f32 {
    let columns = params.count;
    let rows = u32(params.rel2.x);
    var base = columns + rows;
    for (var corner = 0; corner < 4; corner++) {
        if (base + 4u > arrayLength(&data)) {
            break;
        }
        let origin = vec2<i32>(i32(data[base]), i32(data[base + 1u]));
        let size = vec2<i32>(i32(data[base + 2u]), i32(data[base + 3u]));
        base = base + 4u;
        let local = at - origin;
        if (local.x >= 0 && local.y >= 0 && local.x < size.x && local.y < size.y) {
            return data[base + u32(local.y * size.x + local.x)];
        }
        base = base + u32(size.x * size.y);
    }
    return data[u32(at.x)] * data[columns + u32(at.y)];
}
// @filter end

// The source's texel as a working value (an sRGB cache's through
// `to_working`; a unorm texture's bytes / 255 as they are), cut by the
// corners.
// @filter for load
@fragment
fn fs_load(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var texel = texel_of(input, at + params.rel);
    if (params.gamma == 1u) {
        let alpha = u32(round(clamp(texel.a, 0.0, 1.0) * 255.0));
        texel = to_working(vec3<u32>(stored(texel.r), stored(texel.g), stored(texel.b)), alpha);
    }
    if (params.masked == 1u) {
        texel = texel * mask(at);
    }
    return texel;
}
// @filter end

// @filter for load_units
@fragment
fn fs_load_units(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var texel = texel_of(input, at + params.rel);
    if (params.gamma == 1u) {
        let alpha = u32(round(clamp(texel.a, 0.0, 1.0) * 255.0));
        texel = to_working_units(vec3<u32>(stored(texel.r), stored(texel.g), stored(texel.b)), alpha);
    }
    if (params.masked == 1u) {
        texel = texel * mask(at);
    }
    return texel;
}
// @filter end

// Only an explicit native encoded ReadView may select this entry. Its
// UNORM loads recover integer bytes; their hardware f32 values are not
// assumed to equal the CPU byte/255 rounding used by the executor.
// @filter for load_native
@fragment
fn fs_load_native(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var texel = texel_of(input, at + params.rel);
    let bytes = vec4<u32>(round(clamp(texel, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    texel = to_working_units(bytes.rgb, bytes.a);
    if (params.masked == 1u) {
        texel = texel * mask(at);
    }
    return texel;
}
// @filter end

// @filter for matrix
fn unit(v: f32) -> f32 {
    return clamp(v, 0.0, 1.0);
}
// @filter end

// `divide(x, a)`, the exactly rounded `x / a`, is in `divide.wgsl`, put
// before this file (`effect/gpu.rs`).

// One row of a stage, `k·c + constant`, left to right as the executor sums
// it, each product and partial guarded (no fused multiply-add, no
// reassociation).
// @filter for matrix
fn matrix_row(k: vec4<f32>, constant: f32, c: vec4<f32>) -> f32 {
    var v = guard1(guard1(k.x * c.r) + guard1(k.y * c.g));
    v = guard1(v + guard1(k.z * c.b));
    v = guard1(v + guard1(k.w * c.a));
    return guard1(v + constant);
}
// @filter end

// A matrix pass: `MatrixPass::apply`, stage for stage.
// @filter for matrix
@fragment
fn fs_matrix(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = texel_of(input, out_texel(position) + params.rel);
    let alpha = unit(texel.a);
    var c = vec4<f32>(0.0);
    if (alpha > 0.0) {
        c = vec4<f32>(
            unit(divide(texel.r, alpha)),
            unit(divide(texel.g, alpha)),
            unit(divide(texel.b, alpha)),
            alpha,
        );
    }
    for (var s = 0u; s < params.count; s++) {
        let base = s * 20u;
        var next = vec4<f32>(0.0);
        for (var row = 0u; row < 4u; row++) {
            let m = base + row * 5u;
            let k = vec4<f32>(data[m], data[m + 1u], data[m + 2u], data[m + 3u]);
            next[row] = unit(matrix_row(k, data[m + 4u], c));
        }
        c = next;
    }
    return vec4<f32>(c.r * c.a, c.g * c.a, c.b * c.a, c.a);
}
// @filter end

// @filter for taps,halve
fn along(at: vec2<i32>, step: i32) -> vec2<i32> {
    if (params.axis == 0u) {
        return at + vec2<i32>(step, 0);
    }
    return at + vec2<i32>(0, step);
}
// @filter end

// @filter for reconstruct
fn index_on_axis(at: vec2<i32>) -> i32 {
    if (params.axis == 0u) {
        return at.x;
    }
    return at.y;
}
// @filter end

// @filter for halve
fn scaled(at: vec2<i32>, factor: i32) -> vec2<i32> {
    if (params.axis == 0u) {
        return vec2<i32>(at.x * factor, at.y);
    }
    return vec2<i32>(at.x, at.y * factor);
}
// @filter end

// The texel index along the axis that logical index `i` (never negative:
// offsets arrive reduced modulo the period) reads: itself; in a box
// `period` long mirrored at its ends (index −1 reads 0, −2 reads 1,
// periodically, period 2·period); or modulo one period of a periodic
// level (`effect::gpu`'s `periodic_axis`).
// @filter for taps,halve
fn wrapped(i: i32) -> i32 {
    let p = i32(params.period);
    if (params.wrap == 1u) {
        let m = i % (2 * p);
        if (m >= p) {
            return 2 * p - 1 - m;
        }
        return m;
    }
    if (params.wrap == 2u) {
        return i % p;
    }
    return i;
}
// @filter end

// The input `step` texels along the axis from `start`, through `wrapped`.
// @filter for taps,halve
override MAY_WRAP: bool = true;

fn read_along(start: vec2<i32>, step: i32) -> vec4<f32> {
    var p = along(start, step);
    if (MAY_WRAP && params.wrap != 0u) {
        if (params.axis == 0u) {
            p.x = wrapped(p.x);
        } else {
            p.y = wrapped(p.y);
        }
    }
    return texel_of(input, p);
}
// @filter end

// @filter for taps,reconstruct,line,short_taps
fn finish(sum: vec4<f32>) -> vec4<f32> {
    if (params.clamp_out == 1u) {
        return clamp(sum, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    return sum;
}
// @filter end

// Taps along the axis: output index x reads x + first + i (`rel` holds
// the first one's texel).
// @filter for taps
@fragment
fn fs_taps(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let start = out_texel(position) + params.rel;
    var sum: Pairwise;
    for (var i = 0u; i < params.count; i++) {
        pairwise_push(&sum, guard(data[i] * read_along(start, i32(i))));
    }
    return finish(pairwise_total(&sum));
}
// @filter end

// For at most 32 directly addressed leaves, five registers hold all
// completed left subtrees. The last leaf folds in each occupied level,
// low to high, exactly as pairwise_total carries an odd tail upwards.
// @filter for short_taps
@fragment
fn fs_short_taps(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let start = out_texel(position) + params.rel;
    let along = select(vec2<i32>(1, 0), vec2<i32>(0, 1), params.axis == 1u);
    var partial: array<vec4<f32>, 5>;
    for (var i = 0u; i < params.count; i++) {
        var carry = guard(data[i] * texel_of(input, start + i32(i) * along));
        let last = i + 1u == params.count;
        for (var level = 0u; level < 5u; level++) {
            if ((i & (1u << level)) != 0u) {
                carry = guard(partial[level] + carry);
            } else if (!last) {
                partial[level] = carry;
                break;
            }
        }
        if (last) {
            return finish(carry);
        }
    }
    return vec4<f32>(0.0);
}
// @filter end

// One halving along the axis: sample j reads 2j − 1 … 2j + 2 (`rel` holds
// the texel of 2·0 − 1 for output texel 0).
// @filter for halve
@fragment
fn fs_halve(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let start = scaled(out_texel(position), 2) + params.rel;
    // Four leaves have a fixed balanced tree. Guard each rounding point
    // just as the variable-length accumulator does.
    let left = guard(guard(0.125 * read_along(start, 0)) + guard(0.375 * read_along(start, 1)));
    let right = guard(guard(0.375 * read_along(start, 2)) + guard(0.125 * read_along(start, 3)));
    return guard(left + right);
}
// @filter end

// The cubic B-spline back to full resolution: per output index along the
// axis, five floats in `data` — the first blurred sample's texel and its
// four weights.
// @filter for reconstruct
@fragment
fn fs_reconstruct(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    let entry = u32(index_on_axis(at)) * 5u;
    let first = i32(data[entry]);
    let along = select(vec2<i32>(1, 0), vec2<i32>(0, 1), params.axis == 1u);
    let origin = select(vec2<i32>(first, at.y + params.rel.y), vec2<i32>(at.x + params.rel.x, first), params.axis == 1u);
    let a = guard(data[entry + 1u] * texel_of(input, origin));
    let b = guard(data[entry + 2u] * texel_of(input, origin + along));
    let c = guard(data[entry + 3u] * texel_of(input, origin + 2 * along));
    let d = guard(data[entry + 4u] * texel_of(input, origin + 3 * along));
    return finish(guard(guard(a + b) + guard(c + d)));
}
// @filter end

// A mirrored box's periodic blur in its limit: the box mean along the
// axis, `count` weights in `data` over box indices 0…count−1.
// @filter for line
@fragment
fn fs_line(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    var sum: Pairwise;
    for (var i = 0u; i < params.count; i++) {
        var p = vec2<i32>(i32(i), at.y);
        if (params.axis == 1u) {
            p = vec2<i32>(at.x, i32(i));
        }
        pairwise_push(&sum, guard(data[i] * texel_of(input, p)));
    }
    return finish(pairwise_total(&sum));
}
// @filter end

// Restore the mirrored box from a row, column or single texel of means.
// The compact texture starts at the same lattice origin as the box.
// @filter for broadcast
@fragment
fn fs_broadcast(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let last = vec2<i32>(textureDimensions(input)) - vec2<i32>(1);
    return textureLoad(input, min(out_texel(position), last), 0);
}
// @filter end

// A drop shadow's merge: the content (`input`) over its colour times the
// blurred, moved alpha (`second`).
// @filter for shadow
@fragment
fn fs_shadow(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = out_texel(position);
    let content = texel_of(input, at + params.rel);
    let s = texel_of(second, at + params.rel2).a;
    // `(colour·s)·(1 − a)` as the executor groups it, each product guarded:
    // no reassociated product, no fused multiply-add with the content.
    let shadow = guard(guard(params.color * s) * (1.0 - content.a));
    return clamp(content + shadow, vec4<f32>(0.0), vec4<f32>(1.0));
}
// @filter end

// The result into the store's texture: clamped and rounded to the nearest
// byte here, half up (Rust's `round` on these non-negative values), so
// the hardware's conversion — which Vulkan lets round otherwise — gets an
// exact byte value; through an sRGB target, that byte carried into the
// cache's storage (`to_cache`), written as the table's linear value of the
// cache byte, which the hardware encodes back.
// @filter for store
fn byte_of(v: f32) -> f32 {
    // The product guarded: a fused `v·255 + 0.5` could round a near tie
    // the other way than the executor's `(v·255).round()`.
    // Adding 0.5 first rounds the predecessor of 0.5 up to 1. Compare
    // the fraction directly so that this working value still stores zero.
    let steps = guard1(clamp(v, 0.0, 1.0) * 255.0);
    let whole = floor(steps);
    return whole + select(0.0, 1.0, steps - whole >= 0.5);
}
// @filter end

// @filter for store
@fragment
fn fs_store(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = texel_of(input, out_texel(position) + params.rel);
    let bytes = vec4<f32>(byte_of(texel.r), byte_of(texel.g), byte_of(texel.b), byte_of(texel.a));
    if (params.gamma == 1u) {
        // The software backend's bytes, carried into the cache's storage.
        let c = to_cache(vec3<u32>(bytes.rgb), u32(bytes.a));
        let r = f32(linear[c.x]) / 65535.0;
        let g = f32(linear[c.y]) / 65535.0;
        let b = f32(linear[c.z]) / 65535.0;
        return vec4<f32>(r, g, b, bytes.a / 255.0);
    }
    return bytes / 255.0;
}
// @filter end
