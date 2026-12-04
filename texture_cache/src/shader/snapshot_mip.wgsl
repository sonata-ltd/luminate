// D44 native-storage pyramid. Inputs are explicit UNORM views of the
// same sRGB cache allocation. This is not ordinary linear-light LOD.
struct Params {
    source: vec2<u32>,
    halve: u32,
    padding: u32,
    destination_origin: vec2<u32>,
    source_origin: vec2<u32>,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<uniform> blend_tables: BlendTables;

@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i32(index & 1u)*4-1), f32(i32(index >> 1u)*4-1), 0.0, 1.0);
}

fn native(at: vec2<u32>) -> vec4<u32> {
    // Only the assembled logical window's exterior is transparent.
    if (any(at >= params.source)) { return vec4<u32>(0u); }
    return blend_bytes(textureLoad(source, vec2<i32>(at), 0));
}

@fragment fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<u32>(position.xy) - params.destination_origin + params.source_origin;
    if (params.halve == 0u) { return blend_store_srgb(native(at)); }
    let p = 2u * at;
    let sum = native(p) + native(p+vec2<u32>(1u,0u))
        + native(p+vec2<u32>(0u,1u)) + native(p+vec2<u32>(1u,1u));
    let mean = (sum + vec4<u32>(2u)) / 4u;
    return blend_store_srgb(vec4<u32>(blend_store_colour(mean.r,mean.a),
        blend_store_colour(mean.g,mean.a), blend_store_colour(mean.b,mean.a), mean.a));
}
