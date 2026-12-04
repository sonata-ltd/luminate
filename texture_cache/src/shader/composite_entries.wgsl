// The composite's entry points, appended to `composite.wgsl` and
// `blend.wgsl` (D67).

// `testing::fixed_function_blend` only (diagnostics: the pre-D67 blend, the
// reference of fail-first runs and cost measurements). Never a fallback:
// a target the exact blend cannot take is refused (D70).
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return composite_source(in);
}

// Unbounded cut storage: every batch evaluates the same rectangle ramp,
// then max selects an existing f32. The auxiliary target is float32.
@fragment
fn fs_cut(in: VertexOutput) -> @location(0) vec4<f32> {
    let device = in.position.xy + params.sampling.zw;
    let projected = project(device);
    var coverage = 0.0;
    if (within_cut(projected.z, params.drawn.w)) {
        coverage = edge_coverage(projected.xy, device);
    }
    if (params.clip.w > 0.0) {
        coverage = max(coverage, textureLoad(cache_bytes, vec2<i32>(floor(in.position.xy)), 0).x);
    }
    return vec4<f32>(coverage, 0.0, 0.0, 0.0);
}

@group(2) @binding(1) var<uniform> blend_tables: BlendTables;
// The target's stored bytes under this composite: a copy made just before
// its pass.
@group(2) @binding(2) var destination: texture_2d<f32>;

// The composite over the target by the one exact blend; a fragment it
// leaves transparent is not stored (`over(0, d) == d`), so the tiles of a
// masked clip, drawn in one pass, never overwrite each other.
//
// D72: a genuine identity (`composite_identity`: a whole-texel copy at unit
// scale, full opacity and coverage) over a TRANSPARENT destination stores
// the texel's own bytes, unchanged: no arithmetic, so no premultiplied hold
// and no requantisation. Anything else blends, the source held to a
// premultiplied colour in the working space first (`blend_over`).
@fragment
fn fs_exact(in: VertexOutput) -> @location(0) vec4<f32> {
    let source = composite_source(in);
    let under = blend_bytes(textureLoad(destination, vec2<i32>(floor(in.position.xy)), 0));
    if (composite_identity && all(under == vec4<u32>(0u))) {
        let bytes = blend_stored_bytes(composite_texel);
        if (all(bytes == vec4<u32>(0u))) {
            discard;
        }
        return blend_store_srgb(bytes);
    }
    if (all(source == vec4<f32>(0.0))) {
        discard;
    }
    return blend_store_srgb(blend_over(source, under));
}
