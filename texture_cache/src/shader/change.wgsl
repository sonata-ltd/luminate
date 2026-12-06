// D12: whether two textures differ anywhere. Each invocation compares one
// texel's stored values bit for bit (the loads of an 8-bit texture are exact,
// and an sRGB-typed one decodes each byte to its own value) and sets the
// flag; the flag alone is read back.

@group(0) @binding(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> changed: atomic<u32>;

var<workgroup> wg_changed: atomic<u32>;

@compute @workgroup_size(16, 16)
fn compare(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if (local == 0u) {
        atomicStore(&wg_changed, 0u);
    }
    workgroupBarrier();
    let size = textureDimensions(a);
    if (id.x < size.x && id.y < size.y) {
        let at = vec2<i32>(id.xy);
        let x = bitcast<vec4<u32>>(textureLoad(a, at, 0));
        let y = bitcast<vec4<u32>>(textureLoad(b, at, 0));
        if (any(x != y)) {
            atomicStore(&wg_changed, 1u);
        }
    }
    workgroupBarrier();
    if (local == 0u && atomicLoad(&wg_changed) != 0u) {
        atomicOr(&changed, 1u);
    }
}
