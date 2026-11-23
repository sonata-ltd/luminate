// `hash.rs` on the GPU: four lanes, each the wrapping sum over every texel
// of `finalise(texel ^ index * INDEX[lane] ^ SEEDS[lane])`, summed per workgroup and then
// into the area's slot with atomic adds — order-free, so the same four
// numbers as the CPU. `compare` then sets the slot's changed flag and keeps
// the hash for the next draw.

struct Slot {
    previous: array<u32, 4>,
    current: array<atomic<u32>, 4>,
    // 1 when `current` differs from `previous`, or nothing was known before.
    changed: u32,
    // 1 once a hash has been kept.
    known: u32,
    pad0: u32,
    pad1: u32,
}

struct Params {
    size: vec2<u32>,
    gamma: u32,
    pad: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> slot: Slot;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> lanes: array<atomic<u32>, 4>;

// Linear light to sRGB, per channel.
fn encode(linear: vec3<f32>) -> vec3<f32> {
    let low = linear * 12.92;
    let high = 1.055 * pow(linear, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, linear <= vec3<f32>(0.0031308));
}

fn finalise(value: u32) -> u32 {
    var h = value;
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return h;
}

const SEEDS = array<u32, 4>(0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu);
const INDEX = array<u32, 4>(0x9e3779b1u, 0x7feb352du, 0x846ca68bu, 0xcc9e2d51u);

@compute @workgroup_size(16, 16)
fn hash(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if (local < 4u) {
        atomicStore(&lanes[local], 0u);
    }
    workgroupBarrier();
    if (id.x < params.size.x && id.y < params.size.y) {
        var texel = clamp(textureLoad(source, vec2<i32>(id.xy), 0), vec4<f32>(0.0), vec4<f32>(1.0));
        // An sRGB-typed texture loads decoded to linear light: encoded
        // again, the stored byte comes back exactly (the encode of the
        // decode of each of 256 levels rounds to itself), where rounding
        // the linear value to eight bits would merge the darkest levels.
        if (params.gamma == 1u) {
            texel = vec4<f32>(encode(texel.rgb), texel.a);
        }
        let bytes = vec4<u32>(round(texel * 255.0));
        let value = bytes.r | (bytes.g << 8u) | (bytes.b << 16u) | (bytes.a << 24u);
        let index = id.y * params.size.x + id.x;
        for (var lane = 0u; lane < 4u; lane++) {
            atomicAdd(&lanes[lane], finalise(value ^ (index * INDEX[lane]) ^ SEEDS[lane]));
        }
    }
    workgroupBarrier();
    if (local < 4u) {
        atomicAdd(&slot.current[local], atomicLoad(&lanes[local]));
    }
}

@compute @workgroup_size(1)
fn compare() {
    var same = slot.known == 1u;
    for (var lane = 0u; lane < 4u; lane++) {
        let now = atomicLoad(&slot.current[lane]);
        same = same && now == slot.previous[lane];
        slot.previous[lane] = now;
    }
    slot.changed = select(1u, 0u, same);
    slot.known = 1u;
}
