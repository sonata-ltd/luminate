// The same fixed-point source-over as blend.wgsl, tabulated for two 8-bit
// inputs by blend::Tables::raster_levels. The source is already quantised.
struct RasterLevels {
    source: array<u32, 256>,
    cap: array<u32, 256>,
    midpoint: array<u32, 256>,
    bucket: array<u32, 4096>,
    over: array<vec2<u32>, 65536>,
}
@group(0) @binding(0) var<storage, read> levels: RasterLevels;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> stored: array<u32>;
// Width, height and padded destination pitch in pixels.
@group(0) @binding(3) var<uniform> tile: vec4<u32>;
override BGRA: bool = false;

fn channel(src: u32, dst: u32, alpha: u32, cap: u32) -> u32 {
    let value = levels.source[src] + levels.over[alpha * 256u + dst].x;
    let low = levels.bucket[min(value >> 12u, 4095u)];
    return min(cap, low + u32(value >= levels.midpoint[low]));
}

fn unpack(packed: u32) -> vec4<u32> {
    return (vec4(packed) >> vec4<u32>(0, 8, 16, 24)) & vec4(255u);
}

@compute @workgroup_size(8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= tile.x { return; }
    let source_pixel = unpack(source[id.y * tile.x + id.x]);
    if all(source_pixel == vec4(0u)) { return; }
    let s = select(source_pixel, source_pixel.bgra, BGRA);
    let index = id.y * tile.z + id.x;
    let d = unpack(stored[index]);
    let a = levels.over[s.w * 256u + d.w].y;
    let cap = levels.cap[a];
    let r = channel(s.x, d.x, s.w, cap);
    let g = channel(s.y, d.y, s.w, cap);
    let b = channel(s.z, d.z, s.w, cap);
    stored[index] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
