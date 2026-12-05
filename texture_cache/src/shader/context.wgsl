// A 3D rendering context (D71 phase 3), and so a composition run (D93), in
// two stages (D80):
//
// - S (`vs_sample`, `fs_sample`): each plane's one canonical sample per
//   device pixel (D83), at the pixel's centre through the plane's original
//   map, clamped to its picture outside it (D96), stored in 2^24 units
//   (D67's operand precision, `blend_fixed`) in a sample atlas. One plane
//   texture bound per draw: no binding limit caps a scene.
// - C (`fs_compose_exact`, `fs_compose_fixed`): per device pixel, the
//   value of every element over the destination, quantised ONCE (D77, D78,
//   D93), decided by an integer enclosure of the exact value (D82, finish
//   pass GPUK), reading only the atlas and the CPU's plan
//   (`context/gpu_plan.rs`):
//   - a pixel the plan marks as cut is folded region by region, each
//     region's area enclosed by the CPU from the exact geometry (exact conic
//     corners, D79);
//   - any other pixel is covered wholly or not at all by each element, in
//     one order, found by fixed-point tests at its centre that are exact for
//     such a pixel (the plan's module docs prove it).
//
// `context/gpu_plan.rs` builds what stage C reads; `gpu_tests.rs` holds the
// CPU replica of its arithmetic. Keep the three in step.

// ---------------------------------------------------------------- stage S

// A specialization only removes branches proven inactive by the captured
// primitive. Defaults retain the general shader for independent controls.
// Captured sample capabilities: nonlinear warp, projective ReadMap,
// legacy hardware-decoded input (native byte reads need no inverse sRGB).
// The typed auxiliary-read sections keep snapshot and dual-map work only
// for primitives that capture those reads.
override SAMPLE_FEATURES: u32 = 7u;
// Proven captured-plan capabilities: groups, depth lines, marker, cuts.
// The default/general reference retains every branch. No arithmetic or
// per-plane sampling operation changes in a selected variant.
override COMPOSE_FEATURES: u32 = 15u;

fn has_groups() -> bool {
// @context if compose_groups
    return (COMPOSE_FEATURES & 1u) != 0u && (compose.flags & 4u) != 0u;
// @context else
    return false;
// @context end
}
fn has_marker() -> bool {
// @context if compose_marker
    return (COMPOSE_FEATURES & 4u) != 0u && compose.marker != 0u;
// @context else
    return false;
// @context end
}

struct Plane {
    // Canonical ReadMap rows, with integer device anchors in u.w/v.w.
    u: vec4<f32>,
    v: vec4<f32>,
    w: vec4<f32>,
    // Integer source anchors xy and the uniform zero used by read_guard.
    bounds: vec4<f32>,
    // Opacity, identity, native encoded read, and kernel: 0 for Catmull-Rom, 1 for one
    // bilinear tap, 2 for the nearest texel (`FilterQuality::shader_mode`).
    extra: vec4<f32>,
    // For a tile (or a surface of part of a layer): where its texture lies
    // in the layer's texel grid. Zero size for a texture that is all of
    // `bounds`.
    window: vec4<f32>,
    // Original layer dimensions in texels; retained by CPU owner selection.
    per_unit: vec4<f32>,
    family: vec4<u32>,
    owned: vec4<f32>,
    warp: WarpUniform,
    reader: ReaderUniform,
    colour_read: array<vec4<f32>,4>,
    colour_grid: vec4<f32>,
    snapshot_area: vec4<f32>,
}

@group(0) @binding(0) var plane_texture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> plane: Plane;
@group(0) @binding(8) var snapshot_area_texture: texture_2d<f32>;
@group(0) @binding(9) var snapshot_area_class: texture_2d<f32>;

struct SampleOut {
    @builtin(position) position: vec4<f32>,
    // From an atlas pixel to its device pixel (whole pixels).
    @location(0) @interpolate(flat) shift: vec2<f32>,
}

// One corner of an element's atlas rectangle: `place.xy` the corner in
// atlas pixels, `place.zw` the shift to device pixels, `size` the atlas's.
@vertex
fn vs_sample(@location(0) place: vec4<f32>, @location(1) size: vec2<f32>) -> SampleOut {
    var out: SampleOut;
    out.position = vec4<f32>(place.x / size.x * 2.0 - 1.0, 1.0 - place.y / size.y * 2.0, 0.0, 1.0);
    out.shift = place.zw;
    return out;
}

// The layer's size in texels: the whole layer's, which this texture may be
// a tile of.
fn layer_dims() -> vec2<f32> {
    if (plane.window.z > 0.0) {
        return plane.window.zw;
    }
    return vec2<f32>(textureDimensions(plane_texture));
}

// The stored byte of a colour channel read through the sRGB view (the
// hardware's decode, inside its byte's bucket: `blend.rs` proves it per
// adapter): `blend_encode`'s answer, the count of midpoints at or below the
// value, found from an estimate and corrected against the table (at most a
// step or two) instead of `blend_encode`'s eight-step search.
// @context if sample_decoded
fn stored_byte(read: f32) -> u32 {
    let v = blend_fixed(read);
    let l = clamp(read, 0.0, 1.0);
    var estimate = l * 12.92;
    if (l > 0.0031308) {
        estimate = 1.055 * pow(l, 1.0 / 2.4) - 0.055;
    }
    var b = u32(clamp(round(estimate * 255.0), 0.0, 255.0));
    loop {
        if (b == 0u || v >= blend_midpoint(b - 1u)) {
            break;
        }
        b = b - 1u;
    }
    loop {
        if (b >= 255u || v < blend_midpoint(b)) {
            break;
        }
        b = b + 1u;
    }
    return b;
}
// @context end

// One texel of the layer, by its integer coordinate in the layer's grid,
// read from this texture: clamped to its edge.
fn texel(at: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(plane_texture));
    let window = select(plane.window.xy, vec2<f32>(0.0), plane.family.w == 1u);
    let local = vec2<i32>(at) - vec2<i32>(window);
    // D67's storage boundary: the stored byte decoded exactly (the value
    // `blend_exact_decode` gives, by a shorter search).
    let read = textureLoad(plane_texture, clamp(local, vec2<i32>(0), dims - vec2<i32>(1)), 0);
// @context if sample_decoded
    if (plane.extra.z == 0.0) {
    return vec4<f32>(
        f32(blend_linear(stored_byte(read.r))) / 16777216.0,
        f32(blend_linear(stored_byte(read.g))) / 16777216.0,
        f32(blend_linear(stored_byte(read.b))) / 16777216.0,
        read.a,
    );
    }
// @context end
    // The owned UNORM view supplies native stored bytes. Same canonical
    // table decode and alpha operand as the legacy branch, without first
    // asking hardware to decode sRGB and then recovering the byte.
    let bytes = blend_bytes(read);
// @context if sample_cubic
    return vec4<f32>(vec3<f32>(vec3<u32>(sample_levels[bytes.r], sample_levels[bytes.g], sample_levels[bytes.b])) / 16777216.0, read.a);
// @context else
    return vec4<f32>(
        f32(blend_linear(bytes.r)) / 16777216.0,
        f32(blend_linear(bytes.g)) / 16777216.0,
        f32(blend_linear(bytes.b)) / 16777216.0,
        read.a,
    );
// @context end
}

// A bilinear read at `at`, in the layer's texels (centres at half
// integers), its weights in `f32` (never the sampler's: see `composite.wgsl`).
fn tap(at: vec2<f32>) -> vec4<f32> {
    let p = at - vec2<f32>(0.5);
    let i = floor(p);
    let f = p - i;
    // At a texel centre the other taps weigh exactly 0: the same value from
    // one read (a texture placed on whole pixels, the common case).
    if (f.x == 0.0 && f.y == 0.0) {
        return texel(i);
    }
    let top = mix(texel(i), texel(i + vec2<f32>(1.0, 0.0)), f.x);
    let bottom = mix(texel(i + vec2<f32>(0.0, 1.0)), texel(i + vec2<f32>(1.0, 1.0)), f.x);
    return mix(top, bottom, f.y);
}

// `composite.wgsl`'s `reconstruct_at`, for this plane's texture: Nearest
// (the texel holding the point), one bilinear tap, or Catmull-Rom, every
// texel addressed in the layer's grid. `at` is already clamped to the grid
// (plane-edge extension), so the nearest branch never reads outside.
fn reconstruct_at(at: vec2<f32>) -> vec4<f32> {
    let dims = select(layer_dims(),plane.colour_grid.xy,plane.family.w != 0u);
    let first = select(plane.per_unit.zw,vec2<f32>(0.0),plane.family.w != 0u);
    let end = first + dims;
// @context if sample_cubic
// @context else
    if (plane.extra.w > 1.5) {
        let t = min(floor(at), first + ceil(dims) - vec2<f32>(1.0));
        return texel(max(t, first));
    }
    if (plane.extra.w > 0.5) {
        return tap(clamp(at, first + vec2<f32>(0.5), max(first + vec2<f32>(0.5),end - vec2<f32>(0.5))));
    }
// @context end
    let coord = at - vec2<f32>(0.5);
    let base = floor(coord);
    let f = coord - base;
    let near_x = f.x < 0.01 || f.x > 0.99;
    let near_y = f.y < 0.01 || f.y > 0.99;
    let last = first + ceil(dims) - vec2<f32>(1.0);
    if (near_x && near_y) {
        return texel(clamp(round(coord), first, last));
    }
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let xs = array<f32, 4>(
        clamp(base.x - 1.0, first.x, last.x),
        clamp(base.x, first.x, last.x),
        clamp(base.x + 1.0, first.x, last.x),
        clamp(base.x + 2.0, first.x, last.x),
    );
    let ys = array<f32, 4>(
        clamp(base.y - 1.0, first.y, last.y),
        clamp(base.y, first.y, last.y),
        clamp(base.y + 1.0, first.y, last.y),
        clamp(base.y + 2.0, first.y, last.y),
    );
    var wx = array<f32, 4>(w0.x, w1.x, w2.x, w3.x);
    if (near_x) {
        let pair = w1.x + w2.x;
        wx = array<f32, 4>(0.0, w1.x / pair, w2.x / pair, 0.0);
    }
    var wy = array<f32, 4>(w0.y, w1.y, w2.y, w3.y);
    if (near_y) {
        let pair = w1.y + w2.y;
        wy = array<f32, 4>(0.0, w1.y / pair, w2.y / pair, 0.0);
    }
    var color = vec4<f32>(0.0);
    for (var j = select(0, 1, near_y); j < select(4, 3, near_y); j++) {
        if (wy[j] == 0.0) {
            continue;
        }
        for (var i = select(0, 1, near_x); i < select(4, 3, near_x); i++) {
            let weight = wx[i] * wy[j];
            if (weight == 0.0) {
                continue;
            }
            color = color + texel(vec2<f32>(xs[i], ys[j])) * weight;
        }
    }
    return color;
}

// The plane's sample at the device pixel centre `centre`: premultiplied,
// linear, held to a premultiplied colour, opacity applied once;
// transparent behind the eye (D96, case 3).
fn read_guard(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(plane.bounds.z));
}

fn read_row(h: vec3<f32>, x: f32, y: f32) -> f32 {
    return read_guard(read_guard(read_guard(h.x * x) + read_guard(h.y * y)) + h.z);
}

// ReadMap::eval, including its integer device anchor and exactly rounded
// division. Window ownership on the CPU evaluates this same object.
fn read_point(centre: vec2<f32>) -> vec3<f32> {
    let pixel = vec2<i32>(floor(centre)) - vec2<i32>(i32(plane.u.w), i32(plane.v.w));
    let x = f32(pixel.x) + 0.5;
    let y = f32(pixel.y) + 0.5;
    var u = read_row(plane.u.xyz, x, y);
    var v = read_row(plane.v.xyz, x, y);
// @context if sample_projective
    if ((SAMPLE_FEATURES & 2u) != 0u && !(plane.w.x == 0.0 && plane.w.y == 0.0 && plane.w.z == 1.0)) {
        let w = read_row(plane.w.xyz, x, y);
        if (!(w > 0.0)) { return vec3<f32>(0.0); }
        u = divide(u, w);
        v = divide(v, w);
    }
// @context end
    return vec3<f32>(read_guard(plane.bounds.x + u), read_guard(plane.bounds.y + v), 1.0);
}

// @context if sample_auxiliary
var<private> snapshot_coverage: f32;

fn snapshot_mapping() -> FootprintMap {
    var mapping: FootprintMap;
    mapping.domain = vec4<f32>(plane.per_unit.zw,plane.per_unit.xy);
    mapping.warp = plane.warp;
    mapping.colour_read = plane.colour_read;
    mapping.colour_grid = plane.colour_grid;
    mapping.flags = vec4<u32>(select(0u,1u,plane.warp.phases.x>0.0 || plane.warp.phases.y>0.0), select(0u,1u,plane.family.w!=0u),u32(plane.extra.w),0u);
    return mapping;
}

fn snapshot_minified(pixel: vec2<i32>) -> i32 {
    if (plane.snapshot_area.w > 0.5) {
        let local = pixel-vec2<i32>(plane.snapshot_area.xy);
        let dims = vec2<i32>(textureDimensions(snapshot_area_class));
        if (any(local<vec2<i32>(0)) || any(local>=dims)) { snapshot_coverage=0.0; return 1; }
        let decision = textureLoad(snapshot_area_class,local,0);
        snapshot_coverage=decision.y;
        return i32(decision.x);
    }
    let poly = fp_footprint(array<vec4<f32>,4>(plane.u,plane.v,plane.w,plane.bounds),snapshot_mapping(),pixel);
    snapshot_coverage = poly.visible_fraction;
    if (poly.domain == 2u) { return 1; }
    if (poly.domain != 0u) { return -1; }
    if (!(poly.sum > 0.0) || !fp_finite(poly.sum) || !fp_finite(poly.det2)) { return -1; }
    let at_one = fp_guard(fp_guard(1.0-poly.sum)+poly.det2);
    return select(0,1,poly.sum>2.0 || at_one<0.0);
}

fn snapshot_area_sample(centre: vec2<f32>) -> vec4<f32> {
    let pixel = vec2<i32>(floor(centre));
    let local = pixel-vec2<i32>(plane.snapshot_area.xy);
    let dims = vec2<i32>(textureDimensions(snapshot_area_texture));
    if (any(local < vec2<i32>(0)) || any(local >= dims)) { return vec4<f32>(0.0); }
    let native = textureLoad(snapshot_area_texture,local,0);
    let bytes = blend_bytes(native);
    return vec4<f32>(
        f32(blend_linear(bytes.r))/16777216.0,
        f32(blend_linear(bytes.g))/16777216.0,
        f32(blend_linear(bytes.b))/16777216.0,
        native.a,
    );
}
// @context end

var<private> sample_mask: f32;

fn finish_plane_sample(colour: vec4<f32>, mask: f32) -> vec4<f32> {
    let a = clamp(colour.a, 0.0, 1.0);
    let held = vec4<f32>(clamp(colour.rgb, vec3<f32>(0.0), vec3<f32>(a)), a);
    let applied_mask = select(mask, 1.0, plane.family.z != 0u);
    return held * clamp(plane.extra.x, 0.0, 1.0) * applied_mask;
}

fn plane_sample(centre: vec2<f32>) -> vec4<f32> {
    sample_mask = 1.0;
// @context if sample_auxiliary
    snapshot_coverage = 1.0;
    var area_kind = 0;
    if (plane.snapshot_area.z != 0.0) {
        area_kind = snapshot_minified(vec2<i32>(floor(centre)));
    }
// @context end
    let point = read_point(centre);
    if (point.z == 0.0) {
// @context if sample_auxiliary
        // A clipped square may have its centre behind the eye while
        // retaining positive visible lattice area. Select the secondary
        // raster before the point-only validity rejection.
        if (area_kind > 0 && plane.snapshot_area.z > 0.0) {
            return finish_plane_sample(snapshot_area_sample(centre),1.0);
        }
// @context end
        return vec4<f32>(0.0);
    }
    let dims = layer_dims();
    // Plane-edge extension (D96, case 2): clamped to the shading box.
    var at = clamp(point.xy, plane.per_unit.zw, plane.per_unit.zw + dims);
    var mask = 1.0;
// @context if sample_warp
    if ((SAMPLE_FEATURES & 1u) != 0u && (plane.warp.phases.x > 0.0 || plane.warp.phases.y > 0.0)) {
        sample_mask = 0.0;
        let uv = (at - plane.per_unit.zw) / dims;
        var source = sample_warp(plane.warp, uv);
        if (source.z <= 0.0) {
// @context if sample_auxiliary
            if (area_kind <= 0 || plane.snapshot_area.z <= 0.0) { return vec4<f32>(0.0); }
            source = sample_warp_unbounded(plane.warp,uv);
            if (source.z <= 0.0) { return vec4<f32>(0.0); }
            // Only the physical centre owner is clamped. The shared area
            // polygon retains its true source exterior as transparent.
            source = vec3<f32>(clamp(source.xy,vec2<f32>(0.0),vec2<f32>(1.0)),source.z);
// @context else
            return vec4<f32>(0.0);
// @context end
        }
        at = source.xy * dims + plane.per_unit.zw;
        // Half-open source ownership, with only the original outer edge
        // included. Nonowners must not overwrite the owning candidate.
        if (plane.family.w != 2u) {
        let last = plane.per_unit.zw + dims;
        let first = max(plane.owned.xy, plane.per_unit.zw);
        let within_x = at.x >= first.x && (at.x < plane.owned.z || (at.x == last.x && plane.owned.z >= last.x));
        let within_y = at.y >= first.y && (at.y < plane.owned.w || (at.y == last.y && plane.owned.w >= last.y));
        if (!(within_x && within_y)) { discard; }
        }
        mask = source.z;
        if (plane.reader.rows.z > 0.0) {
            mask = min(mask, warp_reader_mask(plane.warp, plane.reader, uv, source.xy));
        }
    }
// @context end
    sample_mask = mask;
// @context if sample_auxiliary
    if (plane.family.w != 0u) {
        // Same ReadMap row/division operation on a continuous canonical
        // source coordinate. Do not floor or recenter the warped point.
        let x = at.x - plane.colour_read[0].w;
        let y = at.y - plane.colour_read[1].w;
        var u = read_row(plane.colour_read[0].xyz,x,y);
        var v = read_row(plane.colour_read[1].xyz,x,y);
        let h = plane.colour_read[2].xyz;
// @context if sample_projective
        if ((SAMPLE_FEATURES & 2u) != 0u && !(h.x == 0.0 && h.y == 0.0 && h.z == 1.0)) {
            let w = read_row(h,x,y);
            if (!(w > 0.0)) { return vec4<f32>(0.0); }
            u = divide(u,w);
            v = divide(v,w);
        }
// @context end
        at = clamp(vec2<f32>(read_guard(plane.colour_read[3].x+u),read_guard(plane.colour_read[3].y+v)),
            vec2<f32>(0.0),plane.colour_grid.xy);
        if (plane.family.w == 2u) {
            // Multipart F ownership is in the common F lattice, AFTER the
            // canonical P/warp map. Storage origins never enter this map
            // or the reconstruction phase; texel subtracts integer taps.
            let last = plane.colour_grid.xy;
            let first = max(plane.owned.xy, vec2<f32>(0.0));
            let within_x = at.x >= first.x && (at.x < plane.owned.z || (at.x == last.x && plane.owned.z >= last.x));
            let within_y = at.y >= first.y && (at.y < plane.owned.w || (at.y == last.y && plane.owned.w >= last.y));
            if (!(within_x && within_y)) { discard; }
        }
    }
// @context end
    var colour = reconstruct_at(at);
// @context if sample_auxiliary
    if (plane.snapshot_area.z != 0.0) {
        if (area_kind < 0) { return vec4<f32>(0.0); }
        if (area_kind > 0 && plane.snapshot_area.z > 0.0) { colour = snapshot_area_sample(centre); }
        else { colour = colour*snapshot_coverage; }
    }
// @context end
    return finish_plane_sample(colour,mask);
}

// @context if sample_cubic
@group(1) @binding(3) var<storage, read> sample_levels: array<u32>;
// @context end
@group(1) @binding(1) var<uniform> blend_tables: BlendTables;

// The sample in 2^24 units, each channel rounded to nearest (`blend_fixed`,
// monotone, so colour stays at most alpha): the exact operand stage C
// folds.
struct SampleStore {
    @location(0) colour: vec4<u32>,
// @context if sample_warp
    @location(1) mask: u32,
// @context end
}

@fragment
fn fs_sample(in: SampleOut) -> SampleStore {
    let device = floor(in.position.xy) + in.shift;
    let centre = device + vec2<f32>(0.5);
// @context if sample_identity
    // The CPU proved every sampled centre lies on a native texel centre
    // inside the original grid. All reconstruction filters take this tap.
    let at = vec2<i32>(floor(read_point(centre).xy)) - vec2<i32>(plane.window.xy);
    let read = textureLoad(plane_texture, clamp(at, vec2<i32>(0), vec2<i32>(textureDimensions(plane_texture)) - 1), 0);
    let bytes = blend_bytes(read);
    let linear = vec3<u32>(blend_linear(bytes.r), blend_linear(bytes.g), blend_linear(bytes.b));
    let s = vec4<f32>(min(vec3<f32>(linear) / 16777216.0, vec3<f32>(read.a)), read.a);
    sample_mask = 1.0;
// @context else
    let s = plane_sample(centre);
// @context end
    var out = vec4<u32>(blend_fixed(s.r), blend_fixed(s.g), blend_fixed(s.b), blend_fixed(s.a));
// @context if sample_identity
    {
// @context else
    if (plane.extra.y > 0.5) {
        // D72: an identity plane (`runs::identity_element`: one texel per
        // device pixel on whole pixels, full opacity) also carries the
        // texel's own stored colour bytes and a flag, in the bits above a
        // sample's 25 (`identity_bytes` unpacks them).
        let point = read_point(centre);
        let dims = vec2<i32>(textureDimensions(plane_texture));
        let at = vec2<i32>(floor(point.xy)) - vec2<i32>(plane.window.xy);
        let read = textureLoad(plane_texture, clamp(at, vec2<i32>(0), dims - vec2<i32>(1)), 0);
        var bytes = blend_bytes(read);
// @context if sample_decoded
        if (plane.extra.z == 0.0) {
            bytes = vec4<u32>(stored_byte(read.r), stored_byte(read.g), stored_byte(read.b), bytes.a);
        }
// @context end
// @context end
        let payload = (1u << 24u) | (bytes.r << 16u) | (bytes.g << 8u) | bytes.b;
        out = out | vec4<u32>(
            (payload & 0x7fu) << 25u,
            ((payload >> 7u) & 0x7fu) << 25u,
            ((payload >> 14u) & 0x7fu) << 25u,
            ((payload >> 21u) & 0xfu) << 25u,
        );
    }
    return SampleStore(out,
// @context if sample_warp
        bitcast<u32>(sample_mask),
// @context end
    );
}

// ---------------------------------------------------------------- stage C

struct Compose {
    // The plan's first device pixel, in the target's pixels.
    origin: vec2<i32>,
    // The plan's size in pixels.
    size: vec2<u32>,
    tiles_x: u32,
    // log2(width) and log2(layer height) of the linear plan layout.
    data_shifts: u32,
    // Where each section of `plan_data` starts (texels).
    tiles_at: u32,
    entries_at: u32,
    lines_at: u32,
    orders_at: u32,
    records_at: u32,
    regions_at: u32,
    members_at: u32,
    elements_at: u32,
    // Bit 0: undecided pixels stored as the testing marker
    // (`testing::mark_undecided_context_pixels`).
    // Bit 4: Stage S wrote a spatial warp mask.
    // Bit 3: the final run is one independently folded authored scope.
    flags: u32,
    // Zero for a final run; otherwise partition-only marker index + 1.
    marker: u32,
}

@group(0) @binding(3) var samples: texture_2d<u32>;
@group(0) @binding(4) var plan_data: texture_2d_array<u32>;
// Canonical f32 role masks, stored losslessly as raw bits by Stage S. They
// are independent coverage operands, never colour or alpha.
@group(0) @binding(7) var masks_or_levels: texture_2d<u32>;
@group(0) @binding(5) var<uniform> compose: Compose;
// Undecided count, then (plan pixel index, original destination bytes).
// The CPU reads these and only their samples before this frame continues.
@group(0) @binding(6) var<storage, read_write> report: array<atomic<u32>>;

@group(1) @binding(2) var destination: texture_2d<f32>;
// @context if compose_scope_history
@group(2) @binding(0) var scope_outside: texture_2d<f32>;
var<private> opening_outside: vec4<u32>;
// @context end

const TILE: i32 = 16;
// 1 in the fold's units, 2^-31.
const ONE31: u32 = 2147483648u;

fn datum(index: u32) -> vec4<u32> {
    let x_bits = compose.data_shifts & 255u;
    let y_bits = compose.data_shifts >> 8u;
    let row = index >> x_bits;
    let xy = vec2<u32>(index & ((1u << x_bits) - 1u), row & ((1u << y_bits) - 1u));
    return textureLoad(plan_data, vec2<i32>(xy), i32(row >> y_bits), 0);
}

// The sample of element `element` at plan pixel `rel` (2^24 units).
fn sample_of(element: u32, rel: vec2<i32>) -> vec4<u32> {
    let place = bitcast<vec4<i32>>(datum(compose.elements_at + 2u * element));
    return textureLoad(samples, place.xy + rel - place.zw, 0) & vec4<u32>(0x1ffffffu);
}

fn group_mask_of(element: u32, rel: vec2<i32>) -> u32 {
    if ((compose.flags & 16u) == 0u) { return bitcast<u32>(1.0); }
    let place = bitcast<vec4<i32>>(datum(compose.elements_at + 2u * element));
    return textureLoad(masks_or_levels, place.xy + rel - place.zw, 0).x;
}

// D72: the stored bytes of an identity element's texel at plan pixel `rel`
// (`fs_sample`), alpha recovered from its sample (`A/255` to nearest in
// 2^24 units, exactly); `w = 256` when the element is not an identity.
fn identity_bytes(element: u32, rel: vec2<i32>) -> vec4<u32> {
    let place = bitcast<vec4<i32>>(datum(compose.elements_at + 2u * element));
    let raw = textureLoad(samples, place.xy + rel - place.zw, 0);
    let payload = (raw.x >> 25u) | ((raw.y >> 25u) << 7u) | ((raw.z >> 25u) << 14u)
        | ((raw.w >> 25u) << 21u);
    if ((payload & (1u << 24u)) == 0u) {
        return vec4<u32>(0u, 0u, 0u, 256u);
    }
    let a = ((raw.w & 0x1ffffffu) * 255u + 8388608u) >> 24u;
    return vec4<u32>((payload >> 16u) & 0xffu, (payload >> 8u) & 0xffu, payload & 0xffu, a);
}

// ------------------------------------------------ integer enclosure (D82)
//
// Values in [0, 1] are held in 2^-31 units (`u32`), each as a pair
// (floor, ceiling) of the exact value: every product is formed exactly in
// 64 bits and rounded down on the lower end, up on the upper. No float
// touches a value, so no compiler, driver or flush to zero can move it, and
// an exact fold (no rounding happened) gives one point.

// `a·b` exactly, as (high, low) words.
fn mul64(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(hi, lo);
}

// `p / 2^s` (`0 < s < 32`, quotient below 2^32): (floor, ceiling).
fn shr(p: vec2<u32>, s: u32) -> vec2<u32> {
    let f = (p.y >> s) | (p.x << (32u - s));
    let rest = p.y & ((1u << s) - 1u);
    return vec2<u32>(f, f + select(0u, 1u, rest != 0u));
}

// `x · k / 2^24` for `k ≤ 2^24`: (floor, ceiling).
fn scale24(x: u32, k: u32) -> vec2<u32> {
    return shr(mul64(x, k), 24u);
}

// `p / 2^32`: (floor, ceiling).
fn shr32(p: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(p.x, p.x + select(0u, 1u, p.y != 0u));
}

// The alpha term of a sample: `255 · s · keep` in alpha units (2^-23 of
// `255·V`), from `keep` (2^-31) and `s` (2^24 units): `keep · 255s / 2^32`.
fn alpha_term(keep: u32, s: u32) -> vec2<u32> {
    return shr32(mul64(keep, 255u * min(s, 16777216u)));
}

// A pixel's value as it is enclosed: each colour channel's lower and upper
// end in 2^-31 units; alpha as `255·V` in 2^-23 units (below 2^31), so that
// the destination's alpha `D/255` enters exactly (`D · keep / 2^8`) and
// alpha's rounding thresholds are half-integers.
struct Value {
    lo: vec4<u32>,
    hi: vec4<u32>,
}

// The fold's running state, front to back: the value so far and the
// transmittance left (`keep`), each enclosed.
struct Fold {
    lo: vec4<u32>,
    hi: vec4<u32>,
    keep_lo: u32,
    keep_hi: u32,
}

fn fold_start() -> Fold {
    return Fold(vec4<u32>(0u), vec4<u32>(0u), ONE31, ONE31);
}

// `s` (2^24 units) behind what is folded so far.
fn retention(element: u32, s: vec4<u32>) -> vec2<u32> {
// @context if compose_single
// @context else
    let op = datum(compose.elements_at + 2u * element + 1u);
    if (op.x == 1u) {
        // Replace retains 1-opacity, regardless of sample alpha.
        return vec2<u32>(16777216u - op.z, 16777216u - op.y);
    }
// @context end
    return vec2<u32>(16777216u - min(s.a, 16777216u));
}

fn fold_add(f: Fold, s: vec4<u32>, element: u32, rel: vec2<i32>) -> Fold {
    var out = f;
    var lo = f.keep_lo;
    var hi = f.keep_hi;
// @context if compose_single
// @context else
    let op = datum(compose.elements_at + 2u * element + 1u);
    if (op.x == 1u) {
        lo = scale24(lo, op.y).x;
        hi = scale24(hi, op.z).y;
    }
// @context end
    for (var c = 0; c < 3; c++) {
        out.lo[c] = out.lo[c] + scale24(lo, s[c]).x;
        out.hi[c] = out.hi[c] + scale24(hi, s[c]).y;
    }
    out.lo.a = out.lo.a + alpha_term(lo, s.a).x;
    out.hi.a = out.hi.a + alpha_term(hi, s.a).y;
// @context if compose_single
// @context else
    if (op.w != 0u) {
        // Glass C=P+(1-Pa)F. Keep both canonical samples exact; there
        // is no intermediate C store or rounded 2^-24 C operand.
        let backdrop = sample_of(op.w - 1u, rel);
        let p_keep = 16777216u - min(s.a,16777216u);
        let f_lo = scale24(lo,p_keep).x;
        let f_hi = scale24(hi,p_keep).y;
        for (var c = 0; c < 3; c++) {
            out.lo[c] = out.lo[c] + scale24(f_lo,backdrop[c]).x;
            out.hi[c] = out.hi[c] + scale24(f_hi,backdrop[c]).y;
        }
        out.lo.a = out.lo.a + alpha_term(f_lo,backdrop.a).x;
        out.hi.a = out.hi.a + alpha_term(f_hi,backdrop.a).y;
    }
// @context end
    let k = retention(element, s);
    out.keep_lo = scale24(f.keep_lo, k.x).x;
    out.keep_hi = scale24(f.keep_hi, k.y).y;
    return out;
}

// The destination behind everything folded: colour `linear` (2^24 units),
// alpha `alpha / 255`.
fn fold_end(f: Fold, linear: vec3<u32>, alpha: u32) -> Value {
    var v = Value(f.lo, f.hi);
    for (var c = 0; c < 3; c++) {
        v.lo[c] = v.lo[c] + scale24(f.keep_lo, linear[c]).x;
        v.hi[c] = v.hi[c] + scale24(f.keep_hi, linear[c]).y;
    }
    v.lo.a = v.lo.a + shr(mul64(f.keep_lo, alpha), 8u).x;
    v.hi.a = v.hi.a + shr(mul64(f.keep_hi, alpha), 8u).y;
    return v;
}

// @context if compose_groups
// Composite the unquantized scope over the actual destination. Value alpha
// is in 255*2^23 units, so remaining numerator n converts to keep31 as
// n*256/255 = n+n/255. Subtract the opposite bound and round outwards.
fn scope_over_destination(scope: Value, stored: vec4<u32>) -> Value {
    let full_alpha = 255u << 23u;
    let lower = full_alpha - min(scope.hi.a, full_alpha);
    let upper = full_alpha - min(scope.lo.a, full_alpha);
    let folded = Fold(scope.lo,scope.hi,lower + lower/255u,upper + (upper+254u)/255u);
    let linear = vec3<u32>(blend_linear(stored.r), blend_linear(stored.g), blend_linear(stored.b));
    return fold_end(folded,linear,stored.a);
}
// @context end

// @context if compose_scope_history
fn add_opening_underlay(f: Fold, lower: u32, upper: u32) -> Fold {
    let result = fold_end(Fold(f.lo,f.hi,lower,upper),opening_outside.rgb,opening_outside.a);
    return Fold(result.lo,result.hi,f.keep_lo,f.keep_hi);
}

// @context end
// The stored alpha byte of `v` (`255·V` in 2^-23 units): `⌊255·V + ½⌋`, at
// most 255.
fn alpha_byte(v: u32) -> u32 {
    let up = select(0u, 1u, (v & 0x7fffffu) >= 0x400000u);
    return min((v >> 23u) + up, 255u);
}

// The nearest encoded byte of `v` (2^-31 units): the count of midpoints
// (2^24 units) at or below it, which is the count at or below `⌊v / 2^7⌋`.
fn colour_byte(v: u32) -> u32 {
    return blend_encode(v >> 7u);
}

// The stored bytes of every value in `v`, when they agree (D99 order:
// alpha first, then each colour the nearest valid at it, D85); `w = 256`
// when they do not (undecided).
fn decide(v: Value) -> vec4<u32> {
    let a = alpha_byte(v.lo.a);
    if (alpha_byte(v.hi.a) != a) {
        return vec4<u32>(0u, 0u, 0u, 256u);
    }
    var out = vec4<u32>(0u, 0u, 0u, a);
    for (var c = 0; c < 3; c++) {
        let lo = blend_store_colour(colour_byte(v.lo[c]), a);
        if (blend_store_colour(colour_byte(v.hi[c]), a) != lo) {
            return vec4<u32>(0u, 0u, 0u, 256u);
        }
        out[c] = lo;
    }
    return out;
}

// ------------------------------------------------ the pixel

// A fixed-point line of the plan at the centre of tile pixel `d`: its sign
// (see `gpu_plan::fixed`).
fn line_holds(index: u32, d: vec2<i32>) -> bool {
    let l = bitcast<vec4<i32>>(datum(compose.lines_at + index));
    return l.x * (2 * d.x + 1) + l.y * (2 * d.y + 1) + l.z >= 0;
}

// Whether entry `e` (element, first line, line count) covers the pixel.
fn covers(e: vec4<u32>, d: vec2<i32>) -> bool {
    for (var i = 0u; i < e.z; i++) {
        if (!line_holds(e.y + i, d)) {
            return false;
        }
    }
    return true;
}

fn order_word(at: u32) -> u32 {
    return datum(compose.orders_at + at / 4u)[at % 4u];
}

// A mixed tile selects one shared rank vector at each whole pixel.
fn in_front(l: u32, m: u32, orders: u32, n: u32, d: vec2<i32>) -> bool {
    let pixel = u32(d.y * 16 + d.x);
    let order = (order_word(orders + pixel / 4u) >> (8u * (pixel % 4u))) & 255u;
    let base = orders + 64u + order * n;
    return order_word(base + l) < order_word(base + m);
}

// Grouped paths retain no bounded per-pixel list. Both tile entries and
// exact cut-region members are accessed by their original semantic order.
struct RoleList {
    start: u32,
    count: u32,
    orders: u32,
    kind: u32, // 0 tile entries; 1 exact region members
    has_depth: bool,
    d: vec2<i32>,
}
fn role_element(list: RoleList, i: u32) -> u32 {
    if (list.kind == 0u) { return datum(compose.entries_at + list.start + i).x; }
    let at = list.start + i;
    return datum(compose.members_at + at / 4u)[at % 4u];
}
fn role_covers(list: RoleList, i: u32) -> bool {
    return list.kind != 0u || covers(datum(compose.entries_at + list.start + i), list.d);
}
fn role_front(list: RoleList, i: u32, j: u32) -> bool {
    // A flat tile or certified region is already in front-to-back order.
    // The planner stores no rank vectors for either; its offset can point to
    // the next tile's depth entries or to unrelated packed sections.
    if (!list.has_depth) { return i < j; }
    return in_front(i, j, list.orders, list.count, list.d);
}
fn role_active(list: RoleList, i: u32, marker: u32) -> bool {
    if (!role_covers(list, i)) { return false; }
    return marker == list.count || (i != marker && role_front(list, marker, i));
}
fn role_op(element: u32) -> vec4<u32> {
    return datum(compose.elements_at + 2u * element + 1u);
}
fn grouped_add(f: Fold, p: vec4<u32>, reader: vec4<u32>, has_reader: bool, op: vec4<u32>) -> Fold {
    var out = f;
    let lo = scale24(f.keep_lo, op.y).x;
    let hi = scale24(f.keep_hi, op.z).y;
    for (var c = 0; c < 3; c++) {
        out.lo[c] = out.lo[c] + scale24(lo, p[c]).x;
        out.hi[c] = out.hi[c] + scale24(hi, p[c]).y;
    }
    out.lo.a = out.lo.a + alpha_term(lo, p.a).x;
    out.hi.a = out.hi.a + alpha_term(hi, p.a).y;
    var keep = vec2<u32>(16777216u - scale24(op.z, p.a).y, 16777216u - scale24(op.y, p.a).x);
    if (has_reader) {
        // In BackdropPicture mode (2 Reader, 3 Picture), Reader selects the
        // backdrop term. G in FilteredGroup mode (4 Reader, 5 Picture) is
        // already the post-filter result, so Reader only selects Replace.
        // NamedFilteredGroup (6 Reader, 7 Picture) keeps ordinary Over: the
        // selected named source is external to the target prefix. The
        // NamedBackdropPicture pair (8 Reader, 9 Picture) also retains the
        // target by the composed P-over-F source alpha.
        if (op.x < 4u || op.x >= 8u) {
            let k = 16777216u - min(p.a, 16777216u);
            let fl = scale24(lo, k).x;
            let fh = scale24(hi, k).y;
            for (var c = 0; c < 3; c++) {
                out.lo[c] = out.lo[c] + scale24(fl, reader[c]).x;
                out.hi[c] = out.hi[c] + scale24(fh, reader[c]).y;
            }
            out.lo.a = out.lo.a + alpha_term(fl, reader.a).x;
            out.hi.a = out.hi.a + alpha_term(fh, reader.a).y;
            if (op.x < 4u) {
// @context if compose_scope_history
                let missing = 16777216u - min(reader.a,16777216u);
                out = add_opening_underlay(out,scale24(fl,missing).x,scale24(fh,missing).y);
// @context end
                keep = vec2<u32>(16777216u - op.z, 16777216u - op.y);
            } else {
                let p_keep = 16777216u - min(p.a, 16777216u);
                let f_lo = scale24(op.y, p_keep).x;
                let f_hi = scale24(op.z, p_keep).y;
                // Coverage and retention are in 2^24 units. alpha_term
                // instead scales Fold alpha to 255*V in 2^23 units.
                let coverage_lo = min(16777216u,
                    scale24(op.y, p.a).x + scale24(f_lo, reader.a).x);
                let coverage_hi = min(16777216u,
                    scale24(op.z, p.a).y + scale24(f_hi, reader.a).y);
                keep = vec2<u32>(16777216u - coverage_hi, 16777216u - coverage_lo);
            }
        } else if (op.x < 6u) {
// @context if compose_scope_history
            let missing = 16777216u - min(p.a,16777216u);
            out = add_opening_underlay(out,scale24(lo,missing).x,scale24(hi,missing).y);
// @context end
            keep = vec2<u32>(16777216u - op.z, 16777216u - op.y);
        }
    }
    out.keep_lo = scale24(f.keep_lo, keep.x).x;
    out.keep_hi = scale24(f.keep_hi, keep.y).y;
    return out;
}
fn grouped(list: RoleList, rel: vec2<i32>, linear: vec3<u32>, alpha: u32) -> Value {
    var marker = list.count;
    if (has_marker()) {
        for (var i = 0u; i < list.count; i++) {
            if (role_element(list, i) + 1u == compose.marker && role_covers(list, i)) { marker = i; }
        }
        if (marker == list.count) { return Value(vec4<u32>(0u), vec4<u32>(ONE31)); }
    }
    var f = fold_start();
    var previous = list.count;
    for (var step = 0u; step < list.count; step++) {
        var next = list.count;
        for (var i = 0u; i < list.count; i++) {
            if (!role_active(list, i, marker)) { continue; }
            if (previous != list.count && (i == previous || !role_front(list, previous, i))) { continue; }
            if (next == list.count || role_front(list, i, next)) { next = i; }
        }
        if (next == list.count) { break; }
        previous = next;
        let element = role_element(list, next);
        let op = role_op(element);
        if (op.x < 2u) {
            f = fold_add(f, sample_of(element, rel), element, rel);
            continue;
        }
        var seen = false;
        var reader = vec4<u32>(0u);
        var picture = vec4<u32>(0u);
        var reader_mask = bitcast<u32>(1.0);
        var picture_mask = bitcast<u32>(1.0);
        var has_reader = false;
        var has_picture = false;
        for (var i = 0u; i < list.count; i++) {
            if (!role_active(list, i, marker)) { continue; }
            let other = role_element(list, i);
            let metadata = role_op(other);
            if (metadata.x < 2u || metadata.w != op.w) { continue; }
            if (i != next && role_front(list, i, next)) { seen = true; }
            let sample = sample_of(other, rel);
            // Each mode has one adjacent Reader/Picture pair: 2/3, 4/5,
            // 6/7, or 8/9. Roles may differ; their logical mode may not.
            if (any(metadata.yz != op.yz) || metadata.x / 2u != op.x / 2u) {
                return Value(vec4<u32>(0u), vec4<u32>(ONE31));
            }
            if ((metadata.x & 1u) == 0u) {
                let mask = group_mask_of(other, rel);
                if (has_reader && (any(reader != sample) || reader_mask != mask)) {
                    return Value(vec4<u32>(0u), vec4<u32>(ONE31));
                }
                reader = sample;
                reader_mask = mask;
                has_reader = true;
            } else {
                let mask = group_mask_of(other, rel);
                if (has_picture && (any(picture != sample) || picture_mask != mask)) {
                    return Value(vec4<u32>(0u), vec4<u32>(ONE31));
                }
                picture = sample;
                picture_mask = mask;
                has_picture = true;
            }
        }
        if (!seen) {
            // The exact CPU correction consumes the unchanged f32 bits.
            // Until the integer enclosure below grows arbitrary-dyadic mask
            // products, any non-unit mask is deliberately undecided rather
            // than quantised to fixed24 or folded as sample alpha.
            if ((has_reader && reader_mask != bitcast<u32>(1.0))
                || (has_picture && picture_mask != bitcast<u32>(1.0))) {
                return Value(vec4<u32>(0u), vec4<u32>(ONE31));
            }
            f = grouped_add(f, picture, reader, has_reader, op);
        }
    }
    return fold_end(f, linear, alpha);
}

// @context if compose_single
// One Over sample starts at unit transmittance. Thus its colour in
// 2^-31 units is s << 7, and its remaining transmittance is k << 7.
// In the alpha channel both products fit u32 before division by two.
// Round the two terms independently, as in fold_add followed by fold_end.
fn single_over(s: vec4<u32>, linear: vec3<u32>, alpha: u32) -> Value {
    let k = 16777216u - s.a;
    let a = 255u * s.a;
    let b = alpha * k;
    let lo_a = (a >> 1u) + (b >> 1u);
    let lo = vec4<u32>(s.rgb << vec3<u32>(7u), lo_a);
    var v = Value(lo, lo);
    v.hi.a += (a & 1u) + (b & 1u);
    for (var c = 0; c < 3; c++) {
        let d = scale24(k << 7u, linear[c]);
        v.lo[c] += d.x;
        v.hi[c] += d.y;
    }
    return v;
}
// @context end

// A pixel no boundary touches: each element covers it wholly or not at
// all, in one order.
fn whole(rel: vec2<i32>, d: vec2<i32>, tile: vec4<u32>, flags: u32, linear: vec3<u32>, alpha: u32) -> Value {
// @context if compose_single
    // The captured plan has exactly one actual source/element. Preserve
    // the same fold operations and coverage test, with zero or one visit.
    var f = fold_start();
    if (tile.y != 0u) {
        let e = datum(compose.entries_at + tile.x);
        if ((flags & 1u) != 0u || covers(e, d)) {
            f = fold_add(f, sample_of(e.x, rel), e.x, rel);
        }
    }
    return fold_end(f, linear, alpha);
// @context else
// @context if compose_groups
    if (has_groups()) {
        return grouped(RoleList(tile.x, tile.y, tile.z, 0u, (flags & 2u) != 0u, d), rel, linear, alpha);
    }
// @context end
    let start = tile.x;
    let count = tile.y;
    var f = fold_start();
    var behind_marker = !has_marker();
    if ((flags & 1u) != 0u) {
        // No line in the tile: every entry covers, in position order.
        for (var i = 0u; i < count; i++) {
            if (f.keep_hi == 0u) {
                break;
            }
            let element = datum(compose.entries_at + start + i).x;
            if (!behind_marker) {
                behind_marker = element + 1u == compose.marker;
                continue;
            }
            f = fold_add(f, sample_of(element, rel), element, rel);
        }
        if (!behind_marker) { return Value(vec4<u32>(0u), vec4<u32>(ONE31)); }
        return fold_end(f, linear, alpha);
    }
// @context if compose_depth
    if ((COMPOSE_FEATURES & 2u) == 0u || (flags & 2u) == 0u) {
// @context else
    {
// @context end
        // Position order throughout.
        for (var i = 0u; i < count; i++) {
            if (f.keep_hi == 0u) {
                break;
            }
            let e = datum(compose.entries_at + start + i);
            if (covers(e, d)) {
                if (!behind_marker) {
                    behind_marker = e.x + 1u == compose.marker;
                    continue;
                }
                f = fold_add(f, sample_of(e.x, rel), e.x, rel);
            }
        }
        if (!behind_marker) { return Value(vec4<u32>(0u), vec4<u32>(ONE31)); }
        return fold_end(f, linear, alpha);
    }
// @context if compose_depth
    // Depth lines: each covering entry behind every covering one in front
    // of it there (`keep` formed per entry, no list kept: no count of
    // entries is too many).
    var v = Value(vec4<u32>(0u), vec4<u32>(0u));
    var all = fold_start();
    var marker_position = count;
    if (has_marker()) {
        for (var i = 0u; i < count; i++) {
            let entry = datum(compose.entries_at + start + i);
            if (entry.x + 1u == compose.marker && covers(entry, d)) { marker_position = i; }
        }
        if (marker_position == count) { return Value(vec4<u32>(0u), vec4<u32>(ONE31)); }
    }
    for (var mi = 0u; mi < count; mi++) {
        let m = datum(compose.entries_at + start + mi);
        if (!covers(m, d)) {
            continue;
        }
        if (has_marker() && (mi == marker_position || !in_front(marker_position, mi, tile.z, count, d))) { continue; }
        let s = sample_of(m.x, rel);
        var front = fold_start();
        for (var li = 0u; li < count; li++) {
            if (li == mi) {
                continue;
            }
            let l = datum(compose.entries_at + start + li);
            if (!covers(l, d) || !in_front(li, mi, tile.z, count, d)) {
                continue;
            }
            if (has_marker() && (li == marker_position || !in_front(marker_position, li, tile.z, count, d))) { continue; }
            let k = retention(l.x, sample_of(l.x, rel));
            front.keep_lo = scale24(front.keep_lo, k.x).x;
            front.keep_hi = scale24(front.keep_hi, k.y).y;
        }
        let contribution = fold_add(front, s, m.x, rel);
        v.lo = v.lo + contribution.lo;
        v.hi = v.hi + contribution.hi;
        let k = retention(m.x, s);
        all.keep_lo = scale24(all.keep_lo, k.x).x;
        all.keep_hi = scale24(all.keep_hi, k.y).y;
    }
    all.lo = v.lo;
    all.hi = v.hi;
    return fold_end(all, linear, alpha);
// @context end
// @context end
}

// A cut pixel: its regions' folds weighted by their enclosed areas, plus
// the slack.
fn cut(rel: vec2<i32>, record: vec4<u32>, linear: vec3<u32>, alpha: u32) -> Value {
    var v = Value(vec4<u32>(0u), vec4<u32>(record.z));
    v.lo = vec4<u32>(0u);
    for (var r = 0u; r < record.y; r++) {
        let at = compose.regions_at + 2u * (record.x + r);
        let area = datum(at);
        let span = datum(at + 1u);
        // The area in 2^-31 units: its 2^-62 enclosure rounded outward.
        let area_lo = (area.x << 1u) | (area.y >> 31u);
        let area_hi = ((area.z << 1u) | (area.w >> 31u)) + select(0u, 1u, (area.w & 0x7fffffffu) != 0u);
        var f = fold_start();
// @context if compose_single
        if (span.y != 0u) {
            let k = span.x;
            let element = datum(compose.members_at + k / 4u)[k % 4u];
            f = fold_add(f, sample_of(element, rel), element, rel);
        }
// @context else
        var behind_marker = !has_marker();
        for (var i = 0u; i < span.y && !has_groups(); i++) {
            if (f.keep_hi == 0u) {
                break;
            }
            let k = span.x + i;
            let element = datum(compose.members_at + k / 4u)[k % 4u];
            if (!behind_marker) {
                behind_marker = element + 1u == compose.marker;
                continue;
            }
            f = fold_add(f, sample_of(element, rel), element, rel);
        }
        if (!behind_marker && !has_groups()) { return Value(vec4<u32>(0u), vec4<u32>(ONE31)); }
// @context end
        var region = fold_end(f, linear, alpha);
// @context if compose_groups
        if (has_groups()) {
            region = grouped(RoleList(span.x, span.y, 0u, 1u, false, vec2<i32>(0)), rel, linear, alpha);
        }
// @context end
        for (var c = 0; c < 4; c++) {
            v.lo[c] = v.lo[c] + shr(mul64(area_lo, region.lo[c]), 31u).x;
            v.hi[c] = v.hi[c] + shr(mul64(area_hi, region.hi[c]), 31u).y;
        }
    }
    return v;
}

// The pixel's value over the destination (stored bytes `stored`),
// enclosed; `w` of the result's `lo` is 1 when the plan could not cut it
// (reported; it is never decided).
fn compose_pixel(rel: vec2<i32>, stored: vec4<u32>) -> Value {
    let linear = vec3<u32>(blend_linear(stored.r), blend_linear(stored.g), blend_linear(stored.b));
    let tile_xy = rel / TILE;
    let d = rel - tile_xy * TILE;
    let at = compose.tiles_at + 4u * (u32(tile_xy.y) * compose.tiles_x + u32(tile_xy.x));
    let tile = datum(at);
    let flags = datum(at + 1u).x;
    let masks = array<vec4<u32>, 2>(datum(at + 2u), datum(at + 3u));
    let bit = u32(d.y * TILE + d.x);
    let word = bit / 32u;
    let mask = masks[word / 4u][word % 4u];
// @context if compose_cuts
    if ((COMPOSE_FEATURES & 8u) == 0u || ((mask >> (bit % 32u)) & 1u) == 0u) {
// @context else
    {
// @context end
        return whole(rel, d, tile, flags, linear, stored.a);
    }
// @context if compose_cuts
    var rank = countOneBits(mask & ((1u << (bit % 32u)) - 1u));
    for (var w = 0u; w < word; w++) {
        rank += countOneBits(masks[w / 4u][w % 4u]);
    }
    let record = datum(compose.records_at + tile.w + rank);
    if ((record.w & 1u) != 0u) {
        // No certified regions (logged on the CPU): undecided.
        var v = whole(rel, d, tile, flags, linear, stored.a);
        v.lo.a = 0u;
        v.hi.a = 0x7fffffffu;
        return v;
    }
    return cut(rel, record, linear, stored.a);
// @context end
}

// D72: the one element covering all of plan pixel `rel` with no other element
// present, or -1.
fn sole_element(rel: vec2<i32>) -> i32 {
    let tile_xy = rel / TILE;
    let d = rel - tile_xy * TILE;
    let at = compose.tiles_at + 4u * (u32(tile_xy.y) * compose.tiles_x + u32(tile_xy.x));
    let tile = datum(at);
    let flags = datum(at + 1u).x;
    var masks = array<vec4<u32>, 2>(datum(at + 2u), datum(at + 3u));
    let bit = u32(d.y * TILE + d.x);
    let word = bit / 32u;
    let mask = masks[word / 4u][word % 4u];
// @context if compose_cuts
    if ((COMPOSE_FEATURES & 8u) == 0u || ((mask >> (bit % 32u)) & 1u) == 0u) {
// @context else
    {
// @context end
// @context if compose_single
        if (tile.y != 0u) {
            let e = datum(compose.entries_at + tile.x);
            if ((flags & 1u) != 0u || covers(e, d)) {
                return i32(e.x);
            }
        }
        return -1;
// @context else
        var found = -1;
        for (var i = 0u; i < tile.y; i++) {
            let e = datum(compose.entries_at + tile.x + i);
            if ((flags & 1u) != 0u || covers(e, d)) {
                if (found >= 0) {
                    return -1;
                }
                found = i32(e.x);
            }
        }
        return found;
// @context end
    }
// @context if compose_cuts
    var rank = countOneBits(mask & ((1u << (bit % 32u)) - 1u));
    for (var w = 0u; w < word; w++) {
        rank += countOneBits(masks[w / 4u][w % 4u]);
    }
    let record = datum(compose.records_at + tile.w + rank);
    if ((record.w & 1u) != 0u || record.y != 1u) {
        return -1;
    }
    let region = compose.regions_at + 2u * record.x;
    let area = datum(region);
    let span = datum(region + 1u);
    let whole = area.x == 0x40000000u && area.y == 0u && area.z == 0x40000000u && area.w == 0u;
    if (!whole || span.y != 1u || record.z != 0u) {
        return -1;
    }
    return i32(datum(compose.members_at + span.x / 4u)[span.x % 4u]);
// @context end
}

@vertex
fn vs_compose(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole target; the scissor keeps the band.
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

// The plan pixel of a fragment, or none outside the plan.
fn plan_pixel(position: vec4<f32>) -> vec3<i32> {
    let rel = vec2<i32>(floor(position.xy)) - compose.origin;
    let inside = rel.x >= 0 && rel.y >= 0 && u32(rel.x) < compose.size.x && u32(rel.y) < compose.size.y;
    return vec3<i32>(rel, select(0, 1, inside));
}

// @context if compose_single
fn single_level(k: u32, row: u32) -> u32 {
    return textureLoad(masks_or_levels, vec2<i32>(i32(k & 255u), i32(row + (k >> 8u))), 0).x;
}

fn single_encode(value: u32) -> u32 {
    let base = single_level(min(value >> 12u, 4095u), 3u);
    return base + u32(value >= single_level(base, 1u));
}

fn single_store(bytes: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(vec3<f32>(f32(single_level(bytes.r, 0u)), f32(single_level(bytes.g, 0u)),
        f32(single_level(bytes.b, 0u))) / 16777216.0, f32(bytes.a) / 255.0);
}

fn single_decide(v: Value) -> vec4<u32> {
    let a = alpha_byte(v.lo.a);
    if alpha_byte(v.hi.a) != a { return vec4<u32>(0u, 0u, 0u, 256u); }
    let cap = single_level(a, 2u);
    var bytes = vec4<u32>(0u, 0u, 0u, a);
    for (var c = 0; c < 3; c++) {
        let lo = min(cap, single_encode(v.lo[c] >> 7u));
        if lo < cap && (v.hi[c] >> 7u) >= single_level(lo, 1u) {
            return vec4<u32>(0u, 0u, 0u, 256u);
        }
        bytes[c] = lo;
    }
    return bytes;
}

// The covered area in 2^-31 units, the identity-copy certificate, and
// the unsupported bit. A cut reads the same packed certificate as the
// general region walk. Whole tiles still use their original fixed lines.
fn single_coverage(rel: vec2<i32>) -> vec4<u32> {
    let tile_xy = rel / TILE;
    let d = rel - tile_xy * TILE;
    let at = compose.tiles_at + 4u * (u32(tile_xy.y) * compose.tiles_x + u32(tile_xy.x));
    let tile = datum(at);
// @context if compose_cuts
    let bit = u32(d.y * TILE + d.x);
    let word = bit / 32u;
    let mask = datum(at + 2u + word / 4u)[word % 4u];
    if ((mask >> (bit % 32u)) & 1u) != 0u {
        var rank = countOneBits(mask & ((1u << (bit % 32u)) - 1u));
        for (var w = 0u; w < word; w++) {
            rank += countOneBits(datum(at + 2u + w / 4u)[w % 4u]);
        }
        let record = datum(compose.records_at + tile.w + rank);
        if (record.y == 0u) { return vec4<u32>(0u, min(ONE31, record.z), 0u, record.w & 1u); }
        let span = datum(compose.regions_at + 2u * record.x + 1u);
        return vec4<u32>(span.zw, record.w >> 1u, record.w & 1u);
    }
// @context end
    if (tile.y == 0u) { return vec4<u32>(0u); }
    if (datum(at + 1u).x & 1u) != 0u || covers(datum(compose.entries_at+tile.x), d) {
        return vec4<u32>(ONE31, ONE31, 1u, 0u);
    }
    return vec4<u32>(0u);
}

// Monotone in each endpoint; increasing and decreasing channels take
// opposite area endpoints. The product is rounded outwards exactly.
fn single_mix(base:u32, endpoint:u32, area:vec2<u32>, upper:bool) -> u32 {
    let rising = endpoint >= base;
    let distance = select(base - endpoint, endpoint - base, rising);
    let high = rising == upper;
    let weight = select(area.x, area.y, high);
    let scaled = shr(mul64(distance, weight), 31u);
    let change = select(scaled.x, scaled.y, high);
    return select(base - change, base + change, rising);
}
// @context end

// The context over the target's stored bytes (a copy, `blend.rs`
// `Destination`), stored once, every byte decided.
@fragment
fn fs_compose_exact(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = plan_pixel(position);
    if (pixel.z == 0) {
        discard;
    }
    let target_pixel = vec2<i32>(floor(position.xy));
    let stored = blend_bytes(textureLoad(destination, target_pixel, 0));
// @context if compose_single
    let coverage = single_coverage(pixel.xy);
    var bytes: vec4<u32>;
    if (coverage.w != 0u) {
        bytes = vec4<u32>(0u, 0u, 0u, 256u);
    } else if coverage.x == ONE31 {
        if (coverage.z != 0u && all(stored == vec4<u32>(0u))) {
            let own = identity_bytes(0u, pixel.xy);
            if (own.w != 256u) {
                if (all(own == stored)) { discard; }
                return single_store(own);
            }
        }
        let s = sample_of(0u, pixel.xy);
        let keep = 16777216u - s.a;
        // For a whole pixel the exact colour in table units is
        // s[c] + linear[c]*keep/2^24. All midpoint thresholds are integers,
        // so taking the floor of the product loses no decision information.
        let alpha = (s.a * 255u + stored.a * keep + 8388608u) >> 24u;
        bytes.a = alpha;
        for (var c = 0; c < 3; c++) {
            let product = scale24(keep, single_level(stored[c], 0u));
            bytes[c] = min(single_encode(s[c] + product.x), single_level(alpha, 2u));
        }
// @context if compose_cuts
    } else if coverage.y != 0u {
        let linear = vec3<u32>(single_level(stored.r, 0u), single_level(stored.g, 0u), single_level(stored.b, 0u));
        let empty = vec4<u32>(linear << vec3<u32>(7u), stored.a << 23u);
        let covered = single_over(sample_of(0u, pixel.xy), linear, stored.a);
        var value: Value;
        for (var c = 0; c < 4; c++) {
            value.lo[c] = single_mix(empty[c], covered.lo[c], coverage.xy, false);
            value.hi[c] = single_mix(empty[c], covered.hi[c], coverage.xy, true);
        }
        bytes = single_decide(value);
// @context end
    } else {
        bytes = vec4<u32>(min(stored.rgb, vec3<u32>(single_level(stored.a, 2u))), stored.a);
    }
// @context else
    if (!has_marker() && !has_groups() && all(stored == vec4<u32>(0u))) {
        // D72: an identity element alone over the whole pixel, over nothing,
        // stores its texel's own bytes (`composite_entries.wgsl` `fs_exact`).
        let sole = sole_element(pixel.xy);
        if (sole >= 0) {
            let own = identity_bytes(u32(sole), pixel.xy);
            if (own.w != 256u) {
                if (all(own == stored)) {
                    discard;
                }
                return blend_store_srgb(own);
            }
        }
    }
// @context if compose_groups
    let scoped = (compose.flags & 8u) != 0u;
// @context if compose_scope_history
    let outside_bytes = blend_bytes(textureLoad(scope_outside,target_pixel,0));
    opening_outside = vec4<u32>(
        blend_linear(outside_bytes.r), blend_linear(outside_bytes.g),
        blend_linear(outside_bytes.b), outside_bytes.a,
    );
// @context end
    var v = compose_pixel(pixel.xy,select(stored,vec4<u32>(0u),scoped));
    if (scoped) {
        v = scope_over_destination(v,stored);
    }
// @context else
    let v = compose_pixel(pixel.xy,stored);
// @context end
    var bytes = decide(v);
// @context end
    if (bytes.w == 256u || (compose.flags & 2u) != 0u) {
        let index = atomicAdd(&report[0], 1u);
// @context if compose_scope_history
        let at = 4u + 3u*index;
        atomicStore(&report[at + 2u], outside_bytes.r | (outside_bytes.g << 8u) | (outside_bytes.b << 16u) | (outside_bytes.a << 24u));
        atomicStore(&report[at], u32(pixel.y) * compose.size.x + u32(pixel.x));
        atomicStore(&report[at + 1u], stored.r | (stored.g << 8u) | (stored.b << 16u) | (stored.a << 24u));
// @context else
        atomicStore(&report[4u + 2u * index], u32(pixel.y) * compose.size.x + u32(pixel.x));
        atomicStore(&report[5u + 2u * index], stored.r | (stored.g << 8u) | (stored.b << 16u) | (stored.a << 24u));
// @context end
        if ((compose.flags & 1u) != 0u) {
            return vec4<f32>(1.0, 0.0, 1.0, 1.0);
        }
        // No guessed store: the same-frame CPU tier writes the byte after
        // reading the original destination and the canonical samples.
        discard;
    }
    if (all(bytes == stored)) {
        discard;
    }
// @context if compose_single
    return single_store(bytes);
// @context else
    return blend_store_srgb(bytes);
// @context end
}

// `testing::fixed_function_blend` only (never a fallback, D70): the
// context's value over transparent, for the hardware's blend.
@fragment
fn fs_compose_fixed(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = plan_pixel(position);
    if (pixel.z == 0) {
        discard;
    }
// @context if compose_scope_history
    opening_outside = vec4<u32>(0u);
// @context end
    let v = compose_pixel(pixel.xy, vec4<u32>(0u));
    let mid = (vec4<f32>(v.lo) + vec4<f32>(v.hi)) * 0.5;
    return vec4<f32>(mid.rgb / 2147483648.0, mid.a / (255.0 * 8388608.0));
}
