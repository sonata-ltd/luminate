@group(0) @binding(0) var cache_texture: texture_2d<f32>;
@group(0) @binding(1) var cache_sampler: sampler;

// Offsets, which must match `composite.rs::Params` field for field — the
// naga test parses this file but cannot compare the two layouts, so a
// mismatch would only ever show as garbage on a GPU:
//   opacity 0, mode 4, mask_edges 8, warp_stretch 12, radius 16, size 32,
//   warp_squash 40, warp_target_width 44, mask_u 48, mask_v 64,
//   warp_radius 80, then twelve scalars from 96 to 144, project_u 144,
//   project_v 160, mask_j 176, project_w 192, mask_w 208, drawn 224,
//   clip 240, owned 256, window 272, sampling 288, clip_mask 304, cut 320,
//   read_u 448, read_v 464, read_w 480, read_at 496, radius_y 512,
//   warp_radius_y 528, owned_planes 544; 608 in all.
// Scalars packed around the vectors rather than vec4s (whose lanes would
// have to be unpacked) keep every vector naturally aligned without `@align`.
struct Params {
    opacity: f32,
    // Reconstruction kernel: 0 = Catmull-Rom, 1 = a single bilinear tap.
    // `FilterQuality::Snap` shares the single-tap value; its crispness comes
    // from the snapped geometry, not from here.
    mode: f32,
    // 1 when the mask cuts the shape's straight edges as well as its
    // corners — a pane of frosted glass, whose quad is not its source's — and
    // 0 when only the corners are.
    mask_edges: f32,
    // How far the genie's stretch has run. 0.0, with `warp_squash` at 0.0,
    // means no warp and takes the fast path below.
    warp_stretch: f32,
    // Corners of the composited rectangle in logical pixels, in iced's
    // order: top-left, top-right, bottom-right, bottom-left. All zero is a
    // rectangle and skips the mask below. Already clamped so no two on one
    // side overlap.
    radius: vec4<f32>,
    // The size of the shape being cut, in logical pixels: the space
    // `radius` is measured in.
    size: vec2<f32>,
    // How far the genie's squash has run: the travel along the axis.
    warp_squash: f32,
    // The width of the band the rows converge on, as a fraction of the
    // content's own width.
    warp_target_width: f32,
    // Where a fragment lies in that shape: `xyz` of each row map the
    // primitive's own uv to a point in logical pixels from the shape's
    // top-left, x then y. For a composite the shape is its content, in the
    // texture's own frame; for a pane of frosted glass it is the pane, in
    // the pane's, which need not be its source's. `mask_u.w` is the largest
    // `w` of the mask's map a drawn fragment may have (the cut in front of
    // the eye of a pane under perspective), 0 for none; `mask_v.w` is
    // unused (0).
    mask_u: vec4<f32>,
    mask_v: vec4<f32>,
    // The content's corner radii in device pixels, reordered into anchor
    // space (top-left there is the anchor corner) so the genie's mask does
    // not have to undo the flips. Real pixels, not `uv`: a radius in `uv`
    // would squeeze with the shape, which is the whole thing the genie's
    // mask exists to avoid.
    warp_radius: vec4<f32>,
    // How sharply a row's travel lags with its distance from the anchor.
    warp_stretch_power: f32,
    // The side curve's control values, at the wide end and the neck end.
    warp_curve_in: f32,
    warp_curve_out: f32,
    // Axis mirrors putting the anchor corner at the origin, 0.0 or 1.0.
    warp_flip_x: f32,
    warp_flip_y: f32,
    // The content rectangle's size in device pixels, the units of
    // `warp_radius`.
    warp_rect_width: f32,
    warp_rect_height: f32,
    // How far from the anchor the last row is drawn, as a fraction of the
    // content's height. Solved once on the CPU (`warp::Genie::far_edge`):
    // it is the same for every column.
    warp_far_edge: f32,
    // Where the content sits inside the texture, in `uv`: its origin and
    // its size. The texture carries bleed padding around the content and
    // the warp is defined on the content, so the map runs in the content's
    // own frame and steps back out to sample.
    warp_inset_x: f32,
    warp_inset_y: f32,
    warp_span_x: f32,
    warp_span_y: f32,
    // Where this fragment reads the texture: `xyz` of each row map the
    // primitive's own uv (0..1 over the rectangle it is drawn into) to the
    // texture's (0..1 over its bounds), `u` then `v`. A rotated or skewed
    // composite is drawn over its quad's bounding rectangle and finds its
    // texel through the inverse map; `composite.rs::Projection` builds it,
    // and `resample.rs` is the same arithmetic on the CPU. `w` is how many
    // device pixels one unit of `u` (or `v`) spans across the quad's edges,
    // which ramp across one device pixel.
    project_u: vec4<f32>,
    project_v: vec4<f32>,
    // The linear part of the map from device pixels to points of the mask's
    // shape: x' = x·mask_j.x + y·mask_j.z, y' = x·mask_j.y + y·mask_j.w.
    // `coverage` turns its distance into device pixels along the distance's
    // own direction through it, so the ramp is one device pixel wide on
    // every side however the shape is stretched, skewed or turned.
    mask_j: vec4<f32>,
    // The third rows of the projection and of the mask's map: the
    // homogeneous `w` each divides by. `(0, 0, 1)` for an affine composite,
    // which then divides by exactly one. A composite under perspective
    // shows nothing where `w <= 0`: the point it would read is behind the
    // eye.
    project_w: vec4<f32>,
    mask_w: vec4<f32>,
    // The primitive's size in device pixels, then 1 when either map is
    // projective — the edge ramp and the mask's Jacobian are then measured
    // per pixel, through these — else 0, then the largest `w` of the
    // projection a drawn fragment may have: the cut in front of the eye, 0
    // for none.
    drawn: vec4<f32>,
    // The clip luminate applies between a layer and its members: where its
    // device half-planes start in `clip_planes`, how many there are, then
    // nothing.
    clip: vec4<f32>,
    // For a tile, the part of the layer it owns, in the layer's uv: (u0, v0,
    // u1, v1), half-open; u0 > u1 owns everything. Tiles of one layer meet
    // exactly: a pixel is drawn by the tile the point it shows falls in.
    owned: vec4<f32>,
    // Where this texture lies in the layer's texel grid: its first texel's
    // offset, then the whole layer's size in texels; zero size for a texture
    // that is the whole layer. Every tile of a layer, and the layer in one
    // texture, compute the same point with the same arithmetic and differ
    // only by this whole-texel offset, so they read the same texels with the
    // same weights.
    window: vec4<f32>,
    // x: unused (0). y: how many of `cut`'s rectangles the composite is
    // cut to (0: none). zw: where the target's first pixel lies in the
    // device grid every map here is in (whole pixels, zero but in a
    // recording of a window of a grid):
    // added to the fragment's own position before anything reads it.
    sampling: vec4<f32>,
    // For a composite drawn through an alpha mask (clip.z is 1): the device
    // pixels [x0, y0, x1, y1) the bound mask covers. Unset for now.
    clip_mask: vec4<f32>,
    // The shape the composite is cut to in place of the quad's edges
    // (`geometry::Cut`): rectangles in the layer's uv, (u0, v0, u1, v1),
    // the first `sampling.y` of them. With one, the texture is read past
    // the layer's grid as it was recorded there (its gutter) rather than
    // clamped to the grid's edge: how far the texture reaches decides
    // nothing a pixel shows.
    cut: array<vec4<f32>, 8>,
    // The read object (`read.rs`'s `ReadMap::uniform`): where a
    // device pixel reads the layer's texel grid, for a composite read texel
    // by texel. `xyz` of `read_u`, `read_v`, `read_w` are the rows of the
    // rebased map `H′`; `read_u.w`, `read_v.w` the pixel anchor `L`;
    // `read_w.w` 0 for no read object (the projection's `uv` is read), 1 to
    // read through it, 2 when the map is exactly a whole-texel copy;
    // `read_at` is the texel anchor `U`, then the guard's zero, then 0.
    // Evaluated by `read_point`.
    read_u: vec4<f32>,
    read_v: vec4<f32>,
    read_w: vec4<f32>,
    read_at: vec4<f32>,
    // The vertical radii beside `radius` and `warp_radius` (equal for
    // circular corners).
    radius_y: vec4<f32>,
    warp_radius_y: vec4<f32>,
    // For a tile drawn without a warp, the part it owns as device
    // half-planes (a, b, c, 0), `a·x + b·y + c` at `device`: x0 and y0 own
    // where it is >= 0, x1 and y1 where it is > 0 (`owned_in_device`). One
    // line in the device grid every tile shares, so a pixel centre on a
    // boundary is exactly one tile's even when tiles are composited in
    // frames of their own (`owned`'s `uv` is rounded in each).
    owned_planes: array<vec4<f32>, 4>,
}
@group(0) @binding(2) var<uniform> params: Params;

// Every clip's device half-planes (a, b, c, _), a·x + b·y + c the signed
// distance of a pixel centre to an edge, positive inside; `clip.rs` holds
// the same rule. Any number of them, in a read-only storage buffer.
@group(1) @binding(0) var<storage, read> clip_planes: array<vec4<f32>>;
fn clip_plane(index: u32) -> vec4<f32> {
    return clip_planes[index];
}

// A coverage mask over the device pixels `params.clip_mask` (`[x0, y0, x1,
// y1)`), used where `params.clip.z` is set: the hook for per-composite
// alpha masks. Nothing sets it yet; an empty 1×1 texture is bound.
@group(1) @binding(1) var clip_mask_texels: texture_2d<f32>;

// How much of the pixel centred on `device` the clip covers: the product of
// each edge's `clamp(0.5 + d)`, in the clip's order. `ClipPolygon::coverage`
// is the same.
fn clip_coverage(device: vec2<f32>) -> f32 {
    if params.clip.z != 0.0 {
        // The mask's pixels only: outside them it draws nothing.
        let r = params.clip_mask;
        let p = floor(device);
        if p.x < r.x || p.y < r.y || p.x >= r.z || p.y >= r.w { return 0.0; }
        return textureLoad(clip_mask_texels, vec2<i32>(p - r.xy), 0).r;
    }
    var covered = 1.0;
    let start = u32(params.clip.x);
    let count = u32(params.clip.y);
    for (var i = 0u; i < count; i = i + 1u) {
        let plane = clip_plane(start + i);
        covered = covered * clamp(0.5 + plane.x * device.x + plane.y * device.y + plane.z, 0.0, 1.0);
    }
    return covered;
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    // One oversized triangle, (-1,-1) (3,-1) (-1,3), covers the whole
    // viewport after clipping. The fragment shader works from each
    // fragment's own device position.
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

// The layer's size in texels: the whole layer's, which this texture may be
// a tile of.
fn layer_dims() -> vec2<f32> {
    if (params.window.z > 0.0) {
        return params.window.zw;
    }
    return vec2<f32>(textureDimensions(cache_texture));
}

// One texel of the layer, by its integer coordinate in the layer's grid,
// read from this texture: clamped to its edge.
fn texel(at: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(cache_texture));
    let local = vec2<i32>(at - params.window.xy);
    return texel_in(clamp(local, vec2<i32>(0), dims - vec2<i32>(1)));
}

// One texel of this texture by its own (already clamped) coordinate, decoded
// automatically by the hardware sRGB texture unit.
fn texel_in(local: vec2<i32>) -> vec4<f32> {
    return textureLoad(cache_texture, local, 0);
}

// A bilinear read at `at` in the layer's texels (centres at half integers),
// clamped cleanly to this texture's texel centres so padded textures and
// tile gutters stay seam-free. Four loads weighted in `f32`, not the
// sampler: the hardware rounds its weights to a few bits of the normalised
// coordinate `local / dims`, which differs between one texture and a tile
// of it, so a layer drawn from tiles would not match itself drawn from one
// texture. Here the weights depend on `at` alone (a tile's offset is a
// whole texel).
fn tap(at: vec2<f32>) -> vec4<f32> {
    let p = at - vec2<f32>(0.5);
    let base = floor(p);
    let last = vec2<f32>(textureDimensions(cache_texture)) - vec2<f32>(1.0);
    let i0 = clamp(base - params.window.xy, vec2<f32>(0.0), last);
    let i1 = clamp(base + vec2<f32>(1.0) - params.window.xy, vec2<f32>(0.0), last);
    // Past the texture's edge both taps are its edge texel: that texel
    // exactly, as the clamped hardware read gave.
    let f = select(p - base, vec2<f32>(0.0), i0 == i1);
    let a = vec2<i32>(i0);
    let b = vec2<i32>(i1);
    let top = mix(texel_in(a), texel_in(vec2<i32>(b.x, a.y)), f.x);
    let bottom = mix(texel_in(vec2<i32>(a.x, b.y)), texel_in(b), f.x);
    return mix(top, bottom, f.y);
}

// The composite's premultiplied linear colour at this fragment, blended by
// hardware fixed-function `PREMULTIPLIED_ALPHA_BLENDING`.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return composite_source(in);
}

fn composite_source(in: VertexOutput) -> vec4<f32> {
    // The fragment's pixel centre in the grid the maps are in: whole
    // pixels added to a half-integer, exact.
    let device = in.position.xy + params.sampling.zw;
    // Into the texture's own uv, through the inverse of the composite's
    // map, and the quad's own anti-aliased edge there.
    let projected = project(device);
    if (!within_cut(projected.z, params.drawn.w)) {
        return vec4<f32>(0.0);
    }
    let local = projected.xy;
    let edge = edge_coverage(local, device);
    if (edge <= 0.0) {
        return vec4<f32>(0.0);
    }

    // `z` is coverage: zero where the collapsed shape does not reach, and
    // fractional inside a rounded corner. Without a running genie the map
    // is the identity everywhere, the outer half of the quad's edge ramp
    // included: `sample_warp` rejects points outside the source's domain,
    // which would drop a pixel whose centre lies just past a fractional
    // edge (`edge_coverage` gives it its partial coverage).
    var source = vec3<f32>(local, 1.0);
    if (warping()) {
        source = warp_source(local);
    }
    if (source.z <= 0.0) {
        return vec4<f32>(0.0);
    }
    let uv = source.xy;
    // A tile draws what its own part of the texture shows, where the warp,
    // if any, takes it from.
    if (warping()) {
        let owned = params.owned;
        if (owned.x <= owned.z
            && (uv.x < owned.x || uv.x >= owned.z || uv.y < owned.y || uv.y >= owned.w)) {
            return vec4<f32>(0.0);
        }
    } else if (!owned_device(device)) {
        return vec4<f32>(0.0);
    }

    // A warped composite has already been rounded by the genie, against its
    // own curved edges; the rectangle's mask below would cut the collapsing
    // shape along the quad it no longer fills.
    var alpha = source.z;
    if (!warping()) {
        let shape = shape_point(device);
        if (!within_cut(shape.z, params.mask_u.w)) {
            return vec4<f32>(0.0);
        }
        alpha = coverage(shape.xy, mask_jacobian(device));
    }

    // Premultiplied throughout, so scaling every channel by the coverage
    // keeps it premultiplied — the same reason the opacity can be a plain
    // multiply. Hold Catmull-Rom lobes to premultiplied bounds (0..=alpha,
    // alpha in 0..=1) so ringing cannot brighten the destination.
    var sample: vec4<f32>;
    if (params.read_w.w > 0.5 && !warping()) {
        let read = read_point(in.position.xy);
        if (read.z <= 0.0) {
            return vec4<f32>(0.0);
        }
        sample = reconstruct_at(read.xy);
    } else {
        sample = reconstruct(uv);
    }
    let held = clamp(sample.a, 0.0, 1.0);
    let premultiplied = vec4<f32>(clamp(sample.rgb, vec3<f32>(0.0), vec3<f32>(held)), held);
    // A rounded-corner mask already ramps all four straight edges as well as
    // the corners; multiplying the quad's own edge ramp on top would square
    // the straight-edge coverage whenever there is no bleed padding.
    let quad_edge = select(
        edge,
        1.0,
        !warping()
            && clamped_to_grid()
            && params.mask_edges == 0.0
            && any(params.radius != vec4<f32>(0.0)),
    );
    let cover = clip_coverage(device);
    return premultiplied * params.opacity * alpha * quad_edge * cover;
}

// Whether the tile owns the device point `device` (`owned_planes`).
fn owned_device(device: vec2<f32>) -> bool {
    let p = vec3<f32>(device, 1.0);
    let planes = params.owned_planes;
    return dot(planes[0].xyz, p) >= 0.0
        && dot(planes[1].xyz, p) >= 0.0
        && dot(planes[2].xyz, p) > 0.0
        && dot(planes[3].xyz, p) > 0.0;
}

// The texel coordinate in the layer's grid this fragment reads through the
// read object (`z` = 1), or `z` = 0 behind the eye.
fn read_point(position: vec2<f32>) -> vec3<f32> {
    let pixel = vec2<i32>(floor(position)) + vec2<i32>(params.sampling.zw)
        - vec2<i32>(i32(params.read_u.w), i32(params.read_v.w));
    let p = vec3<f32>(f32(pixel.x) + 0.5, f32(pixel.y) + 0.5, 1.0);
    var u = dot(params.read_u.xyz, p);
    var v = dot(params.read_v.xyz, p);
    let w_row = params.read_w.xyz;
    if (!(w_row.x == 0.0 && w_row.y == 0.0 && w_row.z == 1.0)) {
        let w = dot(w_row, p);
        if (!(w > 0.0)) {
            return vec3<f32>(0.0);
        }
        u = u / w;
        v = v / w;
    }
    return vec3<f32>(params.read_at.x + u, params.read_at.y + v, 1.0);
}

// Whether a fragment whose map divides by `w` shows a point in front of the
// cut: `w` positive, and at most `limit` when there is one (non-zero). The
// cut is the hit test's (`Homography::near_cut`), so what is drawn is what
// is hit. `resample.rs`'s `within_cut` is the same; keep the two in step.
fn within_cut(w: f32, limit: f32) -> bool {
    return w > 0.0 && (limit <= 0.0 || w <= limit);
}

// Whether the projection or the mask divides: a composite under
// perspective.
fn projective() -> bool {
    return params.drawn.z > 0.5;
}

// The texture uv this fragment shows, and the `w` it was divided by: the
// projection's map, perspective-correct by construction since it is solved
// per fragment. `w` is exactly one for an affine composite.
fn project(uv: vec2<f32>) -> vec3<f32> {
    let p = vec3<f32>(uv, 1.0);
    let w = dot(params.project_w.xyz, p);
    return vec3<f32>(
        vec2<f32>(dot(params.project_u.xyz, p), dot(params.project_v.xyz, p)) / w,
        w,
    );
}

// Where the primitive's `uv` lies in the shape `coverage` cuts, and the `w`
// it was divided by: the mask's map.
fn shape_point(uv: vec2<f32>) -> vec3<f32> {
    let p = vec3<f32>(uv, 1.0);
    let w = dot(params.mask_w.xyz, p);
    return vec3<f32>(
        vec2<f32>(dot(params.mask_u.xyz, p), dot(params.mask_v.xyz, p)) / w,
        w,
    );
}

// The gradient, per device pixel, of the coordinate `row · p / w · p` at
// `uv`: the quotient rule, then uv's own change per device pixel.
fn gradient(row: vec3<f32>, w_row: vec3<f32>, uv: vec2<f32>) -> vec2<f32> {
    let p = vec3<f32>(uv, 1.0);
    let top = dot(row, p);
    let w = dot(w_row, p);
    return (row.xy * w - top * w_row.xy) / (w * w);
}

// The Jacobian from device pixels to the mask's shape at this fragment, in
// `mask_j`'s layout: the uniform one for an affine mask, measured here under
// perspective, where it changes from pixel to pixel.
fn mask_jacobian(uv: vec2<f32>) -> vec4<f32> {
    if (!projective()) {
        return params.mask_j;
    }
    let x = gradient(params.mask_u.xyz, params.mask_w.xyz, uv);
    let y = gradient(params.mask_v.xyz, params.mask_w.xyz, uv);
    return vec4<f32>(x.x, y.x, x.y, y.y);
}

// Coverage of the quad at `local`, the texture's uv: 1 inside, a ramp one
// device pixel wide across each edge, 0 past it — or, for a composite with
// a cut, of its cut (`cut_coverage`). `resample.rs`'s `edge_coverage` is
// the same; keep the two in step.
fn edge_coverage(local: vec2<f32>, uv: vec2<f32>) -> f32 {
    // Device pixels one unit of `u` (and of `v`) spans across the edges:
    // uniform for an affine composite, measured here under perspective.
    var across = vec2<f32>(params.project_u.w, params.project_v.w);
    if (projective()) {
        let u = gradient(params.project_u.xyz, params.project_w.xyz, uv);
        let v = gradient(params.project_v.xyz, params.project_w.xyz, uv);
        across = vec2<f32>(1.0 / length(u), 1.0 / length(v));
    }
    if (!clamped_to_grid()) {
        return cut_coverage(local, across);
    }
    let inside = min(local, vec2<f32>(1.0) - local) * across;
    let ramp = clamp(vec2<f32>(0.5) + inside, vec2<f32>(0.0), vec2<f32>(1.0));
    return ramp.x * ramp.y;
}

// Coverage of the cut at `local`: each of its rectangles ramped as the
// quad's edges are, the largest of them. `geometry::Cut::coverage` is the
// same; keep the two in step. Overflow cuts (> 8 rects, `sampling.y < 0`)
// read their rectangles directly from `clip_planes` (analytic, zero
// auxiliary render targets).
fn cut_coverage(local: vec2<f32>, across: vec2<f32>) -> f32 {
    var most = 0.0;
    if (params.sampling.y < 0.0) {
        let start = u32(params.cut[0].x);
        let count = u32(params.cut[0].y);
        for (var i = 0u; i < count; i = i + 1u) {
            let r = clip_plane(start + i);
            let inside = min(local - r.xy, r.zw - local) * across;
            let ramp = clamp(vec2<f32>(0.5) + inside, vec2<f32>(0.0), vec2<f32>(1.0));
            most = max(most, ramp.x * ramp.y);
        }
        return most;
    }
    let count = u32(params.sampling.y);
    for (var i = 0u; i < count; i = i + 1u) {
        let r = params.cut[i];
        let inside = min(local - r.xy, r.zw - local) * across;
        let ramp = clamp(vec2<f32>(0.5) + inside, vec2<f32>(0.0), vec2<f32>(1.0));
        most = max(most, ramp.x * ramp.y);
    }
    return most;
}

// Whether reads are clamped to the layer's grid: every composite without a
// cut. One with a cut reads its texture past the grid as it was recorded,
// clamped only to the texture itself (`texel`).
fn clamped_to_grid() -> bool {
    return params.sampling.y == 0.0;
}

// Whether a genie is running: fully open is exactly identity.
fn warping() -> bool {
    return params.warp_stretch > 0.0 || params.warp_squash > 0.0;
}

// Coverage of the rounded rectangle at `point`, in the shape's units: 1 well
// inside, 0 well outside, a ramp one device pixel wide across the edge.
// Every distance is measured on screen through the Jacobian `mask_j`:
// inside, the largest of the four sides' signed distances, each along its
// own normal; outside, the distance on screen to the nearest side or vertex;
// an arc's along its own normal. Mirrors `geometry::rounded_coverage`, which
// explains why; keep the two in step. A square shape whose edges are not cut
// is the whole quad.
fn coverage(point: vec2<f32>, j: vec4<f32>) -> f32 {
    if (all(params.radius == vec4<f32>(0.0)) && params.mask_edges == 0.0) {
        return 1.0;
    }

    let size = params.size;
    let r = params.radius;
    // x' = j.x·x + j.z·y, y' = j.y·x + j.w·y, device to shape.
    let determinant = j.x * j.w - j.y * j.z;
    // Zero, infinite or NaN: no shape on screen to measure. By bit pattern
    // (the exponent field all ones), which WGSL guarantees where comparisons
    // with infinities and NaNs it does not.
    if (determinant == 0.0 || (bitcast<u32>(determinant) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }

    // Shape units per device pixel across a vertical side and a horizontal
    // one.
    let across = vec2<f32>(length(j.xz), length(j.yw));
    let sides = max(-point, point - size) / across;
    var distance = max(sides.x, sides.y);
    if (distance > 0.0) {
        distance = min(
            min(
                side_distance(point, vec2<f32>(0.0), vec2<f32>(size.x, 0.0), j, determinant),
                side_distance(point, vec2<f32>(size.x, 0.0), size, j, determinant),
            ),
            min(
                side_distance(point, size, vec2<f32>(0.0, size.y), j, determinant),
                side_distance(point, vec2<f32>(0.0, size.y), vec2<f32>(0.0), j, determinant),
            ),
        );
    }

    // Each arc cuts only the box between its corner and its centre,
    // across its full extent rather than the quadrant it names, so a
    // radius past the midpoint follows the whole side. Clamped radii never
    // overlap along one side: the farthest distance is every cut at once.
    // `r` holds the horizontal radii, `ry` the vertical ones.
    let ry = params.radius_y;
    let top_left = vec2<f32>(r.x, ry.x);
    if (r.x > 0.0 && ry.x > 0.0 && point.x < top_left.x && point.y < top_left.y) {
        distance = max(distance, corner_distance(point, top_left, top_left, j));
    }
    let top_right = vec2<f32>(r.y, ry.y);
    if (r.y > 0.0 && ry.y > 0.0 && point.x > size.x - r.y && point.y < ry.y) {
        distance = max(distance, corner_distance(point, vec2<f32>(size.x - r.y, ry.y), top_right, j));
    }
    let bottom_right = vec2<f32>(r.z, ry.z);
    if (r.z > 0.0 && ry.z > 0.0 && point.x > size.x - r.z && point.y > size.y - ry.z) {
        distance = max(distance, corner_distance(point, size - bottom_right, bottom_right, j));
    }
    let bottom_left = vec2<f32>(r.w, ry.w);
    if (r.w > 0.0 && ry.w > 0.0 && point.x < r.w && point.y > size.y - ry.w) {
        distance = max(distance, corner_distance(point, vec2<f32>(r.w, size.y - ry.w), bottom_left, j));
    }

    return clamp(0.5 - distance, 0.0, 1.0);
}

// How far outside a corner's arc about `centre` the point is, in device
// pixels along the arc's normal: a circle's own distance when the radii
// are equal; else the ellipse's `(|q| - 1) / |grad |q||`, `q` the offset
// from the centre over the radii, measured on screen along the gradient.
// Mirrors `geometry::rounded_coverage_corners`.
fn corner_distance(point: vec2<f32>, centre: vec2<f32>, radii: vec2<f32>, j: vec4<f32>) -> f32 {
    if (radii.x == radii.y) {
        return arc_distance(point, centre, radii.x, j);
    }
    let q = (point - centre) / radii;
    let reach = scaled_length(q);
    if (reach <= 0.0) {
        return -1.0e9;
    }
    let g = vec2<f32>(ratio(q.x, reach) / radii.x, ratio(q.y, reach) / radii.y);
    let gradient = scaled_length(g);
    let n = g / gradient;
    let per_pixel = length(vec2<f32>(j.x * n.x + j.y * n.y, j.z * n.x + j.w * n.y));
    return (reach - 1.0) / gradient / per_pixel;
}


// `√(x² + y²)` scaled by the larger magnitude, as `f32::hypot` on the CPU:
// `length` may square its components, which overflows past 1.8e19 (review
// round 6, findings 5 and 6's class: a mask that large measured every
// pixel in a corner's square as infinitely far).
fn scaled_length(v: vec2<f32>) -> f32 {
    let m = max(abs(v.x), abs(v.y));
    if (m == 0.0 || (bitcast<u32>(m) & 0x7f800000u) == 0x7f800000u) {
        return m;
    }
    let u = vec2<f32>(ratio(v.x, m), ratio(v.y, m));
    return m * sqrt(u.x * u.x + u.y * u.y);
}

// `x / y`, as the CPU's division, for a `y` past 2^126 too: a GPU may
// divide as `x · (1 / y)`, and `1 / y` is then subnormal, which it may
// flush to zero. Both scaled by 2^-64 first, which is exact.
fn ratio(x: f32, y: f32) -> f32 {
    if (abs(y) > 1.8446744e19) {
        return (x * 5.421011e-20) / (y * 5.421011e-20);
    }
    return x / y;
}

// A vector in the shape's units, on screen: through the inverse of `j`.
fn on_screen(v: vec2<f32>, j: vec4<f32>, determinant: f32) -> vec2<f32> {
    return vec2<f32>(j.w * v.x - j.z * v.y, -j.y * v.x + j.x * v.y) / determinant;
}

// The distance on screen from `point` to the side from `start` to `end`.
fn side_distance(
    point: vec2<f32>,
    start: vec2<f32>,
    end: vec2<f32>,
    j: vec4<f32>,
    determinant: f32,
) -> f32 {
    let side = on_screen(end - start, j, determinant);
    let away = on_screen(point - start, j, determinant);
    // Along the side's unit direction over its length, as
    // `geometry::rounded_coverage`: its square overflows.
    let extent = scaled_length(side);
    var along = 0.0;
    if (extent > 0.0) {
        let unit = vec2<f32>(ratio(side.x, extent), ratio(side.y, extent));
        along = clamp(ratio(dot(away, unit), extent), 0.0, 1.0);
    }
    return scaled_length(away - along * side);
}

// How far outside the arc of `radius` about `centre` the point is, in device
// pixels along the arc's normal.
fn arc_distance(point: vec2<f32>, centre: vec2<f32>, radius: f32, j: vec4<f32>) -> f32 {
    let away = point - centre;
    let reach = scaled_length(away);
    if (reach <= 0.0) {
        return -1.0e9;
    }
    let n = vec2<f32>(ratio(away.x, reach), ratio(away.y, reach));
    let per_pixel = length(vec2<f32>(j.x * n.x + j.y * n.y, j.z * n.x + j.w * n.y));
    return (reach - radius) / per_pixel;
}

// How much of this pixel survives the corner mask: `1` away from a corner,
// the circle's coverage inside one. `warp::corner_alpha` is the same
// arithmetic; keep the two in step.
//
// The distances are to the shape's four edges rather than to a rectangle's
// corners, which is what lets it follow a right edge that curves: every row
// is rounded against its own width.
fn warp_source(uv: vec2<f32>) -> vec3<f32> {
    let warp = WarpUniform(
        vec4<f32>(params.warp_stretch, params.warp_squash, params.warp_target_width, params.warp_stretch_power),
        vec4<f32>(params.warp_curve_in, params.warp_curve_out, params.warp_flip_x, params.warp_flip_y),
        vec4<f32>(params.warp_rect_width, params.warp_rect_height, params.warp_far_edge, 0.0),
        vec4<f32>(params.warp_inset_x, params.warp_inset_y, params.warp_span_x, params.warp_span_y),
        params.warp_radius,
        params.warp_radius_y
    );
    return sample_warp(warp, uv);
}

// Catmull-Rom reconstruction (B = 0, C = 1/2): an *interpolating* kernel that
// passes through the source texels (exact at integer phase) with a mild
// high-frequency boost, keeping moving edges and text sharp during a sub-pixel
// translate — sharper than bilinear and far sharper than a smoothing B-spline.
//
// The 4x4 texels are read one by one (`texel`) and weighted in `f32`, as
// `resample.rs` does on the CPU: no hardware filtering, whose weights are
// rounded (see `tap`). The kernel is separable, so when one axis is at
// integer phase (the vertical axis during a horizontal slide, say) that axis
// collapses to its centre row/column and the cost drops to 4 reads; for a
// settled or snapped position both collapse and one read is exact. `uv` is
// the layer's: every texel is addressed in the layer's grid.
//
// Every composite reads this way, a texture that is all of its layer
// included.
fn reconstruct(uv: vec2<f32>) -> vec4<f32> {
    return reconstruct_at(uv * layer_dims());
}

// `reconstruct` at `at`, in texels of the layer's grid.
fn reconstruct_at(at: vec2<f32>) -> vec4<f32> {
    let dims = layer_dims();

    // A whole-texel copy (the read object's map is exactly a
    // whole-texel translation at unit scale, so `at` is a texel centre
    // exactly): that texel alone, whatever the tier.
    if (params.read_w.w > 1.5) {
        var t = floor(at);
        if (clamped_to_grid()) {
            t = clamp(t, vec2<f32>(0.0), ceil(dims) - vec2<f32>(1.0));
        }
        return texel(t);
    }

    // Nearest (an explicit `Snap`): the one texel whose square
    // `[k, k + 1)` holds `at` (texel centres at `k + ½`; a point on a
    // boundary belongs to the texel after it, negative coordinates alike:
    // `floor`), never blended; transparent outside the layer's grid, or for
    // a cut composite outside the texture as recorded. `resample.rs`'s
    // `Kernel::Nearest` is the same rule.
    if (params.mode > 1.5) {
        let t = floor(at);
        var first = vec2<f32>(0.0);
        var end = ceil(dims);
        if (!clamped_to_grid()) {
            first = params.window.xy;
            end = params.window.xy + vec2<f32>(textureDimensions(cache_texture));
        }
        if (t.x < first.x || t.y < first.y || t.x >= end.x || t.y >= end.y) {
            return vec4<f32>(0.0);
        }
        return texel(t);
    }

    // The cheap tiers: one bilinear tap, clamped to the texel centres so the
    // tap never reaches past the layer's edge (a cut composite: read as
    // recorded).
    if (params.mode > 0.5) {
        if (!clamped_to_grid()) {
            return tap(at);
        }
        return tap(clamp(at, vec2<f32>(0.5), dims - vec2<f32>(0.5)));
    }

    // Continuous texel coordinate; texel centres sit at integers.
    let coord = at - vec2<f32>(0.5);
    let base = floor(coord);
    let f = coord - base;

    // Per-axis integer-phase test (texel grid aligned to device pixels).
    let near_x = f.x < 0.01 || f.x > 0.99;
    let near_y = f.y < 0.01 || f.y > 0.99;
    // The layer's texels, or for a cut composite every texel as recorded
    // (`texel` clamps to the texture itself).
    var first = vec2<f32>(0.0);
    var last = ceil(dims) - vec2<f32>(1.0);
    if (!clamped_to_grid()) {
        first = vec2<f32>(-3.0e38);
        last = vec2<f32>(3.0e38);
    }

    // Fully snapped / at rest: one texel maps to one device pixel.
    if (near_x && near_y) {
        return texel(clamp(round(coord), first, last));
    }

    // Catmull-Rom weights per axis, for texels base-1 .. base+2. They sum to
    // 1 on each axis (partition of unity). Each texel is loaded and weighted
    // in `f32` (16 loads; 2 a row on an aligned axis, 1 when snapped), not
    // folded into hardware bilinear fetches, whose weights are rounded from
    // the normalised coordinate (see `tap`).
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let tex_dims = vec2<f32>(textureDimensions(cache_texture));
    let tex_last = tex_dims - vec2<f32>(1.0);
    let x0 = clamp(clamp(base.x - 1.0, first.x, last.x) - params.window.x, 0.0, tex_last.x);
    let x1 = clamp(clamp(base.x, first.x, last.x) - params.window.x, 0.0, tex_last.x);
    let x2 = clamp(clamp(base.x + 1.0, first.x, last.x) - params.window.x, 0.0, tex_last.x);
    let x3 = clamp(clamp(base.x + 2.0, first.x, last.x) - params.window.x, 0.0, tex_last.x);
    let y0 = clamp(clamp(base.y - 1.0, first.y, last.y) - params.window.y, 0.0, tex_last.y);
    let y1 = clamp(clamp(base.y, first.y, last.y) - params.window.y, 0.0, tex_last.y);
    let y2 = clamp(clamp(base.y + 1.0, first.y, last.y) - params.window.y, 0.0, tex_last.y);
    let y3 = clamp(clamp(base.y + 2.0, first.y, last.y) - params.window.y, 0.0, tex_last.y);

    // Near integer phase an axis keeps only its middle two texels, in the
    // ratio of their weights (the outer lobes are below 0.01).
    var wx = vec4<f32>(w0.x, w1.x, w2.x, w3.x);
    if (near_x) {
        let sx = w2.x / max(w1.x + w2.x, 1.0e-6);
        wx = vec4<f32>(0.0, 1.0 - sx, sx, 0.0);
    }
    var wy = vec4<f32>(w0.y, w1.y, w2.y, w3.y);
    if (near_y) {
        let sy = w2.y / max(w1.y + w2.y, 1.0e-6);
        wy = vec4<f32>(0.0, 1.0 - sy, sy, 0.0);
    }

    let xs = vec4<i32>(i32(x0), i32(x1), i32(x2), i32(x3));
    var color = vec4<f32>(0.0);
    if (wy.x != 0.0) {
        color = color + catmull_row(i32(y0), xs, wx) * wy.x;
    }
    color = color + catmull_row(i32(y1), xs, wx) * wy.y;
    color = color + catmull_row(i32(y2), xs, wx) * wy.z;
    if (wy.w != 0.0) {
        color = color + catmull_row(i32(y3), xs, wx) * wy.w;
    }
    return color;
}

// One row of `reconstruct_at`'s Catmull-Rom kernel: this texture's texels
// `xs` of row `y`, weighted by `wx` (an outer one skipped at zero).
fn catmull_row(y: i32, xs: vec4<i32>, wx: vec4<f32>) -> vec4<f32> {
    var sum = texel_in(vec2<i32>(xs.y, y)) * wx.y + texel_in(vec2<i32>(xs.z, y)) * wx.z;
    if (wx.x != 0.0) {
        sum = sum + texel_in(vec2<i32>(xs.x, y)) * wx.x;
    }
    if (wx.w != 0.0) {
        sum = sum + texel_in(vec2<i32>(xs.w, y)) * wx.w;
    }
    return sum;
}
