@group(0) @binding(0) var cache_texture: texture_2d<f32>;
@group(0) @binding(1) var cache_sampler: sampler;

// Offsets, which must match `composite.rs::Params` field for field — the
// naga test parses this file but cannot compare the two layouts, so a
// mismatch would only ever show as garbage on a GPU:
//   opacity 0, mode 4, mask_edges 8, warp_stretch 12, radius 16, size 32,
//   warp_squash 40, warp_target_width 44, mask_u 48, mask_v 64,
//   warp_radius 80, then twelve scalars from 96 to 144, project_u 144,
//   project_v 160, mask_j 176, project_w 192, mask_w 208, drawn 224,
//   clip 240, owned 256, window 272, sampling 288, clip_mask 304, cut 320;
//   448 in all.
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
    // unused.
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
    // x: 1 when the texture may be read through the hardware's filtering
    // (`reconstruct_filtered`), 0 when only texel by texel
    // (`reconstruct_at`); see `composite.rs::fast_sampling`. y: how many of
    // `cut`'s rectangles the composite is cut to (0: none).
    sampling: vec4<f32>,
    // For a clip drawn from a coverage mask (clip.z is 1): the device pixels
    // [x0, y0, x1, y1) the bound mask tile covers.
    clip_mask: vec4<f32>,
    // The shape the composite is cut to in place of the quad's edges
    // (`geometry::Cut`): rectangles in the layer's uv, (u0, v0, u1, v1),
    // the first `sampling.y` of them. With one, the texture is read past
    // the layer's grid as it was recorded there (its gutter) rather than
    // clamped to the grid's edge: how far the texture reaches decides
    // nothing a pixel shows.
    cut: array<vec4<f32>, 8>,
}
@group(0) @binding(2) var<uniform> params: Params;

// Every clip's device half-planes (a, b, c, _), a·x + b·y + c the signed
// distance of a pixel centre to an edge, positive inside; `clip.rs` holds
// the same rule. Any number of them: a read-only storage buffer here, a
// texture read texel by texel where there are no storage buffers (the
// declaration between the markers is replaced; see `composite.rs`).
// clip storage: begin
@group(1) @binding(0) var<storage, read> clip_planes: array<vec4<f32>>;
fn clip_plane(index: u32) -> vec4<f32> {
    return clip_planes[index];
}
// clip storage: end

// A clip's coverage mask (composite.rs `ClipStorage::mask`): the coverage
// of each pixel centre by the clip's planes, the rule below, computed on
// the CPU in f32 where a clip has more planes than a store holds.
@group(1) @binding(1) var clip_mask_texels: texture_2d<f32>;

// How much of the pixel centred on `device` the clip covers: the product of
// each edge's `clamp(0.5 + d)`, in the clip's order. `ClipPolygon::coverage`
// is the same.
fn clip_coverage(device: vec2<f32>) -> f32 {
    if params.clip.z != 0.0 {
        // This tile's pixels only: outside them it draws nothing (another
        // tile of the same mask draws them).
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
    return textureLoad(cache_texture, clamp(local, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

// A bilinear read at `at`, in the layer's texels (centres at half
// integers), its weights in `f32`. Not the sampler's: hardware filtering
// rounds its weights to the adapter's sub-texel precision (8 bits on the
// adapters measured) at points it computes from a normalised coordinate,
// so the same layer point read from two textures of different sizes — a
// tile, the layer in one — could round apart by 1/256 of a texel's step.
fn tap(at: vec2<f32>) -> vec4<f32> {
    let p = at - vec2<f32>(0.5);
    let i = floor(p);
    let f = p - i;
    let top = mix(texel(i), texel(i + vec2<f32>(1.0, 0.0)), f.x);
    let bottom = mix(texel(i + vec2<f32>(0.0, 1.0)), texel(i + vec2<f32>(1.0, 1.0)), f.x);
    return mix(top, bottom, f.y);
}

// The texture holds premultiplied colour, so scaling every channel of the
// reconstructed sample by the group opacity keeps it premultiplied.
//
// The projection maps the fragment's device pixel (its centre, exactly as
// the rasteriser places it, rather than a coordinate interpolated over a
// primitive whose corners the rasteriser snaps) to the point of the
// texture it shows — for a pane of frosted glass, the
// point of the blurred source drawn under it, through the inverse of the
// source's own map — and the warp, if any, moves that point.
// `reconstruct`'s clamp to texel centres keeps a point past the texture edge
// from reading beyond it, which is the clamp-to-edge this needs.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Into the texture's own uv, through the inverse of the composite's
    // map, and the quad's own anti-aliased edge there.
    let projected = project(in.position.xy);
    if (!within_cut(projected.z, params.drawn.w)) {
        return vec4<f32>(0.0);
    }
    let local = projected.xy;
    let edge = edge_coverage(local, in.position.xy);
    if (edge <= 0.0) {
        return vec4<f32>(0.0);
    }

    let source = warp_source(local);
    // `z` is coverage: zero where the collapsed shape does not reach, and
    // fractional inside a rounded corner.
    if (source.z <= 0.0) {
        return vec4<f32>(0.0);
    }
    let uv = source.xy;
    // A tile draws what its own part of the texture shows, where the warp,
    // if any, takes it from.
    let owned = params.owned;
    if (owned.x <= owned.z
        && (uv.x < owned.x || uv.x >= owned.z || uv.y < owned.y || uv.y >= owned.w)) {
        return vec4<f32>(0.0);
    }

    // A warped composite has already been rounded by the genie, against its
    // own curved edges; the rectangle's mask below would cut the collapsing
    // shape along the quad it no longer fills.
    var alpha = source.z;
    if (!warping()) {
        let shape = shape_point(in.position.xy);
        if (!within_cut(shape.z, params.mask_u.w)) {
            return vec4<f32>(0.0);
        }
        alpha = coverage(shape.xy, mask_jacobian(in.position.xy));
    }

    // Premultiplied throughout, so scaling every channel by the coverage
    // keeps it premultiplied — the same reason the opacity can be a plain
    // multiply. A Catmull-Rom lobe rings below zero or past full, and past
    // its own alpha at an edge into transparency: held to a premultiplied
    // colour (each channel within `0..=alpha`, alpha within `0..=1`), as
    // `resample.rs`'s `write_straight` holds it. The target's own clamp
    // keeps each channel within `0..=1` only, and a channel past its alpha
    // then brightened what it was laid over (the backends differed by up
    // to 20 levels at a layer's edges: `tests/overflow_cut.rs`).
    let sample = reconstruct(uv);
    let held = clamp(sample.a, 0.0, 1.0);
    let premultiplied = vec4<f32>(clamp(sample.rgb, vec3<f32>(0.0), vec3<f32>(held)), held);
    return premultiplied * params.opacity * alpha * edge * clip_coverage(in.position.xy);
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
// same; keep the two in step.
fn cut_coverage(local: vec2<f32>, across: vec2<f32>) -> f32 {
    var most = 0.0;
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
    return params.sampling.y < 0.5;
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

    // Each arc cuts only the square between its corner and its centre,
    // across its full extent rather than the quadrant it names, so a
    // radius past the midpoint follows the whole side. Clamped radii never
    // overlap along one side: the farthest distance is every cut at once.
    let top_left = vec2<f32>(r.x, r.x);
    if (r.x > 0.0 && point.x < top_left.x && point.y < top_left.y) {
        distance = max(distance, arc_distance(point, top_left, r.x, j));
    }
    let top_right = vec2<f32>(size.x - r.y, r.y);
    if (r.y > 0.0 && point.x > top_right.x && point.y < top_right.y) {
        distance = max(distance, arc_distance(point, top_right, r.y, j));
    }
    let bottom_right = size - vec2<f32>(r.z);
    if (r.z > 0.0 && point.x > bottom_right.x && point.y > bottom_right.y) {
        distance = max(distance, arc_distance(point, bottom_right, r.z, j));
    }
    let bottom_left = vec2<f32>(r.w, size.y - r.w);
    if (r.w > 0.0 && point.x < bottom_left.x && point.y > bottom_left.y) {
        distance = max(distance, arc_distance(point, bottom_left, r.w, j));
    }

    return clamp(0.5 - distance, 0.0, 1.0);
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
fn corner_alpha(dl: f32, dr: f32, dt: f32, db: f32, r: f32) -> f32 {
    if (r <= 0.0) {
        return 1.0;
    }

    let dx = min(dl, dr);
    let dy = min(dt, db);
    if (dx >= r || dy >= r) {
        return 1.0;
    }

    let reach = scaled_length(vec2<f32>(r - dx, r - dy));

    return clamp(r - reach + 0.5, 0.0, 1.0);
}

// The radius of the corner nearest a pixel, in anchor space: `left` and
// `top` say which edges it is closer to. `warp_radius` is in iced's order
// there, top-left first; `warp::Genie::anchor_corners` put it there.
fn warp_corner(left: bool, top: bool) -> f32 {
    if (top) {
        return select(params.warp_radius.y, params.warp_radius.x, left);
    }
    return select(params.warp_radius.z, params.warp_radius.w, left);
}

// The inverse genie: which source texel this destination pixel shows, with
// `z` set when there is one. The Rust side of the same arithmetic is
// `warp::Genie::source`, which is where it is tested.
//
// The row is found first because the row's width depends on it, which is
// what keeps this closed-form: one cube and two divides, no iteration.
fn warp_source(uv: vec2<f32>) -> vec3<f32> {
    let k = params.warp_stretch;
    let s = params.warp_squash;

    // Fully open is the overwhelmingly common case and is exactly identity.
    if (k <= 0.0 && s <= 0.0) {
        return vec3<f32>(uv, 1.0);
    }
    // Fully collapsed, everything has been drawn through the anchor. The
    // map still admits the one row *at* the anchor, a line of no height
    // that a pixel centre in the padding can land on exactly.
    if (s >= 1.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }


    // Into the content's frame, then into anchor space, where the corner
    // it collapses into is the origin. The frame is the content's own
    // rectangle, not the padded texture: that is the corner the API names.
    let inset = vec2<f32>(params.warp_inset_x, params.warp_inset_y);
    let span = vec2<f32>(params.warp_span_x, params.warp_span_y);
    var p = (uv - inset) / span;
    if (params.warp_flip_x > 0.5) { p.x = 1.0 - p.x; }
    if (params.warp_flip_y > 0.5) { p.y = 1.0 - p.y; }

    // The row's width comes straight from the destination row. `1 - y` is
    // how far along the travel path it sits, which is what makes the neck
    // sweep. The cubic is the side curve — the Bézier through
    // `(0, curve_in, curve_out, 1)`, which at its defaults is the smoothstep
    // and so the reference's own curve. This is `warp::bend`; keep the two
    // in step. Rows converge on `warp_target_width`, not on a point.
    let along = clamp(1.0 - p.y, 0.0, 1.0);
    let u_along = 1.0 - along;
    let bend = 3.0 * u_along * u_along * along * params.warp_curve_in
             + 3.0 * u_along * along * along * params.warp_curve_out
             + along * along * along;
    let w = 1.0 - k * bend * (1.0 - params.warp_target_width);
    if (w <= 1e-4) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let u = p.x / w;

    // Undo the travel to find which row this is showing. The exponent is
    // the per-row lag: 1.0 at the anchor, rising with distance from it, so
    // a far row's shift is a high power of a number below one and is
    // therefore small. That is what keeps the wide end of the shape on
    // screen. `warp::STRETCH_POWER` is the same 2.0; keep the two in step.
    let v = p.y + pow(s, 1.0 + params.warp_stretch_power * k * p.y);
    // The padding before the anchor is where the rows go once they have
    // travelled through it. A row drawn there that still shows content has
    // been consumed, not displaced; only the content's own bleed, `v < 0`,
    // may show past the anchor, and only while nothing has travelled.
    if (p.y < 0.0 && v >= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    // Round the shape's own corners at a radius that does not squeeze with
    // it. The row spans `0..w` across and the shape reaches from the anchor
    // edge to the far edge, both measured here in destination pixels: the
    // squash makes a source row longer than the destination row showing
    // it, so a distance taken in source rows (`1 - v`) would round the far
    // corners to a radius that shrinks as the collapse runs. The radius is
    // clamped to half the visible shape so a narrow end becomes a stadium
    // rather than growing corners larger than itself.
    let far = params.warp_far_edge;
    let width_px = w * params.warp_rect_width;
    let dl = p.x * params.warp_rect_width;
    let dr = (w - p.x) * params.warp_rect_width;
    let dt = p.y * params.warp_rect_height;
    let db = (far - p.y) * params.warp_rect_height;
    let radius = min(
        warp_corner(dl <= dr, dt <= db),
        0.5 * min(width_px, far * params.warp_rect_height)
    );
    let alpha = corner_alpha(dl, dr, dt, db, radius);
    if (alpha <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    // Back out of anchor space and the content's frame. The bounds test is
    // taken on the texture rather than on the content, so the bleed around
    // the content — its own anti-aliased edge — is shown exactly as it is
    // at rest; `warp::Genie::source` tests the content, as a pointer must.
    // Past the texture there is nothing left to show.
    var src = vec2<f32>(u, v);
    if (params.warp_flip_x > 0.5) { src.x = 1.0 - src.x; }
    if (params.warp_flip_y > 0.5) { src.y = 1.0 - src.y; }
    src = src * span + inset;
    if (any(src < vec2<f32>(0.0)) || any(src > vec2<f32>(1.0))) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return vec3<f32>(src, alpha);}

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
fn reconstruct(uv: vec2<f32>) -> vec4<f32> {
    if (params.sampling.x > 0.5) {
        return reconstruct_filtered(uv);
    }
    return reconstruct_at(uv * layer_dims());
}

// Samples a texel centre. `textureSampleLevel` (explicit LOD) is mandatory:
// it is the only sampling form allowed inside the non-uniform control flow
// below. LOD 0 is the only level there is — cache textures have no mip chain.
fn samp(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(cache_texture, cache_sampler, uv, 0.0);
}

// `reconstruct_at` through the hardware's bilinear filtering: the central
// pair of each axis's Catmull-Rom folded into one filtered fetch, 9 fetches
// for the full kernel, 3 for a slide, 1 at rest. The hardware rounds its
// weights to its sub-texel precision (8 bits measured), at a coordinate it
// normalises by the texture's size: within 2/255 of `reconstruct_at` (the
// contract in the design note, measured by `tests/sampling.rs`), and used
// only for a texture that is all of its layer (no tile of the same layer
// rounds differently beside it).
fn reconstruct_filtered(uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(cache_texture));

    // The cheap tiers: one bilinear tap, clamped to the texel centres so the
    // tap never reaches past the texture's edge.
    if (params.mode > 0.5) {
        let clamped = clamp(uv * dims, vec2<f32>(0.5), dims - vec2<f32>(0.5));
        return samp(clamped / dims);
    }

    // Continuous texel coordinate; texel centres sit at integers.
    let coord = uv * dims - vec2<f32>(0.5);
    let base = floor(coord);
    let f = coord - base;

    // Per-axis integer-phase test (texel grid aligned to device pixels).
    let near_x = f.x < 0.01 || f.x > 0.99;
    let near_y = f.y < 0.01 || f.y > 0.99;

    // Fully snapped / at rest: one texel maps to one device pixel — a single
    // tap is exact and skips all reconstruction work.
    if (near_x && near_y) {
        let nearest = round(coord);
        return samp((nearest + vec2<f32>(0.5)) / dims);
    }

    // Catmull-Rom weights per axis. The four taps sum to 1 on each axis
    // (partition of unity), so no normalization is needed afterwards.
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    // Fold the central positive pair into one hardware-bilinear fetch.
    let w12 = w1 + w2;
    let offset12 = w2 / w12;

    // Texel-centre coordinates (in texels) for the three columns/rows, clamped
    // so the outer taps never read past the texture's edge. The recorded
    // content is inset by `BLEED` transparent texels, so those taps fade into
    // transparency instead of smearing the border.
    let lo = vec2<f32>(0.5);
    let hi = dims - vec2<f32>(0.5);

    let c0 = clamp(base - 0.5, lo, hi);              // texel base-1 centre
    let c12 = clamp(base + offset12 + 0.5, lo, hi);  // bilinear-blended pair
    let c3 = clamp(base + 2.5, lo, hi);              // texel base+2 centre

    // Separable collapse: skip an axis that is at integer phase.
    if (near_y) {
        // Horizontal slide: only the central row contributes (w0.y, w3.y ~ 0).
        let y = c12.y / dims.y;
        return samp(vec2<f32>(c0.x / dims.x, y)) * w0.x
             + samp(vec2<f32>(c12.x / dims.x, y)) * w12.x
             + samp(vec2<f32>(c3.x / dims.x, y)) * w3.x;
    }
    if (near_x) {
        // Vertical slide: only the central column contributes.
        let x = c12.x / dims.x;
        return samp(vec2<f32>(x, c0.y / dims.y)) * w0.y
             + samp(vec2<f32>(x, c12.y / dims.y)) * w12.y
             + samp(vec2<f32>(x, c3.y / dims.y)) * w3.y;
    }

    // General 2D (diagonal or scaled) motion: the full 9-tap Catmull-Rom.
    let ux0 = c0.x / dims.x;
    let ux1 = c12.x / dims.x;
    let ux2 = c3.x / dims.x;
    let uy0 = c0.y / dims.y;
    let uy1 = c12.y / dims.y;
    let uy2 = c3.y / dims.y;

    var color = samp(vec2<f32>(ux0, uy0)) * (w0.x * w0.y);
    color = color + samp(vec2<f32>(ux1, uy0)) * (w12.x * w0.y);
    color = color + samp(vec2<f32>(ux2, uy0)) * (w3.x * w0.y);
    color = color + samp(vec2<f32>(ux0, uy1)) * (w0.x * w12.y);
    color = color + samp(vec2<f32>(ux1, uy1)) * (w12.x * w12.y);
    color = color + samp(vec2<f32>(ux2, uy1)) * (w3.x * w12.y);
    color = color + samp(vec2<f32>(ux0, uy2)) * (w0.x * w3.y);
    color = color + samp(vec2<f32>(ux1, uy2)) * (w12.x * w3.y);
    color = color + samp(vec2<f32>(ux2, uy2)) * (w3.x * w3.y);
    return color;
}


// `reconstruct` at `at`, in texels of the layer's grid.
fn reconstruct_at(at: vec2<f32>) -> vec4<f32> {
    let dims = layer_dims();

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
    // 1 on each axis (partition of unity).
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    // The texels, clamped to the layer's edge: its recorded content is
    // inset by `BLEED` transparent texels, so outer taps fade into
    // transparency instead of smearing the border.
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
    // Separable collapse: an axis at integer phase keeps only its central
    // pair, renormalised (its outer weights are within a hair of zero), as
    // `resample.rs`'s `weights` does.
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
    for (var j = 0; j < 4; j++) {
        if (wy[j] == 0.0) {
            continue;
        }
        for (var i = 0; i < 4; i++) {
            let weight = wx[i] * wy[j];
            if (weight == 0.0) {
                continue;
            }
            color = color + texel(vec2<f32>(xs[i], ys[j])) * weight;
        }
    }
    return color;
}
