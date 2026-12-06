// Clean static 3D-context & glass-group WGSL shader.
// Concatenated with `warp.wgsl` at compile time. Zero storage buffers, zero
// fragment read-write buffers (WebGL2/GLES safe), zero blocking readbacks.

struct FragmentUniform {
    // [x0, y0, x1, y1] in global device pixels (expanded by 1 px for AA).
    rect: vec4<f32>,
    // [grid_x, grid_y, target_w, target_h].
    viewport: vec4<f32>,
    // Projective device -> source texel ReadMap rows (relative to read_base.xy).
    // .w carries source.x (in read_u), source.y (in read_v), and near-cut w_limit (in read_w).
    read_u: vec4<f32>,
    read_v: vec4<f32>,
    read_w: vec4<f32>,
    // [pixel_origin_x, pixel_origin_y, offset_x, offset_y]
    read_base: vec4<f32>,
    // [grid_w, grid_h, domain_x, domain_y]
    read_grid: vec4<f32>,
    // Optional half-open ownership bounds [ox0, oy0, ox1, oy1] in source texels
    // (active when from_dev_0.w > 0.5, for multipart F/G/tiled sample families).
    owned: vec4<f32>,
    // Device -> plane local space homography rows (for rounded corners & warp).
    // from_dev_0.w > 0.5 enables `owned` half-open filtering.
    from_dev_0: vec4<f32>,
    from_dev_1: vec4<f32>,
    from_dev_2: vec4<f32>,
    // Rounded-corner shape [x, y, w, h] in plane local space.
    shape: vec4<f32>,
    // Clamped corner radii [tl, tr, br, bl].
    radii: vec4<f32>,
    // [filter_mode (0=CatmullRom, 1=Bilinear, 2=Nearest), opacity, _unused, edge_count]
    flags: vec4<f32>,
    // [op_mode, group_opacity, has_outside, has_warp]
    // op_mode:
    //   0 = Over (unused in fs_over)
    //   1 = Standalone Replace
    //   2 = Group BackdropPicture
    //   3 = Group FilteredGroup
    //   4 = Group NamedFilteredGroup
    //   5 = Group NamedBackdropPicture
    //   6 = Underlay (src + (1 - src.a) * dst)
    //   7 = Mask Role Reader (writes cov to R)
    //   8 = Mask Role Picture (writes cov to G)
    op_info: vec4<f32>,
    // Genie warp uniforms (matching `warp.wgsl`).
    warp_phases: vec4<f32>,
    warp_curve: vec4<f32>,
    warp_extent: vec4<f32>,
    warp_inset_span: vec4<f32>,
    warp_radius: vec4<f32>,
    // [layer_x, layer_y, layer_w, layer_h] for converting local plane coords to warp UV.
    warp_layer: vec4<f32>,
    // Optional warp reader subdomain.
    reader_bounds: vec4<f32>,
    reader_rows: vec4<f32>,
    reader_radius: vec4<f32>,
    // Up to 8 convex polygon edge half-planes:
    //   xy = inward unit normal, z = offset c,
    //   w = 0.0 (AA Original/Near), +1.0 (Split top-left inclusive), -1.0 (Split non-top-left).
    edges: array<vec4<f32>, 8>,
}

@group(0) @binding(0) var<uniform> u: FragmentUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;

@group(1) @binding(0) var dst_tex: texture_2d<f32>;
@group(1) @binding(1) var aux_tex: texture_2d<f32>;
@group(1) @binding(2) var mask_tex: texture_2d<f32>;
@group(1) @binding(3) var outside_tex: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(u.rect.x, u.rect.y),
        vec2<f32>(u.rect.z, u.rect.y),
        vec2<f32>(u.rect.x, u.rect.w),
        vec2<f32>(u.rect.z, u.rect.y),
        vec2<f32>(u.rect.z, u.rect.w),
        vec2<f32>(u.rect.x, u.rect.w),
    );
    let dev = corners[vid] - u.viewport.xy;
    let ndc_x = (dev.x / u.viewport.z) * 2.0 - 1.0;
    let ndc_y = 1.0 - (dev.y / u.viewport.w) * 2.0;
    var out: VertexOutput;
    out.position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    return out;
}

fn fragment_edge_coverage(centre: vec2<f32>) -> f32 {
    let count = u32(u.flags.w);
    var cov = 1.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let e = u.edges[i];
        let d = e.x * centre.x + e.y * centre.y + e.z;
        if (e.w == 0.0) {
            cov = cov * clamp(0.5 + d, 0.0, 1.0);
            if (cov <= 0.0) {
                return 0.0;
            }
        } else if (e.w > 0.0) {
            if (!(d >= 0.0)) {
                return 0.0;
            }
        } else {
            if (!(d > 0.0)) {
                return 0.0;
            }
        }
    }
    return cov;
}

fn dev_to_local(centre: vec2<f32>) -> vec3<f32> {
    let lx = u.from_dev_0.x * centre.x + u.from_dev_0.y * centre.y + u.from_dev_0.z;
    let ly = u.from_dev_1.x * centre.x + u.from_dev_1.y * centre.y + u.from_dev_1.z;
    let lw = u.from_dev_2.x * centre.x + u.from_dev_2.y * centre.y + u.from_dev_2.z;
    if (!(lw > 0.0)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return vec3<f32>(lx / lw, ly / lw, lw);
}

fn local_jacobian(centre: vec2<f32>, local: vec2<f32>, lw: f32) -> vec4<f32> {
    // d(lx/lw)/dx = (m00 - local.x * m20) / lw, etc.
    let inv_w = 1.0 / lw;
    let jx = (u.from_dev_0.x - local.x * u.from_dev_2.x) * inv_w;
    let jy = (u.from_dev_1.x - local.y * u.from_dev_2.x) * inv_w;
    let jz = (u.from_dev_0.y - local.x * u.from_dev_2.y) * inv_w;
    let jw = (u.from_dev_1.y - local.y * u.from_dev_2.y) * inv_w;
    return vec4<f32>(jx, jy, jz, jw);
}

fn ctx_on_screen(v: vec2<f32>, j: vec4<f32>, det: f32) -> vec2<f32> {
    return vec2<f32>(j.w * v.x - j.z * v.y, -j.y * v.x + j.x * v.y) / det;
}

fn ctx_side_distance(
    point: vec2<f32>,
    start: vec2<f32>,
    end: vec2<f32>,
    j: vec4<f32>,
    det: f32,
) -> f32 {
    let side = ctx_on_screen(end - start, j, det);
    let away = ctx_on_screen(point - start, j, det);
    let extent = warp_scaled_length(side);
    var along = 0.0;
    if (extent > 0.0) {
        let unit = vec2<f32>(warp_ratio(side.x, extent), warp_ratio(side.y, extent));
        along = clamp(warp_ratio(dot(away, unit), extent), 0.0, 1.0);
    }
    return warp_scaled_length(away - along * side);
}

fn ctx_arc_distance(point: vec2<f32>, centre: vec2<f32>, radius: f32, j: vec4<f32>) -> f32 {
    let away = point - centre;
    let reach = warp_scaled_length(away);
    if (reach <= 0.0) {
        return -1.0e9;
    }
    let n = vec2<f32>(warp_ratio(away.x, reach), warp_ratio(away.y, reach));
    let per_pixel = length(vec2<f32>(j.x * n.x + j.y * n.y, j.z * n.x + j.w * n.y));
    return (reach - radius) / per_pixel;
}

fn rounded_coverage(centre: vec2<f32>) -> f32 {
    if (all(u.radii == vec4<f32>(0.0))) {
        return 1.0;
    }
    let loc = dev_to_local(centre);
    if (loc.z <= 0.0) {
        return 0.0;
    }
    let point = loc.xy - u.shape.xy;
    let size = u.shape.zw;
    let r = u.radii;
    let j = local_jacobian(centre, loc.xy, loc.z);
    let det = j.x * j.w - j.y * j.z;
    if (det == 0.0 || (bitcast<u32>(det) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    let across = vec2<f32>(length(j.xz), length(j.yw));
    let sides = max(-point, point - size) / across;
    var distance = max(sides.x, sides.y);
    if (distance > 0.0) {
        distance = min(
            min(
                ctx_side_distance(point, vec2<f32>(0.0), vec2<f32>(size.x, 0.0), j, det),
                ctx_side_distance(point, vec2<f32>(size.x, 0.0), size, j, det),
            ),
            min(
                ctx_side_distance(point, size, vec2<f32>(0.0, size.y), j, det),
                ctx_side_distance(point, vec2<f32>(0.0, size.y), vec2<f32>(0.0), j, det),
            ),
        );
    }
    let top_left = vec2<f32>(r.x, r.x);
    if (r.x > 0.0 && point.x < top_left.x && point.y < top_left.y) {
        distance = max(distance, ctx_arc_distance(point, top_left, r.x, j));
    }
    let top_right = vec2<f32>(size.x - r.y, r.y);
    if (r.y > 0.0 && point.x > top_right.x && point.y < top_right.y) {
        distance = max(distance, ctx_arc_distance(point, top_right, r.y, j));
    }
    let bottom_right = size - vec2<f32>(r.z);
    if (r.z > 0.0 && point.x > bottom_right.x && point.y > bottom_right.y) {
        distance = max(distance, ctx_arc_distance(point, bottom_right, r.z, j));
    }
    let bottom_left = vec2<f32>(r.w, size.y - r.w);
    if (r.w > 0.0 && point.x < bottom_left.x && point.y > bottom_left.y) {
        distance = max(distance, ctx_arc_distance(point, bottom_left, r.w, j));
    }
    return clamp(0.5 - distance, 0.0, 1.0);
}

fn load_src_texel(coord: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src_tex));
    let local = clamp(coord - vec2<i32>(u.read_base.zw), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(src_tex, local, 0);
}

fn sample_bilinear(at: vec2<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let local = clamp(at - u.read_base.zw, vec2<f32>(0.5), dims - vec2<f32>(0.5));
    return textureSampleLevel(src_tex, src_sampler, local / dims, 0.0);
}

fn catmull_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

fn catmull_row(v: f32, ux: vec3<f32>, wx: vec3<f32>) -> vec4<f32> {
    var sum = textureSampleLevel(src_tex, src_sampler, vec2<f32>(ux.y, v), 0.0) * wx.y;
    if (wx.x != 0.0) {
        sum = sum + textureSampleLevel(src_tex, src_sampler, vec2<f32>(ux.x, v), 0.0) * wx.x;
    }
    if (wx.z != 0.0) {
        sum = sum + textureSampleLevel(src_tex, src_sampler, vec2<f32>(ux.z, v), 0.0) * wx.z;
    }
    return sum;
}

fn sample_catmull_rom(at: vec2<f32>) -> vec4<f32> {
    let coord = at - vec2<f32>(0.5);
    let base = floor(coord);
    let f = coord - base;
    let near_x = f.x < 0.01 || f.x > 0.99;
    let near_y = f.y < 0.01 || f.y > 0.99;
    if (near_x && near_y) {
        return load_src_texel(vec2<i32>(round(coord)));
    }
    let wx = catmull_weights(f.x);
    let wy = catmull_weights(f.y);
    let dims = vec2<f32>(textureDimensions(src_tex));
    let last = dims - vec2<f32>(1.0);
    let ox = u.read_base.z;
    let oy = u.read_base.w;
    let x0 = clamp(base.x - 1.0 - ox, 0.0, last.x);
    let x1 = clamp(base.x - ox, 0.0, last.x);
    let x2 = clamp(base.x + 1.0 - ox, 0.0, last.x);
    let x3 = clamp(base.x + 2.0 - ox, 0.0, last.x);
    let y0 = clamp(base.y - 1.0 - oy, 0.0, last.y);
    let y1 = clamp(base.y - oy, 0.0, last.y);
    let y2 = clamp(base.y + 1.0 - oy, 0.0, last.y);
    let y3 = clamp(base.y + 2.0 - oy, 0.0, last.y);

    var wx0 = wx.x;
    var wx12 = wx.y + wx.z;
    var wx3 = wx.w;
    let sx = wx.z / max(wx12, 1.0e-6);
    if (near_x) {
        wx0 = 0.0;
        wx12 = 1.0;
        wx3 = 0.0;
    }
    var wy0 = wy.x;
    var wy12 = wy.y + wy.z;
    var wy3 = wy.w;
    let sy = wy.z / max(wy12, 1.0e-6);
    if (near_y) {
        wy0 = 0.0;
        wy12 = 1.0;
        wy3 = 0.0;
    }

    let ux = (vec3<f32>(x0, mix(x1, x2, sx), x3) + vec3<f32>(0.5)) / dims.x;
    let uy = (vec3<f32>(y0, mix(y1, y2, sy), y3) + vec3<f32>(0.5)) / dims.y;
    let wxs = vec3<f32>(wx0, wx12, wx3);
    var acc = vec4<f32>(0.0);
    if (wy0 != 0.0) {
        acc = acc + catmull_row(uy.x, ux, wxs) * wy0;
    }
    acc = acc + catmull_row(uy.y, ux, wxs) * wy12;
    if (wy3 != 0.0) {
        acc = acc + catmull_row(uy.z, ux, wxs) * wy3;
    }
    return acc;
}

fn reconstruct_texel(at: vec2<f32>) -> vec4<f32> {
    let dom = u.read_grid.zw;
    let grid = u.read_grid.xy;
    let mode = u.flags.x;
    if (mode > 1.5) {
        // Nearest: transparent outside the logical grid.
        let t = floor(at);
        if (t.x < dom.x || t.y < dom.y || t.x >= dom.x + ceil(grid.x) || t.y >= dom.y + ceil(grid.y)) {
            return vec4<f32>(0.0);
        }
        return load_src_texel(vec2<i32>(t));
    }
    let clamped = clamp(at, dom + vec2<f32>(0.5), dom + grid - vec2<f32>(0.5));
    if (mode > 0.5) {
        return sample_bilinear(clamped);
    }
    return sample_catmull_rom(clamped);
}

fn hold_premultiplied(colour: vec4<f32>) -> vec4<f32> {
    let a = clamp(colour.a, 0.0, 1.0);
    return vec4<f32>(clamp(colour.rgb, vec3<f32>(0.0), vec3<f32>(a)), a);
}

fn in_owned(at: vec2<f32>) -> bool {
    if (u.from_dev_0.w <= 0.5) {
        return true;
    }
    return at.x >= u.owned.x && at.x < u.owned.z && at.y >= u.owned.y && at.y < u.owned.w;
}

// Evaluates plane's premultiplied linear sample at `centre`.
// Sets `sample_owned_hit = false` if rejected by `owned` half-open bounds.
var<private> sample_owned_hit: bool = true;

fn evaluate_sample(centre: vec2<f32>) -> vec4<f32> {
    sample_owned_hit = true;

    if (u.op_info.w > 0.5) {
        // Genie warp path.
        let loc = dev_to_local(centre);
        if (loc.z <= 0.0) {
            return vec4<f32>(0.0);
        }
        let uv = (loc.xy - u.warp_layer.xy) / u.warp_layer.zw;
        let warp = WarpUniform(
            u.warp_phases,
            u.warp_curve,
            u.warp_extent,
            u.warp_inset_span,
            u.warp_radius,
        );
        let warped = sample_warp(warp, uv);
        if (warped.z <= 0.0) {
            return vec4<f32>(0.0);
        }
        let reader = ReaderUniform(u.reader_bounds, u.reader_rows, u.reader_radius);
        let rmask = warp_reader_mask(warp, reader, uv, warped.xy);
        let mask = warped.z * rmask;
        if (mask <= 0.0) {
            return vec4<f32>(0.0);
        }
        let at = u.read_grid.zw + warped.xy * u.read_grid.xy;
        if (!in_owned(at)) {
            sample_owned_hit = false;
            return vec4<f32>(0.0);
        }
        return hold_premultiplied(reconstruct_texel(at)) * mask;
    }

    let rel = centre - u.read_base.xy;
    let w = u.read_w.x * rel.x + u.read_w.y * rel.y + u.read_w.z;
    if (!(w > 0.0) || (u.read_w.w > 0.0 && w > u.read_w.w)) {
        return vec4<f32>(0.0);
    }
    let at = vec2<f32>(
        u.read_u.w + (u.read_u.x * rel.x + u.read_u.y * rel.y + u.read_u.z) / w,
        u.read_v.w + (u.read_v.x * rel.x + u.read_v.y * rel.y + u.read_v.z) / w,
    );
    if (!in_owned(at)) {
        sample_owned_hit = false;
        return vec4<f32>(0.0);
    }
    return hold_premultiplied(reconstruct_texel(at));
}

@fragment
fn fs_over(in: VertexOutput) -> @location(0) vec4<f32> {
    let centre = in.position.xy + u.viewport.xy;
    let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
    if (cov <= 0.0) {
        return vec4<f32>(0.0);
    }
    let colour = evaluate_sample(centre);
    if (!sample_owned_hit) {
        discard;
    }
    return colour * (cov * clamp(u.flags.y, 0.0, 1.0));
}

// Writes unmasked premultiplied linear sample wherever fragment coverage > 0
// (used to populate grouped glass F/P scratch textures without squaring cov).
@fragment
fn fs_sample_unmasked(in: VertexOutput) -> @location(0) vec4<f32> {
    let centre = in.position.xy + u.viewport.xy;
    let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
    if (cov <= 0.0) {
        discard;
    }
    let colour = evaluate_sample(centre);
    if (!sample_owned_hit) {
        discard;
    }
    return colour * clamp(u.flags.y, 0.0, 1.0);
}

// Writes coverage into R (Reader role) or G (Picture role) for grouped glass.
@fragment
fn fs_mask(in: VertexOutput) -> @location(0) vec4<f32> {
    let centre = in.position.xy + u.viewport.xy;
    let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
    if (cov <= 0.0) {
        return vec4<f32>(0.0);
    }
    // Check half-open ownership when multipart tiles share a role.
    if (u.from_dev_0.w > 0.5) {
        let _s = evaluate_sample(centre);
        if (!sample_owned_hit) {
            return vec4<f32>(0.0);
        }
    }
    let op = i32(u.op_info.x + 0.5);
    if (op == 7) {
        return vec4<f32>(cov, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(0.0, cov, 0.0, 0.0);
}

@fragment
fn fs_replace(in: VertexOutput) -> @location(0) vec4<f32> {
    let local_px = vec2<i32>(floor(in.position.xy));
    let centre = in.position.xy + u.viewport.xy;
    let op = i32(u.op_info.x + 0.5);

    if (op == 6) {
        // Scope-opening underlay: src over dst.
        let s = textureLoad(src_tex, local_px, 0);
        let under = textureLoad(dst_tex, local_px, 0);
        return s + max(1.0 - s.a, 0.0) * under;
    }

    let dst = textureLoad(dst_tex, local_px, 0);

    if (op == 1) {
        // Standalone Replace: o * cov * F + (1 - o * cov) * dst.
        let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
        if (cov <= 0.0) {
            return dst;
        }
        let colour = evaluate_sample(centre);
        if (!sample_owned_hit) {
            discard;
        }
        let o = cov * clamp(u.op_info.y, 0.0, 1.0);
        return o * colour + (1.0 - o) * dst;
    }

    // Grouped glass combine (op == 2..=5):
    // src_tex = F (reader sample, unmasked or premultiplied)
    // aux_tex = P (picture/G sample)
    // mask_tex = (r_cov, m_cov, 0, 0) in target-relative bbox coords
    let mask_local = vec2<i32>(floor(centre - u.rect.xy));
    let masks = textureLoad(mask_tex, mask_local, 0);
    let r = clamp(masks.r, 0.0, 1.0);
    let m_raw = clamp(masks.g, 0.0, 1.0);
    if (r <= 0.0 && m_raw <= 0.0) {
        return dst;
    }
    let m = max(m_raw, r);
    let f = textureLoad(src_tex, mask_local, 0);
    let p = textureLoad(aux_tex, mask_local, 0);
    let behind = max(1.0 - p.a, 0.0);
    let opacity = clamp(u.op_info.y, 0.0, 1.0);

    var value = vec4<f32>(0.0);
    var coverage = 0.0;
    if (op == 2) {
        // BackdropPicture
        value = m * p + r * behind * f;
        coverage = r + (m - r) * p.a;
    } else if (op == 3) {
        // FilteredGroup
        value = m * p;
        coverage = r + (m - r) * p.a;
    } else if (op == 4) {
        // NamedFilteredGroup
        value = m * p;
        coverage = m * p.a;
    } else {
        // NamedBackdropPicture (op == 5)
        value = m * p + r * behind * f;
        coverage = m * p.a + r * behind * f.a;
    }

    let keep = 1.0 - opacity * coverage;
    var source = value * opacity;
    if (u.op_info.z > 0.5 && (op == 2 || op == 3)) {
        let outside = textureLoad(outside_tex, local_px, 0);
        let gap = max(coverage - value.a, 0.0) * opacity;
        source = source + gap * outside;
    }
    return source + keep * dst;
}
