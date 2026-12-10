// Clean static 3D-context & glass-group WGSL shader.
// Concatenated with `warp.wgsl` at compile time. Zero storage buffers, zero
// fragment read-write buffers, zero blocking readbacks.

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
    // Device -> plane local space homography, by rows (`xyz` of `from_dev_0`
    // gives local x, of `from_dev_1` local y, of `from_dev_2` w), for rounded
    // corners and warp.
    // from_dev_0.w > 0.5 enables `owned` half-open filtering.
    from_dev_0: vec4<f32>,
    from_dev_1: vec4<f32>,
    from_dev_2: vec4<f32>,
    // Rounded-corner shape [x, y, w, h] in plane local space.
    shape: vec4<f32>,
    // Clamped corner radii [tl, tr, br, bl].
    radii: vec4<f32>,
    // [filter_mode (0=CatmullRom, 1=Bilinear, 2=Nearest), opacity, blend_flags, edge_count]
    // blend_flags packs `blend_mode (0..=15) | (is_linear ? 64 : 0)`.
    flags: vec4<f32>,
    // [op_mode, group_opacity, warp_lattice_read, has_warp]
    // op_mode:
    //   0 = Over (unused in fs_over)
    //   1 = Standalone Replace (optional blend_mode in flags.z)
    //   2 = Group BackdropPicture
    //   3 = Group FilteredGroup
    //   4 = Group NamedFilteredGroup
    //   5 = Group NamedBackdropPicture
    //   6 = Group MaskedFilteredGroup
    //   7 = Standalone Blend (in fs_replace) / Mask Role Reader (in fs_mask)
    //   8 = Mask Role Picture (in fs_mask)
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
    // The window clear under a root backdrop's run, as stored in the
    // target (zero inside a recording, whose target starts transparent).
    // A root pane replaces what was painted, and the result lies over the
    // clear: with dst already holding the clear, `o·F + (1 − o)·dst` gains
    // `(o − α(o·F))·clear`. Zero for named backdrops, which composite over.
    clear: vec4<f32>,
    // Up to 8 convex polygon edge half-planes:
    //   xy = inward unit normal, z = offset c,
    //   w = 0.0 (AA Original/Near), +1.0 (Split top-left inclusive), -1.0 (Split non-top-left).
    edges: array<vec4<f32>, 8>,
    // The vertical radii beside `radii`, `warp_radius` and `reader_radius`
    // (equal for circular corners).
    radii_y: vec4<f32>,
    warp_radius_y: vec4<f32>,
    reader_radius_y: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: FragmentUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;

@group(1) @binding(0) var dst_tex: texture_2d<f32>;
@group(1) @binding(1) var aux_tex: texture_2d<f32>;
@group(1) @binding(2) var mask_tex: texture_2d<f32>;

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
    // Clamped to the viewport: pixels past it are never drawn, and a
    // fragment reaching far off screen would rely on the guard band.
    let corner = clamp(corners[vid], u.viewport.xy, u.viewport.xy + u.viewport.zw);
    let dev = corner - u.viewport.xy;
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
    // The Jacobian of device -> local, in `Affine`'s layout `[dlx/dx, dly/dx,
    // dlx/dy, dly/dy]`, from the rows: d(lx/lw)/dx = (m00 - lx * m20) / lw, etc.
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
    // `r` holds the horizontal radii, `ry` the vertical ones (equal for a
    // circle).
    let ry = u.radii_y;
    let top_left = vec2<f32>(r.x, ry.x);
    if (r.x > 0.0 && ry.x > 0.0 && point.x < top_left.x && point.y < top_left.y) {
        distance = max(distance, ctx_corner_distance(point, top_left, top_left, j));
    }
    let top_right = vec2<f32>(r.y, ry.y);
    if (r.y > 0.0 && ry.y > 0.0 && point.x > size.x - r.y && point.y < ry.y) {
        distance = max(distance, ctx_corner_distance(point, vec2<f32>(size.x - r.y, ry.y), top_right, j));
    }
    let bottom_right = vec2<f32>(r.z, ry.z);
    if (r.z > 0.0 && ry.z > 0.0 && point.x > size.x - r.z && point.y > size.y - ry.z) {
        distance = max(distance, ctx_corner_distance(point, size - bottom_right, bottom_right, j));
    }
    let bottom_left = vec2<f32>(r.w, ry.w);
    if (r.w > 0.0 && ry.w > 0.0 && point.x < r.w && point.y > size.y - ry.w) {
        distance = max(distance, ctx_corner_distance(point, vec2<f32>(r.w, size.y - ry.w), bottom_left, j));
    }
    return clamp(0.5 - distance, 0.0, 1.0);
}

// `composite.wgsl`'s `corner_distance`: a circle's arc distance when the
// radii are equal, else the ellipse's along its gradient.
fn ctx_corner_distance(point: vec2<f32>, centre: vec2<f32>, radii: vec2<f32>, j: vec4<f32>) -> f32 {
    if (radii.x == radii.y) {
        return ctx_arc_distance(point, centre, radii.x, j);
    }
    let q = (point - centre) / radii;
    let reach = warp_scaled_length(q);
    if (reach <= 0.0) {
        return -1.0e9;
    }
    let g = vec2<f32>(warp_ratio(q.x, reach) / radii.x, warp_ratio(q.y, reach) / radii.y);
    let gradient = warp_scaled_length(g);
    let n = g / gradient;
    let per_pixel = length(vec2<f32>(j.x * n.x + j.y * n.y, j.z * n.x + j.w * n.y));
    return (reach - 1.0) / gradient / per_pixel;
}


fn load_src_texel(coord: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src_tex));
    let local = clamp(coord - vec2<i32>(u.read_base.zw), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(src_tex, local, 0);
}

fn sample_bilinear(at: vec2<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let local = clamp(
        at - u.read_base.zw,
        vec2<f32>(0.5),
        max(dims - vec2<f32>(0.5), vec2<f32>(0.5)),
    );
    // Four loads weighted in f32, not the sampler: the hardware rounds the
    // weights to a few bits of the normalised coordinate `local / dims`,
    // which differs between a texture and a tile of it, so one plane drawn
    // from tiles would not match itself drawn from one texture. Here the
    // weights depend on `at` alone (the tile's offset is a whole texel).
    let p = local - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let last = vec2<i32>(dims) - vec2<i32>(1);
    let i0 = vec2<i32>(base);
    let i1 = min(i0 + vec2<i32>(1), last);
    let top = mix(textureLoad(src_tex, i0, 0), textureLoad(src_tex, vec2<i32>(i1.x, i0.y), 0), f.x);
    let bottom = mix(textureLoad(src_tex, vec2<i32>(i0.x, i1.y), 0), textureLoad(src_tex, i1, 0), f.x);
    return mix(top, bottom, f.y);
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

// One row of four texels of a Catmull-Rom read, weighted in f32.
fn catmull_row(y: i32, xs: vec4<i32>, wx: vec4<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < 4; i = i + 1) {
        if (wx[i] != 0.0) {
            sum = sum + textureLoad(src_tex, vec2<i32>(xs[i], y), 0) * wx[i];
        }
    }
    return sum;
}

fn sample_catmull_rom(at: vec2<f32>) -> vec4<f32> {
    let coord = at - vec2<f32>(0.5);
    let base = floor(coord);
    let f = coord - base;
    let near_x = f.x < 0.01 || f.x > 0.99;
    let near_y = f.y < 0.01 || f.y > 0.99;
    let dims = vec2<f32>(textureDimensions(src_tex));
    let last = dims - vec2<f32>(1.0);
    let ox = u.read_base.z;
    let oy = u.read_base.w;
    let dom = u.read_grid.zw;
    let grid = u.read_grid.xy;
    let min_c = min(max(vec2<f32>(0.0), dom - vec2<f32>(ox, oy)), last);
    let max_c = max(
        min_c,
        min(
            last,
            dom + max(ceil(grid) - vec2<f32>(1.0), vec2<f32>(0.0)) - vec2<f32>(ox, oy),
        ),
    );
    if (near_x && near_y) {
        let local = clamp(vec2<f32>(round(coord)) - vec2<f32>(ox, oy), min_c, max_c);
        return textureLoad(src_tex, vec2<i32>(local), 0);
    }
    let wx = catmull_weights(f.x);
    let wy = catmull_weights(f.y);
    let x0 = clamp(base.x - 1.0 - ox, min_c.x, max_c.x);
    let x1 = clamp(base.x - ox, min_c.x, max_c.x);
    let x2 = clamp(base.x + 1.0 - ox, min_c.x, max_c.x);
    let x3 = clamp(base.x + 2.0 - ox, min_c.x, max_c.x);
    let y0 = clamp(base.y - 1.0 - oy, min_c.y, max_c.y);
    let y1 = clamp(base.y - oy, min_c.y, max_c.y);
    let y2 = clamp(base.y + 1.0 - oy, min_c.y, max_c.y);
    let y3 = clamp(base.y + 2.0 - oy, min_c.y, max_c.y);

    // Sixteen loads weighted in f32, not the sampler's bilinear taps: the
    // hardware rounds a tap's weight to a few bits of the normalised
    // coordinate, which differs between a texture and a tile of it, so a
    // plane read from tiles would not match itself read from one texture.
    // Within 0.01 of a texel centre on an axis, the read along it is the
    // middle two texels alone, in the ratio of their weights (as the taps
    // were).
    var weights_x = wx;
    if (near_x) {
        let s = wx.z / max(wx.y + wx.z, 1.0e-6);
        weights_x = vec4<f32>(0.0, 1.0 - s, s, 0.0);
    }
    var weights_y = wy;
    if (near_y) {
        let s = wy.z / max(wy.y + wy.z, 1.0e-6);
        weights_y = vec4<f32>(0.0, 1.0 - s, s, 0.0);
    }
    let xs = vec4<i32>(vec4<f32>(x0, x1, x2, x3));
    let ys = vec4<i32>(vec4<f32>(y0, y1, y2, y3));
    var acc = vec4<f32>(0.0);
    for (var j = 0; j < 4; j = j + 1) {
        if (weights_y[j] != 0.0) {
            acc = acc + catmull_row(ys[j], xs, weights_x) * weights_y[j];
        }
    }
    return acc;
}

fn reconstruct_texel(at: vec2<f32>) -> vec4<f32> {
    let dom = u.read_grid.zw;
    let grid = u.read_grid.xy;
    let mode = u.flags.x;
    if (mode > 1.5) {
        // Nearest: the texel under `at`, held to the logical grid as the
        // software path holds it (`point` in `sampling.rs`): a pixel an edge's
        // ramp reaches past the box shows the edge texel, its coverage
        // doing the fading.
        let last = dom + max(ceil(grid) - vec2<f32>(1.0), vec2<f32>(0.0));
        let t = clamp(floor(at), dom, last);
        return load_src_texel(vec2<i32>(t));
    }
    let lo = dom + vec2<f32>(0.5);
    let hi = max(dom + grid - vec2<f32>(0.5), lo);
    let clamped = clamp(at, lo, hi);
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
// The coverage of a live warp (its edges and the reader's corners) or of a
// read's near cut at the last sample: 1 without either. `evaluate_sample`
// applies it; a group's masks and a replace take it as coverage instead, as
// the edge coverage is.
var<private> sample_mask: f32 = 1.0;

fn evaluate_sample(centre: vec2<f32>) -> vec4<f32> {
    let colour = evaluate_unmasked(centre);
    return colour * sample_mask;
}

fn evaluate_unmasked(centre: vec2<f32>) -> vec4<f32> {
    sample_owned_hit = true;
    sample_mask = 1.0;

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
            u.warp_radius_y,
        );
        let warped = sample_warp(warp, uv);
        if (warped.z <= 0.0) {
            sample_mask = 0.0;
            return vec4<f32>(0.0);
        }
        let reader = ReaderUniform(u.reader_bounds, u.reader_rows, u.reader_radius, u.reader_radius_y);
        let rmask = warp_reader_mask(warp, reader, uv, warped.xy);
        sample_mask = warped.z * rmask;
        if (sample_mask <= 0.0) {
            sample_mask = 0.0;
            return vec4<f32>(0.0);
        }
        var at: vec2<f32>;
        if (u.op_info.z > 0.5) {
            let source_local = u.warp_layer.xy + warped.xy * u.warp_layer.zw;
            let rel = source_local - u.read_base.xy;
            let w = u.read_w.x * rel.x + u.read_w.y * rel.y + u.read_w.z;
            if (!(w > 0.0)) {
                sample_mask = 0.0;
                return vec4<f32>(0.0);
            }
            at = vec2<f32>(
                u.read_u.w + (u.read_u.x * rel.x + u.read_u.y * rel.y + u.read_u.z) / w,
                u.read_v.w + (u.read_v.x * rel.x + u.read_v.y * rel.y + u.read_v.z) / w,
            );
        } else {
            at = u.read_grid.zw + warped.xy * u.read_grid.xy;
        }
        if (!in_owned(at)) {
            sample_owned_hit = false;
            return vec4<f32>(0.0);
        }
        return hold_premultiplied(reconstruct_texel(at));
    }

    var rel = centre - u.read_base.xy;
    var w = u.read_w.x * rel.x + u.read_w.y * rel.y + u.read_w.z;
    if (u.read_w.w > 0.0) {
        // The read's near cut (`w` at most `read_w.w`) is a straight line in
        // device space, an edge: the part of this pixel in front of it
        // covers, as the software read takes the visible area. A centre past
        // the cut reads at the nearest point on it.
        let g = u.read_w.xy;
        let len = length(g);
        if (len > 0.0) {
            let d = (u.read_w.w - w) / len;
            let cut = clamp(0.5 + d, 0.0, 1.0);
            if (cut <= 0.0) {
                sample_mask = 0.0;
                return vec4<f32>(0.0);
            }
            sample_mask = sample_mask * cut;
            if (d < 0.0) {
                rel = rel + g * (d / len);
                w = u.read_w.w;
            }
        } else if (w > u.read_w.w) {
            sample_mask = 0.0;
            return vec4<f32>(0.0);
        }
    }
    if (!(w > 0.0)) {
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
    if (u.op_info.x > 8.5) {
        return textureLoad(src_tex, vec2<i32>(floor(in.position.xy)), 0);
    }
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
    // A live warp's mask is coverage too: the group's mask holds it.
    let colour = evaluate_unmasked(centre);
    if (!sample_owned_hit || sample_mask <= 0.0) {
        discard;
    }
    return colour * clamp(u.flags.y, 0.0, 1.0);
}

// Writes coverage into R (Reader role) or G (Picture role) for grouped glass.
@fragment
fn fs_mask(in: VertexOutput) -> @location(0) vec4<f32> {
    let centre = in.position.xy + u.viewport.xy;
    var cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
    if (cov <= 0.0) {
        return vec4<f32>(0.0);
    }
    // Check half-open ownership when multipart tiles share a role, and take
    // a live warp's mask (its edges, the reader's frame and corners: a
    // warped plane draws across its whole warp frame) or a near cut's.
    if (u.from_dev_0.w > 0.5 || u.op_info.w > 0.5 || u.read_w.w > 0.0) {
        let _s = evaluate_unmasked(centre);
        if (!sample_owned_hit) {
            return vec4<f32>(0.0);
        }
        cov = cov * sample_mask;
        if (cov <= 0.0) {
            return vec4<f32>(0.0);
        }
    }
    let op = i32(u.op_info.x + 0.5);
    if (op == 7) {
        return vec4<f32>(cov, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(0.0, cov, 0.0, 0.0);
}

// --- Analytic IEC 61966-2-1 sRGB transfer & CSS Compositing 1 §9–11 blending ---

fn linear_to_srgb_channel(l: f32) -> f32 {
    let c = clamp(l, 0.0, 1.0);
    if (c >= 1.0) {
        return 1.0;
    }
    let hi = 1.055 * pow(max(c, 0.0031308), 1.0 / 2.4) - 0.055;
    return clamp(select(hi, c * 12.92, c <= 0.0031308), 0.0, 1.0);
}

fn srgb_to_linear_channel(e: f32) -> f32 {
    let c = clamp(e, 0.0, 1.0);
    if (c >= 1.0) {
        return 1.0;
    }
    let hi = pow((c + 0.055) / 1.055, 2.4);
    return clamp(select(hi, c / 12.92, c <= 0.04045), 0.0, 1.0);
}

fn linear_to_srgb_vec3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(v.r),
        linear_to_srgb_channel(v.g),
        linear_to_srgb_channel(v.b),
    );
}

fn srgb_to_linear_vec3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(v.r),
        srgb_to_linear_channel(v.g),
        srgb_to_linear_channel(v.b),
    );
}

fn blend_hard_light_ch(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) {
        return cb * (2.0 * cs);
    }
    let s2 = 2.0 * cs - 1.0;
    return cb + s2 - cb * s2;
}

fn blend_separable_ch(mode: u32, cb: f32, cs: f32) -> f32 {
    switch mode {
        case 1u: { return cb * cs; }
        case 2u: { return cb + cs - cb * cs; }
        case 3u: { return blend_hard_light_ch(cs, cb); }
        case 4u: { return min(cb, cs); }
        case 5u: { return max(cb, cs); }
        case 6u: {
            if (cb == 0.0) { return 0.0; }
            if (cs == 1.0) { return 1.0; }
            return min(1.0, cb / (1.0 - cs));
        }
        case 7u: {
            if (cb == 1.0) { return 1.0; }
            if (cs == 0.0) { return 0.0; }
            return 1.0 - min(1.0, (1.0 - cb) / cs);
        }
        case 8u: { return blend_hard_light_ch(cb, cs); }
        case 9u: {
            if (cs <= 0.5) {
                return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
            }
            var d: f32;
            if (cb <= 0.25) {
                d = ((16.0 * cb - 12.0) * cb + 4.0) * cb;
            } else {
                d = sqrt(cb);
            }
            return cb + (2.0 * cs - 1.0) * (d - cb);
        }
        case 10u: { return abs(cb - cs); }
        case 11u: { return cb + cs - 2.0 * cb * cs; }
        default: { return cs; }
    }
}

fn blend_lum(c: vec3<f32>) -> f32 {
    return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b;
}

fn blend_sat(c: vec3<f32>) -> f32 {
    return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
}

fn blend_clip_color(c_in: vec3<f32>) -> vec3<f32> {
    var c = c_in;
    let l = blend_lum(c);
    let n = min(min(c.r, c.g), c.b);
    let x = max(max(c.r, c.g), c.b);
    if (n < 0.0) {
        let denom = l - n;
        if (denom > 0.0) {
            c = vec3<f32>(l) + ((c - vec3<f32>(l)) * l) / denom;
        } else {
            c = vec3<f32>(l);
        }
    }
    if (x > 1.0) {
        let denom = x - l;
        if (denom > 0.0) {
            c = vec3<f32>(l) + ((c - vec3<f32>(l)) * (1.0 - l)) / denom;
        } else {
            c = vec3<f32>(l);
        }
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn blend_set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    let d = l - blend_lum(c);
    return blend_clip_color(c + vec3<f32>(d));
}

fn blend_set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    var v = array<f32, 3>(c.r, c.g, c.b);
    var i0 = 0u;
    var i1 = 1u;
    var i2 = 2u;
    if (v[i0] > v[i1]) { let t = i0; i0 = i1; i1 = t; }
    if (v[i1] > v[i2]) { let t = i1; i1 = i2; i2 = t; }
    if (v[i0] > v[i1]) { let t = i0; i0 = i1; i1 = t; }
    var out = array<f32, 3>(0.0, 0.0, 0.0);
    if (v[i2] > v[i0]) {
        out[i1] = ((v[i1] - v[i0]) * s) / (v[i2] - v[i0]);
        out[i2] = s;
    }
    out[i0] = 0.0;
    return vec3<f32>(out[0], out[1], out[2]);
}

fn blend_rgb(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    if (mode == 12u) {
        return blend_set_lum(blend_set_sat(cs, blend_sat(cb)), blend_lum(cb));
    }
    if (mode == 13u) {
        return blend_set_lum(blend_set_sat(cb, blend_sat(cs)), blend_lum(cb));
    }
    if (mode == 14u) {
        return blend_set_lum(cs, blend_lum(cb));
    }
    if (mode == 15u) {
        return blend_set_lum(cb, blend_lum(cs));
    }
    return clamp(
        vec3<f32>(
            blend_separable_ch(mode, cb.r, cs.r),
            blend_separable_ch(mode, cb.g, cs.g),
            blend_separable_ch(mode, cb.b, cs.b),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

// Composites premultiplied `src_raw` (scaled by `eff_cov`) over premultiplied
// `dst` under W3C CSS Compositing 1 §9–11 `blend_mode` in encoded sRGB.
// Unpremultiplies `src_raw` before applying `eff_cov` to avoid precision loss
// at low coverage/opacity.
fn blend_composite(
    dst: vec4<f32>,
    src_raw: vec4<f32>,
    eff_cov: f32,
    blend_mode: u32,
    is_linear: bool,
) -> vec4<f32> {
    let a_raw = clamp(src_raw.a, 0.0, 1.0);
    let as_ = clamp(a_raw * clamp(eff_cov, 0.0, 1.0), 0.0, 1.0);
    if (a_raw <= 0.0 || as_ <= 0.0) {
        return dst;
    }
    let cs_raw = clamp(src_raw.rgb / a_raw, vec3<f32>(0.0), vec3<f32>(1.0));
    let ab = clamp(dst.a, 0.0, 1.0);
    if (ab <= 0.0) {
        if (is_linear && as_ < 0.5 / 255.0) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>(cs_raw * as_, as_);
    }
    let cb_raw = clamp(dst.rgb / ab, vec3<f32>(0.0), vec3<f32>(1.0));
    let cs = select(cs_raw, linear_to_srgb_vec3(cs_raw), is_linear);
    let cb = select(cb_raw, linear_to_srgb_vec3(cb_raw), is_linear);
    let blended = blend_rgb(blend_mode, cb, cs);
    let ao = clamp(as_ + ab - as_ * ab, 0.0, 1.0);
    let rs = cs * as_;
    let rb = cb * ab;
    let ro = clamp(
        (1.0 - ab) * rs + (1.0 - as_) * rb + (as_ * ab) * blended,
        vec3<f32>(0.0),
        vec3<f32>(ao),
    );
    if (is_linear) {
        if (ao < 0.5 / 255.0) {
            return vec4<f32>(0.0);
        }
        let co = clamp(ro / ao, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(srgb_to_linear_vec3(co) * ao, ao);
    }
    return vec4<f32>(ro, ao);
}

@fragment
fn fs_replace(in: VertexOutput) -> @location(0) vec4<f32> {
    let local_px = vec2<i32>(floor(in.position.xy));
    let centre = in.position.xy + u.viewport.xy;
    let op = i32(u.op_info.x + 0.5);
    let blend_bits = u32(max(u.flags.z, 0.0) + 0.5);
    let blend_mode = blend_bits & 63u;
    let is_linear = (blend_bits & 64u) != 0u;

    let dst = textureLoad(dst_tex, local_px, 0);

    if (op == 9) {
        // Pop isolation layer `(C_top, K_top)` onto parent destination `dst`:
        // `C_out = C_top + K_top * dst`.
        let iso_c = textureLoad(src_tex, local_px, 0);
        let keep = clamp(textureLoad(mask_tex, local_px, 0).r, 0.0, 1.0);
        return iso_c + keep * dst;
    }

    if (op == 7) {
        // Standalone RunOp::Blend { mode }.
        let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
        if (cov <= 0.0) {
            discard;
        }
        let colour = evaluate_unmasked(centre);
        let eff_cov = cov * sample_mask * clamp(u.flags.y, 0.0, 1.0);
        if (eff_cov <= 0.0 || !sample_owned_hit) {
            discard;
        }
        return blend_composite(dst, colour, eff_cov, blend_mode, is_linear);
    }

    if (op == 1) {
        // Standalone Replace: o * cov * F + (1 - o * cov) * dst (or blended).
        let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
        if (cov <= 0.0) {
            return dst;
        }
        // A live warp's mask is coverage, as the edges' is: outside it the
        // pane replaces nothing.
        let colour = evaluate_unmasked(centre);
        if (!sample_owned_hit) {
            discard;
        }
        let o = cov * sample_mask * clamp(u.op_info.y, 0.0, 1.0);
        let under = o * max(1.0 - colour.a, 0.0);
        if (blend_mode != 0u) {
            if (o <= 0.0) {
                return dst;
            }
            if (under > 0.0 && u.clear.a > 0.0) {
                let src = o * colour + under * u.clear;
                return blend_composite(dst, src, 1.0, blend_mode, is_linear);
            }
            return blend_composite(dst, colour, o, blend_mode, is_linear);
        }
        return o * colour + (1.0 - o) * dst + under * u.clear;
    }

    // Grouped glass combine (op == 2..=6):
    // src_tex = F (reader sample, unmasked or premultiplied; or R8Unorm mask M for op == 6)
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
    } else if (op == 6) {
        // MaskedFilteredGroup
        let mask = clamp(f.r, 0.0, 1.0);
        value = m * p;
        coverage = mask * r + (m - r) * p.a;
    } else {
        // NamedBackdropPicture (op == 5)
        value = m * p + r * behind * f;
        coverage = m * p.a + r * behind * f.a;
    }

    let keep = 1.0 - opacity * coverage;
    // The clear under what the group replaced (zero for the named modes,
    // whose coverage is the value's alpha).
    let under = opacity * max(coverage - value.a, 0.0);
    if (blend_mode != 0u) {
        if (under > 0.0 && u.clear.a > 0.0) {
            let src = value * opacity + under * u.clear;
            return blend_composite(dst, src, 1.0, blend_mode, is_linear);
        }
        return blend_composite(dst, value, opacity, blend_mode, is_linear);
    }

    return value * opacity + keep * dst + under * u.clear;
}

// Outputs per-pixel destination keep factor `k` in `[0, 1]` to be multiplied
// into an isolation layer's `keep_tex` via hardware blend (`dst * src`).
@fragment
fn fs_keep(in: VertexOutput) -> @location(0) vec4<f32> {
    let local_px = vec2<i32>(floor(in.position.xy));
    let centre = in.position.xy + u.viewport.xy;
    let op = i32(u.op_info.x + 0.5);

    if (op == 9) {
        let k = clamp(textureLoad(src_tex, local_px, 0).r, 0.0, 1.0);
        return vec4<f32>(k, k, k, k);
    }

    if (op == 1) {
        let cov = fragment_edge_coverage(centre) * rounded_coverage(centre);
        if (cov <= 0.0) {
            discard;
        }
        let _colour = evaluate_unmasked(centre);
        if (!sample_owned_hit) {
            discard;
        }
        let o = cov * sample_mask * clamp(u.op_info.y, 0.0, 1.0);
        let k = clamp(1.0 - o, 0.0, 1.0);
        return vec4<f32>(k, k, k, k);
    }

    // Grouped glass combine (op == 2..=6):
    let mask_local = vec2<i32>(floor(centre - u.rect.xy));
    let masks = textureLoad(mask_tex, mask_local, 0);
    let r = clamp(masks.r, 0.0, 1.0);
    let m_raw = clamp(masks.g, 0.0, 1.0);
    if (r <= 0.0 && m_raw <= 0.0) {
        discard;
    }
    let m = max(m_raw, r);
    let f = textureLoad(src_tex, mask_local, 0);
    let p = textureLoad(aux_tex, mask_local, 0);
    let behind = max(1.0 - p.a, 0.0);
    let opacity = clamp(u.op_info.y, 0.0, 1.0);

    var coverage = 0.0;
    if (op == 2 || op == 3) {
        // BackdropPicture / FilteredGroup
        coverage = r + (m - r) * p.a;
    } else if (op == 4) {
        // NamedFilteredGroup
        coverage = m * p.a;
    } else if (op == 6) {
        // MaskedFilteredGroup
        let mask = clamp(f.r, 0.0, 1.0);
        coverage = mask * r + (m - r) * p.a;
    } else {
        // NamedBackdropPicture (op == 5)
        coverage = m * p.a + r * behind * f.a;
    }

    let k = clamp(1.0 - opacity * coverage, 0.0, 1.0);
    return vec4<f32>(k, k, k, k);
}
