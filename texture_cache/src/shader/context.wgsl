// A 3D rendering context: its pieces drawn back to front into a 4×
// multisampled target, shaded once per pixel at the pixel's centre through
// their plane's inverse map (the rasteriser supplies coverage per sample),
// then the resolved target composited one texel per frame pixel.
// `context.rs` does the same on the CPU; keep the two in step.

struct Plane {
    // Rows of the map from offscreen pixels to the plane's layout space.
    u: vec4<f32>,
    v: vec4<f32>,
    w: vec4<f32>,
    // Where the texture lies in the plane's layout space: x, y, width, height.
    bounds: vec4<f32>,
    // The plane's box in the same space.
    content: vec4<f32>,
    // The box's corner radii: top-left, top-right, bottom-right, bottom-left.
    radii: vec4<f32>,
    // Opacity, the offscreen target's width and height, and the kernel:
    // 0 for Catmull-Rom, 1 for one bilinear tap (`FilterQuality::shader_mode`).
    extra: vec4<f32>,
    // For a tile (or a surface of part of a layer): where its texture lies in
    // the layer's texel grid, `bounds` being the layer's; see
    // `composite.wgsl`'s `window`. Zero size for a texture that is all of
    // `bounds`.
    window: vec4<f32>,
    // Texels per unit of the layer: computed once, on the CPU, as
    // `context.rs` computes them.
    per_unit: vec4<f32>,
}

@group(0) @binding(0) var plane_texture: texture_2d<f32>;
@group(0) @binding(1) var plane_sampler: sampler;
@group(0) @binding(2) var<uniform> plane: Plane;

@vertex
fn vs_piece(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> {
    let size = plane.extra.yz;
    return vec4<f32>(position.x / size.x * 2.0 - 1.0, 1.0 - position.y / size.y * 2.0, 0.0, 1.0);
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

// What the box's rounded corners take away at `local` (the plane's layout
// space), as a factor on the rasteriser's straight-edge coverage: 1 outside
// every corner's square, else the rounded coverage over the straight
// edges' own, both measured along their normals through the Jacobian
// `(gx, gy)` (the gradients of local x and y over device pixels).
// `geometry::corner_coverage` is the same; keep the two in step.
fn corner_coverage(local: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> f32 {
    let size = plane.content.zw;
    let p = local - plane.content.xy;
    let r = plane.radii;
    var arc = -3.4e38;
    // top-left, top-right, bottom-right, bottom-left
    let radius = array<f32, 4>(r.x, r.y, r.z, r.w);
    let centre = array<vec2<f32>, 4>(
        vec2<f32>(r.x, r.x),
        vec2<f32>(size.x - r.y, r.y),
        vec2<f32>(size.x - r.z, size.y - r.z),
        vec2<f32>(r.w, size.y - r.w),
    );
    let within = array<bool, 4>(
        p.x < r.x && p.y < r.x,
        p.x > size.x - r.y && p.y < r.y,
        p.x > size.x - r.z && p.y > size.y - r.z,
        p.x < r.w && p.y > size.y - r.w,
    );
    var any = false;
    for (var i = 0; i < 4; i = i + 1) {
        if (radius[i] > 0.0 && within[i]) {
            let away = p - centre[i];
            let reach = scaled_length(away);
            if (reach > 0.0) {
                let n = vec2<f32>(ratio(away.x, reach), ratio(away.y, reach));
                let per_pixel = length(n.x * gx + n.y * gy);
                if (per_pixel > 0.0) {
                    arc = max(arc, (reach - radius[i]) / per_pixel);
                    any = true;
                }
            }
        }
    }
    if (!any) {
        return 1.0;
    }
    let across = vec2<f32>(length(gx), length(gy));
    let sides_v = max(-p, p - size) / across;
    let sides = max(sides_v.x, sides_v.y);
    let straight = clamp(0.5 - sides, 0.0, 1.0);
    let rounded = clamp(0.5 - max(sides, arc), 0.0, 1.0);
    if (straight > 0.0) {
        return rounded / straight;
    }
    return 0.0;
}

// The layer's size in texels: the whole layer's, which this texture may be
// a tile of.
fn layer_dims() -> vec2<f32> {
    if (plane.window.z > 0.0) {
        return plane.window.zw;
    }
    return vec2<f32>(textureDimensions(plane_texture));
}

// One texel of the layer, by its integer coordinate in the layer's grid,
// read from this texture: clamped to its edge.
fn texel(at: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(plane_texture));
    let local = vec2<i32>(at - plane.window.xy);
    return textureLoad(plane_texture, clamp(local, vec2<i32>(0), dims - vec2<i32>(1)), 0);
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

// `composite.wgsl`'s `reconstruct`, verbatim but for the texture and
// uniform it reads; keep the two in step.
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
    return reconstruct_at(uv * layer_dims());
}

// `reconstruct` at `at`, in texels of the layer's grid.
fn reconstruct_at(at: vec2<f32>) -> vec4<f32> {
    let dims = layer_dims();

    // The cheap tiers: one bilinear tap, clamped to the texel centres so the
    // tap never reaches past the layer's edge.
    if (plane.extra.w > 0.5) {
        return tap(clamp(at, vec2<f32>(0.5), dims - vec2<f32>(0.5)));
    }

    // Continuous texel coordinate; texel centres sit at integers.
    let coord = at - vec2<f32>(0.5);
    let base = floor(coord);
    let f = coord - base;

    // Per-axis integer-phase test (texel grid aligned to device pixels).
    let near_x = f.x < 0.01 || f.x > 0.99;
    let near_y = f.y < 0.01 || f.y > 0.99;
    let last = ceil(dims) - vec2<f32>(1.0);

    // Fully snapped / at rest: one texel maps to one device pixel.
    if (near_x && near_y) {
        return texel(clamp(round(coord), vec2<f32>(0.0), last));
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
        clamp(base.x - 1.0, 0.0, last.x),
        clamp(base.x, 0.0, last.x),
        clamp(base.x + 1.0, 0.0, last.x),
        clamp(base.x + 2.0, 0.0, last.x),
    );
    let ys = array<f32, 4>(
        clamp(base.y - 1.0, 0.0, last.y),
        clamp(base.y, 0.0, last.y),
        clamp(base.y + 1.0, 0.0, last.y),
        clamp(base.y + 2.0, 0.0, last.y),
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

@fragment
fn fs_piece(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec3<f32>(position.xy, 1.0);
    let x = dot(plane.u.xyz, p);
    let y = dot(plane.v.xyz, p);
    let w = dot(plane.w.xyz, p);
    if (w <= 0.0) {
        discard;
    }
    let local = vec2<f32>(x, y) / w;
    // The Jacobian of the projective map, per pixel: one device pixel is as
    // many units across as the faster of the two coordinates moves.
    let gx = (plane.u.xy * w - x * plane.w.xy) / (w * w);
    let gy = (plane.v.xy * w - y * plane.w.xy) / (w * w);
    let colour = reconstruct_at((local - plane.bounds.xy) * plane.per_unit.xy);
    return colour * (plane.extra.x * corner_coverage(local, gx, gy));
}

struct Blit {
    // The offscreen target's origin in the frame's pixels.
    origin: vec4<f32>,
}

@group(0) @binding(0) var resolved: texture_2d<f32>;
@group(0) @binding(2) var<uniform> blit: Blit;

@vertex
fn vs_blit(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole frame; the scissor keeps the context.
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_blit(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(floor(position.xy - blit.origin.xy));
    return textureLoad(resolved, texel, 0);
}
