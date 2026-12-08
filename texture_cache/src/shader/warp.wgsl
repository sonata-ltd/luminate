// Shared approved inverse-genie arithmetic: legacy composite and run Stage S.
struct WarpUniform {
    phases: vec4<f32>,
    curve: vec4<f32>,
    extent: vec4<f32>,
    inset_span: vec4<f32>,
    // Horizontal and vertical corner radii (equal for a circle).
    radius: vec4<f32>,
    radius_y: vec4<f32>,
}

struct ReaderUniform {
    bounds: vec4<f32>,
    rows: vec4<f32>,
    radius: vec4<f32>,
    radius_y: vec4<f32>,
}

// The same destination-space corner kernel on an authored subdomain of
// the original source. The inverse warp and its anchor remain unchanged.
fn warp_reader_mask(warp: WarpUniform, reader: ReaderUniform, uv: vec2<f32>, source_uv: vec2<f32>) -> f32 {
    if (reader.rows.z == 0.0) { return 1.0; }
    if (reader.rows.y <= reader.rows.x) { return 0.0; }
    let inset = warp.inset_span.xy;
    let span = warp.inset_span.zw;
    var p = (uv - inset) / span;
    var source = (source_uv - inset) / span;
    if (warp.curve.z > 0.5) { p.x = 1.0 - p.x; source.x = 1.0 - source.x; }
    if (warp.curve.w > 0.5) { p.y = 1.0 - p.y; source.y = 1.0 - source.y; }
    if (any(source < reader.bounds.xy) || any(source > reader.bounds.zw)) { return 0.0; }
    let along = clamp(1.0 - p.y, 0.0, 1.0);
    let u_along = 1.0 - along;
    let bend = 3.0 * u_along * u_along * along * warp.curve.x
             + 3.0 * u_along * along * along * warp.curve.y
             + along * along * along;
    let w = 1.0 - warp.phases.x * bend * (1.0 - warp.phases.z);
    let width_px = (reader.bounds.z - reader.bounds.x) * w * warp.extent.x;
    let dl = (p.x - reader.bounds.x * w) * warp.extent.x;
    let dr = (reader.bounds.z * w - p.x) * warp.extent.x;
    let dt = (p.y - reader.rows.x) * warp.extent.y;
    let db = (reader.rows.y - p.y) * warp.extent.y;
    let corner = warp_corner(reader.radius, reader.radius_y, dl <= dr, dt <= db);
    let limit = 0.5 * vec2<f32>(width_px, (reader.rows.y - reader.rows.x) * warp.extent.y);
    return warp_corner_mask(dl, dr, dt, db, corner, limit);
}

fn warp_scaled_length(v: vec2<f32>) -> f32 {
    let m = max(abs(v.x), abs(v.y));
    if (m == 0.0 || (bitcast<u32>(m) & 0x7f800000u) == 0x7f800000u) {
        return m;
    }
    let u = vec2<f32>(warp_ratio(v.x, m), warp_ratio(v.y, m));
    return m * sqrt(u.x * u.x + u.y * u.y);
}

fn warp_ratio(x: f32, y: f32) -> f32 {
    if (abs(y) > 1.8446744e19) {
        return (x * 5.421011e-20) / (y * 5.421011e-20);
    }
    return x / y;
}

fn warp_corner_alpha(dl: f32, dr: f32, dt: f32, db: f32, r: f32) -> f32 {
    if (r <= 0.0) {
        return 1.0;
    }

    let dx = min(dl, dr);
    let dy = min(dt, db);
    if (dx >= r || dy >= r) {
        return 1.0;
    }

    let reach = warp_scaled_length(vec2<f32>(r - dx, r - dy));

    return clamp(r - reach + 0.5, 0.0, 1.0);
}

// The radii `(rx, ry)` of the corner nearest a pixel, in anchor space:
// `left` and `top` say which edges it is closer to. The radii are in
// iced's order there, top-left first; `warp::Genie::anchor_corners` put
// them there.
fn warp_corner(rx: vec4<f32>, ry: vec4<f32>, left: bool, top: bool) -> vec2<f32> {
    if (top) {
        return select(vec2<f32>(rx.y, ry.y), vec2<f32>(rx.x, ry.x), left);
    }
    return select(vec2<f32>(rx.z, ry.z), vec2<f32>(rx.w, ry.w), left);
}

// The mask of `corner`, clamped to half the visible shape `limit`: a
// circle by the smaller half (as it always was), an ellipse along each
// axis, its distance `(1 - |q|) / |grad |q||` with `q` the offset from the
// centre over the radii.
fn warp_corner_mask(dl: f32, dr: f32, dt: f32, db: f32, corner: vec2<f32>, limit: vec2<f32>) -> f32 {
    if (corner.x == corner.y) {
        return warp_corner_alpha(dl, dr, dt, db, min(corner.x, min(limit.x, limit.y)));
    }
    let r = min(corner, limit);
    let dx = min(dl, dr);
    let dy = min(dt, db);
    if (r.x <= 0.0 || r.y <= 0.0 || dx >= r.x || dy >= r.y) {
        return 1.0;
    }
    let q = vec2<f32>(r.x - dx, r.y - dy) / r;
    let reach = warp_scaled_length(q);
    if (reach <= 0.0) {
        return 1.0;
    }
    let gradient = warp_scaled_length(q / r) / reach;
    return clamp((1.0 - reach) / gradient + 0.5, 0.0, 1.0);
}


// The inverse genie: which source texel this destination pixel shows, with
// `z` set when there is one. The Rust side of the same arithmetic is
// `warp::Genie::source`, which is where it is tested.
//
// The row is found first because the row's width depends on it, which is
// what keeps this closed-form: one cube and two divides, no iteration.
fn sample_warp_geometry(warp: WarpUniform, uv: vec2<f32>) -> vec4<f32> {
    let k = warp.phases.x;
    let s = warp.phases.y;

    // Fully open is the overwhelmingly common case and is exactly identity.
    if (k <= 0.0 && s <= 0.0) {
        return vec4<f32>(uv, 1.0, 1.0);
    }
    // Fully collapsed, everything has been drawn through the anchor. The
    // map still admits the one row *at* the anchor, a line of no height
    // that a pixel centre in the padding can land on exactly.
    if (s >= 1.0) {
        return vec4<f32>(0.0);
    }


    // Into the content's frame, then into anchor space, where the corner
    // it collapses into is the origin. The frame is the content's own
    // rectangle, not the padded texture: that is the corner the API names.
    let inset = vec2<f32>(warp.inset_span.x, warp.inset_span.y);
    let span = vec2<f32>(warp.inset_span.z, warp.inset_span.w);
    var p = (uv - inset) / span;
    if (warp.curve.z > 0.5) { p.x = 1.0 - p.x; }
    if (warp.curve.w > 0.5) { p.y = 1.0 - p.y; }

    // The row's width comes straight from the destination row. `1 - y` is
    // how far along the travel path it sits, which is what makes the neck
    // sweep. The cubic is the side curve — the Bézier through
    // `(0, curve_in, curve_out, 1)`, which at its defaults is the smoothstep
    // and so the reference's own curve. This is `warp::bend`; keep the two
    // in step. Rows converge on `warp_target_width`, not on a point.
    let along = clamp(1.0 - p.y, 0.0, 1.0);
    let u_along = 1.0 - along;
    let bend = 3.0 * u_along * u_along * along * warp.curve.x
             + 3.0 * u_along * along * along * warp.curve.y
             + along * along * along;
    let w = 1.0 - k * bend * (1.0 - warp.phases.z);
    // The coordinate map has a positive-width domain; the numerical point
    // cutoff is applied by sample_warp below.
    if (w <= 0.0) {
        return vec4<f32>(0.0,0.0,0.0,w);
    }

    let u = p.x / w;

    // Undo the travel to find which row this is showing. The exponent is
    // the per-row lag: 1.0 at the anchor, rising with distance from it, so
    // a far row's shift is a high power of a number below one and is
    // therefore small. That is what keeps the wide end of the shape on
    // screen. `warp::STRETCH_POWER` is the same 2.0; keep the two in step.
    let v = p.y + pow(s, 1.0 + warp.phases.w * k * p.y);
    // The padding before the anchor is where the rows go once they have
    // travelled through it. A row drawn there that still shows content has
    // been consumed, not displaced; only the content's own bleed, `v < 0`,
    // may show past the anchor, and only while nothing has travelled.
    let consumed = p.y < 0.0 && v >= 0.0;

    // Round the shape's own corners at a radius that does not squeeze with
    // it. The row spans `0..w` across and the shape reaches from the anchor
    // edge to the far edge, both measured here in destination pixels: the
    // squash makes a source row longer than the destination row showing
    // it, so a distance taken in source rows (`1 - v`) would round the far
    // corners to a radius that shrinks as the collapse runs. The radius is
    // clamped to half the visible shape so a narrow end becomes a stadium
    // rather than growing corners larger than itself.
    let far = warp.extent.z;
    let width_px = w * warp.extent.x;
    let dl = p.x * warp.extent.x;
    let dr = (w - p.x) * warp.extent.x;
    let dt = p.y * warp.extent.y;
    let db = (far - p.y) * warp.extent.y;
    let corner = warp_corner(warp.radius, warp.radius_y, dl <= dr, dt <= db);
    let alpha = warp_corner_mask(dl, dr, dt, db, corner, 0.5 * vec2<f32>(width_px, far * warp.extent.y));


    // Back out of anchor space and the content's frame. The bounds test is
    // taken on the texture rather than on the content, so the bleed around
    // the content — its own anti-aliased edge — is shown exactly as it is
    // at rest; `warp::Genie::source` tests the content, as a pointer must.
    // Past the texture there is nothing left to show.
    var src = vec2<f32>(u, v);
    if (warp.curve.z > 0.5) { src.x = 1.0 - src.x; }
    if (warp.curve.w > 0.5) { src.y = 1.0 - src.y; }
    src = src * span + inset;
    return vec4<f32>(src, select(alpha, 0.0, consumed), w);
}

fn sample_warp_unbounded(warp: WarpUniform, uv: vec2<f32>) -> vec3<f32> {
    return sample_warp_geometry(warp,uv).xyz;
}

// Points outside the source domain are rejected first. The geometry pass uses
// the same inverse coordinates without replacing an out-of-domain vertex by
// the zero sentinel.
fn sample_warp(warp: WarpUniform, uv: vec2<f32>) -> vec3<f32> {
    let source = sample_warp_geometry(warp, uv);
    if (source.w <= 1e-4 || source.z <= 0.0 || any(source.xy < vec2<f32>(0.0)) || any(source.xy > vec2<f32>(1.0))) {
        return vec3<f32>(0.0);
    }
    return source.xyz;
}
