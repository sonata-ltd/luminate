// Shared D44 clipped footprint geometry. The same literal operations are
// used by Stage S, the mapped-footprint prepass and native area integration.
struct FootprintMap {
    domain: vec4<f32>,
    warp: WarpUniform,
    colour_read: array<vec4<f32>,4>,
    colour_grid: vec4<f32>,
    flags: vec4<u32>, // active warp, continuous colour map, quality, reserved
}

fn fp_map(mapping: FootprintMap, point: vec2<f32>) -> vec4<f32> {
    if (mapping.flags.x == 0u && mapping.flags.y == 0u) { return vec4<f32>(point,1.0,1.0); }
    let origin = mapping.domain.xy;
    let dims = mapping.domain.zw;
    let at = clamp(point,origin,origin+dims);
    var source = vec4<f32>((at-origin)/dims,1.0,1.0);
// @context if sample_warp
    if (mapping.flags.x != 0u) { source = sample_warp_geometry(mapping.warp,source.xy); }
// @context end
    if (source.w <= 0.0) { return vec4<f32>(0.0,0.0,0.0,source.w); }
    let mapped = source.xy*dims+origin;
    if (mapping.flags.y == 0u) { return vec4<f32>(mapped,1.0,1.0); }
    let x = mapped.x-mapping.colour_read[0].w;
    let y = mapped.y-mapping.colour_read[1].w;
    return vec4<f32>(
        fp_row(mapping.colour_read[0].xyz,x,y),
        fp_row(mapping.colour_read[1].xyz,x,y),
        fp_row(mapping.colour_read[2].xyz,x,y),1.0);
}

struct FootprintPolygon {
    points: array<vec2<f32>, 8>,
    lattice: array<vec2<f32>, 8>,
    count: u32,
    sum: f32,
    det2: f32,
    visible_fraction: f32,
    domain: u32, // 0 fp_finite, 1 no front, 2 unbounded, 3 invalid/degenerate
}

struct FootprintHomogeneous {
    lattice: array<vec2<f32>, 8>,
    value: array<vec3<f32>, 8>,
    count: u32,
}

fn fp_finite(value: f32) -> bool {
    return (bitcast<u32>(value)&0x7f800000u) != 0x7f800000u;
}

// Keep the shared literal expression structure used by the context sampler.
// A bit round-trip is an identity, NOT a guaranteed optimizer/rounding barrier.
// Nonlinear AREA retains the actual GPU vertex operands; it does not substitute
// CPU evaluation of this expression. Guaranteed native replay rounding instead
// uses the separate integer-RNE arithmetic in area_float.wgsl.
fn fp_guard(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value));
}

fn fp_guard4(value: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(value));
}

fn fp_row(h: vec3<f32>, x: f32, y: f32) -> f32 {
    return fp_guard(fp_guard(fp_guard(h.x*x)+fp_guard(h.y*y))+h.z);
}

fn fp_raw_corner(read: array<vec4<f32>,4>, pixel: vec2<i32>, offset: vec2<f32>) -> vec3<f32> {
    let local = pixel-vec2<i32>(i32(read[0].w),i32(read[1].w));
    let x = f32(local.x)+offset.x;
    let y = f32(local.y)+offset.y;
    let nu = fp_row(read[0].xyz,x,y);
    let nv = fp_row(read[1].xyz,x,y);
    if (read[2].x == 0.0 && read[2].y == 0.0 && read[2].z == 1.0) {
        return vec3<f32>(nu,nv,1.0);
    }
    let nw = fp_row(read[2].xyz,x,y);
    return vec3<f32>(nu,nv,nw);
}

fn fp_clip_w(input: FootprintHomogeneous, edge: f32, greater: bool) -> FootprintHomogeneous {
    var out: FootprintHomogeneous;
    out.count = 0u;
    if (input.count == 0u) { return out; }
    var previous_lattice = input.lattice[input.count-1u];
    var previous = input.value[input.count-1u];
    var previous_in = select(previous.z <= edge, previous.z >= edge, greater);
    for (var i=0u; i<input.count; i=i+1u) {
        let current_lattice = input.lattice[i];
        let current = input.value[i];
        let current_in = select(current.z <= edge, current.z >= edge, greater);
        if (current_in != previous_in) {
            let t = divide(fp_guard(edge-previous.z),fp_guard(current.z-previous.z));
            out.lattice[out.count] = vec2<f32>(
                fp_guard(previous_lattice.x+fp_guard(t*fp_guard(current_lattice.x-previous_lattice.x))),
                fp_guard(previous_lattice.y+fp_guard(t*fp_guard(current_lattice.y-previous_lattice.y))),
            );
            out.value[out.count] = vec3<f32>(
                fp_guard(previous.x+fp_guard(t*fp_guard(current.x-previous.x))),
                fp_guard(previous.y+fp_guard(t*fp_guard(current.y-previous.y))),
                edge,
            );
            out.count = out.count+1u;
        }
        if (current_in) {
            out.lattice[out.count] = current_lattice;
            out.value[out.count] = current;
            out.count = out.count+1u;
        }
        previous_lattice = current_lattice;
        previous = current;
        previous_in = current_in;
    }
    return out;
}

fn fp_footprint(read: array<vec4<f32>,4>, mapping: FootprintMap, pixel: vec2<i32>) -> FootprintPolygon {
    var out: FootprintPolygon;
    out.count = 0u;
    out.sum = 0.0;
    out.det2 = 0.0;
    out.visible_fraction = 0.0;
    out.domain = 3u;
    var raw: FootprintHomogeneous;
    raw.count = 4u;
    raw.lattice[0] = vec2<f32>(0.0,0.0);
    raw.lattice[1] = vec2<f32>(1.0,0.0);
    raw.lattice[2] = vec2<f32>(1.0,1.0);
    raw.lattice[3] = vec2<f32>(0.0,1.0);
    for (var i=0u; i<4u; i=i+1u) {
        raw.value[i] = fp_raw_corner(read, pixel,raw.lattice[i]);
    }
    let affine = read[2].x == 0.0 && read[2].y == 0.0 && read[2].z == 1.0;
    var unclipped = true;
// @context if sample_projective
    unclipped = affine;
    if (!affine) {
        var any_front = false;
        var any_nonfront = false;
        unclipped = true;
        for (var i=0u; i<4u; i=i+1u) {
            any_front = any_front || raw.value[i].z > 0.0;
            any_nonfront = any_nonfront || raw.value[i].z <= 0.0;
            unclipped = unclipped && raw.value[i].z <= read[3].w;
        }
        if (!any_front) {
            out.domain = 1u;
            return out;
        }
        if (any_nonfront) {
            let determinant =
                read[0].x*(read[1].y*read[2].z-read[1].z*read[2].y)-
                read[0].y*(read[1].x*read[2].z-read[1].z*read[2].x)+
                read[0].z*(read[1].x*read[2].y-read[1].y*read[2].x);
            if (determinant != 0.0 && fp_finite(determinant)) {
                // A nonsingular fp_footprint touching/crossing inverse w=0
                // has unbounded projected fp_area. The fp_finite logical source
                // and transparent exterior make its exact fp_area mean zero.
                out.domain = 2u;
            }
            return out;
        }
        raw = fp_clip_w(raw,read[3].w,false);
    }
// @context end
    out.count = raw.count;
    if (out.count < 3u) {
        out.domain = 1u;
        return out;
    }
    out.domain = 0u;
    var lattice_poly: FootprintPolygon;
    lattice_poly.count = raw.count;
    for (var i=0u; i<raw.count; i=i+1u) { lattice_poly.points[i] = raw.lattice[i]; }
    out.visible_fraction = fp_area(lattice_poly);
    var mapped: FootprintHomogeneous;
    mapped.count = raw.count;
    var any_front = false;
    var any_nonfront = false;
    var any_coordinate = false;
    var any_no_coordinate = false;
    for (var i=0u; i<raw.count; i=i+1u) {
        let value = raw.value[i];
        var quotient = value.xy;
// @context if sample_projective
        if (value.z != 1.0) { quotient=vec2<f32>(divide(value.x,value.z),divide(value.y,value.z)); }
// @context end
        let point=vec2<f32>(fp_guard(read[3].x+quotient.x),fp_guard(read[3].y+quotient.y));
        let source = fp_map(mapping,point);
        any_coordinate = any_coordinate || source.w>0.0;
        any_no_coordinate = any_no_coordinate || source.w<=0.0;
        mapped.value[i] = source.xyz;
        mapped.lattice[i] = raw.lattice[i];
        any_front = any_front || source.z>0.0;
        any_nonfront = any_nonfront || source.z<=0.0;
    }
    if (any_no_coordinate) {
        // A positive-width area touching zero has unbounded source area;
        // fully collapsed/nonfront geometry is empty. No zero coordinates
        // participate in a finite polygon.
        out.domain=select(1u,2u,any_coordinate);
        return out;
    }
// @context if sample_projective
    if (mapping.flags.y != 0u) {
        if (!any_front) { out.domain=1u; return out; }
        if (any_nonfront) { out.domain=2u; return out; }
        let h = mapping.colour_read[2].xyz;
        if (!(h.x==0.0 && h.y==0.0 && h.z==1.0)) {
            for (var i=0u; i<mapped.count; i=i+1u) {
                unclipped = unclipped && mapped.value[i].z<=mapping.colour_read[3].w;
            }
            mapped=fp_clip_w(mapped,mapping.colour_read[3].w,false);
        }
    }
// @context end
    raw=mapped;
    out.count=raw.count;
    if (raw.count<3u) { out.domain=1u; return out; }
    lattice_poly.count=raw.count;
    for (var i=0u; i<raw.count; i=i+1u) {
        lattice_poly.points[i]=raw.lattice[i];
        out.lattice[i]=raw.lattice[i];
        var point=raw.value[i].xy;
// @context if sample_projective
        if (raw.value[i].z!=1.0) { point=vec2<f32>(divide(raw.value[i].x,raw.value[i].z),divide(raw.value[i].y,raw.value[i].z)); }
// @context end
        if (mapping.flags.y!=0u) {
            point=vec2<f32>(fp_guard(mapping.colour_read[3].x+point.x),fp_guard(mapping.colour_read[3].y+point.y));
        }
        out.points[i]=point;
    }
    out.visible_fraction=fp_area(lattice_poly);
    if (unclipped) {
        let a = out.points[0];
        let b = out.points[1];
        let c = out.points[2];
        let d = out.points[3];
        let e1 = vec2<f32>(fp_guard(fp_guard(fp_guard(b.x+c.x)-fp_guard(a.x+d.x))*0.5),fp_guard(fp_guard(fp_guard(b.y+c.y)-fp_guard(a.y+d.y))*0.5));
        let e2 = vec2<f32>(fp_guard(fp_guard(fp_guard(d.x+c.x)-fp_guard(a.x+b.x))*0.5),fp_guard(fp_guard(fp_guard(d.y+c.y)-fp_guard(a.y+b.y))*0.5));
        out.sum = fp_guard(fp_guard(fp_guard(fp_guard(e1.x*e1.x)+fp_guard(e1.y*e1.y))+fp_guard(e2.x*e2.x))+fp_guard(e2.y*e2.y));
        let determinant = fp_guard(fp_guard(e1.x*e2.y)-fp_guard(e1.y*e2.x));
        out.det2 = fp_guard(determinant*determinant);
        out.visible_fraction = 1.0;
        return out;
    }
// @context if sample_projective
    let lattice_area = out.visible_fraction;
    let projected_area = fp_area(out);
    var maximum = 0.0;
    for (var i=0u; i<out.count; i=i+1u) {
        let next = (i+1u)%out.count;
        let dl = raw.lattice[next]-raw.lattice[i];
        let dp = out.points[next]-out.points[i];
        let l2 = fp_guard(fp_guard(dl.x*dl.x)+fp_guard(dl.y*dl.y));
        if (l2 > 0.0) { maximum = max(maximum,divide(fp_guard(fp_guard(dp.x*dp.x)+fp_guard(dp.y*dp.y)),l2)); }
    }
    let determinant = divide(projected_area,lattice_area);
    out.det2 = fp_guard(determinant*determinant);
    out.sum = fp_guard(maximum+divide(out.det2,maximum));
// @context end
    return out;
}

fn fp_area(poly: FootprintPolygon) -> f32 {
    if (poly.count < 3u) { return 0.0; }
    let origin = poly.points[0];
    var twice = 0.0;
    for (var i=0u; i<poly.count; i=i+1u) {
        let a = fp_guard4(vec4<f32>(poly.points[i]-origin,0.0,0.0)).xy;
        let b = fp_guard4(vec4<f32>(poly.points[(i+1u)%poly.count]-origin,0.0,0.0)).xy;
        let term = fp_guard(fp_guard(a.x*b.y)-fp_guard(a.y*b.x));
        twice = fp_guard(twice+term);
    }
    return fp_guard(abs(twice)*0.5);
}
