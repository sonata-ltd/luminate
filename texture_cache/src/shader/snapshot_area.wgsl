// D44 R2-F native-storage footprint accumulation. One invocation owns one
// destination pixel, so streamed source windows never race. Windows are
// submitted in canonical level/y/x order; each pass resumes the literal f32
// accumulator from the prior pass. The shared snapshot mip chain remains
// unclipped: a coarse cell crossing source_clip descends until a child fits
// wholly inside, or to a clipped level-zero leaf, in the same accumulator.

struct Params {
    read_u: vec4<f32>,
    read_v: vec4<f32>,
    read_w: vec4<f32>,
    read_at: vec4<f32>,
    source_clip: vec4<f32>,
    logical: vec2<u32>,
    output: vec2<u32>,
    output_origin: vec2<i32>,
    window_origin: vec2<i32>,
    window_size: vec2<u32>,
    scan_origin: vec2<i32>,
    scan_size: vec2<u32>,
    dispatch_origin: vec2<u32>,
    dispatch_size: vec2<u32>,
    window_level: u32,
    clip_enabled: u32,
}

alias Polygon = FootprintPolygon;

struct Choice {
    level: u32,
    blend: f32,
    kind: u32, // 0: D43, 1: R2-F, 2: invalid
}

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value)&0x7f800000u) != 0x7f800000u;
}

// The bit round-trip is the same operation barrier as the canonical context
// sampler: every product/addition rounds separately and no backend may fuse
// or reassociate the ReadMap or footprint arithmetic.
fn guard(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value));
}

fn guard4(value: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(value));
}

fn row(h: vec3<f32>, x: f32, y: f32) -> f32 {
    return guard(guard(guard(h.x*x)+guard(h.y*y))+h.z);
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> first_sum: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> second_sum: array<vec4<f32>>;

@group(0) @binding(5) var<storage,read> mapped_footprints: array<FootprintPolygon>;

fn footprint(pixel: vec2<i32>) -> Polygon {
    if (params.read_at.z > 0.5) {
        let local = vec2<u32>(pixel-params.output_origin);
        return mapped_footprints[local.y*params.output.x+local.x];
    }
    var mapping: FootprintMap;
    return fp_footprint(array<vec4<f32>,4>(params.read_u,params.read_v,params.read_w,params.read_at),mapping,pixel);
}

fn choose(poly: Polygon) -> Choice {
    if (poly.domain == 2u) { return Choice(0u,0.0,3u); }
    if (poly.domain != 0u) { return Choice(0u,0.0,2u); }
    if (poly.count < 3u) { return Choice(0u,0.0,2u); }
    // Finite partial coverage does not override the D43 threshold.
    let sum = poly.sum;
    let det2 = poly.det2;
    if (!(sum > 0.0) || !finite(sum) || !finite(det2)) {
        return Choice(0u,0.0,2u);
    }
    if (!(sum > 2.0 || 1.0-sum+det2 < 0.0)) {
        return Choice(0u,0.0,0u);
    }
    let rho2 = max(max(divide(sum,512.0),divide(guard(2.0*det2),sum)),1.0);
    if (!finite(rho2)) { return Choice(0u,0.0,2u); }
    let exponent = i32((bitcast<u32>(rho2)>>23u)&255u)-127;
    let power = u32(max(exponent/2,0));
    if (power < 2u) { return Choice(0u,0.0,1u); }
    let base = bitcast<f32>((2u*power+127u)<<23u);
    return Choice(power-2u,divide(guard(divide(rho2,base)-1.0),3.0),1u);
}

fn area(poly: Polygon) -> f32 {
    if (poly.count < 3u) { return 0.0; }
    let origin = poly.points[0];
    var twice = 0.0;
    for (var i=0u; i<poly.count; i=i+1u) {
        let a = guard4(vec4<f32>(poly.points[i]-origin,0.0,0.0)).xy;
        let b = guard4(vec4<f32>(poly.points[(i+1u)%poly.count]-origin,0.0,0.0)).xy;
        let term = guard(guard(a.x*b.y)-guard(a.y*b.x));
        twice = guard(twice+term);
    }
    return guard(abs(twice)*0.5);
}

fn clip_axis(input: Polygon, axis: u32, edge: f32, greater: bool) -> Polygon {
    var out: Polygon;
    out.count = 0u;
    if (input.count == 0u) { return out; }
    var previous = input.points[input.count-1u];
    var previous_in = select(previous[axis] <= edge, previous[axis] >= edge, greater);
    for (var i=0u; i<input.count; i=i+1u) {
        let current = input.points[i];
        let current_in = select(current[axis] <= edge, current[axis] >= edge, greater);
        if (current_in != previous_in) {
            let denominator = current[axis]-previous[axis];
            if (denominator != 0.0) {
                let t = divide(guard(edge-previous[axis]),denominator);
                var crossing = vec2<f32>(
                    guard(previous.x+guard(t*guard(current.x-previous.x))),
                    guard(previous.y+guard(t*guard(current.y-previous.y))),
                );
                crossing[axis] = edge;
                out.points[out.count] = crossing;
                out.count = out.count+1u;
            }
        }
        if (current_in) {
            out.points[out.count] = current;
            out.count = out.count+1u;
        }
        previous = current;
        previous_in = current_in;
    }
    return out;
}

fn clip_rect(input: Polygon, rect: vec4<f32>) -> Polygon {
    var p = clip_axis(input,0u,rect.x,true);
    p = clip_axis(p,1u,rect.y,true);
    p = clip_axis(p,0u,rect.z,false);
    return clip_axis(p,1u,rect.w,false);
}

fn inside_clip(rect: vec4<f32>) -> bool {
    return params.clip_enabled == 0u ||
        (rect.x >= params.source_clip.x && rect.y >= params.source_clip.y &&
         rect.z <= params.source_clip.z && rect.w <= params.source_clip.w);
}

fn intersects_clip(rect: vec4<f32>) -> bool {
    return params.clip_enabled == 0u ||
        (rect.x < params.source_clip.z && rect.y < params.source_clip.w &&
         rect.z > params.source_clip.x && rect.w > params.source_clip.y);
}

fn native(global: vec2<i32>) -> vec4<f32> {
    let local = global-params.window_origin;
    if (any(local < vec2<i32>(0)) || any(local >= vec2<i32>(params.window_size))) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(blend_bytes(textureLoad(source,local,0)));
}

fn sum_for(poly: Polygon, selected: u32, initial: vec4<f32>) -> vec4<f32> {
    let level = params.window_level;
    let step_u = 1u << min(level,30u);
    let step = f32(step_u);
    // Continue the literal canonical accumulator across physical x-window
    // segments. A per-segment subtotal changes f32 grouping even when the
    // passes themselves are sorted by (level,y,x).
    var result = initial;
    var minimum = poly.points[0];
    var maximum = poly.points[0];
    for (var i=1u; i<poly.count; i=i+1u) {
        minimum = min(minimum,poly.points[i]);
        maximum = max(maximum,poly.points[i]);
    }
    let lo = vec2<i32>(floor(minimum/step));
    let hi = vec2<i32>(ceil(maximum/step));
    let first = max(lo,params.scan_origin);
    let last = min(hi,params.scan_origin+vec2<i32>(params.scan_size));
    for (var y=first.y; y<last.y; y=y+1) {
        for (var x=first.x; x<last.x; x=x+1) {
            let cell = vec4<f32>(f32(x)*step,f32(y)*step,f32(x+1)*step,f32(y+1)*step);
            var visible = clip_rect(poly,cell);
            var contributes = level == selected;
            if (contributes && params.clip_enabled != 0u && selected > 0u && !inside_clip(cell)) {
                contributes = false;
            }
            if (level < selected && params.clip_enabled != 0u) {
                let coarse_step_u = 1u << min(level+1u,30u);
                let coarse_step = f32(coarse_step_u);
                let ancestor = vec4<f32>(
                    floor(f32(x)/f32(coarse_step_u))*coarse_step,
                    floor(f32(y)/f32(coarse_step_u))*coarse_step,
                    (floor(f32(x)/f32(coarse_step_u))+1.0)*coarse_step,
                    (floor(f32(y)/f32(coarse_step_u))+1.0)*coarse_step,
                );
                contributes = intersects_clip(ancestor) && !inside_clip(ancestor) &&
                    (level == 0u || inside_clip(cell));
            }
            if (contributes && params.clip_enabled != 0u) {
                visible = clip_rect(visible,params.source_clip);
            }
            let weight = select(0.0,area(visible),contributes);
            if (weight > 0.0) {
                result = guard4(result+guard4(weight*native(vec2<i32>(x,y))));
            }
        }
    }
    return result;
}

@compute @workgroup_size(8,8)
fn accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= params.dispatch_size)) { return; }
    let output = params.dispatch_origin+id.xy;
    let index = output.y*params.output.x+output.x;
    let pixel = params.output_origin+vec2<i32>(output);
    let poly = footprint(pixel);
    let selected = choose(poly);
    if (selected.kind != 1u) { return; }
    first_sum[index] = sum_for(poly,selected.level,first_sum[index]);
    if (selected.blend != 0.0) {
        second_sum[index] = sum_for(poly,selected.level+1u,second_sum[index]);
    }
}

@group(0) @binding(4) var<uniform> blend_tables: BlendTables;

@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i32(index&1u)*4-1),f32(i32(index>>1u)*4-1),0.0,1.0);
}

@fragment fn finish(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<u32>(position.xy);
    let index = at.y*params.output.x+at.x;
    let poly = footprint(params.output_origin+vec2<i32>(at));
    let selected = choose(poly);
    if (selected.kind == 3u) { return vec4<f32>(0.0); }
    if (selected.kind != 1u) { return vec4<f32>(0.0); }
    let denominator = area(poly);
    if (!(denominator > 0.0)) { return vec4<f32>(0.0); }
    var value = vec4<f32>(
        divide(first_sum[index].r,denominator),
        divide(first_sum[index].g,denominator),
        divide(first_sum[index].b,denominator),
        divide(first_sum[index].a,denominator),
    );
    if (selected.blend != 0.0) {
        let second = vec4<f32>(
            divide(second_sum[index].r,denominator),
            divide(second_sum[index].g,denominator),
            divide(second_sum[index].b,denominator),
            divide(second_sum[index].a,denominator),
        );
        value = guard4(value+guard4(selected.blend*guard4(second-value)));
    }
    value = guard4(value*poly.visible_fraction);
    var bytes = vec4<u32>(floor(clamp(value,vec4<f32>(0.0),vec4<f32>(255.0))+vec4<f32>(0.5)));
    bytes.r = blend_store_colour(bytes.r,bytes.a);
    bytes.g = blend_store_colour(bytes.g,bytes.a);
    bytes.b = blend_store_colour(bytes.b,bytes.a);
    return blend_store_srgb(bytes);
}
