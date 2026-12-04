// Canonical n16 boundary, streamed through storage. No invocation owns a
// private 256-vertex polygon; mapping is one invocation per boundary vertex.
struct CurvedPolygon {
    points: array<vec2<f32>,256>,
    count:u32, domain:u32, visible_fraction:f32, padding:u32,
}
struct CurvedRaw {
    lattice:array<vec2<f32>,8>,
    count:u32, domain:u32, padding:vec2<u32>,
}
struct CurvedVertex { value:vec4<f32>, lattice:vec2<f32>, padding:vec2<u32> }
struct CurvedParams { read:array<vec4<f32>,4>, mapping:FootprintMap, origin:vec2<i32>, size:vec2<u32> }
@group(0) @binding(0) var<uniform> params:CurvedParams;
@group(0) @binding(1) var<storage,read_write> output:array<CurvedPolygon>;
@group(0) @binding(2) var<storage,read_write> raw_vertices:array<CurvedRaw>;
@group(0) @binding(3) var<storage,read_write> mapped_vertices:array<CurvedVertex>;

// Small initial clip keeps the historical lower-w-first intersection operands.
fn curved_raw_clip(input:FootprintHomogeneous,edge:f32)->FootprintHomogeneous {
    var out:FootprintHomogeneous;
    var previous=input.value[input.count-1u];
    var previous_lattice=input.lattice[input.count-1u];
    var previous_in=previous.z<=edge;
    for(var i=0u;i<input.count;i=i+1u){
        let current=input.value[i]; let lattice=input.lattice[i];
        let inside=current.z<=edge;
        if(inside!=previous_in){
            let a=select(current,previous,previous.z<current.z);
            let b=select(previous,current,previous.z<current.z);
            let la=select(lattice,previous_lattice,previous.z<current.z);
            let lb=select(previous_lattice,lattice,previous.z<current.z);
            let t=divide(fp_guard(edge-a.z),fp_guard(b.z-a.z));
            out.value[out.count]=vec3<f32>(fp_guard(a.x+fp_guard(t*fp_guard(b.x-a.x))),fp_guard(a.y+fp_guard(t*fp_guard(b.y-a.y))),edge);
            out.lattice[out.count]=vec2<f32>(fp_guard(la.x+fp_guard(t*fp_guard(lb.x-la.x))),fp_guard(la.y+fp_guard(t*fp_guard(lb.y-la.y))));
            out.count=out.count+1u;
        }
        if(inside){out.value[out.count]=current;out.lattice[out.count]=lattice;out.count=out.count+1u;}
        previous=current;previous_lattice=lattice;previous_in=inside;
    }
    return out;
}
@compute @workgroup_size(8,8) fn curved_raw(@builtin(global_invocation_id) id:vec3<u32>){
    if(any(id.xy>=params.size)){return;}
    let index=id.y*params.size.x+id.x;
    let pixel=params.origin+vec2<i32>(id.xy);
    raw_vertices[index].count=0u;raw_vertices[index].domain=3u;
    var raw:FootprintHomogeneous;
    raw.count=4u;
    raw.lattice[0]=vec2<f32>(0.0,0.0);raw.lattice[1]=vec2<f32>(1.0,0.0);
    raw.lattice[2]=vec2<f32>(1.0,1.0);raw.lattice[3]=vec2<f32>(0.0,1.0);
    var front=false;var nonfront=false;
    for(var i=0u;i<raw.count;i=i+1u){
        let h=fp_raw_corner(params.read,pixel,raw.lattice[i]);raw.value[i]=h;
        front=front||h.z>0.0;nonfront=nonfront||h.z<=0.0;
        if(!fp_finite(h.x)||!fp_finite(h.y)||!fp_finite(h.z)){return;}
    }
    if(!front){raw_vertices[index].domain=1u;return;}
    if(nonfront){
        let r=params.read;
        let determinant=r[0].x*(r[1].y*r[2].z-r[1].z*r[2].y)-r[0].y*(r[1].x*r[2].z-r[1].z*r[2].x)+r[0].z*(r[1].x*r[2].y-r[1].y*r[2].x);
        if(determinant!=0.0&&fp_finite(determinant)){raw_vertices[index].domain=2u;}
        return;
    }
    if(!(params.read[2].x==0.0&&params.read[2].y==0.0&&params.read[2].z==1.0)){
        raw=curved_raw_clip(raw,params.read[3].w);
    }
    if(raw.count<3u){raw_vertices[index].domain=1u;return;}
    raw_vertices[index].domain=0u;raw_vertices[index].count=raw.count;
    for(var i=0u;i<raw.count;i=i+1u){raw_vertices[index].lattice[i]=raw.lattice[i];}
}
@compute @workgroup_size(8,8) fn curved_map(@builtin(global_invocation_id) id:vec3<u32>){
    if(any(id.xy>=params.size)){return;}
    let index=id.y*params.size.x+id.x;
    let count=raw_vertices[index].count;
    if(raw_vertices[index].domain!=0u||id.z>=count*params.mapping.flags.w){return;}
    let edge=id.z/params.mapping.flags.w;let j=id.z%params.mapping.flags.w;
    let a=raw_vertices[index].lattice[edge];let b=raw_vertices[index].lattice[(edge+1u)%count];
    let left=f32(16u-j)/16.0;let right=f32(j)/16.0;
    let at=vec2<f32>(fp_guard(fp_guard(a.x*left)+fp_guard(b.x*right)),fp_guard(fp_guard(a.y*left)+fp_guard(b.y*right)));
    let h=fp_raw_corner(params.read,params.origin+vec2<i32>(id.xy),at);
    let point=vec2<f32>(fp_guard(params.read[3].x+divide(h.x,h.z)),fp_guard(params.read[3].y+divide(h.y,h.z)));
    mapped_vertices[index*128u+id.z].value=fp_map(params.mapping,point);
    mapped_vertices[index*128u+id.z].lattice=at;
}
struct CurvedState { origin:vec2<f32>, previous:vec2<f32>, twice:f32, count:u32, domain:u32 }
fn curved_emit(index:u32,h:vec3<f32>,lattice:vec2<f32>,state:ptr<function,CurvedState>){
    if((*state).count>=256u){(*state).domain=4u;return;}
    var point=vec2<f32>(divide(h.x,h.z),divide(h.y,h.z));
    if(params.mapping.flags.y!=0u){point=vec2<f32>(fp_guard(params.mapping.colour_read[3].x+point.x),fp_guard(params.mapping.colour_read[3].y+point.y));}
    if(!fp_finite(point.x)||!fp_finite(point.y)){(*state).domain=3u;return;}
    if((*state).count==0u){(*state).origin=lattice;}else{
        let a=(*state).previous-(*state).origin;let b=lattice-(*state).origin;
        (*state).twice=fp_guard((*state).twice+fp_guard(fp_guard(a.x*b.y)-fp_guard(a.y*b.x)));
    }
    (*state).previous=lattice;
    output[index].points[(*state).count]=point;(*state).count=(*state).count+1u;
}
@compute @workgroup_size(8,8) fn curved_finish(@builtin(global_invocation_id) id:vec3<u32>){
    if(any(id.xy>=params.size)){return;}
    let index=id.y*params.size.x+id.x;
    output[index].count=0u;output[index].visible_fraction=0.0;
    output[index].domain=raw_vertices[index].domain;
    if(raw_vertices[index].domain!=0u){return;}
    let count=raw_vertices[index].count*params.mapping.flags.w;
    var valid=false;var invalid=false;var front=false;var nonfront=false;
    for(var i=0u;i<count;i=i+1u){
        let v=mapped_vertices[index*128u+i].value;
        if(!fp_finite(v.x)||!fp_finite(v.y)||!fp_finite(v.z)||!fp_finite(v.w)){output[index].domain=3u;return;}
        valid=valid||v.w>0.0;invalid=invalid||v.w<=0.0;front=front||v.z>0.0;nonfront=nonfront||v.z<=0.0;
    }
    if(invalid){output[index].domain=select(1u,2u,valid);return;}
    var clip=false;
    if(params.mapping.flags.y!=0u){
        if(!front){output[index].domain=1u;return;}
        if(nonfront){output[index].domain=2u;return;}
        let h=params.mapping.colour_read[2].xyz;clip=!(h.x==0.0&&h.y==0.0&&h.z==1.0);
    }
    let limit=params.mapping.colour_read[3].w;
    var previous=mapped_vertices[index*128u+count-1u];
    var state:CurvedState;
    for(var i=0u;i<count;i=i+1u){
        let current=mapped_vertices[index*128u+i];
        if(clip&&(current.value.z<=limit)!=(previous.value.z<=limit)){
            let a=select(current.value.xyz,previous.value.xyz,previous.value.z<current.value.z);
            let b=select(previous.value.xyz,current.value.xyz,previous.value.z<current.value.z);
            let la=select(current.lattice,previous.lattice,previous.value.z<current.value.z);
            let lb=select(previous.lattice,current.lattice,previous.value.z<current.value.z);
            let t=divide(fp_guard(limit-a.z),fp_guard(b.z-a.z));
            let value=vec3<f32>(fp_guard(a.x+fp_guard(t*fp_guard(b.x-a.x))),fp_guard(a.y+fp_guard(t*fp_guard(b.y-a.y))),limit);
            let lattice=vec2<f32>(fp_guard(la.x+fp_guard(t*fp_guard(lb.x-la.x))),fp_guard(la.y+fp_guard(t*fp_guard(lb.y-la.y))));
            curved_emit(index,value,lattice,&state);
        }
        if(!clip||current.value.z<=limit){curved_emit(index,current.value.xyz,current.lattice,&state);}
        if(state.domain!=0u){output[index].domain=state.domain;return;}
        previous=current;
    }
    if(state.count<3u){output[index].domain=1u;return;}
    // Closing edge ends at origin; preserve the historical final add of zero.
    let a=state.previous-state.origin;let b=state.origin-state.origin;
    state.twice=fp_guard(state.twice+fp_guard(fp_guard(a.x*b.y)-fp_guard(a.y*b.x)));
    output[index].count=state.count;output[index].visible_fraction=fp_guard(abs(state.twice)*0.5);
}
