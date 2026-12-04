// Canonical native replay. All stored weights and ordered channel operations
// use integer RNE binary32, independent of driver FMA/reassociation/FTZ.
struct ReplayParams { size:vec2<u32>, _pad:vec2<u32> }
@group(0) @binding(0) var native: texture_2d<f32>;
@group(0) @binding(1) var<uniform> replay_params: ReplayParams;
@group(0) @binding(2) var<storage,read> headers:array<vec4<u32>>;
@group(0) @binding(3) var<storage,read> terms:array<vec4<u32>>;
@group(0) @binding(4) var<storage,read_write> sums:array<vec4<u32>>;
@group(0) @binding(5) var<storage,read> decisions:array<vec4<u32>>;
@group(0) @binding(6) var output:texture_storage_2d<rgba8unorm,write>;
@group(0) @binding(7) var classes:texture_storage_2d<rgba32float,write>;
@group(0) @binding(8) var<uniform> colour_cap:array<vec4<u32>,64>;

@compute @workgroup_size(8,8)
fn accumulate(@builtin(global_invocation_id) id:vec3<u32>) {
    if(any(id.xy>=replay_params.size)){return;}
    let index=id.y*replay_params.size.x+id.x;
    let head=headers[index];
    for(var pair=0u;pair<2u;pair+=1u){
        var value=sums[index*2u+pair];
        let start=head[pair*2u];let count=head[pair*2u+1u];
        for(var term_index=start;term_index<start+count;term_index+=1u){
            let term=terms[term_index];
            let bytes=vec4<u32>(floor(textureLoad(native,vec2<i32>(term.xy),0)*255.0+vec4<f32>(0.5)));
            for(var channel=0u;channel<replay_params._pad.x;channel+=1u){
                value[channel]=r32_add(value[channel],r32_mul(term.z,r32_byte_float(bytes[channel])));
            }
        }
        sums[index*2u+pair]=value;
    }
}

@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3<u32>) {
    if(any(id.xy>=replay_params.size)){return;}
    let index=id.y*replay_params.size.x+id.x;
    let decision=decisions[index];
    let first=sums[index*2u];let second=sums[index*2u+1u];
    var bytes=vec4<u32>(0u);
    for(var channel=0u;channel<replay_params._pad.x;channel+=1u){
        var value=first[channel];
        if(decision.z!=0u){value=r32_add(value,r32_mul(decision.z,r32_add(second[channel],value^0x80000000u)));}
        value=r32_mul(value,decision.y);
        bytes[channel]=r32_store_byte(value);
    }
    bytes=vec4<u32>(min(bytes.rgb,vec3<u32>(colour_cap[bytes.a>>2u][bytes.a&3u])),bytes.a);
    textureStore(output,vec2<i32>(id.xy),vec4<f32>(bytes)/255.0);
    textureStore(classes,vec2<i32>(id.xy),vec4<f32>(f32(decision.x),bitcast<f32>(decision.y),0.0,0.0));
}
