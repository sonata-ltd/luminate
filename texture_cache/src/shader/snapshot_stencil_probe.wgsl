// TEST-ONLY certificate prototype. Every interval encloses the exact canonical
// homogeneous geometry and the separately rounded binary32 weight/accumulation
// operations. Unknown topology or byte rounding requests exact host geometry;
// it never supplies a substitute colour. Native source bytes remain on GPU.
struct ProbeParams {
    h0: vec4<f32>, h1: vec4<f32>, h2: vec4<f32>,
    size: vec2<u32>, logical: vec2<u32>,
    origin: vec2<i32>, source_origin: vec2<i32>,
}
struct Result { bytes: vec4<u32>, lo: vec4<f32>, hi: vec4<f32>, work: vec4<u32>, widths: array<f32,8> }
@group(0) @binding(0) var<uniform> params: ProbeParams;
@group(0) @binding(1) var<storage,read> native_bytes: array<vec4<u32>>;
@group(0) @binding(2) var<storage,read_write> results: array<Result>;
@group(0) @binding(3) var<storage,read> replay_headers: array<vec4<u32>>;
@group(0) @binding(4) var<storage,read> replay_terms: array<vec4<u32>>;
@group(0) @binding(5) var<storage,read_write> ambiguous: array<atomic<u32>>;
var<private> uncertain: bool;
var<private> clips: u32;
var<private> stage: u32;
var<private> failed_stage: u32;
var<private> stage_widths: array<f32,8>;
var<private> next_vertex: u32;
fn fail() { if (!uncertain) { failed_stage=stage; } uncertain=true; }
fn observe(value:vec2<f32>)->vec2<f32> {
    if(stage>0u && stage<=8u){stage_widths[stage-1u]=max(stage_widths[stage-1u],value.y-value.x);}
    return value;
}
const NORMAL: f32 = 1.1754943508222875e-38;
fn guard(x:f32)->f32 { return bitcast<f32>(bitcast<u32>(x)); }
fn finite(x:f32)->bool { return (bitcast<u32>(x)&0x7f800000u)!=0x7f800000u; }
fn magnitude(x:f32)->u32 {return bitcast<u32>(x)&0x7fffffffu;}
fn is_subnormal(x:f32)->bool {let m=magnitude(x);return m>0u&&m<0x800000u;}
fn same_number(a:f32,b:f32)->bool {
    return bitcast<u32>(a)==bitcast<u32>(b)||(magnitude(a)==0u&&magnitude(b)==0u);
}
fn shifted_significand(value:u32,shift:u32)->vec2<u32> {
    if(shift==0u){return vec2<u32>(value,0u);}
    if(shift<32u){return vec2<u32>(value<<shift,value>>(32u-shift));}
    return vec2<u32>(0u,value<<(shift-32u));
}
fn pair_bits(value:vec2<u32>)->u32 {
    return select(32u-countLeadingZeros(value.x),64u-countLeadingZeros(value.y),value.y!=0u);
}
fn pair_zeros(value:vec2<u32>)->u32 {
    return select(32u+countTrailingZeros(value.y),countTrailingZeros(value.x),value.x!=0u);
}
fn pair_mantissa(value:vec2<u32>,bits:u32)->u32 {
    if(bits<=24u){return value.x<<(24u-bits);}
    let shift=bits-24u;
    if(shift<32u){return (value.x>>shift)|(value.y<<(32u-shift));}
    return value.y>>(shift-32u);
}
// Verify the exact signed dyadic sum entirely with integer significands.
// A gap above39 is declined, not approximated; no float residual or
// optimizer barrier is used as evidence that the returned sum is exact.
fn sum_exact(a:f32,b:f32,s:f32)->bool {
    if(!finite(a)||!finite(b)||!finite(s)){return false;}
    if(magnitude(a)==0u){return same_number(b,s);}
    if(magnitude(b)==0u){return same_number(a,s);}
    let ab=bitcast<u32>(a);let bb=bitcast<u32>(b);
    let ae=(ab>>23u)&255u;let be=(bb>>23u)&255u;
    if(ae==0u||be==0u){return false;}
    let base=min(ae,be);let gap=max(ae,be)-base;
    if(gap>39u){return false;}
    let av=shifted_significand((ab&0x7fffffu)|0x800000u,ae-base);
    let bv=shifted_significand((bb&0x7fffffu)|0x800000u,be-base);
    var value:vec2<u32>;var sign=ab&0x80000000u;
    if(((ab^bb)&0x80000000u)==0u){
        let low=av.x+bv.x;value=vec2<u32>(low,av.y+bv.y+u32(low<av.x));
    }else{
        let a_greater=av.y>bv.y||(av.y==bv.y&&av.x>=bv.x);
        var large=av;var small=bv;
        if(!a_greater){large=bv;small=av;sign=bb&0x80000000u;}
        value=vec2<u32>(large.x-small.x,large.y-small.y-u32(large.x<small.x));
    }
    if(all(value==vec2<u32>(0u))){return magnitude(s)==0u;}
    let bits=pair_bits(value);
    if(bits-pair_zeros(value)>24u){return false;}
    let exponent=i32(base)+i32(bits)-24;
    if(exponent<=0||exponent>=255){return false;}
    let expected=sign|(u32(exponent)<<23u)|(pair_mantissa(value,bits)&0x7fffffu);
    return bitcast<u32>(s)==expected;
}
// Exact48-bit integer significand product. No FMA residual or floating
// round-trip is used to infer exactness.
fn product_exact(a:f32,b:f32,p:f32)->bool {
    if(!finite(a)||!finite(b)||!finite(p)){return false;}
    if(magnitude(a)==0u || magnitude(b)==0u){return magnitude(p)==0u;}
    if(magnitude(a)<0x800000u||magnitude(b)<0x800000u||magnitude(p)<0x800000u){return false;}
    let am=(bitcast<u32>(a)&0x7fffffu)|0x800000u;
    let bm=(bitcast<u32>(b)&0x7fffffu)|0x800000u;
    let bottom=(am&65535u)*(bm&65535u);
    let middle=(am>>16u)*(bm&65535u)+(am&65535u)*(bm>>16u);
    let carry=(bottom>>16u)+(middle&65535u);
    let lo=(bottom&65535u)|((carry&65535u)<<16u);
    let hi=(am>>16u)*(bm>>16u)+(middle>>16u)+(carry>>16u);
    let bits=select(32u-countLeadingZeros(lo),64u-countLeadingZeros(hi),hi!=0u);
    let zeros=select(32u+countTrailingZeros(hi),countTrailingZeros(lo),lo!=0u);
    if(bits-zeros>24u){return false;}
    let shift=bits-24u;
    let mantissa=(lo>>shift)|(hi<<(32u-shift));
    let exponent=i32((bitcast<u32>(a)>>23u)&255u)+i32((bitcast<u32>(b)>>23u)&255u)+i32(bits)-174;
    if(exponent<=0 || exponent>=255){return false;}
    let expected=((bitcast<u32>(a)^bitcast<u32>(b))&0x80000000u)|(u32(exponent)<<23u)|(mantissa&0x7fffffu);
    return bitcast<u32>(p)==expected;
}
fn quotient_exact(a:f32,b:f32,q:f32)->bool {
    if(magnitude(b)==0u || !finite(q)){return false;}
    let product=guard(q*b);
    return product_exact(q,b,product) && same_number(product,a);
}
fn down(x:f32)->f32 {
    if (!finite(x)) { fail(); return -3.4028234663852886e38; }
    if (abs(x)<NORMAL) { return -NORMAL; }
    let bits=bitcast<u32>(x);
    return bitcast<f32>(select(bits+1u,bits-1u,x>0.0));
}
fn up(x:f32)->f32 {
    if (!finite(x)) { fail(); return 3.4028234663852886e38; }
    if (abs(x)<NORMAL) { return NORMAL; }
    let bits=bitcast<u32>(x);
    return bitcast<f32>(select(bits-1u,bits+1u,x>0.0));
}
fn point(x:f32)->vec2<f32> {
    // A shader may flush a subnormal input before arithmetic. Such canonical
    // operands require exact refinement rather than a normal-only certificate.
    if (!finite(x) || is_subnormal(x)) { fail(); }
    return vec2<f32>(x);
}
fn add(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    if (all(a==vec2<f32>(0.0))) { return b; }
    if (all(b==vec2<f32>(0.0))) { return a; }
    let low=guard(a.x+b.x);let high=guard(a.y+b.y);
    var lower=low;var upper=high;
    if(!sum_exact(a.x,b.x,low)){lower=down(low);}
    if(!sum_exact(a.y,b.y,high)){upper=up(high);}
    return observe(vec2<f32>(lower,upper));
}
fn neg(a:vec2<f32>)->vec2<f32> { return -a.yx; }
fn sub(a:vec2<f32>,b:vec2<f32>)->vec2<f32> { return add(a,neg(b)); }
fn mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    if (all(a==vec2<f32>(0.0)) || all(b==vec2<f32>(0.0))) { return vec2<f32>(0.0); }
    let aa=vec4<f32>(a.x,a.x,a.y,a.y);let bb=vec4<f32>(b.x,b.y,b.x,b.y);
    var lower=3.4028234663852886e38;var upper=-3.4028234663852886e38;
    for(var i=0u;i<u32(params.h2.w);i+=1u){
        let p=guard(aa[i]*bb[i]);var lo=p;var hi=p;
        if(!product_exact(aa[i],bb[i],p)){lo=down(p);hi=up(p);}
        lower=min(lower,lo);upper=max(upper,hi);
    }
    return observe(vec2<f32>(lower,upper));
}
fn div(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    if (b.x<=0.0 && b.y>=0.0) { fail(); return vec2<f32>(-3.4028234663852886e38,3.4028234663852886e38); }
    if (all(a==vec2<f32>(0.0))) { return vec2<f32>(0.0); }
    // divide() promises correct rounding only for normal operands/results.
    // A subnormal endpoint could produce a normal quotient through its raw
    // WGSL fallback, whose 2.5-ULP error exceeds this one-ULP enclosure.
    if (is_subnormal(a.x)||is_subnormal(a.y)||is_subnormal(b.x)||is_subnormal(b.y)) { fail(); }
    let aa=vec4<f32>(a.x,a.x,a.y,a.y);let bb=vec4<f32>(b.x,b.y,b.x,b.y);
    var lower=3.4028234663852886e38;var upper=-3.4028234663852886e38;
    for(var i=0u;i<u32(params.h2.w);i+=1u){
        let q=divide(aa[i],bb[i]);var lo=q;var hi=q;
        if(!quotient_exact(aa[i],bb[i],q)){lo=down(q);hi=up(q);}
        lower=min(lower,lo);upper=max(upper,hi);
    }
    return observe(vec2<f32>(lower,upper));
}
// Comparisons never choose a topology from a midpoint or arbitrary epsilon.
fn sign(a:vec2<f32>)->i32 {
    if (a.x>0.0) {return 1;} if(a.y<0.0){return -1;}
    if(all(a==vec2<f32>(0.0))){return 0;}
    fail(); return 0;
}
struct Vertex {x:vec2<f32>,y:vec2<f32>,boundaries:u32,identity:u32}
struct Polygon {p:array<Vertex,16>,count:u32}
struct Line {x:vec2<f32>,y:vec2<f32>,c:vec2<f32>}
fn eval(line:Line,p:Vertex)->vec2<f32> {return add(add(mul(line.x,p.x),mul(line.y,p.y)),line.c);}
fn row(h:vec3<f32>,pixel:vec2<i32>)->Line {
    return Line(point(h.x),point(h.y),add(add(mul(point(h.x),point(f32(pixel.x))),mul(point(h.y),point(f32(pixel.y)))),point(h.z)));
}
fn boundary(n:Line,w:Line,edge:f32,greater:bool)->Line {
    var out=Line(sub(n.x,mul(point(edge),w.x)),sub(n.y,mul(point(edge),w.y)),sub(n.c,mul(point(edge),w.c)));
    if(!greater){out=Line(neg(out.x),neg(out.y),neg(out.c));}
    return out;
}
fn push(poly:ptr<function,Polygon>,p:Vertex) {
    if((*poly).count>=16u){fail();return;}
    (*poly).p[(*poly).count]=p; (*poly).count+=1u;
}
fn clip(input:Polygon,line:Line,tag:u32)->Polygon {
    var out:Polygon; if(input.count==0u){return out;}
    var previous=input.p[input.count-1u]; var a=eval(line,previous);
    if((previous.boundaries&tag)!=0u){a=point(0.0);}
    var inside=sign(a)>=0;
    if(uncertain){return out;}
    for(var i=0u;i<input.count;i+=1u){
        var current=input.p[i]; var b=eval(line,current);
        if((current.boundaries&tag)!=0u){b=point(0.0);}
        let classification=sign(b);let next=classification>=0;
        if(uncertain){return out;}
        if(inside!=next){
            if(magnitude(a.x)==0u&&magnitude(a.y)==0u){
                var vertex=previous;vertex.boundaries=vertex.boundaries|tag;push(&out,vertex);
            }else if(classification==0){
                var vertex=current;vertex.boundaries=vertex.boundaries|tag;push(&out,vertex);
            }else{
                let t=div(a,sub(a,b));next_vertex+=1u;
                push(&out,Vertex(add(previous.x,mul(t,sub(current.x,previous.x))),add(previous.y,mul(t,sub(current.y,previous.y))),(previous.boundaries&current.boundaries)|tag,next_vertex));
            }
        }
        if(classification==0){current.boundaries=current.boundaries|tag;}
        if(next){push(&out,current);}
        previous=current;a=b;inside=next;
    }
    return out;
}
fn cross(a:Vertex,b:Vertex,c:Vertex)->vec2<f32> {
    return sub(mul(sub(b.x,a.x),sub(c.y,a.y)),mul(sub(b.y,a.y),sub(c.x,a.x)));
}
fn measure(poly:Polygon,w:Line)->vec2<f32> {
    var sum=vec2<f32>(0.0);if(poly.count<3u){return sum;}
    let a=poly.p[0];
    for(var i=1u;i+1u<poly.count;i+=1u){
        let b=poly.p[i];let c=poly.p[i+1u];
        // The three exact vertices lie on one retained boundary line. This
        // determinant is exactly zero regardless of interval cancellation.
        if((a.boundaries&b.boundaries&c.boundaries)!=0u||a.identity==b.identity||a.identity==c.identity||b.identity==c.identity){continue;}
        var value=cross(a,b,c);
        if(sign(value)<0){value=neg(value);}
        if(uncertain){return sum;}
        value=div(value,mul(mul(eval(w,a),eval(w,b)),eval(w,c)));
        sum=add(sum,value);
    }
    return sum;
}
fn constant_bounds(value:vec4<u32>,count:u32)->Result {
    // Every normalized exact weight is nonnegative and their sum is one.
    // A term traverses one weight rounding, one multiply and at most n-1
    // ordered additions. gamma_(n+2) encloses those relative errors. The
    // extra absolute term encloses subnormal rounding/flush at each step.
    let k=count+2u;
    if(k<count || k>=16777216u){fail();return Result();}
    let nu=point(f32(k)*5.960464477539063e-8);
    let denominator=sub(point(1.0),nu);
    let gamma=div(nu,denominator);
    var out:Result;
    for(var c=0u;c<u32(params.h2.w);c+=1u){
        if(value[c]==0u){out.lo[c]=0.0;out.hi[c]=0.0;continue;}
        let under=div(mul(mul(point(f32(count)),point(f32(value[c])+4.0)),point(NORMAL)),mul(denominator,denominator));
        let radius=add(mul(point(f32(value[c])),gamma),under);
        out.lo[c]=down(guard(f32(value[c])-radius.y));
        out.hi[c]=up(guard(f32(value[c])+radius.y));
    }
    let lo=vec4<u32>(floor(clamp(out.lo,vec4<f32>(0.0),vec4<f32>(255.0))+vec4<f32>(0.5)));
    let hi=vec4<u32>(floor(clamp(out.hi,vec4<f32>(0.0),vec4<f32>(255.0))+vec4<f32>(0.5)));
    out.bytes=lo;out.work=vec4<u32>(select(0u,1u,!uncertain&&all(lo==hi)),count,0u,1u);
    out.widths=stage_widths;
    return out;
}
@compute @workgroup_size(8,8)
fn probe(@builtin(global_invocation_id) id:vec3<u32>) {
    if(any(id.xy>=params.size)){return;}
    uncertain=false;clips=0u;stage=1u;failed_stage=0u;next_vertex=4u;
    let index=id.y*params.size.x+id.x;
    let pixel=params.origin+vec2<i32>(id.xy);
    let u=row(params.h0.xyz,pixel);let v=row(params.h1.xyz,pixel);let w=row(params.h2.xyz,pixel);
    var polygon:Polygon;polygon.count=4u;
    polygon.p[0]=Vertex(point(0.0),point(0.0),5u,1u);polygon.p[1]=Vertex(point(1.0),point(0.0),6u,2u);
    polygon.p[2]=Vertex(point(1.0),point(1.0),10u,3u);polygon.p[3]=Vertex(point(0.0),point(1.0),9u,4u);
    var minimum=vec2<f32>(3.4028234663852886e38);var maximum=vec2<f32>(-3.4028234663852886e38);
    for(var i=0u;i<u32(params.h2.w);i+=1u){
        let denominator=eval(w,polygon.p[i]);if(sign(denominator)<=0){fail();}
        let x=add(div(eval(u,polygon.p[i]),denominator),point(f32(params.source_origin.x)));
        let y=add(div(eval(v,polygon.p[i]),denominator),point(f32(params.source_origin.y)));
        minimum=min(minimum,vec2<f32>(x.x,y.x));maximum=max(maximum,vec2<f32>(x.y,y.y));
    }
    var lo=vec4<f32>(0.0);var hi=vec4<f32>(0.0);
    let begin=vec2<i32>(floor(clamp(minimum,vec2<f32>(0.0),vec2<f32>(params.logical))));
    let end=vec2<i32>(ceil(clamp(maximum,vec2<f32>(0.0),vec2<f32>(params.logical))));
    if(!uncertain && params.h0.w==1.0 && all(minimum>=vec2<f32>(0.0)) && all(maximum<=vec2<f32>(params.logical)) && all(end>begin)){
        let first=native_bytes[u32(begin.y)*params.logical.x+u32(begin.x)];
        var same=true;
        for(var y=begin.y;y<end.y;y+=1){for(var x=begin.x;x<end.x;x+=1){same=same&&all(native_bytes[u32(y)*params.logical.x+u32(x)]==first);}}
        let extent=vec2<u32>(end-begin);
        if(same && extent.x<=0xffffffffu/extent.y){
            stage=2u;
            let constant=constant_bounds(first,extent.x*extent.y);
            if(constant.work.x==1u){results[index]=constant;return;}
            // Failure of this optimization is not a geometry failure.
            uncertain=false;failed_stage=0u;
        }
    }
    stage=3u;
    let total=measure(polygon,w);if(sign(total)<=0){fail();}
    for(var y=begin.y;y<end.y;y+=1){for(var x=begin.x;x<end.x;x+=1){
        if(uncertain){break;}
        clips+=1u;stage=4u;next_vertex=4u;
        var cell=clip(polygon,boundary(u,w,f32(x-params.source_origin.x),true),16u);
        cell=clip(cell,boundary(u,w,f32(x+1-params.source_origin.x),false),32u);
        cell=clip(cell,boundary(v,w,f32(y-params.source_origin.y),true),64u);
        cell=clip(cell,boundary(v,w,f32(y+1-params.source_origin.y),false),128u);
        stage=5u;
        let area=measure(cell,w);if(uncertain){break;}
        if(sign(area)>0){
            // Enclosure endpoints are binary32: they also enclose the exact
            // weight rounded once to binary32 before native multiplication.
            stage=6u;
            let weight=div(area,total);
            let native=native_bytes[u32(y)*params.logical.x+u32(x)];
            for(var channel=0u;channel<u32(params.h2.w);channel+=1u){
                stage=7u;
                let value=add(vec2<f32>(lo[channel],hi[channel]),mul(weight,point(f32(native[channel]))));
                lo[channel]=value.x;hi[channel]=value.y;
            }
        }
    }}
    let lower=vec4<u32>(floor(clamp(lo,vec4<f32>(0.0),vec4<f32>(255.0))+vec4<f32>(0.5)));
    let upper=vec4<u32>(floor(clamp(hi,vec4<f32>(0.0),vec4<f32>(255.0))+vec4<f32>(0.5)));
    // This prototype's fixtures are opaque. D85 alpha-dependent colour caps
    // and finite-cut coverage are separate requirements before production use.
    let certified=!uncertain && all(lower==upper);
    if(!uncertain && !certified){failed_stage=8u;}
    stage_widths[7]=max(max(hi.x-lo.x,hi.y-lo.y),max(hi.z-lo.z,hi.w-lo.w));
    results[index]=Result(lower,lo,hi,vec4<u32>(select(0u,1u,certified),clips,failed_stage,0u),stage_widths);
    if(!certified){let slot=atomicAdd(&ambiguous[0],1u);atomicStore(&ambiguous[slot+1u],index);}
}

@compute @workgroup_size(64)
fn replay(@builtin(global_invocation_id) id:vec3<u32>){
    if(id.x>=u32(params.h1.w)){return;}
    let header=replay_headers[id.x];var accumulator=vec4<u32>(0u);
    for(var i=0u;i<header.z;i+=1u){
        let term=replay_terms[header.y+i];
        let native=native_bytes[term.x];
        for(var c=0u;c<u32(params.h2.w);c+=1u){
            accumulator[c]=r32_add(accumulator[c],r32_mul(term.y,r32_byte_float(native[c])));
        }
    }
    let value=bitcast<vec4<f32>>(accumulator);
    let bytes=vec4<u32>(r32_store_byte(accumulator.x),r32_store_byte(accumulator.y),r32_store_byte(accumulator.z),r32_store_byte(accumulator.w));
    let previous=results[header.x];
    results[header.x]=Result(bytes,previous.lo,previous.hi,vec4<u32>(1u,header.z,previous.work.z,0u),previous.widths);
}

// Independent host-Q verification of every asserted exact-operation flag.
@compute @workgroup_size(64)
fn arithmetic_certificates(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.size.x){return;}
    let input=native_bytes[id.x];let a=bitcast<f32>(input.x);let b=bitcast<f32>(input.y);
    let s=guard(a+b);let p=guard(a*b);let q=divide(a,b);
    let flags=vec4<u32>(u32(sum_exact(a,b,s)),u32(product_exact(a,b,p)),u32(quotient_exact(a,b,q)),0u);
    var out:Result;out.lo=vec4<f32>(s,p,q,0.0);out.work=flags;
    out.bytes=vec4<u32>(r32_add(input.x,input.y),r32_mul(input.x,input.y),r32_store_byte(input.x),0u);
    results[id.x]=out;
}
