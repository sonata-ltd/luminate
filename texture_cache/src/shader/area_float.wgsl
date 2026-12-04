// Binary32 round-to-nearest, ties-even arithmetic for canonical AREA replay.
// All significant arithmetic is integer. Subnormal values remain bit patterns;
// neither driver FTZ nor contraction/reassociation can change an operation.
fn r32_magnitude(bits:u32)->u32 {return bits&0x7fffffffu;}
fn r32_nan(bits:u32)->bool {return r32_magnitude(bits)>0x7f800000u;}
fn r32_significand(bits:u32)->u32 {
    let fraction=bits&0x7fffffu;
    return select(fraction,fraction|0x800000u,(bits&0x7f800000u)!=0u);
}
fn r32_power(bits:u32)->i32 {
    return max(i32((bits>>23u)&255u),1)-150;
}
fn r32_bits(value:vec2<u32>)->u32 {
    return select(32u-countLeadingZeros(value.x),64u-countLeadingZeros(value.y),value.y!=0u);
}
fn r32_shift(value:u32,shift:u32)->vec2<u32> {
    if(shift==0u){return vec2<u32>(value,0u);}
    if(shift<32u){return vec2<u32>(value<<shift,value>>(32u-shift));}
    return vec2<u32>(0u,value<<(shift-32u));
}
fn r32_right(value:vec2<u32>,shift:u32)->u32 {
    if(shift==0u){return value.x;}
    if(shift<32u){return (value.x>>shift)|(value.y<<(32u-shift));}
    if(shift<64u){return value.y>>(shift-32u);}
    return 0u;
}
fn r32_bit(value:vec2<u32>,at:u32)->bool {
    if(at<32u){return ((value.x>>at)&1u)!=0u;}
    return ((value.y>>(at-32u))&1u)!=0u;
}
fn r32_sticky(value:vec2<u32>,count:u32)->bool {
    if(count==0u){return false;}
    if(count<32u){return (value.x&((1u<<count)-1u))!=0u;}
    if(count==32u){return value.x!=0u;}
    if(count<64u){return value.x!=0u||(value.y&((1u<<(count-32u))-1u))!=0u;}
    return any(value!=vec2<u32>(0u));
}
fn r32_rounded_integer(value:vec2<u32>,shift:i32)->u32 {
    if(shift<=0){return value.x<<u32(-shift);}
    if(shift>64){return 0u;}
    let distance=u32(shift);
    let truncated=r32_right(value,distance);
    let increment=r32_bit(value,distance-1u)&&(r32_sticky(value,distance-1u)||(truncated&1u)!=0u);
    return truncated+u32(increment);
}
// value * 2^power, with sign supplied separately. The callsites bound value
// to48 product bits or51 aligned-sum bits, so no integer carry is discarded.
fn r32_pack(sign:u32,value:vec2<u32>,power:i32)->u32 {
    if(all(value==vec2<u32>(0u))){return sign;}
    let leading=power+i32(r32_bits(value))-1;
    if(leading>127){return sign|0x7f800000u;}
    var exponent=max(leading,-126);
    var mantissa=r32_rounded_integer(value,exponent-23-power);
    if(mantissa==0u){return sign;}
    if(exponent == -126 && mantissa<0x800000u){return sign|mantissa;}
    if(mantissa>=0x1000000u){mantissa=mantissa>>1u;exponent+=1;}
    if(exponent>127){return sign|0x7f800000u;}
    return sign|(u32(exponent+127)<<23u)|(mantissa&0x7fffffu);
}
fn r32_product(a:u32,b:u32)->vec2<u32> {
    let bottom=(a&65535u)*(b&65535u);
    let middle=(a>>16u)*(b&65535u)+(a&65535u)*(b>>16u);
    let carry=(bottom>>16u)+(middle&65535u);
    return vec2<u32>((bottom&65535u)|((carry&65535u)<<16u),
        (a>>16u)*(b>>16u)+(middle>>16u)+(carry>>16u));
}
fn r32_mul(a:u32,b:u32)->u32 {
    let sign=(a^b)&0x80000000u;let am=r32_magnitude(a);let bm=r32_magnitude(b);
    if(r32_nan(a)||r32_nan(b)){return 0x7fc00000u;}
    if(am==0x7f800000u||bm==0x7f800000u){
        if(am==0u||bm==0u){return 0x7fc00000u;}
        return sign|0x7f800000u;
    }
    if(am==0u||bm==0u){return sign;}
    return r32_pack(sign,r32_product(r32_significand(a),r32_significand(b)),r32_power(a)+r32_power(b));
}
fn r32_add(a:u32,b:u32)->u32 {
    let am=r32_magnitude(a);let bm=r32_magnitude(b);
    if(r32_nan(a)||r32_nan(b)){return 0x7fc00000u;}
    if(am==0x7f800000u||bm==0x7f800000u){
        if(am==bm&&((a^b)&0x80000000u)!=0u){return 0x7fc00000u;}
        return select(b,a,am==0x7f800000u);
    }
    if(am==0u&&bm==0u){return (a&b)&0x80000000u;}
    if(am==0u){return b;}if(bm==0u){return a;}
    let ap=r32_power(a);let bp=r32_power(b);let base=min(ap,bp);
    // Beyond26 exponent positions the smaller magnitude is strictly below
    // half an ULP even on the lower side of an exact power of two.
    if(max(ap,bp)-base>26){return select(b,a,ap>bp);}
    let av=r32_shift(r32_significand(a),u32(ap-base));
    let bv=r32_shift(r32_significand(b),u32(bp-base));
    var value:vec2<u32>;var sign=a&0x80000000u;
    if(((a^b)&0x80000000u)==0u){
        let low=av.x+bv.x;value=vec2<u32>(low,av.y+bv.y+u32(low<av.x));
    }else{
        let a_greater=av.y>bv.y||(av.y==bv.y&&av.x>=bv.x);
        var large=av;var small=bv;
        if(!a_greater){large=bv;small=av;sign=b&0x80000000u;}
        value=vec2<u32>(large.x-small.x,large.y-small.y-u32(large.x<small.x));
        if(all(value==vec2<u32>(0u))){return 0u;}
    }
    return r32_pack(sign,value,base);
}
fn r32_byte_float(value:u32)->u32 {
    if(value==0u){return 0u;}
    let bits=32u-countLeadingZeros(value);
    return ((bits+126u)<<23u)|((value<<(24u-bits))&0x7fffffu);
}
// The canonical native store is clamp, separately-rounded +0.5, then floor.
fn r32_store_byte(value:u32)->u32 {
    if((value&0x80000000u)!=0u||r32_nan(value)){return 0u;}
    if(value>=0x437f0000u){return 255u;}
    let shifted=r32_add(value,0x3f000000u);
    let exponent=i32((shifted>>23u)&255u)-127;
    if(exponent<0){return 0u;}
    return min(255u,r32_significand(shifted)>>u32(23-exponent));
}
