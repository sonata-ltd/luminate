// The test reference for `divide` (`src/shader/divide.wgsl`): the exactly
// rounded division as first written for the gradient work, by 24 steps of
// integer long division over the significands. `divide` must equal it bit
// for bit on every input (`tests/it/sampling/divide.rs`; the proof is in
// docs/design/gradient.md, "The exact division"). Its loop is what made
// Mesa ANV's compile of `gradient.wgsl` take 66 s and 3 GB: each of the 14
// call sites, inlined, had its 24 steps unrolled.
//
// `x / a` rounded to nearest, ties to even, as IEEE division rounds it. Zero,
// subnormal, infinite or NaN operands, and a quotient past the normal range,
// take WGSL's `/`.
fn divide_long(x: f32, a: f32) -> f32 {
    let xb = bitcast<u32>(x);
    let ab = bitcast<u32>(a);
    let xe = (xb >> 23u) & 0xffu;
    let ae = (ab >> 23u) & 0xffu;
    if (xe == 0u || ae == 0u || xe == 255u || ae == 255u) {
        return x / a;
    }
    var n = (xb & 0x7fffffu) | 0x800000u;
    let d = (ab & 0x7fffffu) | 0x800000u;
    var e = i32(xe) - i32(ae) + 127;
    if (n < d) {
        n = n << 1u;
        e = e - 1;
    }
    // n in [d, 2d): 24 quotient bits, the first 1.
    var q = 0u;
    for (var i = 0; i < 24; i++) {
        q = q << 1u;
        if (n >= d) {
            n = n - d;
            q = q | 1u;
        }
        n = n << 1u;
    }
    // n is now twice the remainder: past half of d rounds up.
    if (n > d || (n == d && (q & 1u) == 1u)) {
        q = q + 1u;
        if (q == 0x1000000u) {
            q = 0x800000u;
            e = e + 1;
        }
    }
    if (e <= 0 || e >= 255) {
        return x / a;
    }
    let sign = (xb ^ ab) & 0x80000000u;
    return bitcast<f32>(sign | (u32(e) << 23u) | (q & 0x7fffffu));
}
