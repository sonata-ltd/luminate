// The exactly rounded division the shaders share (item 4, D1; D17): put
// before `effect.wgsl` (`effect/gpu.rs`), `gradient.wgsl`
// (`gradient/gpu.rs`) and `composite.wgsl` (`composite.rs`), whose period
// and turn decisions `⌊x/L⌋` and read quotients take it, as RADV's `/` lands
// an ulp below an integer quotient and so in the period before
// (`tests/shader_algebra.rs`).
//
// `x / a` rounded to nearest, ties to even, as IEEE division (the
// executor's) rounds it: WGSL's `/` is only within 2.5 ULP, and the RTX 3050
// and Iris Xe differ from the CPU there (`tests/pairwise_sum.rs`). Zero,
// subnormal, infinite or NaN operands, and a quotient past the normal range,
// take WGSL's `/` (an adapter may flush subnormals anyway; the design note
// lists it).
//
// Loop-free (the shader split, 2026-12-01): the significands' quotient is
// estimated by WGSL's `/`, then made exact by an integer remainder. It
// equals the 24-step long division it replaces (`tests/data/divide_long.wgsl`)
// bit for bit on every input whenever the estimate is within 126 ULP of the
// real quotient; WGSL and Vulkan bound `/` there by 2.5 ULP. The proof is in
// docs/design/gradient.md, "The exact division"; `tests/divide.rs` checks it
// on the CPU (a model of this function) and on the GPU (this function). The
// long division's loop, inlined at every call site and unrolled, was most of
// Mesa ANV's 66 s, 3 GB compile of `gradient.wgsl`.
fn divide(x: f32, a: f32) -> f32 {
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
    // n in [d, 2d): the quotient's 24 bits are Q = ⌊2²³·n / d⌋, in
    // [2²³, 2²⁴). Both convert to f32 exactly (n < 2²⁵ is even past 2²⁴);
    // their f32 quotient times 2²³ (exact) is within 2.5 of 2²³·n/d, so its
    // truncation `q0` is within 4 of Q.
    let q0 = u32(f32(n) / f32(d) * 8388608.0);
    // The remainder 2²³·n − q0·d, exactly: its magnitude is below 2³¹
    // (|q0 − 2²³·n/d| < 128 suffices), so its value mod 2³² — what u32
    // arithmetic wraps to — read as an i32 is the remainder itself.
    let rem = bitcast<i32>((n << 23u) - q0 * d);
    // Floored division by d moves q0 to Q and the remainder into [0, d).
    let di = i32(d);
    var k = rem / di;
    var r = rem - k * di;
    if (r < 0) {
        k = k - 1;
        r = r + di;
    }
    var q = u32(i32(q0) + k);
    // Twice the remainder against d: past half rounds up, a tie to even.
    let twice = u32(r) << 1u;
    if (twice > d || (twice == d && (q & 1u) == 1u)) {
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
