//! A frozen cross-fade (a snapshot: CSS Images 4 §7.4's interpolation
//! frozen into an image when a gradient's animation cannot interpolate) as
//! luminate declares it, typed from the declaration (docs/design/gradient.md,
//! "Animation"), not from the library: the frozen terms are rasterised once,
//! at the first draw's scale, one texel per device pixel of the gradient
//! box; each texel is the cross-fade's premultiplied value over the texel
//! (the same box filter as a pixel's), stored as IEEE half floats (round to
//! nearest, ties to even); a drawn pixel samples the texels bilinearly at
//! its centre, clamped to the edge texels, and is then stored as any
//! gradient pixel (`storage`).

/// `v` rounded to the nearest IEEE binary16 value (ties to even), for `v`
/// within its finite range (`|v| < 65 520`); subnormals included.
#[must_use]
pub fn half(v: f64) -> f64 {
    let ulp = half_ulp(v);
    let q = v / ulp;
    let f = q.floor();
    let r = if q - f == 0.5 {
        if f % 2.0 == 0.0 { f } else { f + 1.0 }
    } else {
        q.round()
    };
    r * ulp
}

/// The spacing of binary16 values about `v`: `2^(e − 10)` for `v` in
/// `[2^e, 2^(e+1))`, `2^-24` below the normal range.
#[must_use]
pub fn half_ulp(v: f64) -> f64 {
    let a = v.abs();
    if a < 2f64.powi(-14) {
        return 2f64.powi(-24);
    }
    let e = a.log2().floor();
    // `log2` can land an ulp off at a power of two.
    let e = if 2f64.powf(e) > a {
        e - 1.0
    } else if 2f64.powf(e + 1.0) <= a {
        e + 1.0
    } else {
        e
    };
    2f64.powf(e - 10.0)
}

/// How far a texel stored from a value within `error` of `v` can be from
/// `v`: the error plus half a binary16 step (at the larger magnitude).
#[must_use]
pub fn texel_error(v: [f64; 4], error: f64) -> f64 {
    let most = v.iter().fold(0.0_f64, |m, c| m.max(c.abs() + error));
    error + 0.5 * half_ulp(most)
}

/// The bilinear sample between texels `a` (top left), `b` (top right),
/// `c` (bottom left), `d` (bottom right) at fractions `fx`, `fy`.
#[must_use]
pub fn bilinear(a: [f64; 4], b: [f64; 4], c: [f64; 4], d: [f64; 4], fx: f64, fy: f64) -> [f64; 4] {
    std::array::from_fn(|k| {
        let top = a[k] + (b[k] - a[k]) * fx;
        let bottom = c[k] + (d[k] - c[k]) * fx;
        top + (bottom - top) * fy
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Binary16's own values and ties, checked against its definition.
    #[test]
    fn half_rounds_to_binary16() {
        assert_eq!(half(1.0), 1.0);
        assert_eq!(half_ulp(1.0), 2f64.powi(-10));
        assert_eq!(half_ulp(0.999), 2f64.powi(-11));
        // 1 + 2^-11 is a tie between 1 and 1 + 2^-10: to even (1).
        assert_eq!(half(1.0 + 2f64.powi(-11)), 1.0);
        // 1 + 3·2^-11 ties between 1 + 2^-10 and 1 + 2^-9: to even.
        assert_eq!(half(1.0 + 3.0 * 2f64.powi(-11)), 1.0 + 2f64.powi(-9));
        assert_eq!(half(0.1), 0.0999755859375);
        assert_eq!(half(2f64.powi(-25) * 3.0), 2f64.powi(-24) * 2.0);
        assert_eq!(half(-0.333_333), -0.333251953125);
    }
}
