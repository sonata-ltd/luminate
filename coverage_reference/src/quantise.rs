//! D99's quantiser table (version 1) and D85's validity, both decided in
//! exact rational arithmetic (no `f64`, no `powf`).

use std::sync::OnceLock;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Pow, Signed, Zero};

use crate::geom::Q;

fn int(v: i64) -> Q {
    Q::from_integer(BigInt::from(v))
}

/// The encoded value `e` as `(knee, y)`: below the transfer's knee the
/// decode is `e/12.92` exactly; above it, `y^(12/5)` with
/// `y = (e + 0.055)/1.055`.
enum Decode {
    Linear(Q),
    Power(Q),
}

fn decode(e: &Q) -> Decode {
    let knee = Q::new(4045.into(), 100_000.into());
    if *e <= knee {
        Decode::Linear(e / Q::new(1292.into(), 100.into()))
    } else {
        Decode::Power((e + Q::new(55.into(), 1000.into())) / Q::new(1055.into(), 1000.into()))
    }
}

/// Whether `decode(e) ≥ v` for a rational `v ≥ 0`.
fn decode_at_least(e: &Q, v: &Q) -> bool {
    match decode(e) {
        Decode::Linear(d) => d >= *v,
        // y^(12/5) ≥ v  ⇔  y^12 ≥ v^5 (both sides non-negative)
        Decode::Power(y) => Pow::pow(&y, 12_u32) >= Pow::pow(v, 5_u32),
    }
}

/// The smallest integer `n` in `lo..=hi` with `pred(n)`, for a monotone `pred`.
fn least(mut lo: i64, mut hi: i64, pred: impl Fn(i64) -> bool) -> i64 {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// D99 table version 1, exact: `linear[k] = round_half_away(decode(k/255)·2^24)`,
/// `midpoint[k] = ceil(decode((k+½)/255)·2^24)` for `k < 255`,
/// `midpoint[255] = u32::MAX`.
#[must_use]
pub fn table_v1() -> &'static ([u32; 256], [u32; 256]) {
    static TABLE: OnceLock<([u32; 256], [u32; 256])> = OnceLock::new();
    TABLE.get_or_init(|| {
        let one = 1_i64 << 24;
        let scale = int(one);
        let mut linear = [0_u32; 256];
        let mut midpoint = [u32::MAX; 256];
        for k in 0..256_i64 {
            let e = Q::new(k.into(), 255.into());
            // round half away (values are non-negative): the least n with
            // decode·2^24 < n + ½, i.e. the largest n with n − ½ ≤ decode·2^24.
            let n = least(0, one + 1, |n| {
                !decode_at_least(&e, &((int(n) + Q::new(1.into(), 2.into())) / &scale))
            });
            linear[k as usize] = u32::try_from(n).expect("fits");
        }
        for k in 0..255_i64 {
            let e = Q::new((2 * k + 1).into(), 510.into());
            // ceil: the least n with n ≥ decode·2^24
            let n = least(0, one, |n| {
                !decode_at_least(&e, &(int(n) / &scale)) || {
                    // n/2^24 == decode exactly also qualifies
                    let v = int(n) / &scale;
                    match decode(&e) {
                        Decode::Linear(d) => d == v,
                        Decode::Power(y) => Pow::pow(&y, 12_u32) == Pow::pow(&v, 5_u32),
                    }
                }
            });
            midpoint[k as usize] = u32::try_from(n).expect("fits");
        }
        (linear, midpoint)
    })
}

/// D85, exact: whether colour byte `c` is valid at alpha byte `a` in linear
/// (sRGB) storage: `decode(c/255) ≤ a/255`.
#[must_use]
pub fn valid_linear(c: u8, a: u8) -> bool {
    let e = Q::new(i64::from(c).into(), 255.into());
    let v = Q::new(i64::from(a).into(), 255.into());
    match decode(&e) {
        Decode::Linear(d) => d <= v,
        Decode::Power(y) => Pow::pow(&y, 12_u32) <= Pow::pow(&v, 5_u32),
    }
}

/// D85's largest valid colour byte at alpha byte `a`, linear storage.
#[must_use]
pub fn cap_linear(a: u8) -> u8 {
    static CAP: OnceLock<[u8; 256]> = OnceLock::new();
    CAP.get_or_init(|| {
        std::array::from_fn(|a| {
            let a = u8::try_from(a).expect("byte");
            (0..=255_u8)
                .rev()
                .find(|&c| valid_linear(c, a))
                .unwrap_or(0)
        })
    })[usize::from(a)]
}

/// The storage a run quantises into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    /// wgpu: premultiplied linear light, colour by the midpoint table, D85
    /// cap from the sRGB decode.
    Linear,
    /// CPU (tiny-skia): premultiplied encoded values, `⌊255·V + ½⌋`, colour
    /// at most alpha.
    Encoded,
}

fn clamp01(v: &Q) -> Q {
    if v.is_negative() {
        Q::zero()
    } else if *v > Q::one() {
        Q::one()
    } else {
        v.clone()
    }
}

/// `⌊255·v + ½⌋` (ties up), `v` clamped to `[0, 1]`.
#[must_use]
pub fn nearest_255(v: &Q) -> u8 {
    let x = clamp01(v) * int(255) + Q::new(1.into(), 2.into());
    u8::try_from(x.floor().to_integer()).unwrap_or(255)
}

/// The linear table's byte: the largest `k` with `v·2^24 ≥ midpoint[k−1]`.
#[must_use]
pub fn nearest_linear(v: &Q) -> u8 {
    let x = clamp01(v) * int(1 << 24);
    let (_, midpoint) = table_v1();
    let count = midpoint[..255]
        .iter()
        .take_while(|&&m| int(i64::from(m)) <= x)
        .count();
    u8::try_from(count).expect("at most 255")
}

/// The stored alpha byte of value `v_a`.
#[must_use]
pub fn alpha_byte(v_a: &Q) -> u8 {
    nearest_255(v_a)
}

/// The stored colour byte of value `v` at stored alpha byte `a`.
#[must_use]
pub fn colour_byte(space: Space, v: &Q, a: u8) -> u8 {
    match space {
        Space::Linear => nearest_linear(v).min(cap_linear(a)),
        Space::Encoded => nearest_255(v).min(a),
    }
}

/// The stored texel of an exact value (alpha first, then colour, then D85).
#[must_use]
pub fn quantise(space: Space, v: &[BigRational; 4]) -> [u8; 4] {
    let a = alpha_byte(&v[3]);
    [
        colour_byte(space, &v[0], a),
        colour_byte(space, &v[1], a),
        colour_byte(space, &v[2], a),
        a,
    ]
}
