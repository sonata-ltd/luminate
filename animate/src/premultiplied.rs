//! D85: the ONE validity invariant of a stored premultiplied texel, for
//! every arithmetic store into 8-bit sRGB storage (an `*Srgb` texture: each
//! colour channel sRGB-encoded, alpha linear, premultiplied in linear
//! light, `encode(c·α)` and `α`).
//!
//! **Valid**: a texel `(k, A)` is a premultiplied colour when its decoded
//! colour does not exceed its alpha, `decode(k/255) ≤ A/255` (IEC 61966-2-1,
//! exact real arithmetic). At each alpha byte the valid colour bytes are
//! `0..=srgb_cap()[A]`.
//!
//! **Stored**: an arithmetic store (a blend, a resolve, a gradient's
//! quantiser, a filter's boundary conversion) stores, of the colours valid
//! at its FINAL stored alpha byte, the one nearest the exact result: the
//! nearest encoded byte, held at the cap ([`srgb_store`]). The alpha is
//! rounded first, on its own; the colour is then constrained by it.
//!
//! A byte COPY (an identity composite, D72; a texture copy; a presentation
//! conversion) is not a store: it keeps the bytes it copies, valid or not,
//! and never clamps.
//!
//! Encoded storage (tiny-skia's premultiplied bytes) is the same rule with
//! the identity for `decode`: a colour byte at most its alpha byte.
//!
//! The Rust definition is [`srgb_cap`]; every WGSL path that stores
//! arithmetic results uploads it as a table (`iced_texture_cache`'s
//! `blend.wgsl` and `gradient.wgsl`; its filter boundary table is built
//! from [`srgb_store`]).

/// The sRGB decode in `f64` (encoded `0..=1` to linear).
fn decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// For every alpha byte `A`, the largest colour byte `k` whose decode is at
/// most the alpha: `decode(k/255) ≤ A/255`. (`f64` decides it exactly for
/// every pair: proved against exact integer arithmetic in the tests.)
#[must_use]
pub fn srgb_cap() -> &'static [u8; 256] {
    static TABLE: std::sync::OnceLock<[u8; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|alpha| {
            let alpha = u8::try_from(alpha).map_or(1.0, |a| f64::from(a) / 255.0);
            (0..=255_u8)
                .rev()
                .find(|&k| decode(f64::from(k) / 255.0) <= alpha)
                .unwrap_or(0)
        })
    })
}

/// Whether the stored texel `(colour, alpha)` is a premultiplied colour.
#[must_use]
pub fn srgb_valid(colour: u8, alpha: u8) -> bool {
    colour <= srgb_cap()[usize::from(alpha)]
}

/// The colour byte an arithmetic store holds whose exact result's NEAREST
/// encoded byte is `nearest`, at its final stored alpha byte `alpha`: the
/// nearest VALID byte. The valid bytes are a prefix (`0..=cap`), so it is
/// `nearest` held at the cap.
#[must_use]
pub fn srgb_store(nearest: u8, alpha: u8) -> u8 {
    nearest.min(srgb_cap()[usize::from(alpha)])
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
mod tests {
    use super::*;

    /// An unsigned integer in base-2^32 limbs, little end first: just
    /// enough arithmetic for the exact reference.
    #[derive(Clone)]
    struct Big(Vec<u64>);

    impl Big {
        fn one() -> Self {
            Self(vec![1])
        }

        fn times(mut self, m: u64) -> Self {
            assert!(m < 1 << 32);
            let mut carry = 0;
            for limb in &mut self.0 {
                let v = *limb * m + carry;
                *limb = v & 0xffff_ffff;
                carry = v >> 32;
            }
            while carry > 0 {
                self.0.push(carry & 0xffff_ffff);
                carry >>= 32;
            }
            self
        }

        fn power(base: u64, n: u32) -> Self {
            (0..n).fold(Self::one(), |b, _| b.times(base))
        }

        fn le(&self, other: &Self) -> bool {
            let trim = |v: &[u64]| v.len() - v.iter().rev().take_while(|&&l| l == 0).count();
            let (a, b) = (&self.0[..trim(&self.0)], &other.0[..trim(&other.0)]);
            if a.len() != b.len() {
                return a.len() < b.len();
            }
            for (x, y) in a.iter().rev().zip(b.iter().rev()) {
                if x != y {
                    return x < y;
                }
            }
            true
        }
    }

    /// `decode(c/255) ≤ a/255` in exact integer arithmetic, independent of
    /// `f64`: below the transfer's knee (`c/255 ≤ 0.04045`, i.e. `c ≤ 10`)
    /// `c/(255·12.92) ≤ a/255`, i.e. `100c ≤ 1292a`; above it,
    /// `((c/255 + 0.055)/1.055)^2.4 ≤ a/255` with the base
    /// `(1000c + 14025)/269025`, raised to the 5th power both sides:
    /// `(1000c + 14025)^12 · 255^5 ≤ a^5 · 269025^12`.
    fn exactly_valid(c: u8, a: u8) -> bool {
        let (c, a) = (u64::from(c), u64::from(a));
        if c <= 10 {
            return 100 * c <= 1292 * a;
        }
        let left = Big::power(1000 * c + 14025, 12)
            .times(255)
            .times(255)
            .times(255)
            .times(255)
            .times(255);
        let mut right = Big::power(269_025, 12);
        for _ in 0..5 {
            right = right.times(a);
        }
        left.le(&right)
    }

    /// The definition against exact arithmetic, for every alpha byte and
    /// every candidate colour byte.
    #[test]
    fn the_cap_is_exact_for_every_pair() {
        for a in 0..=255_u8 {
            for c in 0..=255_u8 {
                assert_eq!(
                    srgb_valid(c, a),
                    exactly_valid(c, a),
                    "colour {c} at alpha {a}"
                );
            }
        }
        let cap = srgb_cap();
        assert_eq!((cap[0], cap[1], cap[2], cap[255]), (0, 12, 21, 255));
        assert_eq!(cap[223], 240, "D72's texel: 241 at 223 is past its alpha");
        assert!(cap.windows(2).all(|w| w[0] <= w[1]), "non-decreasing");
    }

    /// The store is the nearest valid byte: for exact results all over each
    /// alpha's range (quarter steps, off ties), the valid byte nearest it,
    /// found by search over the exact reference.
    #[test]
    fn a_store_is_the_nearest_valid_byte() {
        for a in 0..=255_u8 {
            for quarter in 0..=1020_u32 {
                let steps = f64::from(quarter) / 4.0 + 0.1;
                let nearest = steps.round().min(255.0) as u8;
                let want = (0..=255_u8)
                    .filter(|&k| exactly_valid(k, a))
                    .min_by(|&x, &y| {
                        (f64::from(x) - steps)
                            .abs()
                            .total_cmp(&(f64::from(y) - steps).abs())
                    })
                    .expect("0 is always valid");
                assert_eq!(srgb_store(nearest, a), want, "{steps} at alpha {a}");
            }
        }
    }

    /// Zero alpha holds no colour; full alpha holds every colour.
    #[test]
    fn the_limits() {
        for c in 0..=255_u8 {
            assert_eq!(srgb_valid(c, 0), c == 0);
            assert!(srgb_valid(c, 255));
            assert_eq!(srgb_store(c, 0), 0);
            assert_eq!(srgb_store(c, 255), c);
        }
    }
}
