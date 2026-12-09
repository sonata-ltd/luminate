//! The one validity invariant of a stored premultiplied texel, for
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
//! A byte COPY (an identity composite; a texture copy; a presentation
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

/// For every alpha byte `A`, the largest colour byte `k` whose sRGB decode is
/// at most the alpha: `decode(k/255) ≤ A/255` (IEC 61966-2-1, proved against
/// exact integer arithmetic for every `(k, A)` pair in the tests).
pub const SRGB_CAP: [u8; 256] = [
    0, 12, 21, 28, 33, 38, 42, 46, 49, 52, 55, 58, 61, 63, 66, 68, //
    70, 73, 75, 77, 79, 81, 82, 84, 86, 88, 89, 91, 93, 94, 96, 97, //
    99, 100, 102, 103, 104, 106, 107, 109, 110, 111, 112, 114, 115, 116, 117, 118, //
    120, 121, 122, 123, 124, 125, 126, 127, 129, 130, 131, 132, 133, 134, 135, 136, //
    137, 138, 139, 140, 141, 142, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, //
    151, 152, 153, 154, 155, 156, 157, 157, 158, 159, 160, 161, 161, 162, 163, 164, //
    165, 165, 166, 167, 168, 168, 169, 170, 171, 171, 172, 173, 174, 174, 175, 176, //
    176, 177, 178, 179, 179, 180, 181, 181, 182, 183, 183, 184, 185, 185, 186, 187, //
    187, 188, 189, 189, 190, 191, 191, 192, 193, 193, 194, 194, 195, 196, 196, 197, //
    197, 198, 199, 199, 200, 201, 201, 202, 202, 203, 204, 204, 205, 205, 206, 206, //
    207, 208, 208, 209, 209, 210, 210, 211, 212, 212, 213, 213, 214, 214, 215, 215, //
    216, 217, 217, 218, 218, 219, 219, 220, 220, 221, 221, 222, 222, 223, 223, 224, //
    224, 225, 226, 226, 227, 227, 228, 228, 229, 229, 230, 230, 231, 231, 232, 232, //
    233, 233, 234, 234, 235, 235, 236, 236, 237, 237, 237, 238, 238, 239, 239, 240, //
    240, 241, 241, 242, 242, 243, 243, 244, 244, 245, 245, 245, 246, 246, 247, 247, //
    248, 248, 249, 249, 250, 250, 251, 251, 251, 252, 252, 253, 253, 254, 254, 255, //
];

/// For every alpha byte `A`, the largest colour byte `k` whose decode is at
/// most the alpha: `decode(k/255) ≤ A/255`. Returns a reference to
/// [`SRGB_CAP`].
#[must_use]
pub const fn srgb_cap() -> &'static [u8; 256] {
    &SRGB_CAP
}

/// Whether the stored texel `(colour, alpha)` is a premultiplied colour.
#[must_use]
pub const fn srgb_valid(colour: u8, alpha: u8) -> bool {
    colour <= SRGB_CAP[alpha as usize]
}

/// The colour byte an arithmetic store holds whose exact result's NEAREST
/// encoded byte is `nearest`, at its final stored alpha byte `alpha`: the
/// nearest VALID byte. The valid bytes are a prefix (`0..=cap`), so it is
/// `nearest` held at the cap.
#[must_use]
pub const fn srgb_store(nearest: u8, alpha: u8) -> u8 {
    let cap = SRGB_CAP[alpha as usize];
    if nearest < cap { nearest } else { cap }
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
        assert_eq!(cap[223], 240, "241 at 223 is past its alpha");
        assert!(cap.windows(2).all(|w| w[0] <= w[1]), "non-decreasing");
    }

    /// The store is the nearest valid byte: for exact results all over each
    /// alpha's range (quarter steps, off ties), the valid byte nearest it,
    /// found by search over the exact reference.
    #[test]
    fn a_store_is_the_nearest_valid_byte() {
        for a in 0..=255_u8 {
            // The valid bytes at this alpha, found once rather than for
            // every quarter step (the sweep then runs in well under a second).
            let valid: Vec<u8> = (0..=255_u8).filter(|&k| exactly_valid(k, a)).collect();
            for quarter in 0..=1020_u32 {
                let steps = f64::from(quarter) / 4.0 + 0.1;
                let nearest = steps.round().min(255.0) as u8;
                let want = valid
                    .iter()
                    .copied()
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
