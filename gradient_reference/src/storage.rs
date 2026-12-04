//! The 8-bit storage boundary a gradient's pixel crosses once (D68, D73),
//! modelled independently of the library: from the declared contract in
//! `docs/design/gradient.md` ("Dithering and quantisation") and the sRGB
//! transfer of IEC 61966-2-1, in `f64`, sharing no code with
//! `iced_animate::gradient::paint`.
//!
//! - A [`Target::Encoded`] target (tiny-skia) is given sRGB-ENCODED
//!   premultiplied values and stores them as given: level `round(255·v)`.
//! - A [`Target::Srgb`] target (`wgpu`'s `Rgba8UnormSrgb` caches and
//!   windows) is given LINEAR premultiplied values. It stores each colour
//!   channel sRGB-encoded and alpha linearly: a colour's level is
//!   `round(255·encode(v))`, alpha's `round(255·a)`.
//!
//! In both, per pixel and in this order (the contract's steps 1–6):
//! 1. alpha clamped to `[0, 1]`; an exact 0 stores `(0, 0, 0, 0)` with no
//!    noise;
//! 2. alpha's level: 255 from [`OPAQUE`] up, with no noise; else
//!    `round(255·a + n_a)` clamped to `[0, 255]`;
//! 3. each colour channel clamped to `[0, 1]`, then in the stored encoding;
//! 4. its level `round(255·e + n_c)` clamped to `[0, cap(qa)]`, where
//!    `cap(qa)` is the largest level whose value in the target's blending
//!    space does not exceed alpha's (`qa` itself on an encoded target);
//! 5. rounding to nearest, an exact half away from zero;
//! 6. the target holds the levels; a composite reads them back as
//!    `decode(k/255)` (sRGB) or `k/255` (encoded) and `qa/255`.
//!
//! `n` is the D68 noise ([`noise`]), or 0 undithered.

/// The sRGB decode (encoded `0..=1` to linear), IEC 61966-2-1.
#[must_use]
pub fn decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB encode (linear `0..=1` to encoded), IEC 61966-2-1.
#[must_use]
pub fn encode(l: f64) -> f64 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// How a target stores what it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// Given encoded premultiplied values, stores them as given
    /// (tiny-skia); blends encoded values.
    Encoded,
    /// Given linear premultiplied values, stores colour sRGB-encoded and
    /// alpha linearly (`Rgba8UnormSrgb`); blends in linear light.
    Srgb,
}

/// The alpha from which a pixel is stored as opaque, with no noise:
/// `1 − 2⁻¹²` (the contract's "alpha 0 and 1 are kept").
pub const OPAQUE: f64 = 1.0 - 1.0 / 4096.0;

/// Rounding to nearest, an exact half away from zero (`f64::round`).
#[must_use]
pub fn round_half_away(x: f64) -> f64 {
    x.round()
}

/// The largest colour level allowed with alpha level `qa`: the largest `k`
/// whose value in the target's blending space is at most `qa/255`.
///
/// Derived in closed form, not by a search: on an encoded target the
/// colour's value is `k/255`, so `k ≤ qa`. On an sRGB target it is
/// `decode(k/255)`, and `decode` is strictly increasing, so `decode(k/255)
/// ≤ qa/255 ⇔ k ≤ 255·encode(qa/255)`: the floor of that. The floor is
/// exact for every `qa` because `255·encode(qa/255)` is a whole number only
/// at `qa` 0 and 255 (checked to be at least `10⁻⁶` from one elsewhere, by
/// this module's tests), where it is taken as such.
#[must_use]
pub fn cap(target: Target, qa: u8) -> u8 {
    match target {
        Target::Encoded => qa,
        Target::Srgb => match qa {
            0 => 0,
            255 => 255,
            _ => (255.0 * encode(f64::from(qa) / 255.0)).floor() as u8,
        },
    }
}

/// The D68 noise for channel `c` (0–3) of texel `(x, y)` measured from the
/// gradient box's rounded device origin, in levels: `(B[p₁] + B[p₂] + 1)/256
/// − 1`, `p₁ = ((x + 13c) mod 64, (y + 7c) mod 64)`, `p₂ = ((x + 13c + 19)
/// mod 64, (y + 7c + 32) mod 64)`, `B` the 64 × 64 table row by row (the
/// library's `paint::BLUE_NOISE`: data, passed in).
#[must_use]
pub fn noise(table: &[u8; 4096], x: i64, y: i64, c: usize) -> f64 {
    let c = c as i64;
    let read = |dx: i64, dy: i64| -> f64 {
        let u = (x + dx).rem_euclid(64);
        let v = (y + dy).rem_euclid(64);
        f64::from(table[(v * 64 + u) as usize])
    };
    (read(13 * c, 7 * c) + read(13 * c + 19, 7 * c + 32) + 1.0) / 256.0 - 1.0
}

/// The levels `target` stores for the premultiplied `value` (in what the
/// target is given: encoded for [`Target::Encoded`], linear for
/// [`Target::Srgb`]) with noise `n` (levels; zeros undithered).
#[must_use]
pub fn store(target: Target, value: [f64; 4], n: [f64; 4]) -> [u8; 4] {
    let value = value.map(|v| if v.is_nan() { 0.0 } else { v });
    let a = value[3].clamp(0.0, 1.0);
    if a == 0.0 {
        return [0; 4];
    }
    let qa = if a >= OPAQUE {
        255.0
    } else {
        round_half_away(255.0 * a + n[3]).clamp(0.0, 255.0)
    };
    let qa = qa as u8;
    let limit = f64::from(cap(target, qa));
    let level = |v: f64, n: f64| -> u8 {
        let v = v.clamp(0.0, 1.0);
        let e = match target {
            Target::Encoded => v,
            Target::Srgb => encode(v),
        };
        round_half_away(255.0 * e + n).clamp(0.0, limit) as u8
    };
    [
        level(value[0], n[0]),
        level(value[1], n[1]),
        level(value[2], n[2]),
        qa,
    ]
}

/// Every store of a value within `error` (absolute, each channel) of
/// `value`: per channel the least and the greatest level. [`store`] is
/// non-decreasing in every input (alpha's level in alpha; a colour's in its
/// value and, through the cap, in alpha), so the extremes are the stores of
/// the two corners `value ∓ error`.
#[must_use]
pub fn store_range(target: Target, value: [f64; 4], n: [f64; 4], error: f64) -> [(u8, u8); 4] {
    let low = store(target, value.map(|v| v - error), n);
    let high = store(target, value.map(|v| v + error), n);
    [0, 1, 2, 3].map(|c| (low[c], high[c]))
}

/// A stored colour level's value in the target's blending space.
#[must_use]
pub fn stored_value(target: Target, level: u8) -> f64 {
    let e = f64::from(level) / 255.0;
    match target {
        Target::Encoded => e,
        Target::Srgb => decode(e),
    }
}

/// The exact result, in encoded steps (`0..=255`), of the stored pixel
/// `levels` drawn source-over an opaque `under` (an encoded byte), in the
/// target's blending space, before the composite's own store.
#[must_use]
pub fn over(target: Target, levels: [u8; 4], under: u8) -> [f64; 3] {
    let alpha = f64::from(levels[3]) / 255.0;
    let d = stored_value(target, under);
    [0, 1, 2].map(|c| {
        let v = (stored_value(target, levels[c]) + d * (1.0 - alpha)).clamp(0.0, 1.0);
        255.0
            * match target {
                Target::Encoded => v,
                Target::Srgb => encode(v),
            }
    })
}

/// The exact result, in encoded steps, of the CONTINUOUS premultiplied
/// `value` (unstored, the ideal) drawn source-over an opaque `under`.
#[must_use]
pub fn over_ideal(target: Target, value: [f64; 4], under: u8) -> [f64; 3] {
    let alpha = value[3].clamp(0.0, 1.0);
    let d = stored_value(target, under);
    [0, 1, 2].map(|c| {
        let v = (value[c].clamp(0.0, 1.0) + d * (1.0 - alpha)).clamp(0.0, 1.0);
        255.0
            * match target {
                Target::Encoded => v,
                Target::Srgb => encode(v),
            }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The closed-form cap against its definition by search, for every
    /// alpha level; and the floor's margin from a whole number.
    #[test]
    fn the_cap_is_the_largest_level_within_alpha() {
        for qa in 0..=255_u8 {
            let by_search = (0..=255_u8)
                .rev()
                .find(|&k| decode(f64::from(k) / 255.0) <= f64::from(qa) / 255.0)
                .unwrap();
            assert_eq!(cap(Target::Srgb, qa), by_search, "qa {qa}");
            assert_eq!(cap(Target::Encoded, qa), qa);
            if qa != 0 && qa != 255 {
                let x = 255.0 * encode(f64::from(qa) / 255.0);
                assert!((x - x.round()).abs() > 1e-6, "qa {qa}: {x}");
            }
        }
        // Worked by hand (both above the linear segment's 0.0031308):
        // 255·(1.055·(1/255)^(1/2.4) − 0.055) = 12.71 → 12;
        // 255·(1.055·(2/255)^(1/2.4) − 0.055) = 21.66 → 21.
        assert_eq!(cap(Target::Srgb, 1), 12);
        assert_eq!(cap(Target::Srgb, 2), 21);
    }

    /// Alpha below half a level: undithered it stores nothing at all;
    /// dithered, noise that lifts `255·a + n_a` to a half or more stores
    /// alpha 1, and the colour may then reach `cap(1)` (12 on an sRGB
    /// target, 1 on an encoded one) and no further; noise that does not
    /// leaves alpha 0 and so every colour 0 whatever its own noise.
    #[test]
    fn alpha_below_half_a_level() {
        // White at alpha 0.4/255: linear premultiplied (a, a, a, a).
        let a = 0.4 / 255.0;
        let white = [a, a, a, a];
        for target in [Target::Srgb, Target::Encoded] {
            assert_eq!(store(target, white, [0.0; 4]), [0; 4]);
            // n_a 0.0: 0.4 rounds to 0, the colour's +0.9 noise is capped.
            assert_eq!(store(target, white, [0.9, 0.9, 0.9, 0.0]), [0; 4]);
            // n_a 0.1: exactly 0.5 → 1 (a half away from zero).
            let lifted = store(target, white, [0.0, 0.9, -0.9, 0.1 + 1e-12]);
            assert_eq!(lifted[3], 1, "{target:?}");
        }
        // sRGB: the colour level of a = 0.4/255 is 255·12.92·a = 5.168:
        // n 0 → 5, n 0.9 → 6.07 → 6, n −0.9 → 4.27 → 4: all under cap(1) = 12.
        assert_eq!(
            store(Target::Srgb, white, [0.0, 0.9, -0.9, 0.2]),
            [5, 6, 4, 1]
        );
        // Encoded: 255·a = 0.4 → 0, 1.3 → 1 (cap 1), −0.5 → −1 → 0.
        assert_eq!(
            store(Target::Encoded, white, [0.0, 0.9, -0.9, 0.2]),
            [0, 1, 0, 1]
        );
        // The cap binds: white at alpha 1.4/255 with alpha noise −0.95
        // stores alpha 0 (0.45 → 0) and so colour 0; with −0.85, alpha 1
        // (0.55 → 1) and colour min(round(255·encode(1.4/255) − 0.85), 12)
        // = min(round(16.72 − 0.85), 12) = 12.
        let a = 1.4 / 255.0;
        let white = [a, a, a, a];
        assert_eq!(store(Target::Srgb, white, [-0.85, 0.0, 0.0, -0.95]), [0; 4]);
        assert_eq!(
            store(Target::Srgb, white, [-0.85, 0.0, 0.0, -0.85]),
            [12, 12, 12, 1]
        );
        // An exact 0 alpha takes no noise at all.
        assert_eq!(store(Target::Srgb, [0.0; 4], [0.99; 4]), [0; 4]);
        // From OPAQUE up, alpha is 255 whatever its noise.
        assert_eq!(
            store(
                Target::Srgb,
                [1.0, 1.0, 1.0, OPAQUE],
                [0.0, 0.0, 0.0, -0.99]
            )[3],
            255
        );
        assert_eq!(
            store(
                Target::Srgb,
                [1.0, 1.0, 1.0, OPAQUE - 1e-9],
                [0.0, 0.0, 0.0, -0.99]
            )[3],
            254
        );
    }

    /// Store ranges widen only where an input is within `error` of a
    /// rounding tie.
    #[test]
    fn a_store_range_is_one_level_away_from_ties() {
        let v = [0.25, 0.5, 0.75, 1.0];
        let range = store_range(Target::Srgb, v, [0.0; 4], 1e-9);
        assert!(range.iter().all(|(lo, hi)| lo == hi), "{range:?}");
        // 255·a = 127.5 exactly: either side of the tie.
        let range = store_range(Target::Encoded, [0.0, 0.0, 0.0, 0.5], [0.0; 4], 1e-9);
        assert_eq!(range[3], (127, 128));
    }

    /// The noise's values: a multiple of 1/256 in (−1, 1), summing to 0 over
    /// its period for a table holding each byte 16 times.
    #[test]
    fn the_noise_formula() {
        let table: [u8; 4096] = std::array::from_fn(|i| (i % 256) as u8);
        for c in 0..4 {
            let mut sum = 0.0;
            for y in 0..64 {
                for x in 0..64 {
                    let n = noise(&table, x, y, c);
                    assert!(n > -1.0 && n < 1.0);
                    assert_eq!((n * 256.0).fract(), 0.0);
                    sum += n;
                }
            }
            assert_eq!(sum, 0.0);
        }
        // Periodic in 64, negative coordinates included.
        assert_eq!(noise(&table, -1, -65, 2), noise(&table, 63, 63, 2));
    }

    #[test]
    fn composites() {
        // Opaque white stored, over black: itself.
        // (Within f64 noise: encode(decode(1)) is 1 − 2⁻⁵³.)
        let near = |v: [f64; 3], e: f64| v.iter().all(|x| (x - e).abs() < 1e-9);
        assert!(near(over(Target::Srgb, [255; 4], 0), 255.0));
        // Transparent over white: white.
        assert!(near(over(Target::Srgb, [0; 4], 255), 255.0));
        // Black at alpha 254 over white, linear: 1/255 left, encoded 12.71
        // steps (see the cap's worked value).
        let v = over(Target::Srgb, [0, 0, 0, 254], 255);
        assert!((v[0] - 12.71).abs() < 0.005, "{v:?}");
        let v = over(Target::Encoded, [0, 0, 0, 254], 255);
        assert!((v[0] - 1.0).abs() < 1e-9, "{v:?}");
    }
}
