//! The two blending spaces, as independent `f64` references for tests:
//! tiny-skia blends sRGB-ENCODED bytes, wgpu blends in LINEAR light (its
//! caches and targets are `Rgba8UnormSrgb`: decoded on read, encoded on
//! write). The transfer functions are typed from IEC 61966-2-1 and share no
//! code with the renderer.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

pub(crate) mod clip;
pub(crate) mod glass;
pub(crate) mod resample;

/// The sRGB decode (encoded `0..=1` to linear).
pub(crate) fn decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB encode (linear `0..=1` to encoded).
pub(crate) fn encode(l: f64) -> f64 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// Where a backend blends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Space {
    /// tiny-skia: encoded bytes.
    Encoded,
    /// wgpu: linear light.
    Linear,
}

impl Space {
    /// The space `renderer` blends in.
    pub(crate) fn of(renderer: &iced_texture_cache::Renderer) -> Self {
        use iced_texture_cache::GradientRenderer as _;
        match renderer.gradient_encoding() {
            iced_texture_cache::iced_animate::gradient::Encoding::Srgb => Self::Encoded,
            iced_texture_cache::iced_animate::gradient::Encoding::Linear => Self::Linear,
            _ => unreachable!("a backend blending in a space this test does not model"),
        }
    }

    /// A stored encoded value (`0..=1`) in this space.
    pub(crate) fn of_encoded(self, e: f64) -> f64 {
        match self {
            Self::Encoded => e,
            Self::Linear => decode(e),
        }
    }

    /// A value of this space as the encoded value it is stored as (`0..=1`).
    pub(crate) fn to_encoded(self, v: f64) -> f64 {
        match self {
            Self::Encoded => v,
            Self::Linear => encode(v),
        }
    }

    /// The exact encoded value, in steps (`0..=255`), of opaque `under`
    /// with `colour` drawn over it at `alpha`: source-over in this space.
    pub(crate) fn over(self, colour: u8, alpha: f64, under: u8) -> f64 {
        let s = self.of_encoded(f64::from(colour) / 255.0);
        let d = self.of_encoded(f64::from(under) / 255.0);
        self.to_encoded(s * alpha + d * (1.0 - alpha)) * 255.0
    }

    /// The exact encoded value, in steps, of the average of `samples`
    /// (encoded bytes) taken in this space: a multisample resolve.
    pub(crate) fn average(self, samples: &[u8]) -> f64 {
        let sum: f64 = samples
            .iter()
            .map(|&b| self.of_encoded(f64::from(b) / 255.0))
            .sum();
        self.to_encoded(sum / samples.len() as f64) * 255.0
    }
}

/// The 8-bit values a store of the exact `steps` may hold: either value
/// around it (one, when it is whole to within `f64` noise).
pub(crate) fn stored(steps: f64) -> (u8, u8) {
    let lo = (steps + 1e-9).floor().clamp(0.0, 255.0);
    let hi = (steps - 1e-9).ceil().clamp(0.0, 255.0);
    (lo as u8, hi as u8)
}

/// Whether `got` is a store of `steps` (see [`stored`]).
pub(crate) fn holds(got: u8, steps: f64) -> bool {
    let (lo, hi) = stored(steps);
    (lo..=hi).contains(&got)
}

/// The largest encoded byte whose decoded value is at most the linear
/// alpha `alpha / 255`: the limit of a premultiplied colour stored in
/// an `Rgba8UnormSrgb` texel at that alpha (decoded colour ≤ alpha).
pub(crate) fn linear_limit(alpha: u8) -> u8 {
    let a = f64::from(alpha) / 255.0;
    (0..=255_u8)
        .rev()
        .find(|&k| decode(f64::from(k) / 255.0) <= a + 1e-12)
        .unwrap_or(0)
}

/// The texels (one channel's premultiplied colour byte, alpha byte) a
/// backend may store where an opaque colour (its encoded byte `colour`) is
/// drawn at `coverage` (or a colour's own alpha) into a TRANSPARENT texture:
/// - wgpu: the alpha linear, either byte around `255·coverage`; the colour
///   `encode(decode(colour)·coverage)`, either byte around it, and also each
///   capped to [`linear_limit`] of the stored alpha (the validity rule:
///   both the capped and the uncapped store are accepted, as the cap is
///   being built while these references are written);
/// - tiny-skia: the alpha either byte around `255·coverage`, the colour the
///   straight byte premultiplied by that alpha, either byte around it.
pub(crate) fn into_transparent(space: Space, colour: u8, coverage: f64) -> Vec<(u8, u8)> {
    let (a0, a1) = stored(255.0 * coverage);
    let mut out = Vec::new();
    for alpha in a0..=a1 {
        let (k0, k1) = match space {
            Space::Linear => stored(encode(decode(f64::from(colour) / 255.0) * coverage) * 255.0),
            Space::Encoded => stored(f64::from(colour) * f64::from(alpha) / 255.0),
        };
        for k in k0..=k1 {
            out.push((k, alpha));
            if space == Space::Linear {
                out.push((k.min(linear_limit(alpha)), alpha));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// What a backend may store for one channel where a texel as stored
/// (`colour`, premultiplied, and `alpha` bytes) is composited with `weight`
/// (its coverage times the composite's opacity) over an opaque `under`
/// byte, as an inclusive byte range:
/// - wgpu: decoded, blended in linear light, stored once;
/// - tiny-skia (`resample::write_straight`, then tiny-skia's source-over):
///   the straight colour stored, the alpha `weight·alpha` stored, the
///   premultiply stored, the destination's share `under·(255 − a)/255`
///   stored, summed; every combination enumerated.
pub(crate) fn composite(space: Space, colour: u8, alpha: u8, weight: f64, under: u8) -> (u8, u8) {
    let (c, a, u) = (f64::from(colour), f64::from(alpha), f64::from(under));
    match space {
        Space::Linear => {
            let v = weight * decode(c / 255.0) + (1.0 - weight * a / 255.0) * decode(u / 255.0);
            stored(encode(v.clamp(0.0, 1.0)) * 255.0)
        }
        Space::Encoded => {
            if alpha == 0 {
                return (under, under);
            }
            let (s0, s1) = stored((c * 255.0 / a).min(255.0));
            let (w0, w1) = stored(weight * a);
            let (mut lo, mut hi) = (u8::MAX, u8::MIN);
            for s in s0..=s1 {
                for w in w0..=w1 {
                    let (p0, p1) = stored(f64::from(s) * f64::from(w) / 255.0);
                    let (d0, d1) = stored(u * (255.0 - f64::from(w)) / 255.0);
                    for p in [p0, p1] {
                        for d in [d0, d1] {
                            let out = (u16::from(p) + u16::from(d)).min(255) as u8;
                            lo = lo.min(out);
                            hi = hi.max(out);
                        }
                    }
                }
            }
            (lo, hi)
        }
    }
}

/// [`composite`] of an opaque colour byte at `coverage`.
pub(crate) fn opaque_over(space: Space, colour: u8, coverage: f64, under: u8) -> (u8, u8) {
    composite(space, colour, 255, coverage, under)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transfer_round_trips_every_byte() {
        for b in 0..=255_u8 {
            let e = f64::from(b) / 255.0;
            assert!((encode(decode(e)) - e).abs() < 1e-12, "{b}");
        }
        // Published values: decode(0.5) = 0.214 041 1, encode(0.5) = 0.735 357 0.
        assert!((decode(0.5) - 0.214_041_1).abs() < 1e-7);
        assert!((encode(0.5) - 0.735_357_0).abs() < 1e-7);
    }

    #[test]
    fn white_over_black_at_half_coverage_is_half_light_or_half_byte() {
        // Linear: encode(0.5) = 187.5 steps; encoded: 127.5.
        assert_eq!(opaque_over(Space::Linear, 255, 0.5, 0), (187, 188));
        assert_eq!(opaque_over(Space::Encoded, 255, 0.5, 0), (127, 128));
        // Over white the software source-over is exact: P + 255 − A.
        assert_eq!(opaque_over(Space::Encoded, 0, 0.5, 255), (127, 128));
        // Nothing and everything.
        for space in [Space::Linear, Space::Encoded] {
            assert_eq!(opaque_over(space, 9, 0.0, 77), (77, 77));
            assert_eq!(opaque_over(space, 9, 1.0, 77), (9, 9));
        }
    }

    #[test]
    fn the_linear_limit_keeps_the_decoded_colour_at_most_the_alpha() {
        assert_eq!(linear_limit(255), 255);
        assert_eq!(linear_limit(0), 0);
        for alpha in 0..=255_u8 {
            let k = linear_limit(alpha);
            assert!(decode(f64::from(k) / 255.0) <= f64::from(alpha) / 255.0 + 1e-12);
            if k < 255 {
                assert!(decode(f64::from(k + 1) / 255.0) > f64::from(alpha) / 255.0);
            }
        }
        // White at half coverage, stored in a transparent sRGB texel: alpha
        // 127 or 128, colour around encode(0.5) = 187.5 steps.
        let texels = into_transparent(Space::Linear, 255, 0.5);
        assert!(texels.contains(&(188, 128)) && texels.contains(&(187, 127)));
        assert_eq!(
            into_transparent(Space::Encoded, 255, 0.5),
            vec![(127, 127), (128, 128)]
        );
    }
}
