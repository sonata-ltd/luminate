//! An independent `f64` reference for one 2×2 halving of a stored texture
//! (`reduce.rs`'s documented contract): the four texels' average in LINEAR
//! light, premultiplied, a texel past an odd edge transparent; the result
//! stored in the backend's own encoding (D62). It shares no code with the
//! renderer: the transfer functions are `space`'s.
//!
//! What may round: each value the backend STORES in 8 bits may hold either
//! 8-bit value around the exact one (`super::stored`).
//! - wgpu (`Rgba8UnormSrgb`, a texel `encode(c·a)`): decoded on read, the
//!   linear premultiplied values averaged, stored once (colour encoded,
//!   alpha linear).
//! - tiny-skia (a texel `encode(c)·a`): each texel un-premultiplied to its
//!   straight encoded byte (a store), decoded and premultiplied in linear
//!   light; the alpha averaged (a store); the average un-premultiplied and
//!   encoded to the straight byte (a store); premultiplied back (a store).
//!   Every combination of those stores is enumerated.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

// Declared by a test crate next to its `mod space` (`#[path]`), so
// `space/mod.rs` needs no change.
use crate::space::{Space, decode, encode, holds, stored};

/// Whether `got` (RGBA, premultiplied, as stored) is a store of the halving
/// of `texels` (four RGBA texels as stored) in `space`, channel by channel.
/// `Err` with what does not hold.
pub(crate) fn halving_holds(
    space: Space,
    texels: [[u8; 4]; 4],
    got: [u8; 4],
) -> Result<(), String> {
    let alpha_steps: f64 = texels.iter().map(|t| f64::from(t[3])).sum::<f64>() / 4.0;
    if !holds(got[3], alpha_steps) {
        return Err(format!("alpha {} is no store of {alpha_steps}", got[3]));
    }
    for channel in 0..3 {
        let ok = match space {
            Space::Linear => {
                let light: f64 = texels
                    .iter()
                    .map(|t| decode(f64::from(t[channel]) / 255.0))
                    .sum::<f64>()
                    / 4.0;
                holds(got[channel], encode(light) * 255.0)
            }
            Space::Encoded => encoded_halving(texels, channel, got[3], got[channel]),
        };
        if !ok {
            return Err(format!(
                "channel {channel}: {} is no store of the halving of {texels:?}",
                got[channel]
            ));
        }
    }
    Ok(())
}

/// The software backend's halving of one channel, every store either way:
/// whether `colour` at the stored alpha `alpha` is one of its results.
fn encoded_halving(texels: [[u8; 4]; 4], channel: usize, alpha: u8, colour: u8) -> bool {
    if alpha == 0 {
        return colour == 0;
    }
    // Each texel's straight byte, either way (none for no alpha).
    let straights: Vec<Vec<f64>> = texels
        .iter()
        .map(|t| {
            if t[3] == 0 {
                return vec![0.0];
            }
            let exact = (f64::from(t[channel]) * 255.0 / f64::from(t[3])).min(255.0);
            let (lo, hi) = stored(exact);
            if lo == hi {
                vec![f64::from(lo)]
            } else {
                vec![f64::from(lo), f64::from(hi)]
            }
        })
        .collect();
    let mut choice = [0_usize; 4];
    loop {
        // Σ linear(straight)·a over the four, against the stored alpha.
        let sum: f64 = (0..4)
            .map(|i| decode(straights[i][choice[i]] / 255.0) * f64::from(texels[i][3]) / 255.0)
            .sum();
        let average = sum / 4.0;
        let straight = encode((average / (f64::from(alpha) / 255.0)).min(1.0)) * 255.0;
        let (s0, s1) = stored(straight);
        for s in [s0, s1] {
            if holds(colour, f64::from(s) * f64::from(alpha) / 255.0) {
                return true;
            }
        }
        // The next combination.
        let mut i = 0;
        loop {
            if i == 4 {
                return false;
            }
            choice[i] += 1;
            if choice[i] < straights[i].len() {
                break;
            }
            choice[i] = 0;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_halving_of_black_and_white_is_linear_half_grey() {
        let (black, white) = ([0, 0, 0, 255], [255, 255, 255, 255]);
        // linear 0.5 encodes to 187.5 steps: either store.
        for space in [Space::Linear, Space::Encoded] {
            assert!(
                halving_holds(space, [black, white, white, black], [188, 188, 188, 255]).is_ok()
            );
            assert!(
                halving_holds(space, [black, white, white, black], [128, 128, 128, 255]).is_err()
            );
        }
    }

    #[test]
    fn transparency_halves_the_coverage_and_keeps_the_colour() {
        let red = [255, 0, 0, 255];
        let halves = [red, [0; 4], red, [0; 4]];
        // tiny-skia: encode(1)·½; wgpu: encode(1·½) = 187.5 steps.
        assert!(halving_holds(Space::Encoded, halves, [128, 0, 0, 128]).is_ok());
        assert!(halving_holds(Space::Linear, halves, [188, 0, 0, 128]).is_ok());
        assert!(halving_holds(Space::Linear, halves, [128, 0, 0, 128]).is_err());
    }
}
