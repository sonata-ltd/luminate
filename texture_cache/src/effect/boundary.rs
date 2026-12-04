//! The boundary between a wgpu cache and the filter executor (D64): what a
//! texel of each holds, and the one conversion between them that every
//! wgpu filter path uses (`shader/effect.wgsl`'s `to_working` and
//! `to_cache`, through [`table`]).
//!
//! # Definitions
//!
//! - **Cache storage on wgpu** ([`CACHE_FORMAT`](crate::CACHE_FORMAT),
//!   `Rgba8UnormSrgb`): bytes `(b, A)` hold LINEAR light, premultiplied,
//!   then sRGB-encoded: alpha `α = A/255`, colour `decode(b/255) = c·α` with
//!   `c` the straight linear colour.
//! - **Cache storage on tiny-skia**: bytes `(P, A)` hold the straight colour
//!   ENCODED, then premultiplied: `P/255 = encode(c)·α`.
//! - **Filter working values** (both backends): the executor
//!   (`iced_animate::filter`) computes on `f32` premultiplied ENCODED values,
//!   `(P/255, A/255)` (Filter Effects 1 §5 on luminate's encoded colours):
//!   tiny-skia's bytes as `effect::run_software` loads them. On wgpu a
//!   texel's working value is the encoded-premultiplied byte that holds the
//!   same straight colour at the same alpha, divided by 255 exactly as the
//!   CPU divides.
//!
//! # The conversions (exact `f64`, one rounding each, tabulated once)
//!
//! - **To working** (a load): `A = 0` holds no colour: `P = 0`. Otherwise
//!   un-premultiply in linear light, `s = decode(b/255) / α` (clamped to 1:
//!   a colour past its coverage is white at that coverage), encode the
//!   straight colour, premultiply in encoded values and round:
//!   `P = round(255 · encode(s) · α)`. D85: the largest valid byte at the
//!   alpha (`srgb_cap`), which is how the store holds white there, and any
//!   byte past it load as white, `P = A` (the formula alone gives `A − 1`
//!   at some alphas, e.g. 168 at 101 is 100.497 steps: the store's hold
//!   would then lose white on a load/store cycle).
//! - **To cache** (a store): the executor's result is first rounded as the
//!   software backend stores it, `P = round(255·p)`, `A = round(255·a)`
//!   (D57's one rounding of a stored intermediate). Then `A = 0` holds no
//!   colour: `b = 0`. Otherwise un-premultiply in encoded values,
//!   `e = min(P/A, 1)`, decode, premultiply in linear light and round:
//!   `b = round(255 · encode(decode(e) · α))`, held at the largest byte
//!   whose decode is at most `α` (D85: every stored texel is a
//!   premultiplied colour; the hold binds only where the nearest byte of
//!   the colour at its full alpha lies just past it, e.g. `A = 1` stores
//!   white as 12, not 13).
//!
//! Rounding is to nearest, half up (no value lands within `1e-9` of a half:
//! a unit test). So the wgpu store of a filter's result is, byte for byte,
//! the software backend's store of the same working values carried into
//! wgpu's storage; at `A = 255` both conversions are the identity, so opaque
//! texels are the software backend's bytes. A store then a load gives back
//! every `P ≤ A` (unit test, every pair), so repeated load/store cycles hold
//! still after the first; the first load keeps of a cache texel what the
//! encoded-premultiplied byte can hold (linear premultiplied bytes resolve
//! more colours at a low alpha, `A = 1` has 13 valid against 2).

/// The sRGB decode (encoded `0..=1` to linear), IEC 61966-2-1.
fn decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB encode (linear `0..=1` to encoded), IEC 61966-2-1.
fn encode(l: f64) -> f64 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// The exact value, in steps, [`to_working`] rounds: `P` before rounding.
fn working_steps(b: u8, alpha: u8) -> f64 {
    let a = f64::from(alpha) / 255.0;
    let straight = (decode(f64::from(b) / 255.0) / a).min(1.0);
    255.0 * encode(straight) * a
}

/// The exact value, in steps, [`to_cache`] rounds: `b` before rounding.
fn cache_steps(p: u8, alpha: u8) -> f64 {
    let a = f64::from(alpha) / 255.0;
    let straight = (f64::from(p) / f64::from(alpha)).min(1.0);
    255.0 * encode(decode(straight) * a)
}

/// Rounds `steps` (non-negative) to the nearest byte, half up.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn byte(steps: f64) -> u8 {
    (steps + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// The working byte `P` of a wgpu cache texel's colour byte `b` at alpha
/// byte `alpha` (see the module's definitions). D85: the cap byte (the
/// largest valid at the alpha) is how white is stored at that alpha, so it
/// and every byte past it load as white, `P = A`; below it, the formula.
#[must_use]
pub(crate) fn to_working(b: u8, alpha: u8) -> u8 {
    if alpha == 0 {
        return 0;
    }
    if b >= iced_animate::premultiplied::srgb_cap()[usize::from(alpha)] {
        return alpha;
    }
    byte(working_steps(b, alpha))
}

/// The wgpu cache byte `b` of a stored working colour byte `p` at alpha
/// byte `alpha` (see the module's definitions): the nearest VALID byte at
/// that alpha (D85, `iced_animate::premultiplied::srgb_store`).
#[must_use]
pub(crate) fn to_cache(p: u8, alpha: u8) -> u8 {
    if alpha == 0 {
        return 0;
    }
    iced_animate::premultiplied::srgb_store(byte(cache_steps(p, alpha)), alpha)
}

/// Both conversions for every pair, as the shader reads them: entry
/// `alpha · 256 + x` holds `to_cache(x, alpha)` in its low byte and
/// `to_working(x, alpha)` in the next.
#[must_use]
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn table() -> &'static [u32] {
    static TABLE: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![0_u32; 65536];
        for alpha in 0..=255_u8 {
            for x in 0..=255_u8 {
                table[usize::from(alpha) * 256 + usize::from(x)] =
                    u32::from(to_cache(x, alpha)) | u32::from(to_working(x, alpha)) << 8;
            }
        }
        table
    })
}

/// A wgpu cache texel's working value: the executor's `f32` RGBA, as the
/// software backend loads its bytes (`byte / 255`).
#[must_use]
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn load(texel: [u8; 4]) -> [f32; 4] {
    let alpha = texel[3];
    let row = &table()[usize::from(alpha) * 256..];
    let mut out = [f32::from(alpha) / 255.0; 4];
    for c in 0..3 {
        out[c] = f32::from((row[usize::from(texel[c])] >> 8) as u8) / 255.0;
    }
    out
}

/// A working value stored into a wgpu cache: rounded as the software
/// backend stores it (`run_software`), then carried into wgpu's storage.
#[must_use]
#[cfg(any(feature = "wgpu", test))]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn store(texel: [f32; 4]) -> [u8; 4] {
    let software = texel.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    let alpha = software[3];
    let row = &table()[usize::from(alpha) * 256..];
    [
        row[usize::from(software[0])] as u8,
        row[usize::from(software[1])] as u8,
        row[usize::from(software[2])] as u8,
        alpha,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_texels_are_the_software_bytes() {
        for x in 0..=255_u8 {
            assert_eq!(to_working(x, 255), x, "load {x}");
            assert_eq!(to_cache(x, 255), x, "store {x}");
        }
    }

    #[test]
    fn no_alpha_holds_no_colour() {
        for x in 0..=255_u8 {
            assert_eq!(to_working(x, 0), 0);
            assert_eq!(to_cache(x, 0), 0);
        }
    }

    /// D85 meets D74 (question D91): the alphas at which the working bytes
    /// `A − 1` and `A` (white) both store as the largest VALID byte: the
    /// nearest byte of `A − 1`'s exact carried value already reaches the cap
    /// (found independently: the inverse transfer's cap against the exact
    /// value). There the two merge, and the cap loads as white.
    fn merged(alpha: u8) -> bool {
        if alpha < 2 {
            return false;
        }
        // `encode(1)` is not exactly 1 in `f64`; no byte lies within 1e-9 of
        // the limit otherwise (`d85_every_store_is_valid_and_the_nearest_valid`).
        let limit = encode(f64::from(alpha) / 255.0) + 1e-9;
        let cap = (0..=255_u8)
            .rev()
            .find(|&b| f64::from(b) / 255.0 <= limit)
            .unwrap_or(0);
        byte(cache_steps(alpha - 1, alpha)) >= cap
    }

    /// The working byte a load gives back for the stored working byte `p`:
    /// itself, but for `A − 1` where it merges with white (see [`merged`]).
    fn loads_back(p: u8, alpha: u8) -> u8 {
        if merged(alpha) && p == alpha - 1 {
            alpha
        } else {
            p
        }
    }

    /// Every stored working byte loads back as itself (D85: but `A − 1` at
    /// the merged alphas, which loads as white), so a load/store cycle
    /// after the first changes nothing; and the store keeps the order of
    /// colours (strictly, but for the merged pair).
    #[test]
    fn a_store_then_a_load_gives_back_every_working_byte() {
        for alpha in 1..=255_u8 {
            let mut last = None;
            for p in 0..=alpha {
                let b = to_cache(p, alpha);
                assert_eq!(
                    to_working(b, alpha),
                    loads_back(p, alpha),
                    "P {p} at alpha {alpha} (b {b})"
                );
                let merging = merged(alpha) && p == alpha;
                assert!(
                    last.is_none_or(|l| l < b || (merging && l == b)),
                    "P {p} at alpha {alpha}: not increasing"
                );
                last = Some(b);
            }
        }
    }

    /// D74: the working byte is the canonical stored intermediate, carried
    /// into the cache ONE TO ONE. Proved directly, over every alpha byte and
    /// every valid working colour byte `P <= A`, not by cycle stability (a
    /// lossy map can hold still after its first conversion):
    /// - the store is injective: no two working bytes share a cache byte, so
    ///   each alpha has exactly `A + 1` stored colours;
    /// - encoding then decoding recovers the working byte exactly, through
    ///   the tables and through the `f32` working value the executor sees
    ///   (`load`/`store`, `P / 255` then `round(255 p)`);
    /// - repeated load/store cycles hold still from the first, for every
    ///   cache byte (stored or not), and a stored byte holds still at once;
    /// - the limits: `A = 0` holds no colour either way (and an `f32` alpha
    ///   that rounds to 0 drops its colour), a load never yields `P > A`,
    ///   every cache byte at or past the white byte loads as white
    ///   (`P = A`), and a working byte past its alpha stores as white.
    ///
    /// D85 (question D91): every stored texel is valid, and at the alphas
    /// where `A − 1`'s nearest store reaches the cap ([`merged`]) the two
    /// share it: there, and only there, the store is not injective (`A`
    /// colours), and `A − 1` loads back as `A`. Asserted exactly, with the
    /// merged alphas found independently; everything else as before.
    #[test]
    fn the_working_byte_is_carried_one_to_one() {
        let mut merges = Vec::new();
        for alpha in 0..=255_u8 {
            let mut decoded: [Option<u8>; 256] = [None; 256];
            for p in 0..=alpha {
                let b = to_cache(p, alpha);
                if let Some(other) = decoded[usize::from(b)] {
                    assert!(
                        merged(alpha) && (other, p) == (alpha - 1, alpha),
                        "P {other} and {p} at alpha {alpha} both store as {b}"
                    );
                    merges.push(alpha);
                }
                decoded[usize::from(b)] = Some(p);
                let back = loads_back(p, alpha);
                assert_eq!(to_working(b, alpha), back, "P {p} at alpha {alpha} (b {b})");
                let texel = [b, b, b, alpha];
                let (pf, af) = (f32::from(back) / 255.0, f32::from(alpha) / 255.0);
                assert_eq!(load(texel), [pf, pf, pf, af], "P {p} at alpha {alpha}");
                assert_eq!(
                    store(load(texel)),
                    texel,
                    "f32 round trip of P {p} at {alpha}"
                );
            }
            let stored = decoded.iter().flatten().count();
            assert_eq!(
                stored,
                usize::from(alpha) + 1 - usize::from(merged(alpha)),
                "colours stored at alpha {alpha}"
            );
            let white = to_cache(alpha, alpha);
            for b in 0..=255_u8 {
                let p = to_working(b, alpha);
                assert!(
                    p <= alpha,
                    "b {b} at alpha {alpha} loads past its alpha: {p}"
                );
                if b >= white {
                    assert_eq!(p, alpha, "b {b} past white {white} at alpha {alpha}");
                }
                let first = store(load([b, b, b, alpha]));
                let second = store(load(first));
                assert_eq!(second, first, "cycle from b {b} at alpha {alpha}");
                // The first store keeps what the first load gave, but for
                // `A − 1` at a merged alpha, which becomes white.
                let kept = f32::from(loads_back(p, alpha)) / 255.0;
                assert_eq!(load(first)[0], kept, "b {b} at {alpha}");
            }
            for p in alpha.saturating_add(1)..=255 {
                assert_eq!(to_cache(p, alpha), white, "P {p} past alpha {alpha}");
            }
        }
        for b in 0..=255_u8 {
            assert_eq!(load([b, b, b, 0]), [0.0; 4]);
            assert_eq!(
                store([f32::from(b) / 255.0, 1.0, 0.5, 0.49 / 255.0]),
                [0; 4]
            );
        }
        let predicted: Vec<u8> = (0..=255).filter(|&a| merged(a)).collect();
        assert_eq!(merges, predicted);
        println!("D91: {} merged alphas: {merges:?}", merges.len());
    }

    /// D85: every store into the cache is a premultiplied colour at its
    /// stored alpha (decoded colour at most the alpha: by the inverse
    /// transfer, `b/255 ≤ encode(α)`), and of those the nearest the exact
    /// carried value; every pair (alpha byte, working byte, past-alpha
    /// working bytes included).
    #[test]
    fn d85_every_store_is_valid_and_the_nearest_valid() {
        let valid = |b: u8, alpha: u8| {
            let margin = f64::from(b) / 255.0 - encode(f64::from(alpha) / 255.0);
            assert!(
                margin.abs() > 1e-9 || (b == alpha && (alpha == 0 || alpha == 255)),
                "{b} at {alpha} lies on the limit"
            );
            margin <= 1e-9
        };
        let mut held = 0;
        for alpha in 0..=255_u8 {
            let cap = (0..=255_u8).rev().find(|&b| valid(b, alpha)).unwrap_or(0);
            for p in 0..=255_u8 {
                let b = to_cache(p, alpha);
                assert!(valid(b, alpha), "P {p} at alpha {alpha} stores {b}");
                let want = if alpha == 0 {
                    0
                } else {
                    byte(cache_steps(p, alpha)).min(cap)
                };
                if alpha > 0 && want < byte(cache_steps(p, alpha)) {
                    held += 1;
                }
                assert_eq!(b, want, "P {p} at alpha {alpha}");
            }
        }
        assert!(held > 100, "{held} stores held at the cap");
    }

    /// No rounding is decided by `f64` noise: every exact value is whole or
    /// at least `1e-9` from a half.
    #[test]
    fn no_conversion_lands_on_a_half() {
        let near_half = |steps: f64| {
            let fraction = steps - steps.floor();
            (fraction - 0.5).abs() < 1e-9
        };
        for alpha in 1..=255_u8 {
            for x in 0..=255_u8 {
                assert!(!near_half(working_steps(x, alpha)), "load {x} at {alpha}");
                if x <= alpha {
                    assert!(!near_half(cache_steps(x, alpha)), "store {x} at {alpha}");
                }
            }
        }
    }

    /// The low alphas: how many colours each storage resolves.
    #[test]
    fn a_low_alpha_resolves_more_colours_in_the_cache() {
        let colours = |alpha: u8| {
            let mut seen: Vec<u8> = (0..=255).map(|b| to_working(b, alpha)).collect();
            seen.dedup();
            seen.len()
        };
        // `A = 1`: P is 0 or 1; the cache's valid b run 0..=12 (D85: 13's
        // decode exceeds the alpha; before D85 white stored as 13).
        assert_eq!(colours(1), 2);
        assert_eq!(to_cache(1, 1), 12);
    }

    #[test]
    fn the_table_holds_both_conversions() {
        let table = table();
        for (alpha, x) in [(0_u8, 7_u8), (1, 13), (128, 100), (255, 37)] {
            let entry = table[usize::from(alpha) * 256 + usize::from(x)];
            assert_eq!(entry & 0xff, u32::from(to_cache(x, alpha)));
            assert_eq!((entry >> 8) & 0xff, u32::from(to_working(x, alpha)));
            assert_eq!(entry >> 16, 0);
        }
    }

    /// The red glass of `backend`'s overhanging pane (D64): opaque red
    /// blurred to `α = 0.6` keeps `r = 255` over white in linear light.
    #[test]
    fn translucent_red_stays_red_over_white() {
        let alpha = 153_u8;
        let b = to_cache(153, alpha);
        let over_white = decode(f64::from(b) / 255.0) + (1.0 - f64::from(alpha) / 255.0);
        assert!((encode(over_white) * 255.0).round() >= 255.0, "b {b}");
    }
}
