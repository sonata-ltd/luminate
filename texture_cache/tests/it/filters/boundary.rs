//! Analytic sRGB boundary between wgpu caches (`Rgba8UnormSrgb`: linear
//! premultiplied, then sRGB-encoded) and CSS Filter Effects' premultiplied
//! encoded-sRGB working space (`encode(c)·α`).
//!
//! Verifies:
//! - analytic `filter_load_from_cache` and `filter_store_into_cache` against an
//!   independent `f64` IEC 61966-2-1 reference across every `(byte, alpha)` pair,
//! - full round-trip precision preservation at low alphas (no 8-bit working-byte
//!   quantisation!),
//! - GPU filter shader perceptual parity (`GPU_VS_REFERENCE`) against the CPU executor
//!   between analytic conversions across matrices, blurs, shadows, chains,
//!   opaque sources, and repeated load/store cycles.
#![cfg(feature = "wgpu")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use luminate_testkit::space;
use luminate_testkit::tolerance::ROUNDING;

use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Size, Vector};
use iced_texture_cache::effect::{Image, Plan, TexelRect};
use iced_texture_cache::testing::{filter_load_from_cache, filter_store_into_cache};

/// Analytic `f64` reference for loading a wgpu `Rgba8UnormSrgb` cache texel
/// into CSS Filter Effects' premultiplied encoded-sRGB working space.
fn ref_load(b: u8, alpha: u8) -> f64 {
    if alpha == 0 {
        return 0.0;
    }
    let a = f64::from(alpha) / 255.0;
    let straight = (space::decode(f64::from(b) / 255.0) / a).min(1.0);
    space::encode(straight) * a
}

/// Analytic `f64` reference for storing a premultiplied encoded-sRGB working
/// value into a wgpu `Rgba8UnormSrgb` cache texel byte.
fn ref_store(p: f64, a: f64) -> u8 {
    let a = a.clamp(0.0, 1.0);
    let alpha = (a * 255.0).round().clamp(0.0, 255.0) as u8;
    if alpha == 0 {
        return 0;
    }
    let straight = (p / a).clamp(0.0, 1.0);
    (space::encode(space::decode(straight) * a) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Analytic load matches the independent `f64` reference across every
/// `(byte, alpha)` pair without quantising to 8-bit working bytes, and
/// round-trips every valid premultiplied cache byte to within 1 LSB.
#[test]
fn every_cache_texel_loads_and_round_trips_analytically() {
    for alpha in 0..=255_u8 {
        let a_f = f32::from(alpha) / 255.0;
        let cap = space::linear_limit(alpha);
        for b in 0..=255_u8 {
            let got = filter_load_from_cache([b, b, b, alpha]);
            let want = ref_load(b, alpha);
            assert!(
                (f64::from(got[0]) - want).abs() < 1e-5,
                "load b={b} alpha={alpha}: got={} want={want}",
                got[0]
            );
            assert_eq!(got[3], a_f);
            let stored = filter_store_into_cache(got);
            assert_eq!(stored[3], alpha);
            if alpha == 0 {
                assert_eq!(stored, [0; 4]);
            } else if b <= cap {
                assert!(
                    ROUNDING.holds(stored[0], b),
                    "round-trip b={b} alpha={alpha}: got {} ({})",
                    stored[0],
                    ROUNDING.reason
                );
            } else {
                // Bytes past valid premultiplied cap clamp straight colour to 1.0.
                let white = ref_store(f64::from(alpha) / 255.0, f64::from(alpha) / 255.0);
                assert!(
                    ROUNDING.holds(stored[0], white),
                    "clamped b={b} alpha={alpha}: got {} want {white} ({})",
                    stored[0],
                    ROUNDING.reason
                );
            }
        }
    }
    // Low alpha preserves full precision (e.g. alpha=1 resolves > 2 distinct
    // working values, unlike the retired 8-bit working-byte LUT).
    let mut distinct: Vec<u32> = (0..=12_u8)
        .map(|b| filter_load_from_cache([b, b, b, 1])[0].to_bits())
        .collect();
    distinct.dedup();
    assert_eq!(distinct.len(), 13, "alpha=1 keeps all 13 valid levels");
}

/// Analytic store matches the independent `f64` reference across every
/// working `(p, alpha)` pair within [`ROUNDING`].
#[test]
fn every_working_byte_stores_as_the_reference() {
    for alpha in 0..=255_u8 {
        for p in 0..=alpha {
            let pf = f32::from(p) / 255.0;
            let af = f32::from(alpha) / 255.0;
            let got = filter_store_into_cache([pf, pf, pf, af]);
            let want = ref_store(f64::from(pf), f64::from(af));
            assert_eq!(got[3], alpha);
            assert!(
                ROUNDING.holds(got[0], want),
                "store P={p} alpha={alpha}: got={} want={want} ({})",
                got[0],
                ROUNDING.reason
            );
        }
    }
}

/// Source texels of every colour byte at every alpha (`x` the colour, `y`
/// the alpha), the channels apart so that a matrix mixes them.
fn every_pair() -> (Vec<u8>, Size<u32>) {
    let size = Size::new(256, 256);
    let mut bytes = Vec::with_capacity(256 * 256 * 4);
    for y in 0..256_u32 {
        for x in 0..256_u32 {
            bytes.extend([x as u8, ((x * 7 + y) % 256) as u8, (255 - x) as u8, y as u8]);
        }
    }
    (bytes, size)
}

/// CPU reference model: load -> `Plan::run` -> store for either sRGB-typed
/// (`Rgba8UnormSrgb`, analytic boundary) or unorm (`Rgba8Unorm`, direct
/// encoded bytes) cache storage.
fn model(plan: &Plan, source: &[u8], size: Size<u32>, srgb: bool) -> Vec<u8> {
    let rect = TexelRect::new(0, 0, i64::from(size.width), i64::from(size.height));
    let mut input = Image::new(rect);
    for y in 0..i64::from(size.height) {
        for x in 0..i64::from(size.width) {
            let at = ((y * i64::from(size.width) + x) * 4) as usize;
            let texel = [source[at], source[at + 1], source[at + 2], source[at + 3]];
            let loaded = if srgb {
                filter_load_from_cache(texel)
            } else {
                texel.map(|b| f32::from(b) / 255.0)
            };
            input.set(x, y, loaded);
        }
    }
    let output = plan.run(&input, rect);
    let mut out = Vec::with_capacity(source.len());
    for y in 0..i64::from(size.height) {
        for x in 0..i64::from(size.width) {
            let stored = if srgb {
                filter_store_into_cache(output.at(x, y))
            } else {
                output
                    .at(x, y)
                    .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            };
            out.extend(stored);
        }
    }
    out
}

/// The plans: matrices (which un-premultiply), blurs plain and reduced, a
/// shadow, chains.
fn plans() -> Vec<(&'static str, Vec<Filter>)> {
    let blur = |px: f32| Filter::Blur(Length::px(px));
    vec![
        (
            "hue-rotate, saturate",
            vec![Filter::HueRotate(Degrees(130.0)), Filter::Saturate(1.7)],
        ),
        ("invert", vec![Filter::Invert(1.0)]),
        ("blur 2.5", vec![blur(2.5)]),
        (
            "blur 9, brightness 3, contrast 2",
            vec![blur(9.0), Filter::Brightness(3.0), Filter::Contrast(2.0)],
        ),
        (
            "shadow",
            vec![Filter::DropShadow(
                DropShadow::new(Vector::new(3.3, -2.1), Color::from_rgba(0.1, 0.0, 0.4, 0.7))
                    .with_blur(Length::px(3.2)),
            )],
        ),
    ]
}

mod gpu {
    use super::*;
    use iced_texture_cache::testing::GpuFilters;
    use luminate_testkit::tolerance::{GPU_VS_REFERENCE, Tolerance};

    /// At the alpha 0/1 boundary of a blur tail the two sides differ by
    /// less than one level in linear light, which the sRGB toe magnifies;
    /// there the colour is compared in linear light, within [`ROUNDING`]
    /// plus the half level of the alpha tie.
    const ALPHA_TOE_LINEAR_LEVELS: f64 = 1.5;

    struct FilterFormat {
        tag: &'static str,
        srgb: bool,
        build: fn() -> Option<GpuFilters>,
    }

    /// Both cache storage formats: `Rgba8UnormSrgb` (analytic sRGB boundary)
    /// and `Rgba8Unorm` (direct encoded boundary). Built one at a time inside
    /// each loop so a test never holds two GPU permits simultaneously.
    const FILTER_FORMATS: [FilterFormat; 2] = [
        FilterFormat {
            tag: "srgb",
            srgb: true,
            build: GpuFilters::for_srgb_caches,
        },
        FilterFormat {
            tag: "unorm",
            srgb: false,
            build: GpuFilters::new,
        },
    ];

    fn compare(
        name: &str,
        got: &[u8],
        want: &[u8],
        width: u32,
        tolerance: Tolerance,
        srgb: bool,
    ) -> Option<String> {
        let mut worst = 0_i32;
        let mut over = 0_usize;
        let mut first = None;
        for (texel, (g, w)) in got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0)
            .enumerate()
        {
            let alpha_diff = (i32::from(g[3]) - i32::from(w[3])).abs();
            let alpha_edge_zero = srgb && alpha_diff == 1 && (g[3] == 0 || w[3] == 0);
            for c in 0..4 {
                let diff = (i32::from(g[c]) - i32::from(w[c])).abs();
                worst = worst.max(diff);
                let bad = if c < 3 && alpha_edge_zero {
                    // At the alpha 0/1 boundary of a blur tail, linear light differs
                    // by < 1/255 while the 12.92x sRGB toe maps alpha=1 to ~4-12.
                    (space::decode(f64::from(g[c]) / 255.0)
                        - space::decode(f64::from(w[c]) / 255.0))
                    .abs()
                        * 255.0
                        > ALPHA_TOE_LINEAR_LEVELS
                } else {
                    diff > i32::from(tolerance.levels)
                };
                if bad {
                    over += 1;
                    if first.is_none() {
                        first = Some((texel % width as usize, texel / width as usize, w, g));
                    }
                }
            }
        }
        (over > 0).then(|| {
            format!(
                "{name}: {over} channels outside tolerance (worst {worst}; {})",
                tolerance.reason
            )
        })
    }

    /// Every colour at every alpha through each plan, for both `Rgba8UnormSrgb`
    /// and `Rgba8Unorm`: GPU matches the CPU model within 2 LSB.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_translucent_colour_filters_as_the_model() {
        let (source, size) = every_pair();
        for FilterFormat { tag, srgb, build } in FILTER_FORMATS {
            let gpu = build().expect("a GPU adapter");
            let mut wrong = Vec::new();
            for (name, list) in plans() {
                let plan = Plan::new(&FilterList::new(list), 1.0);
                let got = gpu.run_bytes(&plan, &source, size, (0, 0), size, None);
                let want = model(&plan, &source, size, srgb);
                wrong.extend(compare(
                    &format!("{tag} {name}"),
                    &got,
                    &want,
                    size.width,
                    GPU_VS_REFERENCE,
                    srgb,
                ));
            }
            assert!(wrong.is_empty(), "{} ({tag}): {wrong:?}", gpu.adapter());
        }
    }

    /// Opaque sources: opaque outputs match the software bytes within 2 LSB,
    /// and translucent outputs match the format's store (`filter_store_into_cache`
    /// for `Rgba8UnormSrgb`, direct software bytes for `Rgba8Unorm`) within 2 LSB.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn opaque_sources_store_the_software_bytes() {
        let size = Size::new(64, 48);
        let mut source = Vec::new();
        for y in 0..size.height {
            for x in 0..size.width {
                let inside = (12..52).contains(&x) && (10..38).contains(&y);
                source.extend(if inside {
                    [(x * 5) as u8, (y * 9 + x) as u8, (200 - x) as u8, 255]
                } else {
                    [0; 4]
                });
            }
        }
        for FilterFormat { tag, srgb, build } in FILTER_FORMATS {
            let gpu = build().expect("a GPU adapter");
            let mut wrong = Vec::new();
            for (name, list) in plans() {
                let plan = Plan::new(&FilterList::new(list), 1.0);
                let got = gpu.run_bytes(&plan, &source, size, (0, 0), size, None);
                let rect = TexelRect::new(0, 0, i64::from(size.width), i64::from(size.height));
                let mut input = Image::new(rect);
                for (i, texel) in source.chunks(4).enumerate() {
                    let (x, y) = (i as i64 % 64, i as i64 / 64);
                    input.set(x, y, std::array::from_fn(|c| f32::from(texel[c]) / 255.0));
                }
                let output = plan.run(&input, rect);
                for (i, got) in got.chunks(4).enumerate() {
                    let (x, y) = (i as i64 % 64, i as i64 / 64);
                    let software: [u8; 4] = output
                        .at(x, y)
                        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
                    let carried = if srgb {
                        filter_store_into_cache(output.at(x, y))
                    } else {
                        software
                    };
                    let diff_alpha = (i32::from(got[3]) - i32::from(software[3])).abs();
                    let diff_carried = (0..4)
                        .map(|c| (i32::from(got[c]) - i32::from(carried[c])).abs())
                        .max()
                        .unwrap_or(0);
                    // The GPU executor against the CPU plan's stored bytes:
                    // GPU_VS_REFERENCE.
                    let levels = i32::from(GPU_VS_REFERENCE.levels);
                    if diff_alpha > levels || diff_carried > levels {
                        wrong.push(format!(
                            "{tag} {name} at ({x}, {y}): got={got:?} carried={carried:?} sw={software:?} ({})",
                            GPU_VS_REFERENCE.reason
                        ));
                    }
                }
            }
            assert!(
                wrong.is_empty(),
                "{} ({tag}): {:?}",
                gpu.adapter(),
                &wrong[..wrong.len().min(8)]
            );
        }
    }

    /// Repeated load/store cycles: a blurred picture filtered repeatedly
    /// matches the format's model within 2 LSB and stays stable inside uniform
    /// translucent interiors without drift, for both `Rgba8UnormSrgb` and
    /// `Rgba8Unorm`.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn repeated_load_store_cycles_hold_still() {
        const W: usize = 176;
        let size = Size::new(W as u32, 64);
        let blocks: [[u8; 4]; 5] = [
            [6, 10, 12, 1],
            [100, 60, 20, 128],
            [200, 120, 90, 30],
            [9, 4, 2, 0],
            [250, 128, 3, 220],
        ];
        let mut source = vec![0_u8; W * 64 * 4];
        for y in 8..56_usize {
            for x in 8..168_usize {
                let at = (y * W + x) * 4;
                source[at..at + 4].copy_from_slice(&blocks[(x - 8) / 32]);
            }
        }
        let plan = Plan::new(&FilterList::new([Filter::Blur(Length::px(1.5))]), 1.0);
        for FilterFormat { tag, srgb, build } in FILTER_FORMATS {
            let gpu = build().expect("a GPU adapter");
            let mut current = source.clone();
            let mut wanted = current.clone();
            let mut wrong = Vec::new();
            let mut interiors = Vec::new();
            for cycle in 0..4 {
                let got = gpu.run_bytes(&plan, &current, size, (0, 0), size, None);
                wanted = model(&plan, &wanted, size, srgb);
                wrong.extend(compare(
                    &format!("{tag} cycle {cycle}"),
                    &got,
                    &wanted,
                    W as u32,
                    GPU_VS_REFERENCE,
                    srgb,
                ));
                let centres: Vec<[u8; 4]> = (0..5)
                    .map(|k| {
                        let at = (32 * W + 24 + 32 * k) * 4;
                        [got[at], got[at + 1], got[at + 2], got[at + 3]]
                    })
                    .collect();
                interiors.push(centres);
                current = got;
            }
            for (k, block) in blocks.iter().enumerate() {
                let landed = if srgb {
                    filter_store_into_cache(filter_load_from_cache(*block))
                } else {
                    *block
                };
                for (cycle, centres) in interiors.iter().enumerate() {
                    let diff = (0..4)
                        .map(|c| (i32::from(centres[k][c]) - i32::from(landed[c])).abs())
                        .max()
                        .unwrap_or(0);
                    if diff > i32::from(GPU_VS_REFERENCE.levels) {
                        wrong.push(format!(
                            "{tag} block {block:?} cycle {cycle}: {:?} vs {landed:?} (diff {diff}; {})",
                            centres[k], GPU_VS_REFERENCE.reason
                        ));
                    }
                }
            }
            assert!(wrong.is_empty(), "{} ({tag}): {wrong:?}", gpu.adapter());
        }
    }
}
