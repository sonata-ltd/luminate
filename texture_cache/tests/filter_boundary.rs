//! D64: the boundary between wgpu's caches and the filter executor.
//!
//! wgpu caches hold `encode(c·α)` (linear light, premultiplied, then
//! encoded); the executor works on premultiplied ENCODED values
//! `encode(c)·α`, as the software backend stores them. Every wgpu filter
//! path converts at its load and its store (`effect/boundary.rs`). Here:
//! the conversions against an independent `f64` reference (`space`), then
//! the wgpu filter shader, byte for byte, against the software executor run
//! between those conversions — every colour at every alpha, zero and tiny
//! alphas, single filters and chains, and repeated load/store cycles.
#![cfg(feature = "wgpu")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod space;

use iced_animate::filter::{DropShadow, Filter, FilterList, Image, Plan, TexelRect};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Size, Vector};
use iced_texture_cache::testing::{filter_load_from_cache, filter_store_into_cache};

/// Rounds exact `steps` to the nearest byte, half up.
fn byte(steps: f64) -> u8 {
    (steps + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// D85's independently derived largest cache byte whose decoded linear
/// value remains premultiplied at `alpha`.
fn valid_cap(alpha: u8) -> u8 {
    let a = f64::from(alpha) / 255.0;
    (0..=255_u8)
        .rev()
        .find(|&byte| {
            let margin = space::decode(f64::from(byte) / 255.0) - a;
            assert!(
                margin.abs() > 1e-9 || (byte == alpha && (alpha == 0 || alpha == 255)),
                "cap comparison is not decided independently: byte {byte}, alpha {alpha}"
            );
            margin <= 0.0
        })
        .unwrap_or(0)
}

/// The load, independently: un-premultiply in linear light (straight
/// clamped to 1), encode, premultiply in encoded values, round; no colour
/// without alpha.
#[test]
fn every_cache_texel_loads_as_the_reference() {
    for alpha in 0..=255_u8 {
        for b in 0..=255_u8 {
            let got = filter_load_from_cache([b, b, b, alpha]);
            let a = f64::from(alpha) / 255.0;
            let cap = valid_cap(alpha);
            let want = if alpha == 0 {
                0
            // White at this alpha is stored at `cap`, not at `alpha`.
            // Loading it (or an invalid byte past it) clamps the straight
            // colour to one, hence the working premultiplied byte is A.
            } else if b >= cap {
                alpha
            } else {
                let straight = (space::decode(f64::from(b) / 255.0) / a).min(1.0);
                byte(255.0 * space::encode(straight) * a)
            };
            assert_eq!(got[0], f32::from(want) / 255.0, "b {b} at alpha {alpha}");
            assert_eq!(got[3], f32::from(alpha) / 255.0);
        }
    }
}

/// The store, independently: the software backend's byte, un-premultiplied
/// in encoded values, decoded, premultiplied in linear light, rounded.
#[test]
fn every_working_byte_stores_as_the_reference() {
    for alpha in 0..=255_u8 {
        for p in 0..=alpha {
            let got = filter_store_into_cache([
                f32::from(p) / 255.0,
                f32::from(p) / 255.0,
                f32::from(p) / 255.0,
                f32::from(alpha) / 255.0,
            ]);
            let a = f64::from(alpha) / 255.0;
            let want = if alpha == 0 {
                0
            } else {
                byte(255.0 * space::encode(space::decode(f64::from(p) / f64::from(alpha)) * a))
                    .min(valid_cap(alpha))
            };
            assert_eq!(got, [want, want, want, alpha], "P {p} at alpha {alpha}");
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

/// What the wgpu store holds after `plan` on `source` (cache bytes, the
/// target the source's own rect): the executor between the conversions.
fn model(plan: &Plan, source: &[u8], size: Size<u32>) -> Vec<u8> {
    let rect = TexelRect::new(0, 0, i64::from(size.width), i64::from(size.height));
    let mut input = Image::new(rect);
    for y in 0..i64::from(size.height) {
        for x in 0..i64::from(size.width) {
            let at = ((y * i64::from(size.width) + x) * 4) as usize;
            let texel = [source[at], source[at + 1], source[at + 2], source[at + 3]];
            input.set(x, y, filter_load_from_cache(texel));
        }
    }
    let output = plan.run(&input, rect);
    let mut out = Vec::with_capacity(source.len());
    for y in 0..i64::from(size.height) {
        for x in 0..i64::from(size.width) {
            out.extend(filter_store_into_cache(output.at(x, y)));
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

    fn filters() -> GpuFilters {
        GpuFilters::for_caches().expect("a GPU adapter")
    }

    fn compare(name: &str, got: &[u8], want: &[u8], width: u32) -> Option<String> {
        let differ: Vec<usize> = (0..want.len()).filter(|&i| got[i] != want[i]).collect();
        let first = differ.first().map(|&i| {
            let texel = i / 4;
            let at = texel * 4;
            (
                texel % width as usize,
                texel / width as usize,
                &want[at..at + 4],
                &got[at..at + 4],
            )
        });
        eprintln!(
            "boundary: {name}: {} bytes differ, first (x, y, model, gpu) {first:?}",
            differ.len()
        );
        (!differ.is_empty()).then(|| format!("{name}: {} bytes", differ.len()))
    }

    /// Every colour at every alpha (zero and tiny ones included) through
    /// each plan: the wgpu store equals the executor between the
    /// conversions, byte for byte.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_translucent_colour_filters_as_the_model() {
        let gpu = filters();
        let (source, size) = every_pair();
        let mut wrong = Vec::new();
        for (name, list) in plans() {
            let plan = FilterList::new(list).plan(1.0);
            let got = gpu.run_bytes(&plan, &source, size, (0, 0), size, None);
            let want = model(&plan, &source, size);
            wrong.extend(compare(name, &got, &want, size.width));
        }
        eprintln!("boundary: adapter {}", gpu.adapter());
        assert!(wrong.is_empty(), "{}: {wrong:?}", gpu.adapter());
    }

    /// Opaque sources: the working values are the software backend's own
    /// bytes, so every opaque result is the software backend's byte and
    /// every translucent one its byte carried into wgpu's storage; alphas
    /// are the software backend's everywhere.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn opaque_sources_store_the_software_bytes() {
        let gpu = filters();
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
        let mut wrong = Vec::new();
        for (name, list) in plans() {
            let plan = FilterList::new(list).plan(1.0);
            let got = gpu.run_bytes(&plan, &source, size, (0, 0), size, None);
            // The software backend: bytes / 255 in, rounded bytes out.
            let rect = TexelRect::new(0, 0, i64::from(size.width), i64::from(size.height));
            let mut input = Image::new(rect);
            for (i, texel) in source.chunks(4).enumerate() {
                let (x, y) = (i as i64 % 64, i as i64 / 64);
                input.set(x, y, std::array::from_fn(|c| f32::from(texel[c]) / 255.0));
            }
            let output = plan.run(&input, rect);
            let mut opaque = 0;
            let mut translucent = 0;
            for (i, got) in got.chunks(4).enumerate() {
                let (x, y) = (i as i64 % 64, i as i64 / 64);
                let software: [u8; 4] = output
                    .at(x, y)
                    .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
                let carried = filter_store_into_cache(output.at(x, y));
                if got[3] != software[3] || got != carried {
                    wrong.push(format!("{name} at ({x}, {y}): {got:?} vs {software:?}"));
                } else if software[3] == 255 {
                    opaque += 1;
                    if got[..3] != software[..3] {
                        wrong.push(format!(
                            "{name} at ({x}, {y}): opaque {got:?} vs {software:?}"
                        ));
                    }
                } else if software[3] > 0 {
                    translucent += 1;
                }
            }
            eprintln!("boundary: {name}: {opaque} opaque, {translucent} translucent texels");
        }
        assert!(
            wrong.is_empty(),
            "{}: {:?}",
            gpu.adapter(),
            &wrong[..wrong.len().min(8)]
        );
    }

    /// The boundary's cost, measured (printed, not asserted): wall clock,
    /// median of 11 runs after 2 warm-ups, of a 2048² job through the store
    /// path (upload, the passes, read back) with `Rgba8Unorm` textures (no
    /// conversion: the executor's bytes as they are) and with the caches'
    /// sRGB format (the hardware's decode, the nearest-byte search, both
    /// table conversions). A point filter, where load and store are most of
    /// the work, and a reduced blur.
    #[test]
    #[ignore = "needs a GPU adapter; a measurement"]
    fn the_boundary_cost() {
        let size = Size::new(2048, 2048);
        let source: Vec<u8> = (0..2048 * 2048_u32)
            .flat_map(|i| {
                let a = i % 251;
                [(i % 7) * a / 7, (i % 13) * a / 13, a / 2, a].map(|v| v as u8)
            })
            .collect();
        for (plan_name, list) in [
            ("invert", vec![Filter::Invert(1.0)]),
            ("blur 9", vec![Filter::Blur(Length::px(9.0))]),
        ] {
            let plan = FilterList::new(list).plan(1.0);
            for (name, filters) in [
                ("unorm, no conversion", GpuFilters::new()),
                ("caches' sRGB, converted", GpuFilters::for_caches()),
            ] {
                let filters = filters.expect("a GPU adapter");
                let mut times: Vec<f64> = (0..13)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        let _ = filters.run_bytes(&plan, &source, size, (0, 0), size, None);
                        start.elapsed().as_secs_f64() * 1e3
                    })
                    .skip(2)
                    .collect();
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "boundary cost: {plan_name}, {name}: median {:.2} ms (min {:.2}, max {:.2}) on {}",
                    times[times.len() / 2],
                    times[0],
                    times[times.len() - 1],
                    filters.adapter()
                );
            }
        }
    }

    /// Repeated load/store cycles: a blurred picture filtered again and
    /// again, each cycle against the model's; inside uniform translucent
    /// blocks the first cycle lands on the stored working byte and later
    /// cycles hold still.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn repeated_load_store_cycles_hold_still() {
        // Blocks of (colour, alpha) 32 wide in a row, transparent around:
        // a tiny alpha, half alpha, a colour past its coverage, no alpha.
        // Four blurs of 1.5 reach about 9 texels: the centres stay 16 from
        // every edge.
        const W: usize = 176;
        let gpu = filters();
        let size = Size::new(W as u32, 64);
        let blocks: [[u8; 4]; 5] = [
            [6, 10, 13, 1],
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
        let plan = FilterList::new([Filter::Blur(Length::px(1.5))]).plan(1.0);
        let mut current = source;
        let mut wanted = current.clone();
        let mut wrong = Vec::new();
        let mut interiors = Vec::new();
        for cycle in 0..4 {
            let got = gpu.run_bytes(&plan, &current, size, (0, 0), size, None);
            wanted = model(&plan, &wanted, size);
            wrong.extend(compare(&format!("cycle {cycle}"), &got, &wanted, W as u32));
            // Each block's centre texel.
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
            let landed = filter_store_into_cache(filter_load_from_cache(*block));
            for (cycle, centres) in interiors.iter().enumerate() {
                if centres[k] != landed {
                    wrong.push(format!(
                        "block {block:?} cycle {cycle}: {:?}, the stored working byte {landed:?}",
                        centres[k]
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}: {wrong:?}", gpu.adapter());
    }
}
