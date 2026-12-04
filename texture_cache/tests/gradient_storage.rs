//! D68 (2026-12-01): a gradient is dithered and quantised in the encoding
//! its target STORES, once. On `wgpu` (linear values, `Rgba8UnormSrgb`
//! targets) that is the sRGB-encoded byte, so one dither step is one stored
//! level everywhere; before, the shader rounded linear values to 1/255 and
//! the target encoded them, so near black one rounding step was up to 13
//! stored levels (`gradient_evidence`: 7 high against the reference).
//!
//! Each backend against an independent reference in its own storage
//! (`gradient_reference`, `encode = false` for `wgpu`; `tests/space` for
//! the transfer), the `wgpu` CPU raster (its fallback and the raster drawn
//! while a pipeline builds) included: every 8-bit level, near-black ramps,
//! translucent ramps, dithered and not; partitions (tiles, whole-pixel
//! moves) byte-identical; and the step from the CPU's raster to the shader.
#![cfg(feature = "tiny-skia")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

#[path = "space/mod.rs"]
mod space;

use std::time::Duration;

use gradient_reference as reference;
use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless as _};
use iced::time::Instant;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{Gradient, Side};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Renderer, gradient};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory: none.
#[cfg(feature = "wgpu")]
const GPU_MIB: &[(&str, u64)] = &[];

/// The `f32` arithmetic of either backend against the `f64` reference (and
/// the reference's own cubature tolerance, 2·10⁻⁵ of a pixel): an
/// undithered byte is the reference rounded, or, within this much of a
/// half step, the other neighbour.
const TIE: f64 = 0.03;

/// Draws `root` at `scale` and reads it back over `background` (twice: a
/// screenshot sets the scale the next frame draws at).
fn shot(
    renderer: &mut Renderer,
    root: El<'_>,
    size: Size,
    scale: f32,
    background: Color,
) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), renderer);
    let now = Instant::now() + Duration::from_millis(16);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    let physical = Size::new(
        (size.width * scale).round() as u32,
        (size.height * scale).round() as u32,
    );
    let mut shot = Vec::new();
    for _ in 0..2 {
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        shot = renderer.screenshot(physical, scale, background);
    }
    shot
}

/// Every 8-bit level `k` as a solid fill one pixel wide (grey `k`, as
/// `Color::from_rgb8`), dithered as asked.
fn levels(dither: bool) -> El<'static> {
    iced::widget::row((0..=255_u8).map(|k| {
        gradient(Gradient::linear(Side::Right).stop(Color::from_rgb8(k, k, k)))
            .dither(dither)
            .width(1)
            .height(2)
            .into()
    }))
    .into()
}

/// Every level stores itself, dithered or not (a solid fill is flat: never
/// dithered), over black.
fn check_levels(renderer: &mut Renderer, backend: &str) {
    for dither in [false, true] {
        let pixels = shot(
            renderer,
            levels(dither),
            Size::new(256.0, 2.0),
            1.0,
            Color::BLACK,
        );
        let wrong: Vec<String> = (0..256)
            .filter(|&x| pixels[x * 4..x * 4 + 4] != [x as u8, x as u8, x as u8, 255])
            .map(|x| format!("{x}: {:?}", &pixels[x * 4..x * 4 + 4]))
            .collect();
        assert!(
            wrong.is_empty(),
            "{backend}, dither {dither}: {} levels stored as another: {}",
            wrong.len(),
            wrong.join(", ")
        );
    }
}

#[test]
fn every_level_stores_itself() {
    check_levels(&mut headless_tiny_skia(), "cpu");
}

/// Every alpha level `k` (a solid black fill at alpha `k/255`: stored as
/// that level, never dithered) over white: source-over in the backend's
/// blending space, stored once (alpha is linear in every storage; on `wgpu`
/// `1 − k/255` is then encoded, so a level of alpha near opaque is up to 13
/// levels of the result).
fn check_alpha_levels(renderer: &mut Renderer, backend: &str) {
    let space = space::Space::of(renderer);
    let row: El<'static> = iced::widget::row((0..=255_u8).map(|k| {
        let fill: El<'static> = gradient(Gradient::linear(Side::Right).stop(Color::from_rgba8(
            0,
            0,
            0,
            f32::from(k) / 255.0,
        )))
        .dither(false)
        .width(1)
        .height(2)
        .into();
        fill
    }))
    .into();
    let pixels = shot(renderer, row, Size::new(256.0, 2.0), 1.0, Color::WHITE);
    let wrong: Vec<String> = (0..=255_u8)
        .filter_map(|k| {
            let steps = space.over(0, f64::from(k) / 255.0, 255);
            let got = pixels[usize::from(k) * 4];
            (!space::holds(got, steps)).then(|| format!("alpha {k}: {got}, expected {steps:.3}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{backend}: {}", wrong.join(", "));
}

#[test]
fn every_alpha_level_composites_in_its_storage() {
    check_alpha_levels(&mut headless_tiny_skia(), "cpu");
}

/// A ramp case: the production gradient and the reference's.
struct Ramp {
    name: &'static str,
    gradient: Gradient,
    spec: reference::Spec,
}

/// Near-black ramps, opaque and translucent: where one linear 1/255 is up
/// to 13 stored levels.
fn ramps() -> Vec<Ramp> {
    let rgb = |c: Color| reference::Colour::rgb(c.r.into(), c.g.into(), c.b.into(), c.a.into());
    let pair = |name, from: Color, to: Color| Ramp {
        name,
        gradient: Gradient::linear(Side::Right).stop(from).stop(to),
        spec: reference::Spec {
            shape: reference::Shape::Linear(90.0),
            items: vec![
                reference::Item::Stop(rgb(from), None),
                reference::Item::Stop(rgb(to), None),
            ],
            space: None,
            repeating: false,
        },
    };
    vec![
        pair(
            "black to grey 40",
            Color::BLACK,
            Color::from_rgb8(40, 40, 40),
        ),
        pair(
            "black to dark red-green-blue",
            Color::BLACK,
            Color::from_rgb8(24, 9, 3),
        ),
        pair(
            "transparent to dark grey at 0.6",
            Color::TRANSPARENT,
            Color::from_rgba8(40, 30, 20, 0.6),
        ),
        pair(
            "faint to fainter",
            Color::from_rgba8(30, 12, 50, 0.05),
            Color::from_rgba8(6, 2, 9, 0.3),
        ),
    ]
}

const RAMP: Size = Size::new(256.0, 4.0);

fn ramp(g: &Gradient, dither: bool) -> El<'static> {
    gradient(g.clone())
        .dither(dither)
        .width(RAMP.width)
        .height(RAMP.height)
        .into()
}

/// The reference's stored value (steps) of each colour channel over black
/// (source-over an opaque black leaves the source's premultiplied colour):
/// in the backend's storage.
fn reference_steps(case: &Ramp, scale: f64, space: space::Space) -> Vec<[f64; 3]> {
    let encoded = space == space::Space::Encoded;
    let line = reference::resolve(
        &case.spec,
        f64::from(RAMP.width),
        f64::from(RAMP.height),
        encoded,
    );
    let place = reference::Placement {
        rect: [
            0.0,
            0.0,
            f64::from(RAMP.width) * scale,
            f64::from(RAMP.height) * scale,
        ],
        radii: [[0.0; 2]; 4],
        origin: [0.0, 0.0],
        scale,
        opacity: 1.0,
    };
    let (w, h) = (
        (f64::from(RAMP.width) * scale).round() as i64,
        (f64::from(RAMP.height) * scale).round() as i64,
    );
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = reference::pixel(&line, &place, x, y, 2e-5);
            out.push([0, 1, 2].map(|c| space.to_encoded(v[c].clamp(0.0, 1.0)) * 255.0));
        }
    }
    out
}

/// Every ramp, at 1× and 1.5×, dithered and not, drawn by `renderer`: each
/// stored colour byte (over black) against the reference in the backend's
/// storage. Undithered: the reference rounded (`TIE`). Dithered: the noise
/// is under one step either way, so within 1.5 (`TIE` more). Returns the
/// largest distances seen, undithered and dithered.
fn check_ramps(renderer: &mut Renderer, backend: &str) -> (f64, f64) {
    let space = space::Space::of(renderer);
    let mut failures = Vec::new();
    let mut worst = (0.0_f64, 0.0_f64);
    for case in ramps() {
        for scale in [1.0_f32, 1.5] {
            let expected = reference_steps(&case, f64::from(scale), space);
            for dither in [false, true] {
                let pixels = shot(
                    renderer,
                    ramp(&case.gradient, dither),
                    RAMP,
                    scale,
                    Color::BLACK,
                );
                let mut most = 0.0_f64;
                let mut at = String::new();
                for (i, steps) in expected.iter().enumerate() {
                    for c in 0..3 {
                        let got = pixels[i * 4 + c];
                        let d = (f64::from(got) - steps[c]).abs();
                        if d > most {
                            most = d;
                            at = format!(
                                "pixel {i} channel {c}: drew {got}, reference {:.3}",
                                steps[c]
                            );
                        }
                    }
                }
                let bound = if dither { 1.5 + TIE } else { 0.5 + TIE };
                if dither {
                    worst.1 = worst.1.max(most);
                } else {
                    worst.0 = worst.0.max(most);
                }
                eprintln!(
                    "{backend} {} @{scale} dither {dither}: {most:.3} steps from the reference",
                    case.name
                );
                if most > bound {
                    failures.push(format!(
                        "{backend} {} @{scale} dither {dither}: {most:.3} > {bound} ({at})",
                        case.name
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    worst
}

#[test]
fn near_black_and_translucent_ramps_meet_the_reference() {
    let (plain, dithered) = check_ramps(&mut headless_tiny_skia(), "cpu");
    eprintln!("cpu: worst {plain:.3} undithered, {dithered:.3} dithered");
}

/// Faint ramps whose alpha runs from 0 to 2.3 levels across 256 px: the
/// first ~56 px are below HALF an alpha level (D73), where undithered the
/// pixel stores nothing, and dithered the alpha noise can lift it to one
/// level — and only then may the colour be stored, up to the premultiplied
/// cap of that level (12 on an sRGB target: white binds it).
fn faint_ramps() -> Vec<Ramp> {
    let rgb = |c: Color| reference::Colour::rgb(c.r.into(), c.g.into(), c.b.into(), c.a.into());
    let pair = |name, to: Color| Ramp {
        name,
        gradient: Gradient::linear(Side::Right)
            .stop(Color { a: 0.0, ..to })
            .stop(to),
        spec: reference::Spec {
            shape: reference::Shape::Linear(90.0),
            items: vec![
                reference::Item::Stop(rgb(Color { a: 0.0, ..to }), None),
                reference::Item::Stop(rgb(to), None),
            ],
            space: None,
            repeating: false,
        },
    };
    vec![
        pair("faint white", Color::from_rgba(1.0, 1.0, 1.0, 2.3 / 255.0)),
        pair(
            "faint dark red",
            Color::from_rgba(0.35, 0.05, 0.1, 2.3 / 255.0),
        ),
    ]
}

/// What the reference's values may store, within the implementation's
/// `f32` arithmetic of a rounding tie (`f32` noise near these values,
/// about 10⁻⁹, is far below this): elsewhere one store, exactly.
const F32_NEAR_TIE: f64 = 1e-7;

/// Every faint-ramp pixel, dithered and undithered, at 1× and 1.5×, read
/// over a transparent target (the stored levels themselves): EXACTLY the
/// reference as stored (`gradient_reference::storage`, the D68 rules
/// typed from the contract, the noise from its formula and the library's
/// table), all four channels. Returns (pixels checked, pixels at a tie,
/// below-half pixels that dithering lifted to alpha 1).
fn check_faint(renderer: &mut Renderer, backend: &str) -> (usize, usize, usize) {
    use iced_texture_cache::iced_animate::gradient::paint::BLUE_NOISE;
    use reference::storage::{Target, noise, store_range};
    let target = match space::Space::of(renderer) {
        space::Space::Encoded => Target::Encoded,
        space::Space::Linear => Target::Srgb,
    };
    let encoded = target == Target::Encoded;
    let (mut checked, mut ties, mut lifted) = (0, 0, 0);
    let mut failures = Vec::new();
    for case in faint_ramps() {
        for scale in [1.0_f32, 1.5] {
            let s = f64::from(scale);
            let line = reference::resolve(
                &case.spec,
                f64::from(RAMP.width),
                f64::from(RAMP.height),
                encoded,
            );
            let place = reference::Placement {
                rect: [
                    0.0,
                    0.0,
                    f64::from(RAMP.width) * s,
                    f64::from(RAMP.height) * s,
                ],
                radii: [[0.0; 2]; 4],
                origin: [0.0, 0.0],
                scale: s,
                opacity: 1.0,
            };
            let (w, h) = (
                (RAMP.width * scale).round() as i64,
                (RAMP.height * scale).round() as i64,
            );
            for dither in [false, true] {
                let pixels = shot(
                    renderer,
                    ramp(&case.gradient, dither),
                    RAMP,
                    scale,
                    Color::TRANSPARENT,
                );
                for y in 0..h {
                    for x in 0..w {
                        let v = reference::exact::pixel_exact(&line, &place, x, y, 1e-13).value;
                        let n = if dither {
                            [0, 1, 2, 3].map(|c| noise(&BLUE_NOISE, x, y, c))
                        } else {
                            [0.0; 4]
                        };
                        let range = store_range(target, v, n, F32_NEAR_TIE);
                        let i = ((y * w + x) * 4) as usize;
                        let got = &pixels[i..i + 4];
                        checked += 1;
                        ties += usize::from(range.iter().any(|(lo, hi)| lo != hi));
                        if v[3] * 255.0 < 0.5 && got[3] == 1 {
                            lifted += 1;
                        }
                        if (0..4).any(|c| got[c] < range[c].0 || got[c] > range[c].1) {
                            failures.push(format!(
                                "{backend} {} @{scale} dither {dither} pixel ({x}, {y}): stored \
                                 {got:?}, the reference stores {range:?} (alpha {:.4} levels)",
                                case.name,
                                v[3] * 255.0
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checked} pixels:\n{}",
        failures.len(),
        failures[..failures.len().min(30)].join("\n")
    );
    eprintln!("{backend}: faint ramps {checked} pixels exact ({ties} at a tie), {lifted} lifted");
    (checked, ties, lifted)
}

#[test]
fn alpha_below_half_a_level_stores_as_the_reference() {
    let (_, _, lifted) = check_faint(&mut headless_tiny_skia(), "cpu");
    assert!(lifted > 0, "the dithered below-half case is exercised");
}

/// The dither's noise has mean exactly 0 over its 64 × 64 period, in every
/// channel: unbiased (each table value 0..=255 appears sixteen times, so
/// each of the two reads averages 127.5 and `(a + b + 1)/256 − 1` averages
/// 0; the sum is exact in `f64`, every term a multiple of 2⁻⁸).
#[test]
fn the_noise_is_unbiased_over_its_period() {
    use iced_texture_cache::iced_animate::gradient::paint::noise;
    for channel in 0..4 {
        let mut sum = 0.0_f64;
        for y in 0..64 {
            for x in 0..64 {
                let n = noise(x, y, channel);
                assert!(n > -1.0 && n < 1.0, "{n}");
                sum += f64::from(n);
            }
        }
        assert_eq!(sum, 0.0, "channel {channel}");
    }
}

/// The dithered translucent near-black ramp, in a cached layer drawn in
/// tiles and in one texture, and moved by whole pixels: the same bytes.
fn check_partitions(renderer: &mut Renderer, backend: &str) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_tiles(false);
        }
    }
    let _reset = Reset;
    let case = &ramps()[2];
    let size = Size::new(400.0, 8.0);
    let placed = |left: f32, cached: bool| -> El<'static> {
        let fill: El<'static> = iced::widget::container(ramp(&case.gradient, true))
            .padding(iced::Padding {
                top: 2.0,
                right: 0.0,
                bottom: 0.0,
                left,
            })
            .into();
        if cached {
            iced_texture_cache::cached(iced_texture_cache::TextureCache::new(), fill).into()
        } else {
            fill
        }
    };
    // The ramp's own pixels: rows 2.. of the frame, columns from `left`.
    let region = |pixels: &[u8], left: usize, scale: f32| -> Vec<u8> {
        let width = (size.width * scale).round() as usize;
        let (w, h) = (
            (RAMP.width * scale).round() as usize,
            (RAMP.height * scale).round() as usize,
        );
        let top = (2.0 * scale).round() as usize;
        (top..top + h)
            .flat_map(|y| pixels[(y * width + left) * 4..(y * width + left + w) * 4].to_vec())
            .collect()
    };
    for scale in [1.0_f32, 1.5] {
        let direct = shot(renderer, placed(0.0, false), size, scale, Color::BLACK);
        let whole = shot(renderer, placed(0.0, true), size, scale, Color::BLACK);
        iced_texture_cache::testing::force_tiles(true);
        let tiled = shot(renderer, placed(0.0, true), size, scale, Color::BLACK);
        iced_texture_cache::testing::force_tiles(false);
        assert_eq!(whole, direct, "{backend} @{scale}: a cached layer");
        assert_eq!(tiled, direct, "{backend} @{scale}: a layer in tiles");
        // Moved by whole device pixels (40 logical at 1×, 42 at 1.5×: 63
        // device pixels): the pattern moves with the box.
        let left = if scale == 1.0 { 40.0 } else { 42.0 };
        let moved = shot(renderer, placed(left, false), size, scale, Color::BLACK);
        assert_eq!(
            region(&moved, (left * scale) as usize, scale),
            region(&direct, 0, scale),
            "{backend} @{scale}: moved by whole pixels"
        );
    }
}

#[test]
fn partitions_store_the_same_bytes() {
    check_partitions(&mut headless_tiny_skia(), "cpu");
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced::advanced::renderer::Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    /// Draws through the CPU's raster (a store of no vectors: every draw
    /// is the fallback, the bytes a draw shows while its pipeline builds)
    /// until dropped.
    struct CpuRaster;
    impl CpuRaster {
        fn on() -> Self {
            iced_texture_cache::testing::simulate_gradient_store_limit(Some(0));
            Self
        }
    }
    impl Drop for CpuRaster {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_gradient_store_limit(None);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_level_stores_itself() {
        check_levels(&mut headless_wgpu(), "gpu");
        let _raster = CpuRaster::on();
        check_levels(&mut headless_wgpu(), "gpu, the CPU's raster");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_alpha_level_composites_in_its_storage() {
        check_alpha_levels(&mut headless_wgpu(), "gpu");
        let _raster = CpuRaster::on();
        check_alpha_levels(&mut headless_wgpu(), "gpu, the CPU's raster");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn near_black_and_translucent_ramps_meet_the_reference() {
        let (plain, dithered) = check_ramps(&mut headless_wgpu(), "gpu");
        eprintln!("gpu: worst {plain:.3} undithered, {dithered:.3} dithered");
        let _raster = CpuRaster::on();
        let (plain, dithered) = check_ramps(&mut headless_wgpu(), "gpu, the CPU's raster");
        eprintln!("gpu, the CPU's raster: worst {plain:.3} undithered, {dithered:.3} dithered");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn alpha_below_half_a_level_stores_as_the_reference() {
        let (_, _, lifted) = check_faint(&mut headless_wgpu(), "gpu");
        assert!(lifted > 0, "the dithered below-half case is exercised");
        let _raster = CpuRaster::on();
        let (_, _, lifted) = check_faint(&mut headless_wgpu(), "gpu, the CPU's raster");
        assert!(lifted > 0, "the dithered below-half case is exercised");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn partitions_store_the_same_bytes() {
        check_partitions(&mut headless_wgpu(), "gpu");
        let _raster = CpuRaster::on();
        check_partitions(&mut headless_wgpu(), "gpu, the CPU's raster");
    }

    /// The step a gradient first drawn from the CPU's raster (while its
    /// pipeline builds) takes when the shader replaces it: at most one
    /// level per byte on the ramps, over black and over white, dithered and
    /// not (the two quantise the same values the same way; only their
    /// `f32` arithmetic differs). Before D68 it was up to 13 near black.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_cpu_raster_hands_off_to_the_shader_within_a_level() {
        let mut gpu = headless_wgpu();
        let mut failures = Vec::new();
        for case in ramps() {
            for scale in [1.0_f32, 1.5] {
                for dither in [false, true] {
                    for background in [Color::BLACK, Color::WHITE] {
                        let shader = shot(
                            &mut gpu,
                            ramp(&case.gradient, dither),
                            RAMP,
                            scale,
                            background,
                        );
                        let raster = {
                            let _raster = CpuRaster::on();
                            shot(
                                &mut gpu,
                                ramp(&case.gradient, dither),
                                RAMP,
                                scale,
                                background,
                            )
                        };
                        let most = shader
                            .iter()
                            .zip(&raster)
                            .map(|(a, b)| a.abs_diff(*b))
                            .max()
                            .unwrap_or(0);
                        let count = shader.iter().zip(&raster).filter(|(a, b)| a != b).count();
                        eprintln!(
                            "handoff {} @{scale} dither {dither} bg {}: {count} bytes differ, by at most {most}",
                            case.name, background.r
                        );
                        if most > 1 {
                            failures.push(format!(
                                "{} @{scale} dither {dither} bg {}: {most} ({count} bytes)",
                                case.name, background.r
                            ));
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
