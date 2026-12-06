//! A 3D rendering context's rounding. Since D71 phase 3 (D77, D78, D93):
//! each pixel is the area-weighted sum of its visibility regions' exact
//! folds, rounded ONCE at the store (it was D59's per-sample rounding after
//! each plane, then a resolve). The premultiplied bytes are handed on
//! unchanged (an exact straight-alpha round trip).
//!
//! The scene is built so that every input byte is exact on both backends
//! (opaque solid textures read at their texel centres) and no pixel's value
//! lands within 1/100 of a step of a rounding tie, so "nearest" decides
//! every pixel the same in any correctly rounded arithmetic. Expected pixels
//! come from an independent `f64` model of the contract, in each backend's
//! space (D62).
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use iced_core::Renderer as _;
use iced_core::renderer::Quad;
use iced_core::{Color, Point, Rectangle, Size};
use iced_texture_cache::iced_animate::transform::Matrix3d;
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{
    Composite, ContextPlane, FilterQuality, Renderer, TextureCache, TextureRenderer,
};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 8;
/// The two translucent planes' colours and opacities.
const C1: [u8; 3] = [37, 167, 137];
const O1: f32 = 0.6;
const C2: [u8; 3] = [211, 53, 99];
const O2: f32 = 0.35;
/// The second plane's box: its top edge halfway down row 1 (two of four
/// samples covered), its bottom edge three quarters down row 6 (three).
const TOP: f32 = 1.5;
const BOTTOM: f32 = 6.75;
/// The least distance from a rounding tie a plane's blend may have.
const MARGIN: f64 = 0.01;

fn blend(colour: u8, opacity: f32, under: u8) -> f64 {
    let o = f64::from(opacity);
    f64::from(colour) * o + f64::from(under) * (1.0 - o)
}

fn clear_of_ties(v: f64) -> bool {
    (v - v.floor() - 0.5).abs() > MARGIN
}

/// The background's channel value nearest after `seed` (cyclically) whose
/// pixel values at every coverage the scene has stay clear of rounding
/// ties (D71 phase 3: one rounding per pixel).
fn background_channel(seed: u32, channel: usize) -> u8 {
    (0..256)
        .map(|step| ((seed + step) % 256) as u8)
        .find(|&b| {
            COVERAGES
                .iter()
                .all(|&a| clear_of_ties(pixel(C1[channel], C2[channel], b, a)))
        })
        .expect("a value clear of ties")
}

/// Every coverage of the second plane the scene's rows have.
const COVERAGES: [f64; 4] = [0.0, 0.5, 0.75, 1.0];

/// D71 phase 3's contract in encoded steps: the second plane covers the
/// area `a` of the pixel; each region is the exact back-to-front fold, the
/// pixel their area-weighted sum (rounded once by the caller).
fn pixel(c1: u8, c2: u8, background: u8, a: f64) -> f64 {
    let first = blend(c1, O1, background);
    let o2 = f64::from(O2);
    let second = f64::from(c2) * o2 + first * (1.0 - o2);
    a * second + (1.0 - a) * first
}

/// One colour per column.
fn background() -> Vec<[u8; 3]> {
    (0..WIDTH)
        .map(|i| [0, 1, 2].map(|k| background_channel(i * 97 + k as u32 * 61 + 13, k)))
        .collect()
}

/// The area of row `y`'s pixels the second plane covers (D77).
fn coverage(y: u32) -> f64 {
    let (top, bottom) = (f64::from(TOP), f64::from(BOTTOM));
    (bottom.min(f64::from(y) + 1.0) - top.max(f64::from(y))).clamp(0.0, 1.0)
}

/// The contract in `f64` (D71 phase 3, D78/D93): each region's exact fold,
/// weighted by its area, rounded once to nearest (ties up).
fn expected(background: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let mut out = Vec::new();
    for y in 0..HEIGHT {
        let a = coverage(y);
        for column in background {
            out.push([0, 1, 2].map(|k| (pixel(C1[k], C2[k], column[k], a) + 0.5).floor() as u8));
        }
    }
    out
}

fn record(renderer: &mut Renderer, cache: &TextureCache, colours: &[[u8; 3]]) {
    let _ = renderer.record(cache, Size::new(WIDTH, HEIGHT), 1.0, |r| {
        for (column, [red, green, blue]) in colours.iter().enumerate() {
            r.fill_quad(
                Quad {
                    bounds: Rectangle::new(
                        Point::new(column as f32, 0.0),
                        Size::new(1.0, HEIGHT as f32),
                    ),
                    ..Quad::default()
                },
                Color::from_rgb8(*red, *green, *blue),
            );
        }
    });
}

/// The scene drawn as a 3D context (its three planes coplanar) or flat (the
/// second plane over whole rows 2 to 5 only), read back as RGB.
fn draw(renderer: Renderer, background: &[[u8; 3]], three_d: bool) -> Vec<[u8; 3]> {
    draw_with(renderer, background, three_d, [O1, O2])
}

/// [`draw`] with the two planes' opacities given; a second opacity of 0
/// leaves the second plane out.
fn draw_with(
    mut renderer: Renderer,
    background: &[[u8; 3]],
    three_d: bool,
    opacities: [f32; 2],
) -> Vec<[u8; 3]> {
    let caches = [
        TextureCache::new(),
        TextureCache::new(),
        TextureCache::new(),
    ];
    record(&mut renderer, &caches[0], background);
    record(&mut renderer, &caches[1], &[C1; WIDTH as usize]);
    record(&mut renderer, &caches[2], &[C2; WIDTH as usize]);
    let target = Rectangle::with_size(Size::new(WIDTH as f32, HEIGHT as f32));
    let second = Rectangle::new(Point::new(0.0, TOP), Size::new(WIDTH as f32, BOTTOM - TOP));
    let mut planes = vec![
        ContextPlane::new(caches[0].clone(), target, target, Matrix3d::IDENTITY),
        ContextPlane::new(caches[1].clone(), target, target, Matrix3d::IDENTITY),
        ContextPlane::new(caches[2].clone(), target, second, Matrix3d::IDENTITY),
    ];
    planes[1].opacity = opacities[0];
    planes[2].opacity = opacities[1];
    if opacities[1] <= 0.0 {
        let _ = planes.pop();
    }
    let mut shot = Vec::new();
    for _ in 0..2 {
        renderer.reset(target);
        if three_d {
            renderer.draw_context(&planes, target);
        } else {
            let whole = Rectangle::new(Point::new(0.0, 2.0), Size::new(WIDTH as f32, 4.0));
            let composite = Composite::new(FilterQuality::Bilinear);
            renderer.draw_cached(&caches[0], target, target, target, composite.clone());
            renderer.draw_cached(
                &caches[1],
                target,
                target,
                target,
                composite.clone().opacity(opacities[0]),
            );
            if opacities[1] > 0.0 {
                renderer.draw_cached(
                    &caches[2],
                    target,
                    whole,
                    whole,
                    composite.opacity(opacities[1]),
                );
            }
        }
        shot = iced_core::renderer::Headless::screenshot(
            &mut renderer,
            Size::new(WIDTH, HEIGHT),
            1.0,
            Color::WHITE,
        );
    }
    shot.chunks(4).map(|p| [p[0], p[1], p[2]]).collect()
}

/// The pixels where `got` is not `want`, described, at most `limit`.
fn mismatches(got: &[[u8; 3]], want: &[[u8; 3]], limit: usize) -> (usize, Vec<String>) {
    let mut count = 0;
    let mut first = Vec::new();
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            count += 1;
            if first.len() < limit {
                let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
                first.push(format!("({x}, {y}): got {g:?}, want {w:?}"));
            }
        }
    }
    (count, first)
}

/// D71 phase 3 (was D59's per-sample rounding): the software context values
/// each pixel by area and rounds once, to nearest, as the `f64` model does,
/// including the rows the second plane covers a half and three quarters of.
#[test]
fn the_software_context_rounds_once_by_area() {
    let background = background();
    let got = draw(headless_tiny_skia(), &background, true);
    let (count, first) = mismatches(&got, &expected(&background), 8);
    assert_eq!(count, 0, "{count} pixels differ from the model: {first:#?}");
}

/// tiny-skia's lowp `div255`, `(v + 255) >> 8` (tiny-skia 0.11.4
/// `pipeline/lowp.rs`): what the software flat path's opacity and
/// source-over round with.
fn div255(v: u32) -> u32 {
    (v + 255) >> 8
}

/// The flat path as tiny-skia's lowp pipeline computes it, for an opaque
/// texel `colour` drawn at `opacity` over the opaque byte `under`: the
/// opacity as a byte (`from_float`), the source scaled by it, then
/// source-over.
fn lowp(colour: u8, opacity: f32, under: u32) -> u32 {
    let o = (opacity * 255.0 + 0.5) as u32;
    let s = div255(u32::from(colour) * o);
    let sa = div255(255 * o);
    s + div255(under * (255 - sa))
}

/// The rows the flat scene draws as the context does: no partial coverage.
fn whole_rows(pixels: &[[u8; 3]]) -> Vec<[u8; 3]> {
    pixels
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let y = index as u32 / WIDTH;
            if y == 1 || y == 6 { [0; 3] } else { *p }
        })
        .collect()
}

/// D59: the software context against the software flat path on the rows
/// both draw alike (no partial coverage), with the flat path's rounding
/// measured against two models: to nearest at each layer, and tiny-skia's
/// lowp `div255`.
#[test]
fn the_software_context_draws_as_the_flat_path() {
    let background = background();
    let three_d = whole_rows(&draw(headless_tiny_skia(), &background, true));
    let flat = whole_rows(&draw(headless_tiny_skia(), &background, false));
    let nearest = whole_rows(&expected(&background));
    let lowp_model: Vec<[u8; 3]> = whole_rows(
        &(0..HEIGHT)
            .flat_map(|y| {
                background.iter().map(move |column| {
                    [0, 1, 2].map(|k| {
                        let s1 = lowp(C1[k], O1, u32::from(column[k]));
                        let s = if (2..6).contains(&y) {
                            lowp(C2[k], O2, s1)
                        } else {
                            s1
                        };
                        s as u8
                    })
                })
            })
            .collect::<Vec<_>>(),
    );
    let (apart, first) = mismatches(&three_d, &flat, 4);
    let (off_nearest, first_nearest) = mismatches(&flat, &nearest, 4);
    let (context_off_nearest, first_context_nearest) = mismatches(&three_d, &nearest, 4);
    let (off_lowp, _) = mismatches(&flat, &lowp_model, 4);
    let max_diff = three_d
        .iter()
        .zip(&flat)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)))
        .max()
        .unwrap_or(0);
    println!(
        "context vs flat: {apart} px differ (max {max_diff} LSB, first {first:?}); flat vs nearest at each \
         layer: {off_nearest} px (first {first_nearest:?}); flat vs tiny-skia's lowp div255: \
         {off_lowp} px; of {} px compared",
        WIDTH * (HEIGHT - 2)
    );
    assert_eq!(
        context_off_nearest, 0,
        "context vs nearest: {first_context_nearest:#?}"
    );
    assert!(
        max_diff <= 1,
        "context vs flat diverged by {max_diff} LSB: {first:#?}"
    );
}

/// A background whose every channel, under [`C1`] at opacity ½, blends to
/// an exact half step: `C1` is odd, these are even.
fn tie_background() -> Vec<[u8; 3]> {
    (0..WIDTH)
        .map(|i| [0, 1, 2].map(|k| ((i * 4 + k as u32 * 2) % 256) as u8))
        .collect()
}

/// How `pixels` (the tie scene: [`C1`] at ½ over [`tie_background`])
/// decided its exact half steps: rounded down, up, or neither; and how many
/// of those were the even neighbour.
fn tie_tally(name: &str, pixels: &[[u8; 3]], background: &[[u8; 3]]) -> [u32; 4] {
    let mut counts = [0_u32; 4];
    for (index, got) in pixels.iter().enumerate() {
        let column = background[index % WIDTH as usize];
        for k in 0..3 {
            let twice = u32::from(C1[k]) + u32::from(column[k]);
            let (down, up) = (twice / 2, twice / 2 + 1);
            let g = u32::from(got[k]);
            if g == down {
                counts[0] += 1;
            } else if g == up {
                counts[1] += 1;
            } else {
                counts[2] += 1;
            }
            if g % 2 == 0 && (g == down || g == up) {
                counts[3] += 1;
            }
        }
    }
    println!(
        "{name}: of {} exact half steps, {} rounded down, {} up, {} neither; {} to the even \
         neighbour",
        pixels.len() * 3,
        counts[0],
        counts[1],
        counts[2],
        counts[3]
    );
    counts
}

/// D59, measured: how the software context and the software flat path
/// decide an exact half step (a plane's blend whose exact value is `k + ½`).
/// The context rounds it up (`f32::round`, as the contract's `f64` model
/// does); the flat path's decision is measured.
#[test]
fn half_steps_on_the_software_paths() {
    let background = tie_background();
    let three_d = draw_with(headless_tiny_skia(), &background, true, [0.5, 0.0]);
    let flat = draw_with(headless_tiny_skia(), &background, false, [0.5, 0.0]);
    let context = tie_tally("software context", &three_d, &background);
    let _ = tie_tally("software flat", &flat, &background);
    assert_eq!(context[1], WIDTH * HEIGHT * 3, "the context rounds ties up");
}

fn check_sparse_root_shadow(mut renderer: Renderer) {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_texture_cache::{FrameTarget, Frost};
    let bounds = Rectangle::with_size(Size::new(1., 1.));
    let physical = Size::new(1, 1);
    let target = FrameTarget::new(physical, 1.).unwrap();
    let draw = |renderer: &mut Renderer, offset: f32| {
        renderer.begin_frame(target).unwrap();
        let mut planes = Vec::new();
        for (at, color) in [
            (0., Color::from_rgba(0., 0., 1., 0.5)),
            (-offset, Color::WHITE),
        ] {
            let cache = TextureCache::new();
            let _ = renderer.record(&cache, physical, 1., |r| {
                r.fill_quad(
                    Quad {
                        bounds,
                        ..Quad::default()
                    },
                    color,
                );
            });
            planes.push(ContextPlane::new(
                cache,
                bounds,
                bounds,
                Matrix3d::with_translation(at, at, 0.),
            ));
        }
        let clip = Rectangle::new(
            Point::new(-offset, -offset),
            Size::new(offset + 1., offset + 1.),
        );
        renderer.draw_context(&planes, clip);
        let picture = TextureCache::new();
        let _ = renderer.record(&picture, physical, 1., |_| {});
        assert!(iced_texture_cache::testing::draw_grouped_glass(
            renderer,
            TextureCache::new().id(),
            &picture,
            bounds,
            bounds,
            bounds,
            bounds,
            Composite::new(FilterQuality::Bilinear),
            Frost::new(0.).with_filter(FilterList::new([Filter::DropShadow(DropShadow::new(
                iced_core::Vector::new(offset, offset),
                Color::from_rgb8(0, 255, 0)
            ))])),
            false,
        ));
        renderer
            .screenshot_frame(target, Color::TRANSPARENT)
            .unwrap()
    };
    let expected = draw(&mut renderer, 4.);
    assert!(
        expected[1] > 0 && expected[2] > 0 && expected[3] == 255,
        "{expected:?}"
    );
    assert_eq!(draw(&mut renderer, 32768.), expected);
}

#[test]
fn sparse_root_shadow() {
    check_sparse_root_shadow(headless_tiny_skia());
}

fn check_reused_plane_under_root_glass(mut renderer: Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::{FrameTarget, Frost, Record};

    let bounds = Rectangle::with_size(Size::new(1.0, 1.0));
    let physical = Size::new(1, 1);
    let target = FrameTarget::new(physical, 1.0).unwrap();
    let picture = TextureCache::new();
    let identity = TextureCache::new();
    let mut plane = ContextPlane::new(TextureCache::new(), bounds, bounds, Matrix3d::IDENTITY);
    let mut draw = |plane: &ContextPlane, source: Color| {
        renderer.begin_frame(target).unwrap();
        assert_eq!(
            renderer.record(&plane.cache, physical, 1.0, |r| {
                r.fill_quad(
                    Quad {
                        bounds,
                        ..Quad::default()
                    },
                    source,
                );
            }),
            Record::Fresh
        );
        let _ = renderer.record(&picture, physical, 1.0, |_| {});
        renderer.draw_context(std::slice::from_ref(plane), bounds);
        assert!(iced_texture_cache::testing::draw_grouped_glass(
            &mut renderer,
            identity.id(),
            &picture,
            bounds,
            bounds,
            bounds,
            bounds,
            Composite::new(FilterQuality::Bilinear),
            Frost::new(0.0).with_filter(FilterList::new([Filter::Invert(1.0)])),
            false,
        ));
        renderer.screenshot_frame(target, Color::BLACK).unwrap()
    };

    assert_eq!(
        draw(&plane, Color::from_rgb8(255, 0, 0)),
        [0, 255, 255, 255]
    );
    plane.cache.invalidate();
    assert_eq!(
        draw(&plane, Color::from_rgb8(0, 0, 255)),
        [255, 255, 0, 255]
    );

    // Match the preceding generation so only the cache identity changes.
    plane.cache = TextureCache::new();
    plane.cache.invalidate();
    assert_eq!(
        draw(&plane, Color::from_rgb8(0, 255, 0)),
        [255, 0, 255, 255]
    );
}

#[test]
fn reused_plane_under_root_glass() {
    check_reused_plane_under_root_glass(headless_tiny_skia());
}

#[cfg(feature = "wgpu")]
#[path = "space/mod.rs"]
mod space;

/// D67 + D61 on wgpu, under D62 (each backend blends in its own space):
/// one exact blend for flat and 3D composition, in LINEAR light, every store
/// the nearest 8-bit encoded value (ties up), the resolve averaged in linear
/// light and stored once. Each GPU case is held to an independent `f64`
/// model of that contract (`space`, IEC 61966-2-1 typed in `f64`), with a
/// scene whose every blend and resolve lies at least [`MARGIN`] of a step
/// from a rounding tie, so any correctly rounded arithmetic decides it alike.
#[cfg(feature = "wgpu")]
mod gpu {
    use super::space::Space;
    use super::*;

    /// The linear-light blend of `colour` at `opacity` over `under`, in
    /// encoded steps.
    fn over(colour: u8, opacity: f32, under: u8) -> f64 {
        Space::Linear.over(colour, f64::from(opacity), under)
    }

    /// The nearest byte, ties up (the scene has none; see [`MARGIN`]).
    fn store(steps: f64) -> u8 {
        (steps + 0.5).floor().clamp(0.0, 255.0) as u8
    }

    /// D71 phase 3's contract in linear light, in encoded steps: the second
    /// plane covers the area `a`; each region is the exact fold in linear
    /// light, the pixel their area-weighted sum, encoded and stored once.
    fn linear_pixel(c1: u8, c2: u8, background: u8, a: f64) -> f64 {
        let linear = |byte: u8| Space::Linear.of_encoded(f64::from(byte) / 255.0);
        let first = linear(background) * (1.0 - f64::from(O1)) + linear(c1) * f64::from(O1);
        let second = first * (1.0 - f64::from(O2)) + linear(c2) * f64::from(O2);
        Space::Linear.to_encoded(a * second + (1.0 - a) * first) * 255.0
    }

    /// The background's channel value nearest after `seed` (cyclically)
    /// whose pixel values at every coverage the scene has stay clear of
    /// rounding ties in linear light.
    fn linear_background_channel(seed: u32, channel: usize) -> u8 {
        (0..256)
            .map(|step| ((seed + step) % 256) as u8)
            .find(|&b| {
                COVERAGES
                    .iter()
                    .all(|&a| clear_of_ties(linear_pixel(C1[channel], C2[channel], b, a)))
            })
            .expect("a value clear of ties")
    }

    fn linear_background() -> Vec<[u8; 3]> {
        (0..WIDTH)
            .map(|i| [0, 1, 2].map(|k| linear_background_channel(i * 97 + k as u32 * 61 + 13, k)))
            .collect()
    }

    /// The contract in `f64`, linear light (D71 phase 3): each pixel valued
    /// by area and stored once.
    fn linear_expected(background: &[[u8; 3]]) -> Vec<[u8; 3]> {
        let mut out = Vec::new();
        for y in 0..HEIGHT {
            let a = coverage(y);
            for column in background {
                out.push([0, 1, 2].map(|k| store(linear_pixel(C1[k], C2[k], column[k], a))));
            }
        }
        out
    }

    /// D71 phase 3 (was D67/D61's per-sample blend): the GPU context
    /// values each pixel by area and stores it once, as the linear model
    /// does, including the rows the second plane covers a half and three
    /// quarters of.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_context_matches_the_linear_model() {
        let background = linear_background();
        let gpu = draw(headless_wgpu(), &background, true);
        let want = linear_expected(&background);
        let (count, first) = mismatches(&gpu, &want, 16);
        // The model's exact values where they differ, to locate a miss.
        for (index, (g, w)) in gpu
            .iter()
            .zip(&want)
            .enumerate()
            .filter(|(_, (g, w))| g != w)
            .take(6)
        {
            let (x, y) = (index % WIDTH as usize, index as u32 / WIDTH);
            for k in (0..3).filter(|&k| g[k] != w[k]) {
                let b = background[x][k];
                let v = linear_pixel(C1[k], C2[k], b, coverage(y));
                println!(
                    "({x}, {y}) channel {k}: background {b}, model {v:.4} steps at coverage {}; \
                     got {}, want {}",
                    coverage(y),
                    g[k],
                    w[k]
                );
            }
        }
        assert_eq!(count, 0, "{count} px differ from the model: {first:#?}");
    }

    /// D67, fail-first: the GPU flat path blends by the same operation (on
    /// the rows it draws whole).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_flat_path_matches_the_linear_model() {
        let background = linear_background();
        let flat = whole_rows(&draw(headless_wgpu(), &background, false));
        let (count, first) = mismatches(&flat, &whole_rows(&linear_expected(&background)), 16);
        assert_eq!(count, 0, "{count} px differ from the model: {first:#?}");
    }

    /// D67: GPU 3D == GPU flat, byte for byte, on every row both draw alike.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_context_draws_as_the_gpu_flat_path() {
        let background = linear_background();
        let three_d = whole_rows(&draw(headless_wgpu(), &background, true));
        let flat = whole_rows(&draw(headless_wgpu(), &background, false));
        let (apart, first) = mismatches(&three_d, &flat, 16);
        assert_eq!(apart, 0, "context vs flat: {first:#?}");
    }

    /// D67's read boundary: every stored byte (0..=255, one grey column
    /// each) read and blended at opacity 0.6 over black, flat and as a
    /// context, equals the linear model: a hardware decode outside its
    /// byte's bucket would move a column by about 0.6 of a step.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_stored_byte_reads_exactly() {
        const OPACITY: f32 = 0.6;
        let mut renderer = headless_wgpu();
        let size = Size::new(256, 1);
        let target = Rectangle::with_size(Size::new(256.0, 1.0));
        let cache = TextureCache::new();
        let _ = renderer.record(&cache, size, 1.0, |r| {
            for k in 0..=255_u8 {
                r.fill_quad(
                    Quad {
                        bounds: Rectangle::new(Point::new(f32::from(k), 0.0), Size::new(1.0, 1.0)),
                        ..Quad::default()
                    },
                    Color::from_rgb8(k, k, k),
                );
            }
        });
        let mut plane = ContextPlane::new(cache.clone(), target, target, Matrix3d::IDENTITY);
        plane.opacity = OPACITY;
        for three_d in [false, true] {
            let mut shot = Vec::new();
            for _ in 0..2 {
                renderer.reset(target);
                if three_d {
                    renderer.draw_context(std::slice::from_ref(&plane), target);
                } else {
                    renderer.draw_cached(
                        &cache,
                        target,
                        target,
                        target,
                        Composite::new(FilterQuality::Bilinear).opacity(OPACITY),
                    );
                }
                shot = iced_core::renderer::Headless::screenshot(
                    &mut renderer,
                    size,
                    1.0,
                    Color::BLACK,
                );
            }
            let mut wrong = Vec::new();
            let mut ties = 0;
            for k in 0..=255_u8 {
                let exact = over(k, OPACITY, 0);
                if !clear_of_ties(exact) {
                    ties += 1;
                    continue;
                }
                let got = shot[usize::from(k) * 4];
                if got != store(exact) {
                    wrong.push((k, got, exact));
                }
            }
            println!(
                "{}: {ties} bytes skipped as ties",
                if three_d { "context" } else { "flat" }
            );
            assert!(
                wrong.is_empty(),
                "three_d {three_d}: (byte, got, exact) {wrong:?}"
            );
        }
    }

    /// Translucent premultiplied stores, in the `f64` model: `colour` at
    /// `opacity` (its texel opaque, or a stored translucent texel of
    /// `alpha` bytes) over the stored `(colour, alpha)` bytes `under`; the
    /// exact (colour steps, alpha steps).
    fn over_stored(colour: u8, alpha: u8, opacity: f32, under: (u8, u8)) -> (f64, f64) {
        use super::space::{decode, encode};
        let o = f64::from(opacity);
        let a = f64::from(alpha) / 255.0 * o;
        let s = decode(f64::from(colour) / 255.0) * o;
        let d = decode(f64::from(under.0) / 255.0);
        let da = f64::from(under.1) / 255.0;
        (
            encode(s + d * (1.0 - a)) * 255.0,
            (a + da * (1.0 - a)) * 255.0,
        )
    }

    /// D67, nested groups: a group recorded from two translucent members
    /// over nothing (its surface holds translucent premultiplied bytes),
    /// itself drawn at ½ over an opaque background, flat and as a context
    /// plane: both equal the linear model at every column clear of ties.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)] // one scene, its model and both paths
    fn nested_groups_match_the_linear_model() {
        const OPACITIES: [f32; 3] = [0.6, 0.35, 0.5];
        let mut renderer = headless_wgpu();
        let size = Size::new(WIDTH, 1);
        let target = Rectangle::with_size(Size::new(WIDTH as f32, 1.0));
        let background = linear_background();
        let fill = |renderer: &mut Renderer, cache: &TextureCache, colours: &[[u8; 3]]| {
            let _ = renderer.record(cache, size, 1.0, |r| {
                for (column, [red, green, blue]) in colours.iter().enumerate() {
                    r.fill_quad(
                        Quad {
                            bounds: Rectangle::new(
                                Point::new(column as f32, 0.0),
                                Size::new(1.0, 1.0),
                            ),
                            ..Quad::default()
                        },
                        Color::from_rgb8(*red, *green, *blue),
                    );
                }
            });
        };
        let [ground, first, second, group] = [(); 4].map(|()| TextureCache::new());
        fill(&mut renderer, &ground, &background);
        fill(&mut renderer, &first, &[C1; WIDTH as usize]);
        fill(&mut renderer, &second, &[C2; WIDTH as usize]);
        let composite = Composite::new(FilterQuality::Bilinear);
        let _ = renderer.record(&group, size, 1.0, |r| {
            r.draw_cached(
                &first,
                target,
                target,
                target,
                composite.clone().opacity(OPACITIES[0]),
            );
            r.draw_cached(
                &second,
                target,
                target,
                target,
                composite.clone().opacity(OPACITIES[1]),
            );
        });
        // The model, column by column; `None` where a store lies within
        // `MARGIN` of a tie.
        let clear = |(c, a): (f64, f64)| clear_of_ties(c) && clear_of_ties(a);
        let want: Vec<Option<[u8; 3]>> = background
            .iter()
            .map(|column| {
                let mut out = [0; 3];
                for k in 0..3 {
                    let g1 = over_stored(C1[k], 255, OPACITIES[0], (0, 0));
                    let g1s = (store(g1.0), store(g1.1));
                    let g2 = over_stored(C2[k], 255, OPACITIES[1], g1s);
                    let g2s = (store(g2.0), store(g2.1));
                    let fin = over_stored(g2s.0, g2s.1, OPACITIES[2], (column[k], 255));
                    if !(clear(g1) && clear(g2) && clear(fin)) {
                        return None;
                    }
                    out[k] = store(fin.0);
                }
                Some(out)
            })
            .collect();
        let kept = want.iter().flatten().count();
        assert!(
            kept >= WIDTH as usize / 2,
            "only {kept} columns clear of ties"
        );
        let mut plane = ContextPlane::new(group.clone(), target, target, Matrix3d::IDENTITY);
        plane.opacity = OPACITIES[2];
        let ground_plane = ContextPlane::new(ground.clone(), target, target, Matrix3d::IDENTITY);
        let mut shots = Vec::new();
        for three_d in [false, true] {
            let mut shot = Vec::new();
            for _ in 0..2 {
                renderer.reset(target);
                if three_d {
                    renderer.draw_context(&[ground_plane.clone(), plane.clone()], target);
                } else {
                    renderer.draw_cached(&ground, target, target, target, composite.clone());
                    renderer.draw_cached(
                        &group,
                        target,
                        target,
                        target,
                        composite.clone().opacity(OPACITIES[2]),
                    );
                }
                shot = iced_core::renderer::Headless::screenshot(
                    &mut renderer,
                    size,
                    1.0,
                    Color::WHITE,
                );
            }
            let got: Vec<[u8; 3]> = shot.chunks(4).map(|p| [p[0], p[1], p[2]]).collect();
            let wrong: Vec<_> = got
                .iter()
                .zip(&want)
                .enumerate()
                .filter(|(_, (g, w))| w.is_some_and(|w| **g != w))
                .map(|(x, (g, w))| (x, *g, w.unwrap_or_default()))
                .collect();
            assert!(
                wrong.is_empty(),
                "three_d {three_d}: (x, got, want) {wrong:?}"
            );
            shots.push(got);
        }
        assert_eq!(shots[0], shots[1], "flat vs context");
    }

    /// The scene's first plane alone at opacity ½ over a TRANSPARENT target,
    /// read back as RGBA.
    fn half_over_nothing(three_d: bool) -> Vec<u8> {
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        record(&mut renderer, &cache, &[C1; WIDTH as usize]);
        let target = Rectangle::with_size(Size::new(WIDTH as f32, HEIGHT as f32));
        let mut plane = ContextPlane::new(cache.clone(), target, target, Matrix3d::IDENTITY);
        plane.opacity = 0.5;
        let mut shot = Vec::new();
        for _ in 0..2 {
            renderer.reset(target);
            if three_d {
                renderer.draw_context(std::slice::from_ref(&plane), target);
            } else {
                renderer.draw_cached(
                    &cache,
                    target,
                    target,
                    target,
                    Composite::new(FilterQuality::Bilinear).opacity(0.5),
                );
            }
            shot = iced_core::renderer::Headless::screenshot(
                &mut renderer,
                Size::new(WIDTH, HEIGHT),
                1.0,
                Color::TRANSPARENT,
            );
        }
        shot
    }

    /// D67's one tie rule: an exact half step (alpha ½ · 255 = 127.5 over
    /// nothing) is stored UP, on the flat path and in the context alike;
    /// and the two store the same bytes (colour included).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn half_steps_round_up_on_flat_and_3d_alike() {
        let flat = half_over_nothing(false);
        let three_d = half_over_nothing(true);
        let alphas = |shot: &[u8]| shot.chunks(4).filter(|p| p[3] != 128).count();
        assert_eq!(alphas(&flat), 0, "flat: alpha other than 128");
        assert_eq!(alphas(&three_d), 0, "context: alpha other than 128");
        assert_eq!(flat, three_d, "flat vs context");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reused_plane_under_root_glass() {
        check_reused_plane_under_root_glass(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn sparse_root_shadow() {
        check_sparse_root_shadow(headless_wgpu());
    }

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 32, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced_core::renderer::Headless>::new(
                    iced_core::Font::DEFAULT,
                    iced_core::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    /// How the GPU's bytes relate to the model's exact quantities, by row
    /// (how many samples the second plane covers) and by the fraction of
    /// the resolve's exact average `sum / 4`: per (row, quarter), how many
    /// channels equal the average rounded down, rounded to nearest (ties
    /// up), or neither. Full rows also check the per-plane blends.
    fn tally(gpu: &[[u8; 3]], background: &[[u8; 3]]) {
        use std::collections::BTreeMap;
        let mut table: BTreeMap<(u32, u32), [u32; 4]> = BTreeMap::new();
        for y in 0..HEIGHT {
            // The quarters of the pixel the second plane covers (the old
            // multisample count, for this measurement's table).
            let n = (coverage(y) * 4.0).round() as u32;
            for (x, column) in background.iter().enumerate() {
                let got = gpu[(y * WIDTH) as usize + x];
                for k in 0..3 {
                    let s1 = blend(C1[k], O1, column[k]).round() as u32;
                    let s2 = blend(C2[k], O2, s1 as u8).round() as u32;
                    let sum = n * s2 + (4 - n) * s1;
                    let entry = table.entry((n, sum % 4)).or_default();
                    let g = u32::from(got[k]);
                    let down = sum / 4;
                    let nearest = (sum + 2) / 4;
                    if g == down && g == nearest {
                        entry[0] += 1;
                    } else if g == down {
                        entry[1] += 1;
                    } else if g == nearest {
                        entry[2] += 1;
                    } else {
                        entry[3] += 1;
                    }
                }
            }
        }
        for ((n, quarter), [both, down, nearest, other]) in table {
            println!(
                "{n} of 4 samples covered, sum % 4 = {quarter}: {both} channels both, \
                 {down} rounded down only, {nearest} to nearest only, {other} neither"
            );
        }
    }

    /// D67's cost, measured (asserts nothing): wall time per frame
    /// (screenshot included) of 8 translucent full-frame layers over an
    /// opaque one at 1024×768, drawn flat and as one 3D context of 9
    /// coplanar planes.
    #[test]
    #[ignore = "a measurement; needs a GPU adapter"]
    fn measure_blend_cost() {
        const W: u32 = 1024;
        const H: u32 = 768;
        const LAYERS: usize = 8;
        const FRAMES: u32 = 30;
        let mut renderer = headless_wgpu();
        let target = Rectangle::with_size(Size::new(W as f32, H as f32));
        let caches: Vec<TextureCache> = (0..=LAYERS).map(|_| TextureCache::new()).collect();
        for (i, cache) in caches.iter().enumerate() {
            let _ = renderer.record(cache, Size::new(W, H), 1.0, |r| {
                r.fill_quad(
                    Quad {
                        bounds: target,
                        ..Quad::default()
                    },
                    Color::from_rgb8((i * 29 % 256) as u8, (i * 71 % 256) as u8, 200),
                );
            });
        }
        let planes: Vec<ContextPlane> = caches
            .iter()
            .enumerate()
            .map(|(i, cache)| {
                let mut plane =
                    ContextPlane::new(cache.clone(), target, target, Matrix3d::IDENTITY);
                plane.opacity = if i == 0 { 1.0 } else { 0.5 };
                plane
            })
            .collect();
        for (fixed, three_d) in [(true, false), (false, false), (true, true), (false, true)] {
            iced_texture_cache::testing::fixed_function_blend(fixed);
            let counts = iced_texture_cache::testing::blend_counts();
            let frame = |renderer: &mut Renderer| {
                renderer.reset(target);
                if three_d {
                    renderer.draw_context(&planes, target);
                } else {
                    for (i, cache) in caches.iter().enumerate() {
                        let opacity = if i == 0 { 1.0 } else { 0.5 };
                        renderer.draw_cached(
                            cache,
                            target,
                            target,
                            target,
                            Composite::new(FilterQuality::Bilinear).opacity(opacity),
                        );
                    }
                }
                let _ = iced_core::renderer::Headless::screenshot(
                    renderer,
                    Size::new(W, H),
                    1.0,
                    Color::WHITE,
                );
            };
            for _ in 0..3 {
                frame(&mut renderer);
            }
            let start = std::time::Instant::now();
            for _ in 0..FRAMES {
                frame(&mut renderer);
            }
            let per = start.elapsed() / FRAMES;
            let after = iced_texture_cache::testing::blend_counts();
            let frames = u64::from(FRAMES) + 3;
            println!(
                "measure_blend_cost: {} by {} at {W}x{H}, {LAYERS} translucent layers: {per:?} \
                 per frame; per frame {} exact passes, {} copies, {} bytes copied; {} fallbacks",
                if three_d { "3D context" } else { "flat" },
                if fixed {
                    "fixed function"
                } else {
                    "the exact blend"
                },
                (after.0 - counts.0) / frames,
                (after.1 - counts.1) / frames,
                (after.2 - counts.2) / frames,
                after.3 - counts.3,
            );
        }
        iced_texture_cache::testing::fixed_function_blend(false);
    }

    /// D59's measurement, kept as a measurement (D62: the GPU blends in
    /// linear light, the software context encoded bytes, so the two are
    /// not expected to agree on translucent planes): how the GPU relates to
    /// the ENCODED model, and its tie decisions. Asserts nothing.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_against_the_encoded_model_measured() {
        let background = background();
        let gpu = draw(headless_wgpu(), &background, true);
        let (count, _) = mismatches(&gpu, &expected(&background), 16);
        println!("GPU context vs the encoded f64 model: {count} px differ");
        tally(&gpu, &background);
        let ties = tie_background();
        let _ = tie_tally(
            "GPU context",
            &draw_with(headless_wgpu(), &ties, true, [0.5, 0.0]),
            &ties,
        );
        let _ = tie_tally(
            "GPU flat",
            &draw_with(headless_wgpu(), &ties, false, [0.5, 0.0]),
            &ties,
        );
    }
}
