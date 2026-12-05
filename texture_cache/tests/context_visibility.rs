//! D71 phase 3 on wgpu: a 3D context drawn by its two stages (each plane's
//! sample stored exactly, then every pixel's visibility partition valued
//! once over the destination). Held to an independent `f64` model in
//! linear light (its own sRGB transfer, its own supersampled visibility with
//! each plane's own `z/w`), and to the stage contract's invariances: a split
//! plane draws as the whole, bands (spatial streaming) change no byte,
//! coplanar planes tie by painting order.
//!
//! Interim (assumptions.md, "Build round D71-3D", A1): the GPU tier is
//! `f32`, so the model comparison allows two levels; the invariance tests
//! are exact.
#![cfg(feature = "wgpu")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Degrees, Font, Pixels, Point, Rectangle, Size};
use iced_texture_cache::iced_animate::transform::Matrix3d;
use iced_texture_cache::{ContextPlane, Renderer, TextureCache, TextureRenderer as _};

const SIDE: u32 = 64;

fn headless() -> Renderer {
    let renderer = iced_texture_cache::testing::gpu_permit::weighted(&[], 16, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            Font::DEFAULT,
            Pixels(16.0),
            Some("wgpu"),
        ))
    });
    renderer.expect("a GPU adapter is available")
}

/// An opaque texture of one colour, 40 units square.
fn solid(renderer: &mut Renderer, rgb: [u8; 3]) -> TextureCache {
    let cache = TextureCache::new();
    let _ = renderer.record(&cache, Size::new(40, 40), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(40.0, 40.0)),
                ..Quad::default()
            },
            Color::from_rgb8(rgb[0], rgb[1], rgb[2]),
        );
    });
    cache
}

fn tilted(angle: f32) -> Matrix3d {
    Matrix3d::with_translation(32.0, 32.0, 0.0)
        * Matrix3d::with_perspective(Some(120.0))
        * Matrix3d::with_rotation_y(Degrees(angle))
        * Matrix3d::with_translation(-20.0, -20.0, 0.0)
}

fn plane(
    cache: &TextureCache,
    content: Rectangle,
    transform: Matrix3d,
    opacity: f32,
) -> ContextPlane {
    let box_ = Rectangle::with_size(Size::new(40.0, 40.0));
    let mut plane = ContextPlane::new(cache.clone(), box_, content, transform);
    plane.opacity = opacity;
    plane
}

/// The planes drawn over opaque black, read back as RGBA.
fn draw(renderer: &mut Renderer, planes: &[ContextPlane]) -> Vec<[u8; 4]> {
    let target = Rectangle::with_size(Size::new(SIDE as f32, SIDE as f32));
    let mut shot = Vec::new();
    for _ in 0..2 {
        renderer.reset(target);
        renderer.draw_context(planes, target);
        shot = Headless::screenshot(renderer, Size::new(SIDE, SIDE), 1.0, Color::BLACK);
    }
    shot.chunks(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
}

fn decode(byte: u8) -> f64 {
    let c = f64::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn encode(linear: f64) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0 + 0.5).floor() as u8
}

/// The model: `n × n` samples per pixel; at each, every plane whose box
/// holds the sample's preimage, ordered by its own `z/w` there (ties: the
/// later plane in front), composited back to front in linear light over
/// black, averaged, stored once.
fn model(planes: &[(Matrix3d, Rectangle, [u8; 3], f32)], px: u32, py: u32, n: u32) -> [u8; 3] {
    let mut sum = [0.0; 3];
    for sy in 0..n {
        for sx in 0..n {
            let x = f64::from(px) + (f64::from(sx) + 0.5) / f64::from(n);
            let y = f64::from(py) + (f64::from(sy) + 0.5) / f64::from(n);
            let mut hits: Vec<(f64, usize)> = Vec::new();
            for (i, (transform, content, _, _)) in planes.iter().enumerate() {
                let m = transform.to_array().map(f64::from);
                let (a, b, c) = (m[0] - x * m[3], m[4] - x * m[7], m[12] - x * m[15]);
                let (d, e, f) = (m[1] - y * m[3], m[5] - y * m[7], m[13] - y * m[15]);
                let det = a * e - b * d;
                if det == 0.0 {
                    continue;
                }
                let u = (-c * e + b * f) / det;
                let v = (-a * f + c * d) / det;
                let w = m[3] * u + m[7] * v + m[15];
                let r = content;
                if w <= 0.0
                    || u < f64::from(r.x)
                    || v < f64::from(r.y)
                    || u > f64::from(r.x + r.width)
                    || v > f64::from(r.y + r.height)
                {
                    continue;
                }
                hits.push(((m[2] * u + m[6] * v + m[14]) / w, i));
            }
            hits.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite").then(a.1.cmp(&b.1)));
            let mut value = [0.0; 3];
            for (_, i) in hits {
                let (_, _, rgb, opacity) = planes[i];
                let o = f64::from(opacity);
                for k in 0..3 {
                    value[k] = decode(rgb[k]) * o + value[k] * (1.0 - o);
                }
            }
            for k in 0..3 {
                sum[k] += value[k] / f64::from(n * n);
            }
        }
    }
    sum.map(encode)
}

/// Two translucent planes cutting through each other, against the model.
#[test]
#[ignore = "needs a GPU adapter"]
fn intersecting_translucent_planes_match_the_model() {
    let mut renderer = headless();
    let (red, blue) = ([200, 40, 30], [20, 60, 210]);
    let caches = [solid(&mut renderer, red), solid(&mut renderer, blue)];
    let content = Rectangle::with_size(Size::new(40.0, 40.0));
    let scene = [
        (tilted(35.0), content, red, 0.8),
        (tilted(-35.0), content, blue, 0.6),
    ];
    let planes: Vec<ContextPlane> = scene
        .iter()
        .zip(&caches)
        .map(|((t, c, _, o), cache)| plane(cache, *c, *t, *o))
        .collect();
    let got = draw(&mut renderer, &planes);
    let mut worst = 0;
    let mut at = (0, 0);
    for py in 0..SIDE {
        for px in 0..SIDE {
            let want = model(&scene, px, py, 128);
            let pixel = got[(py * SIDE + px) as usize];
            for k in 0..3 {
                let d = (i32::from(pixel[k]) - i32::from(want[k])).abs();
                if d > worst {
                    worst = d;
                    at = (px, py);
                }
            }
        }
    }
    println!("worst {worst} levels at {at:?}");
    assert!(worst <= 2, "worst difference {worst} levels at {at:?}");
}

/// A plane split into two pieces sharing an edge draws as the whole.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_split_plane_draws_as_the_whole() {
    let mut renderer = headless();
    let cache = solid(&mut renderer, [30, 160, 90]);
    let transform = tilted(35.0);
    let whole = Rectangle::with_size(Size::new(40.0, 40.0));
    let unsplit = draw(&mut renderer, &[plane(&cache, whole, transform, 0.7)]);
    let left = Rectangle::new(Point::ORIGIN, Size::new(17.25, 40.0));
    let right = Rectangle::new(Point::new(17.25, 0.0), Size::new(22.75, 40.0));
    let split = draw(
        &mut renderer,
        &[
            plane(&cache, left, transform, 0.7),
            plane(&cache, right, transform, 0.7),
        ],
    );
    let differing = unsplit.iter().zip(&split).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "pixels differing between split and unsplit");
}

/// D80: drawn in bands of a few rows (the sample atlas capped), every byte
/// is the same.
#[test]
#[ignore = "needs a GPU adapter"]
fn bands_change_no_byte() {
    let mut renderer = headless();
    let caches = [
        solid(&mut renderer, [200, 40, 30]),
        solid(&mut renderer, [20, 60, 210]),
    ];
    let content = Rectangle::with_size(Size::new(40.0, 40.0));
    let planes = [
        plane(&caches[0], content, tilted(35.0), 0.8),
        plane(&caches[1], content, tilted(-35.0), 0.6),
    ];
    let whole = draw(&mut renderer, &planes);
    iced_texture_cache::testing::context_atlas_budget(4096 * 3);
    let before = iced_texture_cache::testing::context_sample_preparation_metrics();
    let (segments_before, presents_before, ..) =
        iced_texture_cache::testing::context_segment_metrics();
    let banded = draw(&mut renderer, &planes);
    let after = iced_texture_cache::testing::context_sample_preparation_metrics();
    let (segments_after, presents_after, ..) =
        iced_texture_cache::testing::context_segment_metrics();
    iced_texture_cache::testing::context_atlas_budget(0);
    // Each segment has a first present. Every extra present draws one more band.
    let extra_bands = (presents_after - presents_before) - (segments_after - segments_before);
    assert!(
        extra_bands > 0,
        "the atlas budget triggered spatial streaming"
    );
    assert_eq!(after.0 - before.0, 2, "one vertex upload per frame");
    assert_eq!(
        after.1 - before.1,
        (2 + extra_bands) * 2 * 6,
        "two quads per band"
    );
    assert_eq!(whole, banded, "pixels differing between one band and many");
    assert!(whole.iter().any(|p| p[0] > 100), "something is drawn");
}

/// Planes of one supporting plane tie: painting order decides.
#[test]
#[ignore = "needs a GPU adapter"]
fn coplanar_planes_tie_by_painting_order() {
    let mut renderer = headless();
    let (red, blue) = ([255, 0, 0], [0, 0, 255]);
    let caches = [solid(&mut renderer, red), solid(&mut renderer, blue)];
    let base = tilted(25.0);
    let content = Rectangle::with_size(Size::new(30.0, 30.0));
    let a = plane(&caches[0], content, base, 1.0);
    // An exact power-of-two scale keeps the supporting plane exactly.
    let b = plane(
        &caches[1],
        Rectangle::new(Point::new(15.0, 12.0), Size::new(30.0, 30.0)),
        base * Matrix3d::with_scale(0.5, 0.5, 1.0) * Matrix3d::with_scale(2.0, 2.0, 1.0),
        1.0,
    );
    let ab = draw(&mut renderer, &[a.clone(), b.clone()]);
    let ba = draw(&mut renderer, &[b, a]);
    let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
    let mut overlap = 0;
    for (x, y) in ab.iter().zip(&ba) {
        if (*x == red || *x == blue) && (*y == red || *y == blue) && x != y {
            overlap += 1;
            assert_eq!(*x, blue);
            assert_eq!(*y, red);
        }
    }
    assert!(overlap > 50, "the planes overlap ({overlap})");
}

/// The encoded byte of a linear value, and how far (in levels) the value is
/// from a rounding threshold: a margin far above the `f32` tier's error
/// lets a comparison be exact.
fn encoded_with_margin(linear: f64) -> (u8, f64) {
    let l = linear.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    let steps = c * 255.0;
    let fraction = steps - steps.floor();
    ((steps + 0.5).floor() as u8, (fraction - 0.5).abs())
}

/// A7 (review round): no cap on how many elements cross one pixel. Twelve
/// coplanar planes (painting order) whose left edges all fall inside one
/// pixel column, at `10 + k/13`, and their right edges inside another: in
/// those pixels every plane is partial. Plane 0 is opaque white at the
/// back, the other eleven black at opacity 0.9 in front of it. The model
/// integrates the vertical strips exactly in `f64`; every compared pixel is
/// at least 0.01 levels from a threshold, so the bytes must be equal.
#[test]
#[ignore = "needs a GPU adapter"]
fn twelve_partial_planes_in_one_pixel_are_all_counted() {
    let mut renderer = headless();
    let white = solid(&mut renderer, [255, 255, 255]);
    let black = solid(&mut renderer, [0, 0, 0]);
    let content = Rectangle::with_size(Size::new(40.0, 40.0));
    let lefts: Vec<f32> = (0..12).map(|k| 10.0 + (k + 1) as f32 / 13.0).collect();
    let opacity = |k: usize| if k == 0 { 1.0_f32 } else { 0.9 };
    let planes: Vec<ContextPlane> = lefts
        .iter()
        .enumerate()
        .map(|(k, x)| {
            let cache = if k == 0 { &white } else { &black };
            let mut p = plane(
                cache,
                content,
                Matrix3d::with_translation(*x, 8.0, 0.0),
                opacity(k),
            );
            p.filter = iced_texture_cache::FilterQuality::Snap;
            p
        })
        .collect();
    let got = draw(&mut renderer, &planes);
    // The value over black of the strip `[x0, x1)` of row-interior pixels.
    let at = |x: f64| -> f64 {
        let mut value = 0.0;
        for (k, left) in lefts.iter().enumerate() {
            let left = f64::from(*left);
            if x >= left && x < left + 40.0 {
                let white = if k == 0 { 1.0 } else { 0.0 };
                let o = f64::from(opacity(k));
                value = white * o + value * (1.0 - o);
            }
        }
        value
    };
    let mut checked = 0;
    for py in 0..SIDE {
        for px in 0..SIDE {
            let mut breaks: Vec<f64> = vec![f64::from(px), f64::from(px + 1)];
            for left in &lefts {
                for edge in [f64::from(*left), f64::from(*left) + 40.0] {
                    if edge > f64::from(px) && edge < f64::from(px + 1) {
                        breaks.push(edge);
                    }
                }
            }
            breaks.sort_by(f64::total_cmp);
            let inside = (8..48).contains(&py);
            let linear = if inside {
                breaks
                    .windows(2)
                    .map(|w| (w[1] - w[0]) * at(f64::midpoint(w[0], w[1])))
                    .sum()
            } else {
                0.0
            };
            let (want, margin) = encoded_with_margin(linear);
            assert!(
                margin > 0.01,
                "pixel ({px}, {py}) is {margin} levels from a threshold"
            );
            let pixel = got[(py * SIDE + px) as usize];
            assert_eq!(
                [pixel[0], pixel[1], pixel[2]],
                [want; 3],
                "pixel ({px}, {py}): linear {linear}"
            );
            checked += usize::from(breaks.len() > 2 && inside);
        }
    }
    assert_eq!(
        checked, 80,
        "two columns of 40 pixels with twelve partial planes"
    );
}

/// A7 (review round): no cap on a region's vertices. A white box with
/// corners of radius 1 on whole pixels: each corner pixel holds a quarter
/// disc, `π/4` of it, as many tens of chords (interim A2: sagitta ≤ 1/4096
/// px, so the area is within 3e-4 of `π/4`, 0.04 levels here, far below the
/// pixel's 0.26-level margin).
#[test]
#[ignore = "needs a GPU adapter"]
fn a_small_rounded_corner_keeps_every_vertex() {
    let mut renderer = headless();
    let white = solid(&mut renderer, [255, 255, 255]);
    let content = Rectangle::with_size(Size::new(40.0, 40.0));
    let mut p = plane(
        &white,
        content,
        Matrix3d::with_translation(10.0, 10.0, 0.0),
        1.0,
    );
    p.filter = iced_texture_cache::FilterQuality::Snap;
    p.corners = 1.0.into();
    let got = draw(&mut renderer, &[p]);
    let (want, margin) = encoded_with_margin(std::f64::consts::FRAC_PI_4);
    assert!(margin > 0.2, "margin {margin}");
    for (px, py) in [(10, 10), (49, 10), (49, 49), (10, 49)] {
        let pixel = got[(py * SIDE + px) as usize];
        assert_eq!(
            [pixel[0], pixel[1], pixel[2]],
            [want; 3],
            "corner pixel ({px}, {py})"
        );
    }
    for (px, py) in [(11, 10), (10, 11), (30, 30), (48, 49)] {
        let pixel = got[(py * SIDE + px) as usize];
        assert_eq!(
            [pixel[0], pixel[1], pixel[2]],
            [255; 3],
            "inner pixel ({px}, {py})"
        );
    }
}

/// GATE C-R1: the atlas budget hook acts on its own thread only, as every
/// other test hook does: a one-texel budget set on another thread leaves
/// this thread's context in one band (one compose pass per frame drawn),
/// and set on this thread, cuts it into bands. (Counts the process's exact
/// passes: run with `--test-threads 1`.)
#[test]
#[ignore = "needs a GPU adapter"]
fn the_atlas_budget_is_the_threads_own() {
    let mut renderer = headless();
    let cache = solid(&mut renderer, [200, 40, 30]);
    let content = Rectangle::with_size(Size::new(40.0, 40.0));
    let planes = [plane(&cache, content, tilted(35.0), 1.0)];
    let passes = |renderer: &mut Renderer| {
        let before = iced_texture_cache::testing::blend_counts().0;
        let _ = draw(renderer, &planes);
        iced_texture_cache::testing::blend_counts().0 - before
    };
    let whole = passes(&mut renderer);
    std::thread::spawn(|| iced_texture_cache::testing::context_atlas_budget(1))
        .join()
        .expect("the other thread");
    let other = passes(&mut renderer);
    iced_texture_cache::testing::context_atlas_budget(1);
    let own = passes(&mut renderer);
    iced_texture_cache::testing::context_atlas_budget(0);
    assert_eq!(
        other, whole,
        "another thread's budget changed this thread's bands"
    );
    assert!(
        own > whole,
        "this thread's budget makes bands ({own} vs {whole} passes)"
    );
}
