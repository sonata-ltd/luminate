//! A 3D context on wgpu: each piece the ordering cuts drawn back to front
//! with hardware premultiplied-alpha blending in linear light; a plane's own
//! edges anti-aliased by a one-pixel ramp (`0.5 + d`, `d` the signed
//! distance of the pixel's centre to the edge, a factor per edge), and the
//! cuts between pieces of one plane owned crisply, by the top-left rule.
//! Held to an independent `f64` model (its own sRGB transfer, its own depth
//! from each plane's `z/w`): within 2 levels on every pixel no edge or
//! crossing passes through, and edges by their own rule.
#![cfg(feature = "wgpu")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Degrees, Point, Rectangle, Size};
use iced_texture_cache::iced_animate::transform::Matrix3d;
use iced_texture_cache::{ContextPlane, Renderer, TextureCache, TextureRenderer as _};

const SIDE: u32 = 64;

fn headless() -> Renderer {
    luminate_testkit::gpu::wgpu(16)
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
    if !iced_texture_cache::CACHE_FORMAT.is_srgb() {
        return c;
    }
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn encode(linear: f64) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let c = if !iced_texture_cache::CACHE_FORMAT.is_srgb() {
        l
    } else if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0 + 0.5).floor() as u8
}

/// Which planes hold the preimage of device point `(x, y)` in their box, in
/// depth order by their own `z/w` there (ties: the later plane in front).
fn hits(planes: &[(Matrix3d, Rectangle, [u8; 3], f32)], x: f64, y: f64) -> Vec<usize> {
    let mut hits: Vec<(f64, usize)> = Vec::new();
    for (i, (transform, content, _, _)) in planes.iter().enumerate() {
        let m = transform.to_array_f64();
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
    hits.into_iter().map(|(_, i)| i).collect()
}

/// The model of a pixel no edge or crossing comes near: the same planes, in
/// the same order, at each of `n × n` samples over the pixel grown by half a
/// pixel on every side (an edge's ramp reaches that far), composited back to
/// front in linear light over black and stored once. `None` for a pixel the
/// samples disagree on, whose value is the edges' rule, not this one.
fn model(
    planes: &[(Matrix3d, Rectangle, [u8; 3], f32)],
    px: u32,
    py: u32,
    n: u32,
) -> Option<[u8; 3]> {
    let at = |s: u32| -0.5 + 2.0 * (f64::from(s) + 0.5) / f64::from(n);
    let first = hits(planes, f64::from(px) + at(0), f64::from(py) + at(0));
    for sy in 0..n {
        for sx in 0..n {
            if hits(planes, f64::from(px) + at(sx), f64::from(py) + at(sy)) != first {
                return None;
            }
        }
    }
    let mut value = [0.0; 3];
    for i in first {
        let (_, _, rgb, opacity) = planes[i];
        let o = f64::from(opacity);
        for k in 0..3 {
            value[k] = decode(rgb[k]) * o + value[k] * (1.0 - o);
        }
    }
    Some(value.map(encode))
}

/// Two translucent planes cutting through each other, against the model:
/// within 2 levels (the GPU's `f32` against `f64`) on every pixel no edge
/// or crossing passes through.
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
    let (mut worst, mut at, mut compared) = (0, (0, 0), 0);
    for py in 0..SIDE {
        for px in 0..SIDE {
            let Some(want) = model(&scene, px, py, 8) else {
                continue;
            };
            compared += 1;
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
    assert!(compared > 2000, "most pixels are compared: {compared}");
    assert!(
        worst <= i32::from(luminate_testkit::tolerance::GPU_VS_REFERENCE.levels),
        "worst difference {worst} levels at {at:?} ({})",
        luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
    );
}

/// A plane drawn as two planes meeting along `x = 17.25`: byte for byte
/// the whole away from that edge (more than 1.5 px from it), and along it
/// the two edges' ramps let through no more than the worst case, both at
/// one half: `1 − (1 − ½·o)²` of the colour where the whole has `o` (in
/// linear light, plus 2 levels). Two planes are not one: their shared edge
/// is anti-aliased twice, as in browsers.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_split_plane_draws_as_the_whole() {
    let mut renderer = headless();
    let colour = [30, 160, 90];
    let cache = solid(&mut renderer, colour);
    let transform = tilted(35.0);
    let opacity = 0.7;
    let whole = Rectangle::with_size(Size::new(40.0, 40.0));
    let unsplit = draw(&mut renderer, &[plane(&cache, whole, transform, opacity)]);
    let left = Rectangle::new(Point::ORIGIN, Size::new(17.25, 40.0));
    let right = Rectangle::new(Point::new(17.25, 0.0), Size::new(22.75, 40.0));
    let split = draw(
        &mut renderer,
        &[
            plane(&cache, left, transform, opacity),
            plane(&cache, right, transform, opacity),
        ],
    );
    let on_screen = |y: f32| {
        let [x, y, _, w] = transform.map_point([17.25, y, 0.0]).map(f64::from);
        (x / w, y / w)
    };
    let ((x0, y0), (x1, y1)) = (on_screen(0.0), on_screen(40.0));
    let length = (x1 - x0).hypot(y1 - y0);
    let from_seam = |px: u32, py: u32| {
        let (cx, cy) = (f64::from(px) + 0.5, f64::from(py) + 0.5);
        ((x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0)).abs() / length
    };
    let o = f64::from(opacity);
    let thinnest = 1.0 - (1.0 - 0.5 * o).powi(2);
    let most: i32 = colour
        .iter()
        .map(|&c| i32::from(encode(decode(c) * o)) - i32::from(encode(decode(c) * thinnest)))
        .max()
        .unwrap_or(0)
        + 2;
    let mut on_seam = 0;
    for py in 0..SIDE {
        for px in 0..SIDE {
            let (a, b) = (
                unsplit[(py * SIDE + px) as usize],
                split[(py * SIDE + px) as usize],
            );
            if from_seam(px, py) > 1.5 {
                assert_eq!(a, b, "({px}, {py}) away from the seam");
            } else if a != b {
                on_seam += 1;
                for k in 0..3 {
                    let d = (i32::from(a[k]) - i32::from(b[k])).abs();
                    assert!(d <= most, "({px}, {py}) on the seam: {a:?} against {b:?}");
                }
            }
        }
    }
    assert!(on_seam <= 3 * 40, "only the seam differs: {on_seam} pixels");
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

/// No cap on how many planes cross one pixel. Twelve coplanar planes
/// (painting order) whose left edges all fall inside one pixel column, at
/// `10 + k/13`, and their right edges inside another: in those pixels every
/// plane is partial. Plane 0 is opaque white at the back, the other eleven
/// black at opacity 0.9 in front of it. Each plane covers a pixel by its
/// edges' ramps, `clamp(½ + d)` per edge, `d` from the pixel's centre, and
/// blends over the planes before it with that coverage: the model does the
/// same in `f64`, in linear light, and every pixel is within 2 levels.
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
    let ramp = |d: f64| (0.5 + d).clamp(0.0, 1.0);
    let mut partial = 0;
    for py in 0..SIDE {
        for px in 0..SIDE {
            let (cx, cy) = (f64::from(px) + 0.5, f64::from(py) + 0.5);
            let mut value = 0.0;
            let mut crossed = 0;
            for (k, left) in lefts.iter().enumerate() {
                let left = f64::from(*left);
                let coverage =
                    ramp(cx - left) * ramp(left + 40.0 - cx) * ramp(cy - 8.0) * ramp(48.0 - cy);
                crossed += usize::from(coverage > 0.0 && coverage < 1.0);
                let white = if k == 0 { 1.0 } else { 0.0 };
                let a = f64::from(opacity(k)) * coverage;
                value = white * a + value * (1.0 - a);
            }
            let want = encode(value);
            let pixel = got[(py * SIDE + px) as usize];
            for k in 0..3 {
                let d = (i32::from(pixel[k]) - i32::from(want)).abs();
                assert!(
                    d <= i32::from(luminate_testkit::tolerance::GPU_VS_REFERENCE.levels),
                    "pixel ({px}, {py}): {pixel:?}, want {want} ({})",
                    luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
                );
            }
            partial += usize::from(crossed == 12 && (9..47).contains(&py));
        }
    }
    assert_eq!(partial, 2 * 38, "two columns where all twelve are partial");
}

/// A white box with corners of radius 1 on whole pixels: each corner pixel
/// holds a quarter disc, `π/4` of it, and the pixels beside it are whole
/// (within 2 levels of the `f64` values).
#[test]
#[ignore = "needs a GPU adapter"]
fn a_small_rounded_corner_covers_a_quarter_disc() {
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
    let within = |pixel: [u8; 4], want: u8| {
        pixel[..3]
            .iter()
            .all(|&c| luminate_testkit::tolerance::GPU_VS_REFERENCE.holds(c, want))
    };
    let quarter_disc = encode(std::f64::consts::FRAC_PI_4);
    for (px, py) in [(10, 10), (49, 10), (49, 49), (10, 49)] {
        let pixel = got[(py * SIDE + px) as usize];
        assert!(
            within(pixel, quarter_disc),
            "corner pixel ({px}, {py}): {pixel:?}, want {quarter_disc}"
        );
    }
    for (px, py) in [(11, 10), (10, 11), (30, 30), (48, 49)] {
        let pixel = got[(py * SIDE + px) as usize];
        assert!(within(pixel, 255), "inner pixel ({px}, {py}): {pixel:?}");
    }
}
