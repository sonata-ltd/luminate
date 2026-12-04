//! D65: every composite on wgpu reads its texture with the one exact,
//! texel-by-texel sampler (`composite.wgsl` `reconstruct_at`, through the
//! read object), a texture that is all of its layer included — never
//! through the hardware's filtering, whose quantised weights the sRGB
//! textures' decode amplifies near black. Checked against an independent
//! `f64` model of the sampler on the stored texels, and as one texture
//! against the same layer in tiles, byte for byte: dark gradients,
//! translucent edges, fractional placements, scaling, rotation and
//! perspective, for both kernels.
//!
//! Run on each local adapter (`VK_ICD_FILENAMES`); `--nocapture` prints
//! what was measured. The settings are the test's thread's (see
//! `testing`), so the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;
mod space;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::canvas;
use iced::{Color, Degrees, Event, Point, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::scrollable;
use iced_texture_cache::testing::force_tiles;
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, layer};

const WINDOW: Size = Size::new(96.0, 96.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

fn wgpu() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

fn shot(root: &impl Fn() -> El<'static>) -> Vec<u8> {
    let mut renderer = wgpu();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    for _ in 0..2 {
        now += Duration::from_millis(16);
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), WINDOW, cache, &mut renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
    }
    let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
    crate::digest::note(renderer.screenshot(physical, 1.0, Color::from_rgb(0.2, 0.6, 0.3)))
}

/// One-pixel checks, a hard edge, a translucent ramp and a transparent hole:
/// the content that shows rounding the most.
#[derive(Debug, Clone, Copy)]
struct Hard(f32);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Hard {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        for y in 0..40 {
            for x in 0..40 {
                if (x + y) % 2 == 0 {
                    frame.fill_rectangle(
                        Point::new(self.0 + x as f32, y as f32),
                        Size::new(1.0, 1.0),
                        Color::BLACK,
                    );
                }
            }
        }
        frame.fill_rectangle(
            Point::new(self.0 + 40.0, 0.0),
            Size::new(20.0, 40.0),
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        for x in 0..60 {
            frame.fill_rectangle(
                Point::new(self.0 + x as f32, 40.0),
                Size::new(1.0, 20.0),
                Color::from_rgba(0.0, 0.0, 1.0, x as f32 / 60.0),
            );
        }
        vec![frame.into_geometry()]
    }
}

/// The side of the measured source and target, texels.
const MEASURED: u32 = 1024;

/// Wall-clock milliseconds of `f`, as (median, min, max) of `samples` runs
/// after `warm` unmeasured ones.
fn timed(warm: usize, samples: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
    for _ in 0..warm {
        f();
    }
    let mut times: Vec<f64> = (0..samples)
        .map(|_| {
            let start = std::time::Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0], times[times.len() - 1])
}

/// D65/D46 measurement, WALL CLOCK (no GPU timestamps on this path): the
/// cost of the read. Isolated: `COMPOSITES` composites of a 1 024² source
/// into a 1 024² cache, finished by a blocking readback, per kernel, at a
/// fractional place (`5.23, 3.61`: every pixel reconstructed) and at a whole
/// one (the whole-texel copy: the control, whose time is everything but the
/// reconstruction). Whole frame: a full-window layer, 1 024 × 768, moved by
/// a fraction each frame, per kernel, screenshot included. Prints only.
#[test]
#[ignore = "a measurement; needs a GPU adapter"]
#[allow(clippy::too_many_lines)] // two measurements, read top to bottom
fn measure_read_cost() {
    use iced_texture_cache::testing::texture_bytes;
    use iced_texture_cache::{Composite, TextureCache, TextureRenderer as _};
    const COMPOSITES: usize = 8;
    const FRAME: Size = Size::new(1024.0, 768.0);

    {
        let mode = "exact";
        let mut renderer = wgpu();
        let side = Size::new(MEASURED as f32, MEASURED as f32);
        let size = iced::Size::new(MEASURED, MEASURED);
        renderer.reset(Rectangle::with_size(side));
        let source = TextureCache::new();
        let _ = renderer.record(&source, size, 1.0, |r| {
            use iced::advanced::renderer::Quad;
            for i in 0..64_u8 {
                r.fill_quad(
                    Quad {
                        bounds: Rectangle::new(
                            Point::new(f32::from(i) * 16.0, 0.0),
                            Size::new(16.0, MEASURED as f32),
                        ),
                        ..Quad::default()
                    },
                    Color::from_rgba8(i * 4, 255 - i * 4, i, (f32::from(i) + 64.0) / 128.0),
                );
            }
        });
        for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
            for (label, at) in [
                ("whole-texel copy", (5.0_f32, 3.0_f32)),
                ("fractional", (5.23, 3.61)),
            ] {
                let placed = Rectangle::new(Point::new(at.0, at.1), side);
                let (median, min, max) = timed(3, 15, || {
                    // A new cache each time: a recording is always drawn.
                    let target = TextureCache::new();
                    let _ = renderer.record(&target, size, 1.0, |r| {
                        for _ in 0..COMPOSITES {
                            r.draw_cached(
                                &source,
                                placed,
                                placed,
                                Rectangle::with_size(side),
                                Composite::new(filter).opacity(0.5),
                            );
                        }
                    });
                    let _ = texture_bytes(&renderer, target.id());
                });
                eprintln!(
                    "D65 MEASURE {mode} isolated {filter:?} {label}: {COMPOSITES} composites of 1024^2, median {median:.2} ms (min {min:.2}, max {max:.2})"
                );
            }
        }

        for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
            let mut renderer = wgpu();
            let mut cache = user_interface::Cache::default();
            let mut now = Instant::now();
            let mut frame = 0_u32;
            let (median, min, max) = timed(3, 20, || {
                frame += 1;
                now += Duration::from_millis(16);
                let shift = 0.1 + (frame % 8) as f32 * 0.11;
                let root: El<'static> =
                    layer(canvas(Hard(0.0)).width(FRAME.width).height(FRAME.height))
                        .filter_quality(filter)
                        .transform(TransformList::new().translate(shift, shift * 0.7))
                        .transform_origin(TransformOrigin::TOP_LEFT)
                        .into();
                let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
                    UserInterface::build(root, FRAME, std::mem::take(&mut cache), &mut renderer);
                let _ = ui.update(
                    &[Event::Window(window::Event::RedrawRequested(now))],
                    mouse::Cursor::Unavailable,
                    &mut renderer,
                    &mut clipboard::Null,
                    &mut Vec::new(),
                );
                renderer.reset(Rectangle::with_size(FRAME));
                ui.draw(
                    &mut renderer,
                    &iced::Theme::Light,
                    &renderer::Style {
                        text_color: Color::BLACK,
                    },
                    mouse::Cursor::Unavailable,
                );
                cache = ui.into_cache();
                let _ = renderer.screenshot(
                    iced::Size::new(1024, 768),
                    1.0,
                    Color::from_rgb(0.2, 0.6, 0.3),
                );
            });
            eprintln!(
                "D65 MEASURE {mode} frame {filter:?}: 1024x768 layer moved by a fraction, screenshot included, median {median:.2} ms (min {min:.2}, max {max:.2})"
            );
        }
    }
}

/// Where the D65 content lies in its 2 000-px layer: across the boundary of
/// the first two tiles (1 022) when the layer is forced into tiles.
const AT: f32 = 995.0;

/// The content that shows a sampler's rounding the most in linear light
/// (D65): a dark ramp (1-px columns of greys 0..=118), near-black contrast
/// (black against dark greys, column by column), and translucent edges (an
/// alpha ramp with a transparent column every fourth), all 1-px columns at
/// whole positions, so the texels are exact.
#[derive(Debug, Clone, Copy)]
struct Dark(f32);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Dark {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        for x in 0..60_u8 {
            let at = |y: f32| Point::new(self.0 + f32::from(x), y);
            let grey = x * 2;
            frame.fill_rectangle(
                at(0.0),
                Size::new(1.0, 20.0),
                Color::from_rgb8(grey, grey, grey),
            );
            let dark = if x % 2 == 0 { 0 } else { 20 + x };
            frame.fill_rectangle(
                at(20.0),
                Size::new(1.0, 20.0),
                Color::from_rgb8(dark, dark / 2, dark),
            );
            if x % 4 != 3 {
                frame.fill_rectangle(
                    at(40.0),
                    Size::new(1.0, 20.0),
                    Color::from_rgba8(200, x * 4, 30, (f32::from(x) * 4.0 + 10.0) / 255.0),
                );
            }
        }
        vec![frame.into_geometry()]
    }
}

/// `Dark` at `AT` in a 2 000 × 60 layer, placed by `map` (which takes the
/// content's corner to where it shows) and read with `filter`.
fn dark_scene(map: TransformList, filter: FilterQuality) -> El<'static> {
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    scrollable(
        layer(canvas(Dark(AT)).width(2000.0).height(60.0))
            .filter_quality(filter)
            .transform(map.translate(-AT, 0.0))
            .transform_origin(TransformOrigin::TOP_LEFT),
    )
    .direction(scrollable::Direction::Both {
        vertical: hidden(),
        horizontal: hidden(),
    })
    .into()
}

/// The maps of the D65 tests: fractional translations (a few near the
/// kernels' integer-phase tolerance), scaling both ways, rotation and
/// perspective, each taking the content's corner near the window's corner.
fn dark_maps() -> Vec<(String, TransformList)> {
    let mut maps = Vec::new();
    for (x, y) in [
        (8.0, 9.0),
        (8.03, 9.0),
        (8.23, 9.61),
        (8.5, 9.5),
        (8.77, 9.11),
        (8.97, 9.97),
    ] {
        maps.push((
            format!("translate {x:.2} {y:.2}"),
            TransformList::new().translate(x, y),
        ));
    }
    for scale in [0.37_f32, 0.81, 1.3, 2.3] {
        maps.push((
            format!("scale {scale}"),
            TransformList::new().translate(4.3, 6.6).scale(scale, scale),
        ));
    }
    for degrees in [3.0_f32, 17.0, 45.0] {
        maps.push((
            format!("rotate {degrees}"),
            TransformList::new()
                .translate(30.4, 6.7)
                .rotate(Degrees(degrees)),
        ));
    }
    maps.push((
        "perspective".into(),
        TransformList::new()
            .translate(10.0, 10.0)
            .perspective(200.0)
            .rotate_y(Degrees(35.0)),
    ));
    maps
}

/// D65: a layer drawn from one texture reads as the same layer in tiles,
/// byte for byte, in the default settings (tiles are read by the exact
/// sampler, so this holds only when one texture is too): dark gradients,
/// near-black contrast, translucent edges, fractional placements, scaling,
/// rotation and perspective, for both kernels.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_layer_in_one_texture_reads_as_the_layer_in_tiles() {
    let mut failures = Vec::new();
    for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
        for (name, map) in dark_maps() {
            let root = || dark_scene(map.clone(), filter);
            force_tiles(false);
            let whole = shot(&root);
            force_tiles(true);
            let tiled = shot(&root);
            force_tiles(false);
            let drawn = whole.chunks(4).filter(|p| p[..3] != [51, 153, 76]).count();
            assert!(
                drawn > 300,
                "{filter:?} {name}: the content is in view ({drawn} px)"
            );
            let worst = whole
                .iter()
                .zip(&tiled)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            let pixels = whole
                .chunks(4)
                .zip(tiled.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            eprintln!("D65 WHOLE/TILED {filter:?} {name}: max {worst}, {pixels} px");
            if pixels > 0 {
                failures.push(format!("{filter:?} {name}: {pixels} px, max {worst}"));
            }
        }
    }
    assert!(failures.is_empty(), "one texture != tiles: {failures:#?}");
}

/// The D65 reference's source, in texels: `SOURCE` wide and high.
const SOURCE: iced::Size<u32> = iced::Size {
    width: 48,
    height: 24,
};
/// The target the source is composited into.
const TARGET: iced::Size<u32> = iced::Size {
    width: 120,
    height: 64,
};

/// The reference's source, drawn in whole-pixel quads: a dark ramp, near-black
/// contrast and translucent columns (some transparent), as `Dark`.
fn dark_quads(renderer: &mut Renderer) {
    use iced::advanced::renderer::Quad;
    let mut quad = |x: u8, y: f32, color: Color| {
        renderer.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(f32::from(x), y), Size::new(1.0, 8.0)),
                ..Quad::default()
            },
            color,
        );
    };
    for x in 0..SOURCE.width as u8 {
        let grey = x * 2;
        quad(x, 0.0, Color::from_rgb8(grey, grey, grey));
        let dark = if x % 2 == 0 { 0 } else { 20 + x };
        quad(x, 8.0, Color::from_rgb8(dark, dark / 2, dark));
        if x % 4 != 3 {
            quad(
                x,
                16.0,
                Color::from_rgba8(200, x * 5, 30, (f32::from(x) * 5.0 + 10.0) / 255.0),
            );
        }
    }
}

/// The canonical sampler's taps along one axis at `coord` (texel centres at
/// integers), as `resample.rs`'s `weights` and `composite.wgsl`'s
/// `reconstruct_at` define them, in `f64`: Bilinear's two; Catmull-Rom's
/// four, or (`near`: within 0.01 of integer phase) its central pair
/// renormalised.
fn taps(coord: f64, catmull_rom: bool, near: bool) -> Vec<(i64, f64)> {
    let base = coord.floor();
    let f = coord - base;
    #[allow(clippy::cast_possible_truncation)] // a texel of a small texture
    let base = base as i64;
    if !catmull_rom {
        return vec![(base, 1.0 - f), (base + 1, f)];
    }
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    if near {
        let pair = w1 + w2;
        return vec![(base, w1 / pair), (base + 1, w2 / pair)];
    }
    vec![(base - 1, w0), (base, w1), (base + 1, w2), (base + 2, w3)]
}

/// The integer-phase decisions `f32` may take at `coord`: `false`/`true`
/// away from the tolerance's ends, both within `1e-4` of one.
fn phases(coord: f64) -> Vec<bool> {
    let f = coord - coord.floor();
    let near = !(0.01..=0.99).contains(&f);
    if (f - 0.01).abs() < 1e-4 || (f - 0.99).abs() < 1e-4 {
        vec![near, !near]
    } else {
        vec![near]
    }
}

/// The exact premultiplied linear colour the canonical sampler reads at
/// `at` (texels of the source, centres at half integers) from `texels`
/// (stored bytes, sRGB-encoded premultiplied), held to a premultiplied
/// colour as the shader holds it: one candidate per integer-phase decision
/// `f32` may take.
fn exact_reads(texels: &[u8], at: (f64, f64), catmull_rom: bool) -> Vec<[f64; 4]> {
    let texel = |x: i64, y: i64| -> [f64; 4] {
        let width = i64::from(SOURCE.width);
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)] // within the source
        let i = ((y * width + x) * 4) as usize;
        let channel = |k: usize| f64::from(texels[i + k]) / 255.0;
        [
            space::decode(channel(0)),
            space::decode(channel(1)),
            space::decode(channel(2)),
            channel(3),
        ]
    };
    let (cx, cy) = (at.0 - 0.5, at.1 - 0.5);
    let mut reads = Vec::new();
    for near_x in phases(cx) {
        for near_y in phases(cy) {
            let sum = if catmull_rom && near_x && near_y {
                // At rest: the one texel nearest.
                #[allow(clippy::cast_possible_truncation)]
                texel(cx.round() as i64, cy.round() as i64)
            } else {
                let mut sum = [0.0; 4];
                for (y, wy) in taps(cy, catmull_rom, near_y) {
                    for (x, wx) in taps(cx, catmull_rom, near_x) {
                        for (s, t) in sum.iter_mut().zip(texel(x, y)) {
                            *s += t * wx * wy;
                        }
                    }
                }
                sum
            };
            let alpha = sum[3].clamp(0.0, 1.0);
            reads.push([
                sum[0].clamp(0.0, alpha),
                sum[1].clamp(0.0, alpha),
                sum[2].clamp(0.0, alpha),
                alpha,
            ]);
        }
    }
    reads
}

/// D65: every composite on wgpu reads its texture with the canonical exact
/// sampler. The source (`dark_quads`, read back as stored) is composited
/// into a cache at fractional places and magnified, with each kernel; every
/// pixel whose kernel lies inside the source and whose square lies inside
/// the composite must hold a store of the `f64` reference (`exact_reads`,
/// encoded), each channel either value around the exact one — no more.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)] // one scene and its reference, read top to bottom
fn every_read_is_the_exact_sampler() {
    use iced_texture_cache::testing::texture_bytes;
    use iced_texture_cache::{Composite, TextureCache, TextureRenderer as _};

    let mut renderer = wgpu();
    let whole = |size: iced::Size<u32>| {
        Rectangle::with_size(Size::new(size.width as f32, size.height as f32))
    };
    renderer.reset(whole(TARGET));
    let source = TextureCache::new();
    let _ = renderer.record(&source, SOURCE, 1.0, dark_quads);
    let (size, texels) = texture_bytes(&renderer, source.id()).expect("the source is recorded");
    assert_eq!(size, SOURCE, "the source's texture is the source");

    let mut failures = Vec::new();
    let (mut checked, mut dark) = (0_usize, 0_usize);
    for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
        let catmull_rom = filter == FilterQuality::CatmullRom;
        for (x, y, scale) in [
            (5.0_f32, 3.0_f32, 1.0_f32),
            (5.03, 3.0, 1.0),
            (5.23, 3.61, 1.0),
            (5.5, 3.5, 1.0),
            (5.77, 3.11, 1.0),
            (5.97, 3.97, 1.0),
            (1.3, 0.6, 1.7),
            (1.3, 0.6, 2.3),
        ] {
            let target = TextureCache::new();
            let placed = Rectangle::new(
                Point::new(x, y),
                Size::new(SOURCE.width as f32 * scale, SOURCE.height as f32 * scale),
            );
            let _ = renderer.record(&target, TARGET, 1.0, |r| {
                r.draw_cached(
                    &source,
                    placed,
                    placed,
                    whole(TARGET),
                    Composite::new(filter),
                );
            });
            let (size, drawn) =
                texture_bytes(&renderer, target.id()).expect("the target is recorded");
            let drawn = crate::digest::note(drawn);
            assert_eq!(size, TARGET);
            let (mut wrong, mut worst) = (0_usize, 0.0_f64);
            let (x, y, scale) = (f64::from(x), f64::from(y), f64::from(scale));
            let reach = i32::from(catmull_rom);
            for py in 0..TARGET.height {
                for px in 0..TARGET.width {
                    let (left, top) = (f64::from(px), f64::from(py));
                    let inside = left >= x
                        && top >= y
                        && left + 1.0 <= x + f64::from(SOURCE.width) * scale
                        && top + 1.0 <= y + f64::from(SOURCE.height) * scale;
                    let at = ((left + 0.5 - x) / scale, (top + 0.5 - y) / scale);
                    let (bx, by) = ((at.0 - 0.5).floor(), (at.1 - 0.5).floor());
                    let kernel_inside = bx - f64::from(reach) >= 0.0
                        && by - f64::from(reach) >= 0.0
                        && bx + 1.0 + f64::from(reach) <= f64::from(SOURCE.width - 1)
                        && by + 1.0 + f64::from(reach) <= f64::from(SOURCE.height - 1);
                    if !inside || !kernel_inside {
                        continue;
                    }
                    checked += 1;
                    let i = ((py * TARGET.width + px) * 4) as usize;
                    let got = &drawn[i..i + 4];
                    let steps = |read: &[f64; 4], k: usize| {
                        if k == 3 {
                            read[3] * 255.0
                        } else {
                            space::encode(read[k]) * 255.0
                        }
                    };
                    let reads = exact_reads(&texels, at, catmull_rom);
                    if reads[0][3] > 0.5 && steps(&reads[0], 0) < 40.0 {
                        dark += 1;
                    }
                    let holds = reads
                        .iter()
                        .any(|read| (0..4).all(|k| space::holds(got[k], steps(read, k))));
                    if !holds {
                        wrong += 1;
                        for (k, &byte) in got.iter().enumerate() {
                            worst = worst.max((f64::from(byte) - steps(&reads[0], k)).abs());
                        }
                    }
                }
            }
            eprintln!(
                "D65 EXACT {filter:?} at ({x}, {y}) x{scale}: {wrong} px off the reference, worst {worst:.2} steps"
            );
            if wrong > 0 {
                failures.push(format!(
                    "{filter:?} at ({x}, {y}) x{scale}: {wrong} px, worst {worst:.2} steps"
                ));
            }
        }
    }
    eprintln!("D65 EXACT: {checked} px checked, {dark} of them opaque and dark");
    assert!(
        checked > 10_000,
        "the reference covers the composites ({checked} px)"
    );
    assert!(
        failures.is_empty(),
        "reads off the exact sampler: {failures:#?}"
    );
}
