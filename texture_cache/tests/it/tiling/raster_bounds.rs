//! Round 5: the software backend's rasters (composites here; gradients in
//! `gradients.rs`) are bounded by what the frame's target can show, never
//! by an arbitrary cap: a composite whose clip is far larger than the
//! target draws what the target shows, reset or begun. Round 6: what waits
//! for the target is drawn at the target's scale. Round 7: so is a fresh
//! `wgpu` renderer's; the software size cap is an error; the `wgpu`
//! composite is cut to the target as the software one is. Round 8: nothing
//! waits for the target any more — a fresh renderer is given it
//! (`TextureRenderer::begin_frame`), and one neither reset nor begun draws
//! no raster, an explicit error.
#![cfg(feature = "tiny-skia")]

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Point, Rectangle, Size};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::Transform;
use iced_texture_cache::{
    Composite, FilterQuality, FrameTarget, Frost, Renderer, TextureCache, TextureRenderer,
};

/// Composites a solid red 4×4 texture scaled up to 40 000 px a side (its
/// clip as large), over the 8×8 target, `reset` to it or begun for it, and
/// reads the target back over white.
fn huge_composite(renderer: &mut Renderer, reset: bool) -> Vec<u8> {
    let cache = TextureCache::new();
    let _ = renderer.record(&cache, Size::new(4, 4), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(4.0, 4.0)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
    });
    if reset {
        renderer.reset(Rectangle::with_size(Size::new(8.0, 8.0)));
    } else {
        let target = FrameTarget::new(Size::new(8, 8), 1.0).expect("valid");
        renderer.begin_frame(target).expect("not recording");
    }
    let bounds = Rectangle::new(
        Point::new(-20_000.0, -20_000.0),
        Size::new(40_000.0, 40_000.0),
    );
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        bounds,
        Composite::new(FilterQuality::Bilinear),
    );
    renderer.screenshot(Size::new(8, 8), 1.0, Color::WHITE)
}

#[test]
fn a_composite_past_the_software_limit_draws_what_the_target_shows() {
    for reset in [true, false] {
        let pixels = huge_composite(&mut headless_tiny_skia(), reset);
        assert!(
            pixels.chunks(4).all(|p| p == [255, 0, 0, 255]),
            "reset {reset}: {pixels:?}"
        );
    }
}

/// The 4×2 logical target read back at `scale`, in physical pixels.
fn physical(scale: f32) -> Size<u32> {
    Size::new((4.0 * scale).round() as u32, (2.0 * scale).round() as u32)
}

/// Records into `cache`, at `scale`, a 4×2 logical texture of
/// 1-device-pixel columns, alternately red and blue.
fn record_columns(renderer: &mut Renderer, cache: &TextureCache, scale: f32) {
    let physical = physical(scale);
    let _ = renderer.record(cache, physical, scale, |r| {
        for column in 0..physical.width {
            #[allow(clippy::cast_precision_loss)]
            let x = column as f32 / scale;
            let color = if column % 2 == 0 {
                Color::from_rgb(1.0, 0.0, 0.0)
            } else {
                Color::from_rgb(0.0, 0.0, 1.0)
            };
            r.fill_quad(
                Quad {
                    bounds: Rectangle::new(Point::new(x, 0.0), Size::new(1.0 / scale, 2.0)),
                    ..Quad::default()
                },
                color,
            );
        }
    });
}

/// How a frame reaches the target's scale (see [`frame_at`]).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Frame {
    /// Into a fresh renderer given the target first (`begin_frame`), read
    /// back with `screenshot_frame`.
    Begun,
    /// Into a fresh renderer neither reset nor begun: it knows no target,
    /// and draws no raster.
    Unbounded,
    /// Into a renderer reset to the target, already at its scale: drawn
    /// twice, the second frame read back (a screenshot adopts the scale).
    Settled,
}

/// Draws a frame with `draw` over the 4×2 target, read back at `scale`
/// over white, as `mode` says.
fn frame_at(
    renderer: &mut Renderer,
    scale: f32,
    mode: Frame,
    mut draw: impl FnMut(&mut Renderer),
) -> Vec<u8> {
    let target = Rectangle::with_size(Size::new(4.0, 2.0));
    match mode {
        Frame::Begun => {
            let target = FrameTarget::new(physical(scale), scale).expect("valid");
            renderer.begin_frame(target).expect("not recording");
            draw(renderer);
            renderer
                .screenshot_frame(target, Color::WHITE)
                .expect("drawn for this target")
        }
        Frame::Unbounded => {
            draw(renderer);
            renderer.screenshot(physical(scale), scale, Color::WHITE)
        }
        Frame::Settled => {
            let mut shot = Vec::new();
            for _ in 0..2 {
                renderer.reset(target);
                draw(renderer);
                shot = renderer.screenshot(physical(scale), scale, Color::WHITE);
            }
            shot
        }
    }
}

/// The columns (`record_columns`) composited over the 4×2 target.
fn columns_composite(renderer: &mut Renderer, scale: f32, mode: Frame) -> Vec<u8> {
    let cache = TextureCache::new();
    record_columns(renderer, &cache, scale);
    let bounds = Rectangle::with_size(Size::new(4.0, 2.0));
    frame_at(renderer, scale, mode, |r| {
        r.draw_cached(
            &cache,
            bounds,
            bounds,
            bounds,
            Composite::new(FilterQuality::Bilinear),
        );
    })
}

/// Review round 6, round 8: a composite drawn by a fresh renderer given its
/// target is drawn at the target's scale, as a reset renderer already at
/// that scale draws it, at 1×, 1.5× and 2×.
#[test]
fn a_begun_composite_draws_at_the_target_scale() {
    for scale in [1.0, 1.5, 2.0] {
        let expected = columns_composite(&mut headless_tiny_skia(), scale, Frame::Settled);
        let begun = columns_composite(&mut headless_tiny_skia(), scale, Frame::Begun);
        assert_eq!(
            begun, expected,
            "@{scale}\nbegun {begun:?}\ndirect {expected:?}"
        );
    }
}

/// The columns composited, then a pane of glass over them blurred by
/// 1 px, in one frame.
fn columns_glass(renderer: &mut Renderer, scale: f32, mode: Frame) -> Vec<u8> {
    let cache = TextureCache::new();
    record_columns(renderer, &cache, scale);
    let bounds = Rectangle::with_size(Size::new(4.0, 2.0));
    frame_at(renderer, scale, mode, |r| {
        r.draw_cached(
            &cache,
            bounds,
            bounds,
            bounds,
            Composite::new(FilterQuality::Bilinear),
        );
        r.draw_frosted(
            &cache,
            bounds,
            bounds,
            Transform::IDENTITY,
            1.0,
            Frost::new(1.0),
        );
    })
}

/// Review round 6, round 8: a pane of glass drawn by a fresh renderer given
/// its target is drawn at the target's scale, as a reset renderer draws it.
#[test]
fn begun_glass_draws_at_the_target_scale() {
    for scale in [1.0, 1.5, 2.0] {
        let expected = columns_glass(&mut headless_tiny_skia(), scale, Frame::Settled);
        assert!(
            expected.chunks(4).any(|p| p != [255, 255, 255, 255]),
            "@{scale}: the glass draws"
        );
        let begun = columns_glass(&mut headless_tiny_skia(), scale, Frame::Begun);
        assert_eq!(
            begun, expected,
            "@{scale}\nbegun {begun:?}\ndirect {expected:?}"
        );
    }
}

/// A pane of glass blurred by 1 px over the columns, which are placed
/// (`note_placed`) but not composited: where the glass reads them is
/// noted as the frame is drawn.
fn placed_glass(renderer: &mut Renderer, scale: f32, mode: Frame) -> Vec<u8> {
    let cache = TextureCache::new();
    record_columns(renderer, &cache, scale);
    let bounds = Rectangle::with_size(Size::new(4.0, 2.0));
    frame_at(renderer, scale, mode, |r| {
        r.note_placed(&cache, bounds, Transform::IDENTITY);
        r.draw_frosted(
            &cache,
            bounds,
            bounds,
            Transform::IDENTITY,
            1.0,
            Frost::new(1.0),
        );
    })
}

/// The columns as the one flat plane of a 3D rendering context.
fn columns_context(renderer: &mut Renderer, scale: f32, mode: Frame) -> Vec<u8> {
    use iced_texture_cache::ContextPlane;
    use iced_texture_cache::iced_animate::transform::Matrix3d;
    let cache = TextureCache::new();
    record_columns(renderer, &cache, scale);
    let bounds = Rectangle::with_size(Size::new(4.0, 2.0));
    let planes = [ContextPlane::new(cache, bounds, bounds, Matrix3d::IDENTITY)];
    frame_at(renderer, scale, mode, |r| r.draw_context(&planes, bounds))
}

/// Review round 6, round 8: a 3D rendering context drawn by a fresh
/// renderer given its target is drawn at the target's scale, as a reset
/// renderer draws it.
#[test]
fn a_begun_context_draws_at_the_target_scale() {
    for scale in [1.0, 1.5, 2.0] {
        let expected = columns_context(&mut headless_tiny_skia(), scale, Frame::Settled);
        assert!(
            expected.chunks(4).any(|p| p != [255, 255, 255, 255]),
            "@{scale}: the context draws"
        );
        let begun = columns_context(&mut headless_tiny_skia(), scale, Frame::Begun);
        assert_eq!(
            begun, expected,
            "@{scale}\nbegun {begun:?}\ndirect {expected:?}"
        );
    }
}

/// Hard-edged stripes over the 4×2 target as a gradient: red for 0.75 px,
/// then blue for 1.25 px, repeating every 2 px. Every pixel is red and
/// blue mixed by how much of it each covers, so a raster placed off the
/// target's scale shows as other mixes.
fn columns_gradient(renderer: &mut Renderer, scale: f32, mode: Frame) -> Vec<u8> {
    use iced_texture_cache::GradientRenderer as _;
    use iced_texture_cache::iced_animate::gradient::{Gradient, LineOffset, Side};
    let bounds = Rectangle::with_size(Size::new(4.0, 2.0));
    let (red, blue) = (
        Color::from_rgb(1.0, 0.0, 0.0),
        Color::from_rgb(0.0, 0.0, 1.0),
    );
    let stripes = Gradient::linear(Side::Right)
        .stop_at(red, LineOffset::px(0.0))
        .stop_at(red, LineOffset::px(0.75))
        .stop_at(blue, LineOffset::px(0.75))
        .stop_at(blue, LineOffset::px(2.0))
        .with_repeating(true);
    let resolved = std::sync::Arc::new(stripes.resolve(bounds.size()).expect("valid"));
    let paint = iced_texture_cache::GradientPaint::new(resolved, bounds).with_dither(false);
    let cache = iced_texture_cache::GradientCache::default();
    frame_at(renderer, scale, mode, |r| r.draw_gradient(&paint, &cache))
}

/// A case: what one frame draws over the 4×2 target, read back.
type Case = fn(&mut Renderer, f32, Frame) -> Vec<u8>;

/// Every raster whose placement depends on the scale.
const CASES: [(&str, Case); 5] = [
    ("composite", columns_composite),
    ("glass", columns_glass),
    ("placed glass", placed_glass),
    ("context", columns_context),
    ("gradient", columns_gradient),
];

/// Round 7, round 8: a fresh renderer's first frame, begun for its target,
/// draws every raster at the target's scale, as a renderer already at that
/// scale draws it, at 1×, 1.5× and 2×.
fn a_fresh_frame_draws_at_the_target_scale(headless: fn() -> Renderer) {
    for (name, case) in CASES {
        for scale in [1.0, 1.5, 2.0] {
            let settled = case(&mut headless(), scale, Frame::Settled);
            assert!(
                settled.chunks(4).any(|p| p != [255, 255, 255, 255]),
                "{name} @{scale}: it draws"
            );
            let fresh = case(&mut headless(), scale, Frame::Begun);
            assert_eq!(
                fresh, settled,
                "{name} @{scale}\nfresh {fresh:?}\nsettled {settled:?}"
            );
        }
    }
}

#[test]
fn a_fresh_renderer_draws_every_raster_at_the_target_scale() {
    a_fresh_frame_draws_at_the_target_scale(headless_tiny_skia);
}

/// Round 8: a renderer neither reset nor begun knows no target: every
/// raster it is given is an explicit error, counted, and draws nothing —
/// never a crop, never a raster at a guessed scale.
fn an_unbounded_raster_is_an_error(headless: fn() -> Renderer) {
    for (name, case) in CASES {
        let errors = iced_texture_cache::testing::unbounded_rasters();
        let pixels = case(&mut headless(), 1.0, Frame::Unbounded);
        assert!(
            iced_texture_cache::testing::unbounded_rasters() > errors,
            "{name}: counted"
        );
        assert!(
            pixels.chunks(4).all(|p| p == [255, 255, 255, 255]),
            "{name}: nothing drawn"
        );
    }
}

#[test]
fn a_raster_with_no_target_is_an_error() {
    an_unbounded_raster_is_an_error(headless_tiny_skia);
}

struct CompositionRuns;

impl CompositionRuns {
    fn select(_enabled: bool) -> Self {
        Self
    }
}

fn raster_past_the_software_limit(runs: bool) -> (Vec<u8>, u64) {
    let _runs = CompositionRuns::select(runs);
    let mut renderer = headless_tiny_skia();
    let cache = TextureCache::new();
    let _ = renderer.record(&cache, Size::new(4, 4), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(4.0, 4.0)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
    });
    // One pixel wider than the software limit's side.
    let target = Size::new(16_385, 1);
    renderer.reset(Rectangle::with_size(Size::new(16_385.0, 1.0)));
    let bounds = Rectangle::new(Point::new(-100.0, -100.0), Size::new(20_000.0, 200.0));
    let errors = iced_texture_cache::testing::oversized_rasters();
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        bounds,
        Composite::new(FilterQuality::Bilinear),
    );
    let pixels = renderer.screenshot(target, 1.0, Color::WHITE);
    (
        pixels,
        iced_texture_cache::testing::oversized_rasters() - errors,
    )
}

/// The software whole-raster path refuses a texture wider than its allocation
/// limit and leaves the original white target untouched.
#[test]
fn a_raster_past_the_software_limit_is_an_error() {
    let (pixels, errors) = raster_past_the_software_limit(false);
    assert_eq!(errors, 1);
    assert_eq!(pixels.len(), 16_385 * 4);
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [255, 255, 255, 255])
    );
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    /// The round 6 cases (and the gradient) on both backends: the CPU's
    /// begun rasters draw as the GPU draws them for a renderer reset to
    /// the target at its scale.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn begun_rasters_draw_as_on_the_gpu() {
        for (name, case) in CASES {
            for scale in [1.0, 1.5, 2.0] {
                let cpu = case(&mut headless_tiny_skia(), scale, Frame::Begun);
                let gpu = case(&mut headless_wgpu(), scale, Frame::Settled);
                if name == "gradient" {
                    assert_same_mixes(&cpu, &gpu, scale);
                    continue;
                }
                let most = cpu
                    .iter()
                    .zip(&gpu)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                // The two backends' blurs differ already at 1× over a
                // target this small (not a matter of scale): the glass is
                // compared on each backend only. The rest are flat fills:
                // tiny-skia's raster is the reference, within the GPU's
                // rounding.
                assert!(
                    name.contains("glass")
                        || most <= luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
                    "{name} @{scale}: {most} ({})\ncpu {cpu:?}\ngpu {gpu:?}",
                    luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
                );
            }
        }
    }

    /// The stripes' pixels mix red and blue in each backend's own storage
    /// space: `iced_tiny_skia` in sRGB-encoded values, `iced_wgpu` in
    /// linear light under gamma correction. A pixel's bytes are therefore
    /// compared as the share of red and of blue they mix, not byte for
    /// byte (a 50/50 mix is 128 encoded but 188 in linear light).
    /// Tolerance: 2/255 of the share (`GPU_VS_REFERENCE`, GPU against an
    /// exact value):
    /// the CPU byte rounds the share by 0.5/255, the GPU byte by 0.5/255
    /// in encoded units, at most 1.2/255 once decoded.
    fn assert_same_mixes(cpu: &[u8], gpu: &[u8], scale: f32) {
        let linear = iced_graphics::color::GAMMA_CORRECTION;
        let decode = |v: u8| {
            let e = f64::from(v) / 255.0;
            if !linear {
                e
            } else if e <= 0.04045 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            }
        };
        for (i, (c, g)) in cpu.iter().zip(gpu).enumerate() {
            let (cpu_share, gpu_share) = (f64::from(*c) / 255.0, decode(*g));
            // The mixes within GPU_VS_REFERENCE's levels, as a share.
            assert!(
                (cpu_share - gpu_share).abs()
                    <= f64::from(luminate_testkit::tolerance::GPU_VS_REFERENCE.levels) / 255.0,
                "gradient @{scale} byte {i}: cpu {c} mixes {cpu_share:.4}, gpu {g} mixes \
                 {gpu_share:.4} ({})\ncpu {cpu:?}\ngpu {gpu:?}",
                luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
            );
        }
    }

    /// Round 7 on the GPU: a fresh renderer's composites, glass and
    /// contexts draw at its target's scale (they drew at 1× whatever the
    /// target); round 8: given the target by `begin_frame`.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_fresh_renderer_draws_every_raster_at_the_target_scale_on_the_gpu() {
        a_fresh_frame_draws_at_the_target_scale(headless_wgpu);
    }

    /// Round 8 on the GPU: no target, no raster, an explicit error.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_raster_with_no_target_is_an_error_on_the_gpu() {
        an_unbounded_raster_is_an_error(headless_wgpu);
    }

    /// Round 7: the GPU composite is cut to the target as the CPU's is: a
    /// composite 40 000 px across over an 8×8 target draws the CPU's
    /// pixels through a primitive no larger than the target.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_composite_past_the_target_is_cut_to_it_on_the_gpu() {
        for reset in [true, false] {
            let cpu = huge_composite(&mut headless_tiny_skia(), reset);
            let _ = iced_texture_cache::testing::take_widest_primitive();
            let gpu = huge_composite(&mut headless_wgpu(), reset);
            let widest = iced_texture_cache::testing::take_widest_primitive();
            assert_eq!(gpu, cpu, "reset {reset}");
            assert!(
                widest > 0.0 && widest <= 8.0,
                "reset {reset}: a primitive {widest} px wide"
            );
        }
    }
}
