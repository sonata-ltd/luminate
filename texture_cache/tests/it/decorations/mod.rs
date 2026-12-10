//! Analytic decorative stroke (`DecorationLine`, `DecorationPaint`,
//! `DecorationLayer`, `DecorationRenderer`) integration and real-GPU test suite
//! across `tiny-skia` and real `wgpu` (both default gamma-correct linear
//! blending and `iced_wgpu/web-colors`).
//!
//! Modules:
//! - [`accuracy`]: all 5 styles × 3 caps × 3 orientations × 2 scales, sub-pixel
//!   hairline energy conservation, `clip_ends` edge-flush vs periodic clipping,
//!   `ext_dash` (>16 dash segments), far-coordinate precision (`33_554_436.0`
//!   at `scale = 1.5`), steep `Wavy` (`Aω² > 1`), and degenerate inputs.
//! - [`scene`]: `DecorationLayer` inside `Layer` (`live_at_rest` / `DisplayList`
//!   replay, cached, `force_tiles`), `Tier::Paint` selective invalidation on
//!   animation and `Drop`, `Isolation::Isolate` + `mix_blend_mode` +
//!   `Backdrop::root()`, `Layer` visual effects (`transform`, `border_radius`,
//!   `clip_path`, `mask`, `filter`, `box_shadow`, `opacity`, `Preserve3d`,
//!   `Backdrop::of`), and direct `DecorationRenderer::draw_decoration` inside a
//!   custom widget with nested clips and `DecorationCache` reuse.
//! - [`gpu`]: real-GPU `#[ignore]` suite (`decorations::gpu::*`), wired into CI
//!   for both default linear `wgpu` and `iced_wgpu/web-colors`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{container, space};
use iced::{Color, Event, Padding, Rectangle, Size, Vector, mouse, window};
use iced_animate::__internal::decoration::{coverage, prepare_device_stroke};
use iced_animate::__internal::dither;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{force_tiles, force_tiles_setting};
use iced_texture_cache::{
    DecorationCache, DecorationPaint, DecorationRenderer, FrameTarget, Renderer, TextureRenderer,
};
use luminate_testkit::space::Space;

mod accuracy;
#[cfg(feature = "wgpu")]
mod gpu;
mod scene;

pub(super) type El<'a> = iced_texture_cache::Element<'a, ()>;

pub(super) const FRAME: Duration = Duration::from_millis(16);

/// Minimal headless window harness driving iced's `UserInterface` lifecycle on
/// any `iced_texture_cache::Renderer` (`tiny-skia` or `wgpu`).
pub(super) struct Window {
    pub(super) renderer: Renderer,
    cache: Option<user_interface::Cache>,
    pub(super) now: Instant,
    size: Size,
    bg: Color,
    messages: Vec<()>,
}

impl Window {
    pub(super) fn new(renderer: Renderer, size: Size, bg: Color) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            size,
            bg,
            messages: Vec::new(),
        }
    }

    pub(super) fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        let next = self.now + FRAME;
        self.frame_at_scale(next, root, 1.0)
    }

    pub(super) fn frame_at<'a>(&mut self, at: Instant, root: impl Into<El<'a>>) -> Vec<u8> {
        self.frame_at_scale(at, root, 1.0)
    }

    pub(super) fn frame_at_scale<'a>(
        &mut self,
        at: Instant,
        root: impl Into<El<'a>>,
        scale: f32,
    ) -> Vec<u8> {
        self.now = at;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let events = [Event::Window(window::Event::RedrawRequested(self.now))];
        let _ = ui.update(
            &events,
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut self.messages,
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(
            (self.size.width * scale).round() as u32,
            (self.size.height * scale).round() as u32,
        );
        self.renderer.screenshot(physical, scale, self.bg)
    }
}

/// RAII guard restoring `testing::force_tiles` on drop.
pub(super) struct RestoreForceTiles(bool);

impl RestoreForceTiles {
    pub(super) fn set(on: bool) -> Self {
        let prev = force_tiles_setting();
        force_tiles(on);
        Self(prev)
    }
}

impl Drop for RestoreForceTiles {
    fn drop(&mut self) {
        force_tiles(self.0);
    }
}

/// Solid coloured box of fixed logical size.
pub(super) fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

/// Places `content` at logical `(x, y)` via container top-left padding.
pub(super) fn at<'a>(content: impl Into<El<'a>>, x: f32, y: f32) -> El<'a> {
    container(content)
        .padding(Padding {
            top: y,
            right: 0.0,
            bottom: 0.0,
            left: x,
        })
        .into()
}

/// Renders `paint` directly through [`DecorationRenderer::draw_decoration`] at
/// `scale` with optional logical `translation` over opaque `bg`.
pub(super) fn render_paint(
    renderer: &mut Renderer,
    paint: &DecorationPaint,
    cache: &DecorationCache,
    size: Size<u32>,
    scale: f32,
    translation: Vector,
    bg: Color,
) -> Vec<u8> {
    let target = FrameTarget::new(size, scale).expect("valid FrameTarget");
    renderer.begin_frame(target).expect("begin_frame");
    if translation == Vector::ZERO {
        renderer.draw_decoration(paint, cache);
    } else {
        renderer.with_translation(translation, |r| {
            r.draw_decoration(paint, cache);
        });
    }
    renderer.screenshot_frame(target, bg).expect("screenshot")
}

/// Computes the exact analytic reference RGBA8 frame for `paint` composited
/// over opaque `bg` in `space`, at `scale` with optional logical `translation`.
pub(super) fn reference_rgba(
    paint: &DecorationPaint,
    size: Size<u32>,
    scale: f32,
    translation: Vector,
    bg: Color,
    space: Space,
) -> Vec<u8> {
    let scale64 = f64::from(scale);
    let offset = [
        f64::from(translation.x) * scale64,
        f64::from(translation.y) * scale64,
    ];
    let color = paint.line().color();
    let opacity = paint.opacity();
    let bg_u8 = [
        (f64::from(bg.r) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(bg.g) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(bg.b) * 255.0).round().clamp(0.0, 255.0) as u8,
        255_u8,
    ];
    let src_u8 = [
        (f64::from(color.r) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(color.g) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(color.b) * 255.0).round().clamp(0.0, 255.0) as u8,
    ];
    let mut out = Vec::with_capacity((size.width * size.height * 4) as usize);

    for py in 0..size.height {
        for px in 0..size.width {
            let ref_px = [f64::from(px), f64::from(py)];
            let cov = prepare_device_stroke(
                paint.line(),
                paint.start(),
                paint.end(),
                scale64,
                offset,
                ref_px,
            )
            .map_or(0.0, |stroke| coverage(&stroke, [0.5, 0.5]));
            let mut src_a = (color.a * opacity * cov).clamp(0.0, 1.0);
            if src_a >= dither::OPAQUE {
                src_a = 1.0;
            }
            if src_a <= 0.0 {
                out.extend_from_slice(&bg_u8);
            } else {
                let alpha = f64::from(src_a);
                let red = space
                    .over(src_u8[0], alpha, bg_u8[0])
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let green = space
                    .over(src_u8[1], alpha, bg_u8[1])
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let blue = space
                    .over(src_u8[2], alpha, bg_u8[2])
                    .round()
                    .clamp(0.0, 255.0) as u8;
                out.extend_from_slice(&[red, green, blue, 255]);
            }
        }
    }
    out
}

/// Fills a uniform opaque `bg` buffer of `size`.
pub(super) fn solid_bg_rgba(size: Size<u32>, bg: Color) -> Vec<u8> {
    let px = [
        (f64::from(bg.r) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(bg.g) * 255.0).round().clamp(0.0, 255.0) as u8,
        (f64::from(bg.b) * 255.0).round().clamp(0.0, 255.0) as u8,
        255_u8,
    ];
    px.into_iter()
        .cycle()
        .take((size.width * size.height * 4) as usize)
        .collect()
}
