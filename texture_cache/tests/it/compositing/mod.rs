//! CSS compositing (`mix-blend-mode`, `isolation`, `clip-path`, `mask`)
//! integration and real-GPU test suite across `tiny-skia` and real `wgpu`
//! (both default linear blending and `iced_wgpu/web-colors`).
//!
//! Modules:
//! - [`blend`]: all 16 W3C CSS Compositing 1 §9–11 `BlendMode`s, `Isolation`,
//!   animated `Anim<BlendMode>`, and blend interactions (tiling, genie,
//!   shadows, filters, `backdrop_filter`, `Preserve3d`).
//! - [`clip_path`]: all 5 `ClipPath` shapes (including elliptical corners,
//!   negative inset overflow, 5-point star `NonZero`/`EvenOdd`, cubic Bézier
//!   paths with holes), degenerate empty shapes, animated `ClipPath`, chunked
//!   tiling, genie, named `Backdrop::of`, `Transform::hits_clipped`, 2D/morph/3D
//!   hit-testing, and native-overlay suppression.
//! - [`mask`]: `Handle::Rgba`, encoded PNG `Handle::Bytes`, Linear/Radial/
//!   Conic/Repeating `Gradient` + animated `GradientMix`, `MaskMode`
//!   (`Alpha`/`Luminance`/`MatchSource`, Rec. 709 coefficients, zero dark
//!   fringe), `MaskSize`, `MaskRepeat` (including coupled-axis `Round`),
//!   `MaskPosition`, `MaskClip` (`BorderBox` vs `NoClip`), `MaskComposite`
//!   (all 4 ops + bottom-to-top folding + `MaskSource::None`), chunked tiling,
//!   genie, named `Backdrop::of`, and pointer pass-through guarantee.
//! - [`interactions`]: `backdrop_filter` + `clip_path`/`mask` source-over
//!   compositing and full cross-feature interaction matrix (`backdrop_filter` +
//!   `border_radius` + `clip_path` + `mask` + `box_shadow` + `text_shadow` +
//!   `filter` + `mix_blend_mode` + `genie` + `Preserve3d`).
//! - [`gpu`]: real-GPU `#[ignore]` suite (`compositing::gpu::*`), wired into
//!   CI for both default linear `wgpu` and `iced_wgpu/web-colors`.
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
use iced::{Color, Event, Padding, Point, Rectangle, Size, mouse, window};
use iced_animate::compositing::blend::composite_srgb_premul_f64;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{
    force_surface_tiles, force_surface_tiles_setting, force_tiles, force_tiles_setting,
    simulate_max_texture_size, simulated_max_texture_size,
};
use iced_texture_cache::{BlendMode, FrameTarget, Renderer, TextureRenderer as _};
use luminate_testkit::space::Space;

mod blend;
mod clip_path;
#[cfg(feature = "wgpu")]
mod gpu;
mod interactions;
mod mask;

pub(super) type El<'a> = iced_texture_cache::Element<'a, ()>;

pub(super) const FRAME: Duration = Duration::from_millis(16);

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
        self.frame_at(next, root)
    }

    pub(super) fn frame_scaled<'a>(&mut self, scale: f32, root: impl Into<El<'a>>) -> Vec<u8> {
        let next = self.now + FRAME;
        self.frame_at_scaled(next, scale, root)
    }

    pub(super) fn frame_at<'a>(&mut self, at: Instant, root: impl Into<El<'a>>) -> Vec<u8> {
        self.frame_at_scaled(at, 1.0, root)
    }

    pub(super) fn frame_at_scaled<'a>(
        &mut self,
        at: Instant,
        scale: f32,
        root: impl Into<El<'a>>,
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
        let physical = Size::new(
            (self.size.width * scale).round() as u32,
            (self.size.height * scale).round() as u32,
        );
        let target = FrameTarget::new(physical, scale).expect("valid frame target");
        self.renderer
            .begin_frame(target)
            .expect("begin scaled frame");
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
        self.renderer
            .screenshot_frame(target, self.bg)
            .expect("capture scaled frame")
    }
}

pub(super) struct InteractiveWindow<M> {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    size: Size,
    bg: Color,
    messages: Vec<M>,
}

impl<M: Clone> InteractiveWindow<M> {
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

    pub(super) fn run<'a>(
        &mut self,
        root: impl Into<iced_texture_cache::Element<'a, M>>,
        cursor: mouse::Cursor,
        events: &[Event],
    ) -> (Vec<u8>, Vec<M>) {
        self.now += FRAME;
        self.messages.clear();
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, M, iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let mut all = Vec::with_capacity(events.len() + 1);
        all.extend_from_slice(events);
        all.push(Event::Window(window::Event::RedrawRequested(self.now)));
        let _ = ui.update(
            &all,
            cursor,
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
            cursor,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(
            self.size.width.round() as u32,
            self.size.height.round() as u32,
        );
        let shot = self.renderer.screenshot(physical, 1.0, self.bg);
        let out = std::mem::take(&mut self.messages);
        (shot, out)
    }

    pub(super) fn frame<'a>(
        &mut self,
        root: impl Into<iced_texture_cache::Element<'a, M>>,
    ) -> Vec<u8> {
        self.run(root, mouse::Cursor::Unavailable, &[]).0
    }
}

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

pub(super) struct RestoreForceSurfaceTiles(Option<u32>);

impl RestoreForceSurfaceTiles {
    pub(super) fn set(side: Option<u32>) -> Self {
        let prev = force_surface_tiles_setting();
        force_surface_tiles(side);
        Self(prev)
    }
}

impl Drop for RestoreForceSurfaceTiles {
    fn drop(&mut self) {
        force_surface_tiles(self.0);
    }
}

pub(super) struct RestoreMaxTextureSize(Option<u32>);

impl RestoreMaxTextureSize {
    pub(super) fn set(limit: Option<u32>) -> Self {
        let prev = simulated_max_texture_size();
        simulate_max_texture_size(limit);
        Self(prev)
    }
}

impl Drop for RestoreMaxTextureSize {
    fn drop(&mut self) {
        simulate_max_texture_size(self.0);
    }
}

pub(super) fn click_events(point: Point) -> [Event; 3] {
    [
        Event::Mouse(mouse::Event::CursorMoved { position: point }),
        Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
        Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
    ]
}

pub(super) fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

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

/// Converts a straight sRGB [`Color`] with extra group `opacity` to
/// premultiplied sRGB `[f64; 4]`.
pub(super) fn premul_srgb(c: Color, opacity: f32) -> [f64; 4] {
    let a = f64::from(c.a) * f64::from(opacity);
    [
        f64::from(c.r) * a,
        f64::from(c.g) * a,
        f64::from(c.b) * a,
        a,
    ]
}

/// Quantises the expected RGBA8 pixel for compositing `fg` (at `opacity`) over
/// opaque `bg` under `mode`. Non-normal blend modes always blend in encoded
/// sRGB per CSS Compositing 1 §9–11; `BlendMode::Normal` uses the renderer's
/// native `source-over` blending space (`space`).
pub(super) fn expected_rgba8_in(
    mode: BlendMode,
    bg: Color,
    fg: Color,
    opacity: f32,
    space: Space,
) -> [u8; 4] {
    if mode.is_normal() && space == Space::Linear {
        let a = f64::from(fg.a) * f64::from(opacity);
        let ch = |fg_c: f32, bg_c: f32| {
            let s = space.of_encoded(f64::from(fg_c));
            let d = space.of_encoded(f64::from(bg_c));
            (space.to_encoded((s * a + d * (1.0 - a)).clamp(0.0, 1.0)) * 255.0).round() as u8
        };
        return [ch(fg.r, bg.r), ch(fg.g, bg.g), ch(fg.b, bg.b), 255];
    }
    expected_rgba8(mode, bg, fg, opacity)
}

/// Quantises a premultiplied sRGB `[f64; 4]` result to `[u8; 4]` RGBA8.
pub(super) fn expected_rgba8(mode: BlendMode, bg: Color, fg: Color, opacity: f32) -> [u8; 4] {
    let out = composite_srgb_premul_f64(mode, premul_srgb(bg, 1.0), premul_srgb(fg, opacity));
    let q = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    [q(out[0]), q(out[1]), q(out[2]), q(out[3])]
}

pub(super) fn assert_pixel_near(got: [u8; 4], want: [u8; 4], max_diff: u8, label: &str) {
    let diff = (0..4).map(|i| got[i].abs_diff(want[i])).max().unwrap_or(0);
    assert!(
        diff <= max_diff,
        "{label}: got {got:?}, expected {want:?} (max channel diff {diff} > {max_diff})"
    );
}

/// Encodes a small RGBA8 pixel grid as a valid uncompressed (stored-deflate)
/// PNG byte stream with zero external dependencies, for testing
/// `image::Handle::from_bytes` decoding.
#[cfg(feature = "image")]
pub(super) fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn adler32(bytes: &[u8]) -> u32 {
        let mut s1 = 1_u32;
        let mut s2 = 0_u32;
        for &b in bytes {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    fn push_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(&kind);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);

    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    push_chunk(&mut png, *b"IHDR", &ihdr);

    // Filtered scanlines: filter byte 0 (None) + row bytes.
    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for row in rgba.chunks_exact(row_bytes) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    // Zlib stream with a single uncompressed stored deflate block.
    let len = u16::try_from(raw.len()).expect("PNG payload fits in one stored deflate block");
    let mut zlib = Vec::with_capacity(raw.len() + 11);
    zlib.extend_from_slice(&[0x78, 0x01]); // CMF/FLG (deflate, no compression)
    zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    push_chunk(&mut png, *b"IDAT", &zlib);

    push_chunk(&mut png, *b"IEND", &[]);
    png
}
