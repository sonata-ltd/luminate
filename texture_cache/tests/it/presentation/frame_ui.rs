//! Frames of a whole interface — nested cached layers, text, gradients —
//! against the target they are shown on: a fresh renderer's first capture
//! at the requested scale, and a window's frames across scale changes,
//! resizes and several windows.
//!
//! A window here is what `iced_winit` does with a renderer: lay out, reset
//! and draw, then present with the viewport (`Headless::screenshot` ends
//! the frame exactly as the present does, and refuses what the present
//! does not present). The `tiny_skia` tests need no GPU; the wgpu ones are
//! `#[ignore]`d.
#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{column, text};
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::DeviceGrid;
use iced_texture_cache::iced_animate::gradient::Gradient;
use iced_texture_cache::{
    FrameTarget, Layer, Renderer, TextureCache, TextureRenderer, gradient, testing,
};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Two caches, one inside the other, holding text and a gradient, next to
/// text and a gradient drawn directly: everything a frame rasterises at its
/// scale.
fn scene(outer: &TextureCache, inner: &TextureCache) -> El<'static> {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    column![
        Layer::with_cache(
            outer.clone(),
            column![
                text("Ag 1.5").size(13.3),
                Layer::with_cache(
                    inner.clone(),
                    gradient(Gradient::linear(Degrees(30.0)).stop(red).stop(blue))
                        .border_radius(3.5)
                        .width(30.5)
                        .height(9.25),
                ),
            ],
        ),
        text("scale").size(11.0),
        gradient(
            Gradient::linear(Degrees(80.0))
                .stop(blue)
                .stop(Color::WHITE)
        )
        .width(40.25)
        .height(7.5),
    ]
    .into()
}

/// An interface and the renderer it is drawn with.
struct Window {
    renderer: Renderer,
    outer: TextureCache,
    inner: TextureCache,
    cache: Option<user_interface::Cache>,
    size: Size,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn physical(size: Size, scale: f32) -> Size<u32> {
    Size::new(
        (size.width * scale).round() as u32,
        (size.height * scale).round() as u32,
    )
}

impl Window {
    fn new(renderer: Renderer, size: Size) -> Self {
        Self {
            renderer,
            outer: TextureCache::new(),
            inner: TextureCache::new(),
            cache: Some(user_interface::Cache::default()),
            size,
        }
    }

    /// Lays out, updates and draws one frame; `begun` begins it for its
    /// target first.
    fn draw(&mut self, begun: Option<FrameTarget>) {
        if let Some(target) = begun {
            self.renderer.begin_frame(target).expect("not recording");
        }
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> = UserInterface::build(
            scene(&self.outer, &self.inner),
            self.size,
            self.cache.take().unwrap_or_default(),
            &mut self.renderer,
        );
        let now = Instant::now() + Duration::from_millis(16);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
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
    }

    /// What a window does: draws, then presents at `scale`. Empty when the
    /// present refuses the frame.
    fn present(&mut self, scale: f32) -> Vec<u8> {
        self.draw(None);
        self.renderer
            .screenshot(physical(self.size, scale), scale, Color::WHITE)
    }

    /// Presents at `scale` until a frame is shown, as `iced_winit` redraws
    /// after an outdated surface; returns it and how many were refused.
    fn present_until_shown(&mut self, scale: f32) -> (Vec<u8>, u32) {
        for refused in 0..3 {
            let shot = self.present(scale);
            if !shot.is_empty() {
                return (shot, refused);
            }
        }
        panic!("no frame shown at {scale}");
    }

    /// A frame begun for its target and captured.
    fn capture(&mut self, scale: f32) -> Vec<u8> {
        let target = FrameTarget::new(physical(self.size, scale), scale).expect("valid");
        self.draw(Some(target));
        self.renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("drawn for this target")
    }
}

fn assert_same_pixels(a: &[u8], b: &[u8], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sizes differ");
    assert!(!a.is_empty(), "{what}: empty");
    let mut differing = 0usize;
    let mut first = None;
    for (i, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        if pa != pb {
            differing += 1;
            if first.is_none() {
                first = Some((i, pa, pb));
            }
        }
    }
    assert_eq!(
        differing, 0,
        "{what}: {differing} pixels differ (first={first:?})"
    );
}

const SIZE: Size = Size::new(64.0, 56.0);

/// The first capture of a fresh renderer, begun for its target with no
/// warm-up frame, equals the same renderer's next capture.
fn assert_first_capture(make: impl Fn() -> Renderer, scale: f32) {
    let mut window = Window::new(make(), SIZE);
    let first = window.capture(scale);
    let second = window.capture(scale);
    assert_same_pixels(&first, &second, &format!("first capture at {scale}"));
    // And another renderer's, warmed up at that scale the window's way.
    let mut warmed = Window::new(make(), SIZE);
    let _ = warmed.present_until_shown(scale);
    let (shown, _) = warmed.present_until_shown(scale);
    assert_same_pixels(&first, &shown, &format!("warmed at {scale}"));
}

/// A window across monitors, resized as it goes: a frame drawn before a
/// scale change is refused once, and the redraw equals a fresh renderer's
/// first capture at that scale and size.
fn assert_window_transitions(make: impl Fn() -> Renderer) {
    let mut window = Window::new(make(), SIZE);
    let (_, refused) = window.present_until_shown(1.0);
    assert_eq!(refused, 0, "a fresh renderer starts at 1");
    let mut scale = 1.0;
    for (next, size) in [
        (2.0, SIZE),
        (1.0, SIZE),
        (1.5, Size::new(70.0, 60.0)),
        (1.5, Size::new(64.0, 56.0)),
        (1.25, Size::new(64.0, 60.0)),
        (2.0, SIZE),
    ] {
        window.size = size;
        let (shown, refused) = window.present_until_shown(next);
        assert_eq!(
            refused,
            u32::from(next != scale),
            "{scale} -> {next}: one refusal per scale change"
        );
        // The redraw is presented again unchanged at the same scale.
        let (again, refused) = window.present_until_shown(next);
        assert_eq!(refused, 0, "{next}: the next present succeeds");
        assert_same_pixels(&shown, &again, &format!("{next}: presented again"));
        let mut reference = Window::new(make(), size);
        let expected = reference.capture(next);
        assert_same_pixels(&shown, &expected, &format!("{scale} -> {next} at {size:?}"));
        scale = next;
    }
}

/// Two windows at different scales, drawn and presented in turn: neither
/// ever refuses a frame after its first, and each equals its own reference.
fn assert_windows_at_different_scales(make: impl Fn() -> Renderer) {
    let mut low = Window::new(make(), SIZE);
    let mut high = Window::new(make(), SIZE);
    let _ = low.present_until_shown(1.0);
    let _ = high.present_until_shown(2.0);
    let expected_low = Window::new(make(), SIZE).capture(1.0);
    let expected_high = Window::new(make(), SIZE).capture(2.0);
    for round in 0..3 {
        let (shown_low, refused_low) = low.present_until_shown(1.0);
        let (shown_high, refused_high) = high.present_until_shown(2.0);
        assert_eq!((refused_low, refused_high), (0, 0), "round {round}");
        assert_same_pixels(&shown_low, &expected_low, &format!("low, round {round}"));
        assert_same_pixels(&shown_high, &expected_high, &format!("high, round {round}"));
    }
}

/// A fresh window and a later rescale each reject the frame laid out before
/// iced reveals the target scale, adopt that renderer-owned grid, and show
/// the immediate redraw at exactly that target. No process-wide or
/// thread-local scale override participates.
fn assert_first_visible_frames_use_the_adopted_grid(make: impl Fn() -> Renderer) {
    let mut window = Window::new(make(), SIZE);

    for scale in [1.5, 1.25] {
        let stale = window.present(scale);
        assert!(stale.is_empty(), "the old-grid frame at {scale}x was shown");
        assert_eq!(
            window.renderer.device_scale(),
            Some(scale),
            "the rejected present adopts this window's grid"
        );

        let shown = window.present(scale);
        assert!(
            !shown.is_empty(),
            "the immediate redraw at {scale}x was refused"
        );
        let expected = Window::new(make(), SIZE).capture(scale);
        assert_same_pixels(
            &shown,
            &expected,
            &format!("the first visible frame at {scale}x"),
        );
    }
}

mod tiny_skia {
    use super::*;

    #[test]
    fn first_visible_frames_use_the_renderer_grid_adopted_at_initial_and_changed_scale() {
        assert_first_visible_frames_use_the_adopted_grid(testing::headless_tiny_skia);
    }

    #[test]
    fn a_fresh_renderers_first_capture_is_at_its_scale() {
        for scale in [1.0, 2.0, 1.5, 1.25] {
            assert_first_capture(testing::headless_tiny_skia, scale);
        }
    }

    #[test]
    fn a_window_across_monitors_refuses_one_frame_per_change() {
        assert_window_transitions(testing::headless_tiny_skia);
    }

    #[test]
    fn windows_at_different_scales_keep_their_own() {
        assert_windows_at_different_scales(testing::headless_tiny_skia);
    }
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn first_visible_frames_use_the_renderer_grid_adopted_at_initial_and_changed_scale() {
        assert_first_visible_frames_use_the_adopted_grid(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_fresh_renderers_first_capture_is_at_its_scale() {
        for scale in [1.0, 2.0, 1.5, 1.25] {
            assert_first_capture(headless_wgpu, scale);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_window_across_monitors_refuses_one_frame_per_change() {
        assert_window_transitions(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn windows_at_different_scales_keep_their_own() {
        assert_windows_at_different_scales(headless_wgpu);
    }
}
