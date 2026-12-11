//! CSS `box-shadow`, `text-shadow`, and `Layer::ink_overflow` integration tests
//! across both `tiny-skia` and real `wgpu` (default linear blending and
//! `iced_wgpu/web-colors`).
//!
//! Contracts checked:
//! - Analytic rounded-rectangle box shadows against an independent undithered
//!   brute-force supersampled `f64` 2D Gaussian convolution (`reference`),
//!   within [`accuracy::shadow_vs_reference_tolerance`] (`<= 3` levels in
//!   `Space::Encoded`, `<= 4` levels in `Space::Linear`, accounting for
//!   [`luminate_testkit::tolerance::GPU_VS_REFERENCE`] plus triangular
//!   blue-noise dithering), and cross-backend parity within
//!   [`luminate_testkit::tolerance::CROSS_BACKEND`];
//! - `Layer::ink_overflow` on both `live_at_rest` and cached layers;
//! - Culled discovery keeping offscreen layers whose outer `box_shadow` or
//!   `text_shadow` reaches into the viewport and dropping them once out of view;
//! - Retained and incremental software damage clearing old shadow areas without
//!   ghosting while `own_cache` record count stays constant;
//! - Pointer hit-testing ignoring outer `box_shadow` and `text_shadow` while
//!   honouring the rounded border box;
//! - Single `Layer::text_shadow` matching `Filter::DropShadow` (`EXACT`), and
//!   multiple `Layer::text_shadow`s casting independently in CSS front-to-back
//!   order;
//! - Scene interactions: `border_radius` + `backdrop_filter`, 2D transform +
//!   `opacity` + `filter`, `Preserve3d`, `box_shadow` + `text_shadow` +
//!   `filter`, and `Strategy::Tiled`.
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
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::Renderer;

mod accuracy;
#[cfg(feature = "wgpu")]
mod gpu;
mod interactions;
mod reference;
#[cfg(feature = "tiny-skia")]
mod scene;
mod text_shadow;

pub(super) type El<'a> = iced_texture_cache::Element<'a, ()>;

const FRAME: Duration = Duration::from_millis(16);

/// Minimal headless window harness driving iced's `UserInterface` lifecycle on
/// any `iced_texture_cache::Renderer` (`tiny-skia` or `wgpu`).
pub(super) struct Window {
    pub(super) renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    size: Size,
    bg: Color,
    pub(super) messages: Vec<()>,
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
        self.frame_at_scale(root, 1.0, &[], mouse::Cursor::Unavailable)
    }

    pub(super) fn frame_at_scale<'a>(
        &mut self,
        root: impl Into<El<'a>>,
        scale: f32,
        events: &[Event],
        cursor: mouse::Cursor,
    ) -> Vec<u8> {
        self.draw_frame(root, events, cursor);
        let physical = Size::new(
            (self.size.width * scale).round() as u32,
            (self.size.height * scale).round() as u32,
        );
        self.renderer.screenshot(physical, scale, self.bg)
    }

    pub(super) fn draw_frame<'a>(
        &mut self,
        root: impl Into<El<'a>>,
        events: &[Event],
        cursor: mouse::Cursor,
    ) {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let mut all = Vec::with_capacity(events.len() + 1);
        all.push(Event::Window(window::Event::RedrawRequested(self.now)));
        all.extend_from_slice(events);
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
    }

    pub(super) fn click_at<'a>(&mut self, root: impl Into<El<'a>>, point: Point) {
        let cursor = mouse::Cursor::Available(point);
        let events = [
            Event::Mouse(mouse::Event::CursorMoved { position: point }),
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
        ];
        self.draw_frame(root, &events, cursor);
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
