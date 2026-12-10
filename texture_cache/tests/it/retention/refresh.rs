//! Regression tests for layer refresh on view rebuilds and draw-time theme
//! or base-style switches, across both uncached `layer(content)` and explicit
//! `.cache(handle)` layers, `live_at_rest(true)` members, and group surfaces.

#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::theme::Base as _;
use iced::time::Instant;
use iced::widget::{column, container, space, text};
use iced::{Color, Event, Rectangle, Size, Theme, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{discovery_counts, headless_tiny_skia, reset_discovery_counts};
use iced_texture_cache::{Renderer, TextureCache, layer};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(160.0, 80.0);
const RED: Color = Color::from_rgb(0.9, 0.1, 0.1);
const BLUE: Color = Color::from_rgb(0.1, 0.2, 0.9);

/// A window driven as iced's runtime drives one: `build` runs only on view
/// rebuilds (`Widget::diff`), whereas `draw_frame` runs `RedrawRequested` +
/// `draw` on the kept `UserInterface` (idle redraws and draw-time theme
/// switches).
struct Window {
    renderer: Renderer,
    ui: Option<UserInterface<'static, (), Theme, Renderer>>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer, root: El<'static>) -> Self {
        let mut window = Self {
            renderer,
            ui: None,
            now: Instant::now(),
        };
        window.build(root);
        window
    }

    fn build(&mut self, root: El<'static>) {
        let cache = self
            .ui
            .take()
            .map_or_else(user_interface::Cache::default, UserInterface::into_cache);
        self.ui = Some(UserInterface::build(root, SIZE, cache, &mut self.renderer));
    }

    fn draw_frame(&mut self, theme: &Theme) -> Vec<u8> {
        let base = theme.base();
        self.draw_frame_with_style(
            theme,
            &renderer::Style {
                text_color: base.text_color,
            },
            base.background_color,
        )
    }

    fn draw_frame_with_style(
        &mut self,
        theme: &Theme,
        style: &renderer::Style,
        clear: Color,
    ) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let ui = self.ui.as_mut().expect("built");
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(&mut self.renderer, theme, style, mouse::Cursor::Unavailable);
        self.renderer
            .screenshot(Size::new(SIZE.width as u32, SIZE.height as u32), 1.0, clear)
    }
}

fn fresh_shot(renderer: fn() -> Renderer, root: El<'static>, theme: &Theme) -> Vec<u8> {
    let mut window = Window::new(renderer(), root);
    window.draw_frame(theme)
}

fn fresh_shot_with_style(
    renderer: fn() -> Renderer,
    root: El<'static>,
    theme: &Theme,
    style: &renderer::Style,
    clear: Color,
) -> Vec<u8> {
    let mut window = Window::new(renderer(), root);
    window.draw_frame_with_style(theme, style, clear)
}

fn solid(color: Color) -> El<'static> {
    container(space())
        .width(80.0)
        .height(40.0)
        .style(move |_| container::Style::default().background(color))
        .into()
}

fn assert_pixels_equal(got: &[u8], want: &[u8], context: &str) {
    let differing = got
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differing, 0, "{context}: {differing} pixels differ");
}

fn assert_uncached_text_follows_theme_switch_on_rebuild(renderer: fn() -> Renderer) {
    let view = || -> El<'static> { layer(text("Hello").size(20)).into() };
    let mut window = Window::new(renderer(), view());
    let light = window.draw_frame(&Theme::Light);

    window.build(view());
    let dark = window.draw_frame(&Theme::Dark);
    let fresh_dark = fresh_shot(renderer, view(), &Theme::Dark);

    assert_ne!(light, dark, "theme switch must change rendered pixels");
    assert_pixels_equal(
        &dark,
        &fresh_dark,
        "uncached layer(text) after Light -> Dark rebuild",
    );
}

fn assert_uncached_container_follows_draw_time_theme_switch(renderer: fn() -> Renderer) {
    let view = || -> El<'static> {
        layer(
            container(text("Hello").size(18))
                .padding(8)
                .style(container::rounded_box),
        )
        .into()
    };
    let mut window = Window::new(renderer(), view());
    let light = window.draw_frame(&Theme::Light);

    // Draw-time theme switch WITHOUT rebuilding the UserInterface.
    let dark = window.draw_frame(&Theme::Dark);
    let fresh_dark = fresh_shot(renderer, view(), &Theme::Dark);

    assert_ne!(
        light, dark,
        "draw-time theme switch must change rendered pixels"
    );
    assert_pixels_equal(
        &dark,
        &fresh_dark,
        "uncached layer(container(text)) after draw-time Light -> Dark switch",
    );
}

fn assert_uncached_layer_refreshes_same_bounds_text_change(renderer: fn() -> Renderer) {
    let view = |label: &'static str| -> El<'static> {
        layer(container(text(label).size(18)).width(120.0).height(40.0)).into()
    };
    let mut window = Window::new(renderer(), view("AAAA"));
    let first = window.draw_frame(&Theme::Light);

    window.build(view("BBBB"));
    let second = window.draw_frame(&Theme::Light);
    let fresh_second = fresh_shot(renderer, view("BBBB"), &Theme::Light);

    assert_ne!(
        first, second,
        "changing text with identical bounds must repaint"
    );
    assert_pixels_equal(&second, &fresh_second, "uncached layer(text) AAAA -> BBBB");
}

fn assert_uncached_layer_refreshes_same_bounds_color_change(renderer: fn() -> Renderer) {
    let view = |color: Color| -> El<'static> { layer(solid(color)).opacity(0.9).into() };
    let mut window = Window::new(renderer(), view(RED));
    let first = window.draw_frame(&Theme::Light);

    window.build(view(BLUE));
    let second = window.draw_frame(&Theme::Light);
    let fresh_second = fresh_shot(renderer, view(BLUE), &Theme::Light);

    assert_ne!(
        first, second,
        "changing container colour with identical bounds must repaint"
    );
    assert_pixels_equal(
        &second,
        &fresh_second,
        "uncached layer(container RED -> BLUE).opacity(0.9)",
    );
}

fn assert_explicit_cache_refreshes_on_theme_switch_and_reuses_after(renderer: fn() -> Renderer) {
    let handle = TextureCache::new();
    let view = |cache: TextureCache| -> El<'static> {
        layer(
            container(text("Title").size(18))
                .padding(8)
                .style(container::rounded_box),
        )
        .cache(cache)
        .into()
    };
    let mut window = Window::new(renderer(), view(handle.clone()));
    let light = window.draw_frame(&Theme::Light);
    assert_eq!(handle.record_count(), 1, "initial Light draw records once");

    // Draw-time theme switch automatically refreshes the explicit cache.
    let dark = window.draw_frame(&Theme::Dark);
    let fresh_dark = fresh_shot(renderer, view(TextureCache::new()), &Theme::Dark);
    assert_eq!(
        handle.record_count(),
        2,
        "Light -> Dark draw-time switch must re-record explicit cache once"
    );
    assert_ne!(
        light, dark,
        "explicit cache must render dark pixels after theme switch"
    );
    assert_pixels_equal(
        &dark,
        &fresh_dark,
        "explicit .cache(handle) on Light -> Dark",
    );

    // Idle redraw under the same theme reuses the cached texture.
    let dark_idle = window.draw_frame(&Theme::Dark);
    assert_eq!(
        handle.record_count(),
        2,
        "idle redraw under the same theme must not re-record explicit cache"
    );
    assert_pixels_equal(&dark_idle, &fresh_dark, "explicit cache idle redraw");

    // Same-theme view rebuild with explicit `.cache(handle)` preserves cache reuse.
    window.build(view(handle.clone()));
    let dark_rebuilt = window.draw_frame(&Theme::Dark);
    assert_eq!(
        handle.record_count(),
        2,
        "same-theme rebuild must reuse explicit cache until invalidated"
    );
    assert_pixels_equal(
        &dark_rebuilt,
        &fresh_dark,
        "explicit cache same-theme rebuild",
    );
}

fn assert_live_at_rest_member_refreshes_on_text_and_theme_change(renderer: fn() -> Renderer) {
    let outer = TextureCache::new();
    let view = |outer_cache: TextureCache, label: &'static str| -> El<'static> {
        layer(column![
            layer(container(text(label).size(18)).width(120.0).height(40.0)).live_at_rest(true),
        ])
        .cache(outer_cache)
        .into()
    };
    let mut window = Window::new(renderer(), view(outer.clone(), "AAAA"));
    let first = window.draw_frame(&Theme::Light);

    // Text change on an uncached `live_at_rest(true)` member inside an
    // explicitly cached parent must refresh the member's DisplayList.
    window.build(view(outer.clone(), "BBBB"));
    let second = window.draw_frame(&Theme::Light);
    let fresh_second = fresh_shot(renderer, view(TextureCache::new(), "BBBB"), &Theme::Light);
    assert_ne!(
        first, second,
        "live_at_rest member text change must repaint"
    );
    assert_pixels_equal(&second, &fresh_second, "live_at_rest member AAAA -> BBBB");

    // Draw-time theme switch without rebuild must refresh the member too.
    let dark = window.draw_frame(&Theme::Dark);
    let fresh_dark = fresh_shot(renderer, view(TextureCache::new(), "BBBB"), &Theme::Dark);
    assert_ne!(
        second, dark,
        "live_at_rest member theme switch must repaint"
    );
    assert_pixels_equal(&dark, &fresh_dark, "live_at_rest member Light -> Dark");
}

fn assert_explicit_cache_contract_preserved_on_same_theme_rebuild(renderer: fn() -> Renderer) {
    let handle = TextureCache::new();
    let view = |cache: TextureCache, color: Color| -> El<'static> {
        layer(solid(color)).cache(cache).into()
    };
    let mut window = Window::new(renderer(), view(handle.clone(), RED));
    let red_shot = window.draw_frame(&Theme::Light);
    assert_eq!(handle.record_count(), 1);

    // Same-theme, same-size, same-shape rebuild reuses cached pixels until invalidated.
    window.build(view(handle.clone(), BLUE));
    let reused_shot = window.draw_frame(&Theme::Light);
    assert_eq!(
        handle.record_count(),
        1,
        "explicit .cache(handle) must reuse texture across same-theme rebuilds"
    );
    assert_pixels_equal(
        &reused_shot,
        &red_shot,
        "explicit cache retains old pixels before invalidate",
    );

    // Explicit invalidation re-records with the new colour.
    handle.invalidate();
    let blue_shot = window.draw_frame(&Theme::Light);
    let fresh_blue = fresh_shot(renderer, view(TextureCache::new(), BLUE), &Theme::Light);
    assert_eq!(handle.record_count(), 2, "invalidate() triggers re-record");
    assert_ne!(red_shot, blue_shot, "invalidated explicit cache repaints");
    assert_pixels_equal(&blue_shot, &fresh_blue, "explicit cache after invalidate()");
}

fn assert_uncached_layer_reuses_texture_on_idle_redraws(renderer: fn() -> Renderer) {
    let view = || -> El<'static> { layer(text("Idle").size(18)).into() };
    let mut window = Window::new(renderer(), view());
    reset_discovery_counts();
    let first = window.draw_frame(&Theme::Light);
    assert!(
        discovery_counts().texture_records >= 1,
        "first draw records the uncached layer"
    );

    reset_discovery_counts();
    for _ in 0..4 {
        let again = window.draw_frame(&Theme::Light);
        assert_pixels_equal(&again, &first, "idle redraws stay identical");
    }
    let idle = discovery_counts();
    assert_eq!(
        idle.texture_records, 0,
        "idle redraws without diff() or theme change must record 0 times"
    );
    assert_eq!(
        idle.text_draws, 0,
        "idle redraws without diff() or theme change must draw 0 text items"
    );
}

fn assert_group_surface_and_style_refresh_on_draw_time_changes(renderer: fn() -> Renderer) {
    let outer = TextureCache::new();
    let inner = TextureCache::new();
    let view = |outer_cache: TextureCache, inner_cache: TextureCache| -> El<'static> {
        layer(column![
            container(text("Outer").size(16))
                .padding(4)
                .style(container::rounded_box),
            layer(text("Inner").size(16)).cache(inner_cache),
        ])
        .cache(outer_cache)
        .opacity(0.9)
        .into()
    };
    let mut window = Window::new(renderer(), view(outer.clone(), inner.clone()));
    let light = window.draw_frame(&Theme::Light);
    assert_eq!((outer.record_count(), inner.record_count()), (1, 1));

    // Draw-time theme switch refreshes both the group surface's outer plane
    // and its explicitly cached member layer.
    let dark = window.draw_frame(&Theme::Dark);
    let fresh_dark = fresh_shot(
        renderer,
        view(TextureCache::new(), TextureCache::new()),
        &Theme::Dark,
    );
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (2, 2),
        "draw-time theme switch must refresh both outer group and member layer"
    );
    assert_ne!(
        light, dark,
        "group surface pixels must change on Light -> Dark"
    );
    assert_pixels_equal(
        &dark,
        &fresh_dark,
        "group surface + member on Light -> Dark",
    );

    // Changing only `renderer::Style { text_color }` under the same theme also refreshes.
    let tinted_style = renderer::Style { text_color: RED };
    let clear = Theme::Dark.base().background_color;
    let tinted = window.draw_frame_with_style(&Theme::Dark, &tinted_style, clear);
    let fresh_tinted = fresh_shot_with_style(
        renderer,
        view(TextureCache::new(), TextureCache::new()),
        &Theme::Dark,
        &tinted_style,
        clear,
    );
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (3, 3),
        "changing renderer::Style::text_color must refresh both layers"
    );
    assert_ne!(
        dark, tinted,
        "text_color style change must update rendered pixels"
    );
    assert_pixels_equal(
        &tinted,
        &fresh_tinted,
        "group surface + member on Style::text_color change",
    );
}

#[test]
fn uncached_layer_text_follows_theme_switch_on_rebuild() {
    assert_uncached_text_follows_theme_switch_on_rebuild(headless_tiny_skia);
}

#[test]
fn uncached_layer_container_follows_draw_time_theme_switch() {
    assert_uncached_container_follows_draw_time_theme_switch(headless_tiny_skia);
}

#[test]
fn uncached_layer_refreshes_same_bounds_text_change() {
    assert_uncached_layer_refreshes_same_bounds_text_change(headless_tiny_skia);
}

#[test]
fn uncached_layer_refreshes_same_bounds_color_change() {
    assert_uncached_layer_refreshes_same_bounds_color_change(headless_tiny_skia);
}

#[test]
fn explicit_cache_refreshes_on_theme_switch_and_reuses_after() {
    assert_explicit_cache_refreshes_on_theme_switch_and_reuses_after(headless_tiny_skia);
}

#[test]
fn live_at_rest_member_refreshes_on_text_and_theme_change() {
    assert_live_at_rest_member_refreshes_on_text_and_theme_change(headless_tiny_skia);
}

#[test]
fn explicit_cache_contract_preserved_on_same_theme_rebuild() {
    assert_explicit_cache_contract_preserved_on_same_theme_rebuild(headless_tiny_skia);
}

#[test]
fn uncached_layer_reuses_texture_on_idle_redraws() {
    assert_uncached_layer_reuses_texture_on_idle_redraws(headless_tiny_skia);
}

#[test]
fn group_surface_and_style_refresh_on_draw_time_changes() {
    assert_group_surface_and_style_refresh_on_draw_time_changes(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn uncached_layer_text_follows_theme_switch_on_rebuild() {
        assert_uncached_text_follows_theme_switch_on_rebuild(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn uncached_layer_container_follows_draw_time_theme_switch() {
        assert_uncached_container_follows_draw_time_theme_switch(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn uncached_layer_refreshes_same_bounds_text_change() {
        assert_uncached_layer_refreshes_same_bounds_text_change(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn uncached_layer_refreshes_same_bounds_color_change() {
        assert_uncached_layer_refreshes_same_bounds_color_change(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn explicit_cache_refreshes_on_theme_switch_and_reuses_after() {
        assert_explicit_cache_refreshes_on_theme_switch_and_reuses_after(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn live_at_rest_member_refreshes_on_text_and_theme_change() {
        assert_live_at_rest_member_refreshes_on_text_and_theme_change(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn explicit_cache_contract_preserved_on_same_theme_rebuild() {
        assert_explicit_cache_contract_preserved_on_same_theme_rebuild(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn uncached_layer_reuses_texture_on_idle_redraws() {
        assert_uncached_layer_reuses_texture_on_idle_redraws(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn group_surface_and_style_refresh_on_draw_time_changes() {
        assert_group_surface_and_style_refresh_on_draw_time_changes(headless_wgpu);
    }
}
