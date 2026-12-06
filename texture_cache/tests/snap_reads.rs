//! An explicit [`FilterQuality::Snap`] reads one texel per device pixel
//! (D45, D54, D55): the texel whose square holds the point the pixel's
//! centre maps to, never a blend of neighbours, on every path a texture is
//! read through (an ordinary layer, its tiles, a group's surface, a 3D
//! context's plane), and on both backends. The geometry is still snapped
//! where it can be (D55.1). An automatic tier that is `Snap` (a software
//! adapter's) keeps its bilinear look (D54).
//!
//! Every scene is a layer of red and blue halves over black: a pixel with
//! both red and blue in it is a blend of the two texels across the seam,
//! which nearest reconstruction never makes (an edge over black only scales
//! one colour down).
#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::space;
use iced::widget::{container, row};
use iced::{Color, Degrees, Event, Padding, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{force_tiles, headless_tiny_skia};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::{FilterQuality, Layer, Renderer, layer, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const SIZE: Size = Size::new(160.0, 120.0);

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

/// Red on the left, blue on the right, `width` by `height`.
fn halves(width: f32, height: f32) -> El<'static> {
    row![
        solid(RED, width / 2.0, height),
        solid(BLUE, width / 2.0, height)
    ]
    .into()
}

/// `content` at (40, 30) over black.
fn scene(content: impl Into<El<'static>>) -> El<'static> {
    stack![
        solid(Color::BLACK, SIZE.width, SIZE.height),
        container(content.into()).padding(Padding::default().left(40.0).top(30.0)),
    ]
    .into()
}

struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, SIZE, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(SIZE.width as u32, SIZE.height as u32);
        self.renderer.screenshot(physical, 1.0, Color::WHITE)
    }
}

/// A scene drawn three times (settled), the last shot.
fn settled(renderer: fn() -> Renderer, view: &dyn Fn() -> El<'static>) -> Vec<u8> {
    let mut window = Window::new(renderer());
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(view());
    }
    shot
}

/// Pixels holding both red and blue: blends across the seam.
fn blends(shot: &[u8]) -> usize {
    shot.chunks(4)
        .filter(|px| px[0] >= 24 && px[2] >= 24 && px[1] <= 24)
        .count()
}

/// Pixels showing red or blue at all: the scene drew something.
fn shown(shot: &[u8]) -> usize {
    shot.chunks(4)
        .filter(|px| px[0] >= 128 || px[2] >= 128)
        .count()
}

/// The ways a layer is placed off the device grid, and a fractional
/// translation (snapped, D55.1).
fn placements() -> Vec<(&'static str, TransformList)> {
    vec![
        ("turned", TransformList::new().rotate(Degrees(30.0))),
        ("scaled", TransformList::new().scale(1.37, 1.37)),
        (
            "under perspective",
            // Turned in the screen too: about its centre alone the seam would
            // stay on a pixel edge, which no kernel blends.
            TransformList::new()
                .perspective(100.0)
                .rotate_y(Degrees(30.0))
                .rotate(Degrees(10.0)),
        ),
        ("translated", TransformList::new().translate(0.4, 0.3)),
    ]
}

fn halves_layer(quality: Option<FilterQuality>, transform: TransformList) -> Layer<'static, ()> {
    let layer = layer(halves(40.0, 40.0)).transform(transform);
    match quality {
        Some(quality) => layer.filter_quality(quality),
        None => layer,
    }
}

/// Explicit `Snap`: no blend, however the layer is placed; `Bilinear`
/// blends where it lies off the grid (so the scene measures something).
fn assert_an_explicit_snap_layer_reads_one_texel(renderer: fn() -> Renderer) {
    force_tiles(false);
    let mut failures = Vec::new();
    for (what, transform) in placements() {
        let snap = settled(renderer, &|| {
            scene(halves_layer(Some(FilterQuality::Snap), transform.clone()))
        });
        let bilinear = settled(renderer, &|| {
            scene(halves_layer(
                Some(FilterQuality::Bilinear),
                transform.clone(),
            ))
        });
        if shown(&snap) < 800 {
            failures.push(format!("{what}: Snap drew {} pixels", shown(&snap)));
        }
        if blends(&snap) != 0 {
            failures.push(format!("{what}: Snap blends {} pixels", blends(&snap)));
        }
        if what != "translated" && blends(&bilinear) == 0 {
            failures.push(format!("{what}: Bilinear blends nothing"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_explicit_snap_layer_reads_one_texel() {
    assert_an_explicit_snap_layer_reads_one_texel(headless_tiny_skia);
}

/// The same with the layer in tiles: no blend, and the tiles draw what the
/// layer in one texture draws, byte for byte (a seam would differ).
fn assert_explicit_snap_tiles_read_as_one_texture(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for (what, transform) in placements() {
        let view = || {
            scene(
                layer(halves(1100.0, 40.0))
                    .filter_quality(FilterQuality::Snap)
                    .transform(transform.clone().scale(0.1, 1.0)),
            )
        };
        force_tiles(false);
        let whole = settled(renderer, &view);
        force_tiles(true);
        let tiled = settled(renderer, &view);
        force_tiles(false);
        let differing = whole.iter().zip(&tiled).filter(|(a, b)| a != b).count();
        if differing != 0 {
            failures.push(format!("{what}: tiles vs one texture: {differing} values"));
        }
        if blends(&tiled) != 0 {
            failures.push(format!("{what}: tiles blend {} pixels", blends(&tiled)));
        }
        if shown(&tiled) < 400 {
            failures.push(format!("{what}: tiles drew {} pixels", shown(&tiled)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn explicit_snap_tiles_read_as_one_texture() {
    assert_explicit_snap_tiles_read_as_one_texture(headless_tiny_skia);
}

/// A group (half opaque, a member layer inside) composites its surface
/// with one texel per pixel too.
fn assert_an_explicit_snap_group_reads_one_texel(renderer: fn() -> Renderer) {
    force_tiles(false);
    let mut failures = Vec::new();
    for (what, transform) in placements() {
        let shot = settled(renderer, &|| {
            scene(
                layer(row![
                    solid(RED, 20.0, 40.0),
                    layer(solid(BLUE, 20.0, 40.0)).filter_quality(FilterQuality::Snap),
                ])
                .opacity(0.75)
                .filter_quality(FilterQuality::Snap)
                .transform(transform.clone()),
            )
        });
        if blends(&shot) != 0 {
            failures.push(format!("{what}: the group blends {} pixels", blends(&shot)));
        }
        if shown(&shot) < 800 {
            failures.push(format!("{what}: the group drew {} pixels", shown(&shot)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_explicit_snap_group_reads_one_texel() {
    assert_an_explicit_snap_group_reads_one_texel(headless_tiny_skia);
}

/// A plane of a 3D rendering context (`preserve-3d`) at a fractional
/// place, which is never snapped: one texel per pixel (D55.3).
fn assert_an_explicit_snap_context_plane_reads_one_texel(renderer: fn() -> Renderer) {
    force_tiles(false);
    let mut failures = Vec::new();
    for (what, transform) in [
        ("translated", TransformList::new().translate(2.25, 0.4)),
        ("turned", TransformList::new().rotate(Degrees(30.0))),
    ] {
        let shot = settled(renderer, &|| {
            scene(
                layer(stack![
                    solid(Color::BLACK, 60.0, 50.0),
                    layer(halves(40.0, 40.0))
                        .filter_quality(FilterQuality::Snap)
                        .transform(transform.clone().translate_z(1.0)),
                ])
                .transform_style(TransformStyle::Preserve3d),
            )
        });
        if blends(&shot) != 0 {
            failures.push(format!("{what}: the plane blends {} pixels", blends(&shot)));
        }
        if shown(&shot) < 800 {
            failures.push(format!("{what}: the plane drew {} pixels", shown(&shot)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_explicit_snap_context_plane_reads_one_texel() {
    assert_an_explicit_snap_context_plane_reads_one_texel(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Each red or blue pixel of a shot: which one it is (0 none, 1 red, 2
    /// blue), the texel nearest reconstruction picked there.
    fn picks(shot: &[u8]) -> Vec<u8> {
        shot.chunks(4)
            .map(|px| match (px[0] >= 128, px[2] >= 128) {
                (true, false) => 1,
                (false, true) => 2,
                _ => 0,
            })
            .collect()
    }

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_explicit_snap_layer_reads_one_texel() {
        assert_an_explicit_snap_layer_reads_one_texel(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn explicit_snap_tiles_read_as_one_texture() {
        assert_explicit_snap_tiles_read_as_one_texture(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_explicit_snap_group_reads_one_texel() {
        assert_an_explicit_snap_group_reads_one_texel(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_explicit_snap_context_plane_reads_one_texel() {
        assert_an_explicit_snap_context_plane_reads_one_texel(headless_wgpu);
    }

    /// Both backends pick the same texel for every pixel off the grid:
    /// one texel convention, one tie rule (D45). Only where both drew a
    /// colour at full strength: the edges' coverage ramps differ within
    /// the backends' parity.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn both_backends_pick_the_same_texels() {
        force_tiles(false);
        let mut failures = Vec::new();
        for (what, transform) in placements() {
            let view = || scene(halves_layer(Some(FilterQuality::Snap), transform.clone()));
            let cpu = picks(&settled(headless_tiny_skia, &view));
            let gpu = picks(&settled(headless_wgpu, &view));
            let apart = cpu
                .iter()
                .zip(&gpu)
                .filter(|(a, b)| **a != 0 && **b != 0 && a != b)
                .count();
            if apart != 0 {
                failures.push(format!("{what}: {apart} pixels picked another texel"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// The automatic tier: a layer off the grid reads as one with the
    /// adapter's tier set explicitly, byte for byte, but where that tier is
    /// `Snap` (a software adapter's): then it reads as an explicit
    /// `Bilinear` one (D54: the automatic `Snap` keeps its bilinear look).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_automatic_tier_keeps_its_bilinear_look() {
        force_tiles(false);
        iced_texture_cache::set_filter_quality(None);
        let tier = iced_texture_cache::TextureRenderer::filter_quality(&headless_wgpu());
        let reads = match tier {
            FilterQuality::Snap => FilterQuality::Bilinear,
            tier => tier,
        };
        eprintln!("automatic tier {tier:?}, read as {reads:?}");
        let mut failures = Vec::new();
        for (what, transform) in placements() {
            if what == "translated" || what == "scaled" {
                // Snapped by an automatic `Snap` (D55.1), not by `Bilinear`.
                continue;
            }
            let automatic = settled(headless_wgpu, &|| {
                scene(halves_layer(None, transform.clone()))
            });
            let explicit = settled(headless_wgpu, &|| {
                scene(halves_layer(Some(reads), transform.clone()))
            });
            if automatic != explicit {
                failures.push(format!(
                    "{what}: the automatic tier does not read as {reads:?}"
                ));
            }
            if blends(&automatic) == 0 {
                failures.push(format!("{what}: the automatic tier blends nothing"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
