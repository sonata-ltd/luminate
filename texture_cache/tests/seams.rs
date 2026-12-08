//! Tiles of one layer meet without a seam: a fine pattern across tile
//! boundaries, at a fractional offset, turned, under Catmull-Rom, drawn in
//! tiles and drawn from one texture are the same picture.
//!
//! Tiles are forced (every texture larger than one tile counts as too
//! large) on the test's thread only (see `testing`), so the tests run in
//! parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;
mod space;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::canvas;
use iced::widget::container;
use iced::{Color, Degrees, Event, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{force_tiles, headless_tiny_skia, texture_count};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, layer};
use space::Space;

/// Video memory a GPU renderer of a test here is expected to use, in MiB,
/// where it is more than the file's default (`headless_wgpu`); measured
/// per test on an RTX 3050 laptop GPU, with a quarter's headroom.
const GPU_MIB: &[(&str, u64)] = &[("gpu::tiles_meet_without_a_seam", 224)];

const WINDOW: Size = Size::new(120.0, 90.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

fn shot(renderer: &mut Renderer, root: El<'_>) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, WINDOW, user_interface::Cache::default(), renderer);
    let mut now = Instant::now();
    // Two frames: the first records, the second shows what is at rest.
    for _ in 0..2 {
        now += Duration::from_millis(16);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
    }
    let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
    crate::digest::note(renderer.screenshot(physical, 1.0, Color::WHITE))
}

/// A one-pixel checkerboard of black and white with a red cross every 7
/// pixels: the finest pattern there is, which any seam, gap or overlap
/// between tiles shows.
#[derive(Debug, Clone, Copy)]
struct Checks;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Checks {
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::WHITE);
        // Only around the tile corner the window shows.
        for y in 950..1100 {
            for x in 950..1100 {
                let colour = if x % 7 == 0 || y % 7 == 0 {
                    Color::from_rgb(1.0, 0.0, 0.0)
                } else if (x + y) % 2 == 0 {
                    Color::BLACK
                } else {
                    continue;
                };
                frame.fill_rectangle(Point::new(x as f32, y as f32), Size::new(1.0, 1.0), colour);
            }
        }
        vec![frame.into_geometry()]
    }
}

/// Ten-pixel squares of red and blue over the whole canvas.
#[derive(Debug, Clone, Copy)]
struct Grid;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Grid {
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::from_rgb(0.0, 0.0, 1.0));
        for y in (0..bounds.height as usize).step_by(10) {
            for x in (0..bounds.width as usize).step_by(10) {
                if (x / 10 + y / 10) % 2 == 0 {
                    let at = Point::new(x as f32, y as f32);
                    frame.fill_rectangle(at, Size::new(10.0, 10.0), Color::from_rgb(1.0, 0.0, 0.0));
                }
            }
        }
        vec![frame.into_geometry()]
    }
}

/// The checkerboard canvas, its tile corner (at 1022, 1022 in its layout
/// space) in the window, moved by a fraction of a pixel and `turn`ed.
fn scene(turn: f32, opacity: f32, member: bool) -> El<'static> {
    use iced::widget::scrollable::{Direction, Scrollbar};
    let hidden = || Scrollbar::new().width(0).scroller_width(0);
    let placed = layer(canvas(Checks).width(2000.0).height(2000.0))
        .filter_quality(FilterQuality::CatmullRom)
        .transform(
            TransformList::new()
                .translate(-962.37, -967.61)
                .rotate(Degrees(turn)),
        )
        .transform_origin(TransformOrigin::TOP_LEFT)
        .opacity(opacity);
    // In a scrollable, so that the canvas keeps its size whatever the
    // window's.
    let placed = iced::widget::scrollable(placed).direction(Direction::Both {
        vertical: hidden(),
        horizontal: hidden(),
    });
    if member {
        layer(
            container(placed)
                .width(WINDOW.width)
                .height(WINDOW.height)
                .clip(true),
        )
        .opacity(0.6)
        .into()
    } else {
        placed.into()
    }
}

/// How far a tiled picture may be from the same in one texture: exact on
/// tiny-skia (CPU arithmetic: every tile, and the layer in one texture, read
/// the same texels with the same weights, see `Composite::owned`); on wgpu,
/// where each tile is its own `f32` draw, 2 levels, or 8 through a warp
/// (a filtered resample per tile). A seam, gap or overlap differs by far
/// more: without the gutter, 157; without the partition, 68.
fn tolerance(renderer: &Renderer, warped: bool) -> u8 {
    match (Space::of(renderer), warped) {
        (Space::Encoded, _) => 0,
        (Space::Linear, false) => 2,
        (Space::Linear, true) => 8,
    }
}

/// Tiles meet without a seam, within [`tolerance`].
fn assert_tiles_meet_without_a_seam(renderer: fn() -> Renderer) {
    for (turn, opacity, member) in [
        (0.0, 1.0, false),
        (9.0, 1.0, false),
        (9.0, 0.7, false),
        (-4.0, 1.0, true),
        (-4.0, 0.7, true),
    ] {
        force_tiles(false);
        let mut one = renderer();
        let allowed = tolerance(&one, false);
        let reference = shot(&mut one, scene(turn, opacity, member));
        force_tiles(true);
        let mut tiled = renderer();
        let tiles = shot(&mut tiled, scene(turn, opacity, member));
        force_tiles(false);
        let worst = tiles
            .iter()
            .zip(&reference)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= allowed,
            "turned {turn}°, opacity {opacity}, member {member}: differs by {worst}"
        );
        // It is tiled: more than one texture holds the canvas.
        assert!(
            texture_count(&tiled) > texture_count(&one),
            "turned {turn}°: not tiled ({} vs {})",
            texture_count(&tiled),
            texture_count(&one)
        );
    }
}

/// A genie and a morph shape the layer as a whole: the same tiled as not,
/// within [`tolerance`] of a warp.
fn assert_a_tiled_layer_warps_and_morphs_as_one(renderer: fn() -> Renderer) {
    let warped = |kind: u8, resolution: f32| -> El<'static> {
        // Shrunk twenty times over: the four tiles meet in the window.
        let content = layer(canvas(Grid).width(2000.0).height(2000.0))
            .filter_quality(FilterQuality::CatmullRom)
            .test_resolution(resolution);
        let content = match kind {
            0 => content.genie(0.05, iced_texture_cache::GenieShape::default()),
            _ => content.morph(
                0.02,
                iced_texture_cache::Morph {
                    target: Rectangle::new(Point::new(10.0, 10.0), Size::new(60.0, 60.0)),
                    radius: 0.0,
                    target_radius: 12.0,
                },
            ),
        };
        // Its middle, where the tiles meet, in the window.
        iced::widget::scrollable(content)
            .direction(iced::widget::scrollable::Direction::Both {
                vertical: iced::widget::scrollable::Scrollbar::new()
                    .width(0)
                    .scroller_width(0),
                horizontal: iced::widget::scrollable::Scrollbar::new()
                    .width(0)
                    .scroller_width(0),
            })
            .into()
    };
    for kind in [0, 1] {
        // The genie is drawn at full resolution; the morph, which shrinks
        // the layer twenty times over, at the coarser level of detail it
        // needs (level 1 here, the coarsest the layer has): its reference is
        // the layer in one texture recorded at half resolution.
        force_tiles(false);
        let mut one = renderer();
        let allowed = tolerance(&one, true);
        let reference = shot(&mut one, warped(kind, if kind == 1 { 0.5 } else { 1.0 }));
        force_tiles(true);
        let tiles = shot(&mut renderer(), warped(kind, 1.0));
        force_tiles(false);
        let worst = tiles
            .iter()
            .zip(&reference)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= allowed,
            "{}: differs by {worst}",
            ["genie", "morph"][kind as usize]
        );
    }
}

/// A tiled layer with a member over its content, drawn as one group at
/// half opacity, flat or as a plane of a 3D rendering context: the member
/// is over the content, not blended with it twice — the same tiled as not,
/// within [`tolerance`].
fn assert_a_tiled_group_is_one_layer(renderer: fn() -> Renderer) {
    use iced::widget::scrollable;
    use iced_texture_cache::transform::scene::TransformStyle;
    let space = Space::of(&renderer());
    let group = |context: bool| -> El<'static> {
        let square = layer(
            container(iced::widget::space())
                .width(1000.0)
                .height(1000.0)
                .style(|_| container::Style::default().background(Color::from_rgb(0.0, 0.8, 0.0))),
        )
        .translate(Vector::new(1000.0, 1000.0));
        let group = layer(stack![canvas(Checks).width(2000.0).height(2000.0), square])
            .filter_quality(FilterQuality::CatmullRom)
            .transform(
                TransformList::new()
                    .translate(-962.37, -967.61)
                    .rotate(Degrees(3.0)),
            )
            .transform_origin(TransformOrigin::TOP_LEFT)
            .opacity(0.5);
        let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
        let shown: El<'static> = scrollable(group)
            .direction(scrollable::Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            })
            .into();
        if context {
            layer(container(shown).width(WINDOW.width).height(WINDOW.height))
                .perspective(600.0)
                .transform_style(TransformStyle::Preserve3d)
                .into()
        } else {
            shown
        }
    };
    for context in [false, true] {
        force_tiles(false);
        let mut one = renderer();
        let allowed = tolerance(&one, false);
        let reference = shot(&mut one, group(context));
        force_tiles(true);
        let tiles = shot(&mut renderer(), group(context));
        force_tiles(false);
        let worst = tiles
            .iter()
            .zip(&reference)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(worst <= allowed, "context {context}: differs by {worst}");
        // The member, opaque green in the group, the group at half opacity
        // over the white page, once: exactly that mix in the backend's own
        // blending space, rounded either way when stored — never a
        // darker green (blended twice).
        let want: [f64; 3] = std::array::from_fn(|c| space.over([0, 204, 0][c], 0.5, 255));
        assert!(
            tiles
                .chunks(4)
                .any(|p| (0..3).all(|c| space::holds(p[c], want[c]))),
            "context {context}: no member (want {want:?})"
        );
    }
}

#[test]
fn a_tiled_group_is_one_layer() {
    assert_a_tiled_group_is_one_layer(headless_tiny_skia);
}

#[test]
fn a_tiled_layer_warps_and_morphs_as_one() {
    assert_a_tiled_layer_warps_and_morphs_as_one(headless_tiny_skia);
}

#[test]
fn tiles_meet_without_a_seam() {
    assert_tiles_meet_without_a_seam(headless_tiny_skia);
}

mod gpu {
    use super::*;
    use iced::Pixels;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 288, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_tiled_group_is_one_layer() {
        assert_a_tiled_group_is_one_layer(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_tiled_layer_warps_and_morphs_as_one() {
        assert_a_tiled_layer_warps_and_morphs_as_one(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn tiles_meet_without_a_seam() {
        assert_tiles_meet_without_a_seam(headless_wgpu);
    }
}
