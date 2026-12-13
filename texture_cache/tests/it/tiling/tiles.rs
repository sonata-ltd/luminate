//! Content too large for one texture, recorded in tiles of what is visible
//! through its own widget drawing: a text editor and a canvas, each far
//! longer than any texture either backend allows, as a root layer and as a
//! member, turned and inside a 3D rendering context. Each is compared with
//! the same widget at a size one texture holds: what is visible is the same.
//!
//! Every assertion runs on the software backend; the `gpu` module runs them
//! on wgpu (`cargo test -p iced_texture_cache --test it -- --include-ignored tiling::tiles::`).
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::container;
use iced::widget::{canvas, text_editor};
use iced::{Color, Degrees, Event, Length, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{headless_tiny_skia, texture_count};
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{Renderer, layer};

const FRAME: Duration = Duration::from_millis(16);
const WINDOW: Size = Size::new(100.0, 80.0);
/// Longer than either backend's texture limit (8192 on wgpu, 16 384 here).
const HUGE: f32 = 17_000.0;

type El<'a> = iced_texture_cache::Element<'a, ()>;

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Harness {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, WINDOW, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        self.renderer.screenshot(physical, 1.0, Color::WHITE)
    }
}

/// The largest difference of any channel of any pixel between two shots.
fn worst(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

/// Red and blue stripes, 6 px, across the whole canvas.
#[derive(Debug, Clone, Copy)]
struct Stripes;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Stripes {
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
        let mut x = 0.0;
        let mut red = true;
        while x < bounds.width {
            let colour = if red {
                Color::from_rgb(1.0, 0.0, 0.0)
            } else {
                Color::from_rgb(0.0, 0.0, 1.0)
            };
            frame.fill_rectangle(Point::new(x, 0.0), Size::new(6.0, bounds.height), colour);
            x += 6.0;
            red = !red;
        }
        vec![frame.into_geometry()]
    }
}

fn stripes(width: f32) -> El<'static> {
    canvas(Stripes).width(width).height(40.0).into()
}

/// `content` in a scrollable along `direction`, so that it keeps its size
/// whatever the window's.
fn unbounded(content: El<'_>, horizontal: bool) -> El<'_> {
    use iced::widget::scrollable::{Direction, Scrollbar};
    let direction = if horizontal {
        Direction::Horizontal(Scrollbar::new().width(0).scroller_width(0))
    } else {
        Direction::Vertical(Scrollbar::new().width(0).scroller_width(0))
    };
    iced::widget::scrollable(content)
        .direction(direction)
        .into()
}

/// A read-only editor of many lines, `height` tall.
fn editor(content: &text_editor::Content<Renderer>, height: f32) -> El<'_> {
    text_editor(content)
        .height(Length::Fixed(height))
        .width(100.0)
        .size(16.0)
        .line_height(iced::widget::text::LineHeight::Absolute(iced::Pixels(20.0)))
        .wrapping(iced::widget::text::Wrapping::None)
        .into()
}

fn lines() -> text_editor::Content<Renderer> {
    let text: String = (0..1200).fold(String::new(), |text, i| text + &format!("line {i}\n"));
    text_editor::Content::with_text(&text)
}

/// How the content is placed: as a root layer, as a member of a turned
/// layer, or as a plane of a 3D rendering context.
#[derive(Debug, Clone, Copy)]
enum Placement {
    Root,
    Turned,
    Context,
    /// A member of a layer drawn at half opacity, as one group.
    Faded,
}

const PLACEMENTS: [Placement; 4] = [
    Placement::Root,
    Placement::Turned,
    Placement::Context,
    Placement::Faded,
];

fn place(content: El<'_>, placement: Placement, horizontal: bool) -> El<'_> {
    match placement {
        Placement::Root => unbounded(layer(content).into(), horizontal),
        Placement::Turned => {
            layer(container(unbounded(layer(content).into(), horizontal)).padding(10))
                .transform(TransformList::new().rotate(Degrees(12.0)))
                .transform_origin(TransformOrigin::TOP_LEFT)
                .into()
        }
        Placement::Context => layer(container(unbounded(
            layer(content)
                .transform(
                    TransformList::new()
                        .translate_z(10.0)
                        .rotate_y(Degrees(8.0)),
                )
                .transform_origin(TransformOrigin::TOP_LEFT)
                .into(),
            horizontal,
        )))
        .perspective(400.0)
        .perspective_origin(TransformOrigin::TOP_LEFT)
        .transform_style(TransformStyle::Preserve3d)
        .into(),
        Placement::Faded => layer(container(unbounded(layer(content).into(), horizontal)))
            .opacity(0.5)
            .into(),
    }
}

fn assert_a_huge_canvas_draws_as_a_small_one(renderer: fn() -> Renderer, placement: Placement) {
    let tiled = Harness::new(renderer()).frame(place(stripes(HUGE), placement, true));
    let reference = Harness::new(renderer()).frame(place(stripes(400.0), placement, true));
    let difference = worst(&tiled, &reference);
    assert!(difference == 0, "{placement:?}: differs by {difference}");
    // Red over white, at half opacity too: blended in linear light (wgpu,
    // which blends in linear light under gamma correction) half red is (255, 188, 188), in encoded values (tiny-skia)
    // (255, 128, 128); white is 255 everywhere.
    assert!(
        tiled.chunks(4).any(|p| p[0] > 200 && p[2] < 230),
        "{placement:?}: nothing drawn"
    );
}

fn assert_a_huge_editor_draws_as_a_small_one(renderer: fn() -> Renderer, placement: Placement) {
    let content = lines();
    let tiled = Harness::new(renderer()).frame(place(editor(&content, HUGE), placement, false));
    // A tile boundary restricts the destination, while an authored clip
    // selects the masked quad pipeline. Give both editors the same clips.
    let reference =
        Harness::new(renderer()).frame(place(editor(&content, 300.0), placement, false));
    let difference = worst(&tiled, &reference);
    assert!(difference == 0, "{placement:?}: differs by {difference}");
    // Text at half opacity over white is lighter in linear light (wgpu,
    // Black at half is 188) than in encoded values (128).
    assert!(
        tiled.chunks(4).any(|p| p[0] < 230),
        "{placement:?}: no text drawn"
    );
}

/// Far into a huge canvas, across the boundary between two tiles: each tile
/// is drawn by the canvas under its own translation and viewport, so the
/// stripes are where they belong in both.
fn assert_a_canvas_draws_each_tile_in_place(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    // The boundary between tiles 8 and 9 is at 9214 (tiles are 1024 texels
    // from the content's edge, 2 px outside the canvas).
    let from = 9170.0;
    let shot = harness.frame(unbounded(
        layer(stripes(HUGE))
            .translate(Vector::new(-from, 0.0))
            .into(),
        true,
    ));
    for x in 0..WINDOW.width as usize {
        let at = from + x as f32;
        // Away from the stripes' own edges.
        if at % 6.0 < 1.0 || at % 6.0 > 5.0 {
            continue;
        }
        let red = (at / 6.0).floor() as i64 % 2 == 0;
        let pixel = &shot[(20 * WINDOW.width as usize + x) * 4..][..4];
        let expected = if red { [255, 0, 0] } else { [0, 0, 255] };
        // A stripe's interior against its fill colour: GPU_VS_REFERENCE.
        assert!(
            luminate_testkit::tolerance::GPU_VS_REFERENCE.holds_px(&pixel[..3], &expected),
            "at {at}: {pixel:?}, expected {expected:?} ({})",
            luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
        );
    }
}

/// Far into a huge editor: line 520 onwards, 10 400 px down, drawn by the
/// tiles there exactly as an editor holding those lines draws them.
fn assert_an_editor_draws_each_tile_in_place(renderer: fn() -> Renderer) {
    let content = lines();
    let tail: String = (520..1200).fold(String::new(), |text, i| text + &format!("line {i}\n"));
    let tail = text_editor::Content::with_text(&tail);
    // Lines are 20.0 px apart (no wrapping): 520 of them, 10 400 px.
    let tiled = Harness::new(renderer()).frame(unbounded(
        layer(editor(&content, HUGE))
            .translate(Vector::new(0.0, -10_400.0))
            .into(),
        false,
    ));
    let reference =
        Harness::new(renderer()).frame(unbounded(layer(editor(&tail, 300.0)).into(), false));
    // Below the reference's own top border.
    let from = 4 * WINDOW.width as usize * 4;
    let difference = worst(&tiled[from..], &reference[from..]);
    assert!(difference == 0, "differs by {difference}");
    assert!(tiled[from..].chunks(4).any(|p| p[0] < 120), "no text drawn");
}

/// Scrolling through a canvas 200 000 px tall keeps a handful of tiles:
/// those that come into view are recorded, those that leave are dropped.
fn assert_tiles_stay_bounded_while_scrolling(renderer: Renderer) {
    let tall = || canvas(Stripes).width(100.0).height(200_000.0);
    let mut harness = Harness::new(renderer);
    let mut most = 0;
    for step in 0..40 {
        let y = step as f32 * 4_777.0;
        let _ = harness.frame(unbounded(
            layer(tall()).translate(Vector::new(0.0, -y)).into(),
            false,
        ));
        most = most.max(texture_count(&harness.renderer));
    }
    assert!(most <= 12, "{most} textures held");
}

/// Stock iced renders a rounded corner differently when a clip cuts the
/// opposite end of the quad. An extra scrollable in just one editor fixture
/// would change its corner pixels even at the top of the viewport.
#[test]
fn iced_tiny_skia_draws_a_clipped_quad_differently() {
    use iced::advanced::renderer::Quad;
    let border = iced::Theme::Light
        .extended_palette()
        .background
        .strong
        .color;
    let corner = |clip: Option<f32>| {
        let mut renderer = iced_tiny_skia::Renderer::new(iced::Font::DEFAULT, iced::Pixels(16.0));
        renderer.reset(Rectangle::with_size(Size::new(104.0, 304.0)));
        let quad = Quad {
            bounds: Rectangle::new(Point::new(2.0, 2.0), Size::new(100.0, 300.0)),
            border: iced::Border {
                radius: 2.0.into(),
                width: 1.0,
                color: border,
            },
            ..Quad::default()
        };
        match clip {
            Some(height) => renderer.with_layer(
                Rectangle::new(Point::ORIGIN, Size::new(104.0, height)),
                |renderer| renderer.fill_quad(quad, Color::WHITE),
            ),
            None => renderer.fill_quad(quad, Color::WHITE),
        }
        let shot = renderer.screenshot(Size::new(104, 304), 1.0, Color::WHITE);
        shot[(3 * 104 + 3) * 4]
    };
    // Measured: 247 within the clip, 251 cut by one 100 px below.
    assert_eq!(corner(None), 247);
    assert_eq!(corner(Some(200.0)), 251);
}

#[test]
fn a_huge_canvas_draws_as_a_small_one() {
    for placement in PLACEMENTS {
        assert_a_huge_canvas_draws_as_a_small_one(headless_tiny_skia, placement);
    }
}

#[test]
fn a_huge_editor_draws_as_a_small_one() {
    for placement in PLACEMENTS {
        assert_a_huge_editor_draws_as_a_small_one(headless_tiny_skia, placement);
    }
}

#[test]
fn a_canvas_draws_each_tile_in_place() {
    assert_a_canvas_draws_each_tile_in_place(headless_tiny_skia());
}

#[test]
fn an_editor_draws_each_tile_in_place() {
    assert_an_editor_draws_each_tile_in_place(headless_tiny_skia);
}

#[test]
fn tiles_stay_bounded_while_scrolling() {
    assert_tiles_stay_bounded_while_scrolling(headless_tiny_skia());
}

#[test]
fn idle_tiled_layer_does_not_advance_scene_epoch() {
    use iced::widget::{column, container, space};
    use iced_texture_cache::testing::{scene_epoch, surface_evidence_walks};
    use iced_texture_cache::{Layer, TextureCache, stack};

    luminate_testkit::isolated::run(|| {
        let mut harness = Harness::new(headless_tiny_skia());
        let tiled_cache = TextureCache::new();
        let group_cache = TextureCache::new();
        let member_cache = TextureCache::new();
        let view = || -> El<'static> {
            let tiled = Layer::with_cache(tiled_cache.clone(), stripes(HUGE));
            let grouped = layer(stack![
                container(space()).width(20.0).height(20.0),
                layer(container(space()).width(10.0).height(10.0)).cache(member_cache.clone()),
            ])
            .cache(group_cache.clone())
            .opacity(0.5);
            column![tiled, grouped].into()
        };

        // Settle the tiled layer and the sibling group surface.
        let _ = harness.frame(view());
        let _ = harness.frame(view());

        let epoch_before = scene_epoch();
        let walks_before = surface_evidence_walks();
        for _ in 0..3 {
            let _ = harness.frame(view());
        }
        assert_eq!(
            scene_epoch(),
            epoch_before,
            "idle frames of a tiled layer must not advance SCENE_EPOCH"
        );
        assert_eq!(
            surface_evidence_walks(),
            walks_before,
            "sibling group surfaces must fast-path unchanged_since_evidence on idle tiled frames"
        );

        // Actual invalidation must advance SCENE_EPOCH.
        tiled_cache.invalidate();
        let _ = harness.frame(view());
        assert!(
            scene_epoch() > epoch_before,
            "invalidating a tiled layer must advance SCENE_EPOCH"
        );
    });
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_huge_canvas_draws_as_a_small_one() {
        for placement in PLACEMENTS {
            assert_a_huge_canvas_draws_as_a_small_one(headless_wgpu, placement);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_huge_editor_draws_as_a_small_one() {
        for placement in PLACEMENTS {
            assert_a_huge_editor_draws_as_a_small_one(headless_wgpu, placement);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_canvas_draws_each_tile_in_place() {
        assert_a_canvas_draws_each_tile_in_place(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_editor_draws_each_tile_in_place() {
        assert_an_editor_draws_each_tile_in_place(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn tiles_stay_bounded_while_scrolling() {
        assert_tiles_stay_bounded_while_scrolling(headless_wgpu());
    }
}
