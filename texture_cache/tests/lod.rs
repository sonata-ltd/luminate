//! Levels of detail and group surfaces of tiled layers: whatever a layer's
//! transformed visible region, it fits the tile budget — minified parts at
//! coarser levels — and stays one layer.
//!
//! Uses the test hooks (`force_tiles`, `surface_tile_records`, …), which act
//! on the test's thread only (see `testing`), so the tests run in parallel.
//! Every assertion runs on both backends.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

#[path = "space/mod.rs"]
mod blending;
mod digest;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::{Color, Degrees, Event, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    content_draws, force_tiles, headless_tiny_skia, pyramid, recorded_tile_levels, settle_hashes,
    surface_tile_records, synchronous_readbacks, texture_count,
};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{GenieShape, Renderer, layer};
use iced_texture_cache::{container, scrollable};

/// Video memory a GPU renderer of a test here is expected to use, in MiB,
/// where it is more than the file's default (`headless_wgpu`); measured
/// per test on an RTX 3050 laptop GPU, with a quarter's headroom.
const GPU_MIB: &[(&str, u64)] = &[
    ("gpu::a_far_group_under_perspective_is_one_group", 3200),
    ("gpu::a_genie_shows_all_of_a_layer_past_the_budget", 1024),
    ("gpu::levels_meet_without_a_seam", 832),
];

const WINDOW: Size = Size::new(120.0, 90.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// A window that draws frames of one tree, keeping its state between them.
struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        iced_texture_cache::testing::composition_runs(true);
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        let trace = std::env::var_os("LUMINATE_LOD_TRACE").is_some();
        iced_texture_cache::testing::log_composites(trace);
        self.now += Duration::from_millis(16);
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
        let shot = self.renderer.screenshot(physical, 1.0, Color::WHITE);
        if trace {
            use blending::resample::{Kernel, Texture, apply, invert};
            for c in iced_texture_cache::testing::take_composites() {
                let Some((edges, _, scale)) = c.owned else {
                    continue;
                };
                let inverse = invert(c.to_device);
                let local = |x, y| {
                    let (u, v, _) = apply(inverse, (x, y));
                    (u, v)
                };
                let (x, y) = local(48.5, 40.5);
                let corners = [
                    local(48., 40.),
                    local(49., 40.),
                    local(48., 41.),
                    local(49., 41.),
                ];
                let min = |axis: usize| {
                    corners
                        .iter()
                        .map(|p| if axis == 0 { p.0 } else { p.1 })
                        .fold(f64::INFINITY, f64::min)
                };
                let max = |axis: usize| {
                    corners
                        .iter()
                        .map(|p| if axis == 0 { p.0 } else { p.1 })
                        .fold(f64::NEG_INFINITY, f64::max)
                };
                if max(0) < f64::from(edges[0])
                    || min(0) > f64::from(edges[2])
                    || max(1) < f64::from(edges[1])
                    || min(1) > f64::from(edges[3])
                {
                    continue;
                }
                let Some((size, bytes)) =
                    iced_texture_cache::testing::texture_bytes(&self.renderer, c.texture)
                else {
                    continue;
                };
                let texture = Texture {
                    width: size.width as usize,
                    height: size.height as usize,
                    texels: bytes.as_chunks::<4>().0.to_vec(),
                };
                let tx = (x - f64::from(c.bounds.x)) * f64::from(scale);
                let ty = (y - f64::from(c.bounds.y)) * f64::from(scale);
                let owns = x >= f64::from(edges[0])
                    && x < f64::from(edges[2])
                    && y >= f64::from(edges[1])
                    && y < f64::from(edges[3]);
                eprintln!(
                    "LOD sample center=({x},{y}) scale={scale} owns={owns} edges={edges:?} bounds={:?} localtexel=({tx},{ty}) sample={:?}",
                    c.bounds,
                    texture.sample(
                        blending::Space::of(&self.renderer),
                        Kernel::Bilinear,
                        tx,
                        ty
                    )
                );
            }
        }
        crate::digest::note(shot)
    }
}

/// Two frames of `root` in a fresh window: the second is at rest.
fn shot(renderer: Renderer, root: impl Fn() -> El<'static>) -> Vec<u8> {
    let mut window = Window::new(renderer);
    let _ = window.frame(root());
    window.frame(root())
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

/// Where `reference` is one colour over a pixel and all eight around it,
/// `shot` must be that colour too: away from edges, which a coarser level
/// draws coarser, the two agree exactly — no hole, seam or misplaced part.
/// Returns how many pixels disagree.
fn disagreements_away_from_edges(shot: &[u8], reference: &[u8]) -> usize {
    fn at(image: &[u8], w: usize, x: usize, y: usize) -> &[u8] {
        &image[(y * w + x) * 4..][..4]
    }
    let (w, h) = (WINDOW.width as usize, WINDOW.height as usize);
    let mut count = 0;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let colour = at(reference, w, x, y);
            let uniform = (y - 1..=y + 1)
                .all(|yy| (x - 1..=x + 1).all(|xx| at(reference, w, xx, yy) == colour));
            if uniform && at(shot, w, x, y) != colour {
                if std::env::var_os("LUMINATE_LOD_TRACE").is_some() {
                    eprintln!(
                        "LOD ({x}, {y}): got {:?}, expected {:?}",
                        at(shot, w, x, y),
                        colour
                    );
                }
                count += 1;
            }
        }
    }
    count
}

/// Four solid quadrants: red, green, blue, yellow.
#[derive(Debug, Clone, Copy)]
struct Quadrants;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Quadrants {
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
        let half = Size::new(bounds.width / 2.0, bounds.height / 2.0);
        let colours = [
            (Point::ORIGIN, Color::from_rgb(1.0, 0.0, 0.0)),
            (Point::new(half.width, 0.0), Color::from_rgb(0.0, 0.8, 0.0)),
            (Point::new(0.0, half.height), Color::from_rgb(0.0, 0.0, 1.0)),
            (
                Point::new(half.width, half.height),
                Color::from_rgb(1.0, 0.9, 0.0),
            ),
        ];
        for (at, colour) in colours {
            frame.fill_rectangle(at, half, colour);
        }
        vec![frame.into_geometry()]
    }
}

/// Squares of red and blue, this many pixels a side.
#[derive(Debug, Clone, Copy)]
struct Grid(f32);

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
        let side = self.0;
        let (columns, rows) = (
            (bounds.width / side) as usize,
            (bounds.height / side) as usize,
        );
        for y in 0..rows {
            for x in 0..columns {
                if (x + y) % 2 == 0 {
                    let at = Point::new(x as f32 * side, y as f32 * side);
                    frame.fill_rectangle(at, Size::new(side, side), Color::from_rgb(1.0, 0.0, 0.0));
                }
            }
        }
        vec![frame.into_geometry()]
    }
}

/// `content` in a scrollable both ways, so that it keeps its size.
fn unbounded(content: impl Into<El<'static>>) -> El<'static> {
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    scrollable(content.into())
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
}

/// A genie over a layer of 9 x 9 tiles — 81 at full resolution, past the
/// budget of 64 — shows all of it: the parts the budget cannot hold at full
/// resolution at the next level, nothing left out. Compared with the layer
/// in one texture at half resolution, away from its colours' edges.
fn assert_a_genie_shows_all_of_a_layer_past_the_budget(renderer: fn() -> Renderer) {
    let genie = |resolution: f32| -> El<'static> {
        unbounded(
            layer(canvas(Quadrants).width(9000.0).height(9000.0))
                .test_resolution(resolution)
                .genie(
                    0.02,
                    GenieShape {
                        target_width: 0.01,
                        ..GenieShape::default()
                    },
                ),
        )
    };
    force_tiles(false);
    let reference = shot(renderer(), || genie(0.5));
    force_tiles(true);
    let _ = recorded_tile_levels();
    let mut window = Window::new(renderer());
    let _ = window.frame(genie(1.0));
    let tiled = window.frame(genie(1.0));
    let levels = recorded_tile_levels();
    let held = texture_count(&window.renderer);
    force_tiles(false);
    let off = disagreements_away_from_edges(&tiled, &reference);
    assert_eq!(off, 0, "{off} pixels missing or misplaced");
    // The colours the reference shows are there.
    let mut shown = 0;
    for colour in [[255, 0, 0], [0, 204, 0], [0, 0, 255], [255, 230, 0]] {
        let close = |p: &[u8]| p[..3].iter().zip(colour).all(|(a, b)| a.abs_diff(b) <= 2);
        if reference.chunks(4).any(close) {
            shown += 1;
            assert!(tiled.chunks(4).any(close), "{colour:?} is missing");
        }
    }
    assert!(shown >= 2, "the window shows {shown} of the quadrants");
    // The tiles within their budget; the reduction pyramid within its own.
    let (bytes, kept, budget) = pyramid();
    assert!(
        held <= 64 + 4 + kept as usize,
        "{held} textures held, {kept} of them the pyramid's"
    );
    assert!(bytes <= budget, "the pyramid holds {bytes} bytes");
    // Full resolution where the budget allows, the next level elsewhere.
    assert_eq!(levels, 0b11, "levels recorded: {levels:b}");
}

/// A group (half opacity, with a member over its content) far away under
/// perspective: its visible part spans more than one texture at full
/// resolution, so its surface is in tiles, at the coarser level the
/// distance allows (an eighth here). It is still one group — the member
/// over the content at half opacity, once — and equals the same group in
/// one texture at the same original recording resolution, exactly. Both
/// routes reduce on the same lattice. `test_resolution(0.125)` instead moves
/// the full-resolution recording's padding origin from -2 to -8 before
/// reduction, and is a different source lattice (the control below).
fn assert_a_far_group_under_perspective_is_one_group(renderer: fn() -> Renderer) {
    use iced_texture_cache::transform::scene::TransformStyle;
    iced_texture_cache::testing::composition_runs(true);
    let scene = |resolution: f32| -> El<'static> {
        // Its square lies on the coarse level's texel grid (offsets of 8 from
        // the layer's), so the two draw it alike.
        let square =
            layer(
                container(container(space()).width(992.0).height(992.0).style(|_| {
                    container::Style::default().background(Color::from_rgb(0.0, 0.8, 0.0))
                }))
                .padding(6),
            )
            .translate(Vector::new(400.0, 400.0));
        let group = layer(stack![
            canvas(Grid(10.0)).width(7996.0).height(7996.0),
            square
        ])
        .opacity(0.5)
        .test_resolution(resolution)
        .transform(
            TransformList::new()
                .translate_z(-5000.0)
                .rotate_x(Degrees(20.0)),
        )
        .transform_origin(TransformOrigin::TOP_LEFT);
        layer(
            container(unbounded(group))
                .width(WINDOW.width)
                .height(WINDOW.height),
        )
        .perspective(500.0)
        .perspective_origin(TransformOrigin::TOP_LEFT)
        .transform_style(TransformStyle::Flat)
        .into()
    };
    let capture = |resolution| {
        let before = iced_texture_cache::testing::tile_work().1;
        let renderer = renderer();
        let space = blending::Space::of(&renderer);
        let image = shot(renderer, || scene(resolution));
        (
            image,
            iced_texture_cache::testing::tile_work().1 - before,
            space,
        )
    };
    force_tiles(false);
    let (reference, reference_tiles, space) = capture(1.0);
    assert_eq!(
        reference_tiles, 0,
        "reference must record its own source in one texture"
    );
    force_tiles(true);
    let _ = recorded_tile_levels();
    let (tiled, tiled_tiles, _) = capture(1.0);
    assert!(
        tiled_tiles > 0,
        "partition control must record actual own tiles"
    );
    let levels = recorded_tile_levels();
    force_tiles(false);
    assert_eq!(levels, 0b1000, "levels recorded: {levels:b}");
    let difference = worst(&tiled, &reference);
    assert_eq!(difference, 0, "differs by {difference}");
    // The member's green (204) at the group's half opacity over the white
    // page, once, as the backend stores it in its own blending space (D62;
    // takeover 37: was `p[1] > 150 && p[0] < 150`, encoded bytes, which
    // linear light puts at red 187.5).
    let member = [0_u8, 204, 0].map(|c| space.over(c, 0.5, 255));
    assert!(
        tiled
            .chunks(4)
            .any(|p| (0..3).all(|i| blending::holds(p[i], member[i]))),
        "no member: green at half opacity over white is {member:?} in {space:?}"
    );
}

/// The old far-group reference used full recordings anchored at -8 and -2
/// respectively, then three 2x2 reductions. Their phase differs by 6/8 of
/// a coarse texel; they are not two allocations of one canonical source.
/// Keep that different-input scenario as an independently derived control.
#[test]
fn reference_resolution_changes_the_full_recording_reduction_phase() {
    use iced::advanced::renderer::Quad;
    use iced_texture_cache::{TextureCache, TextureRenderer as _};
    let mut renderer = headless_tiny_skia();
    let record = |renderer: &mut Renderer, inset: f32| {
        let full = TextureCache::new();
        let reduced = TextureCache::new();
        let _ = renderer.record(&full, Size::new(64, 64), 1., |r| {
            r.fill_quad(
                Quad {
                    bounds: Rectangle::new(Point::new(inset, inset), Size::new(10., 10.)),
                    ..Quad::default()
                },
                Color::BLACK,
            );
        });
        assert!(renderer.reduce(&full, &reduced, 3, (0, 0), Size::new(8, 8), 0.125, None));
        iced_texture_cache::testing::texture_bytes(renderer, reduced.id())
            .unwrap()
            .1
    };
    let coarse_reference = record(&mut renderer, 8.);
    let original = record(&mut renderer, 2.);
    assert_eq!((-2_f64 - (-8_f64)) * 0.125, 0.75);
    // At origin -8 the first coarse cell is padding; the next is entirely
    // inside the 10x10 black square. At -2 the first cell has a 6x6 square:
    // after two halvings its quadrants have alpha64,128,128,255, and the
    // third half-up store is (64+128+128+255+2)/4 =144.
    assert_eq!(&coarse_reference[..4], &[0, 0, 0, 0]);
    assert_eq!(&coarse_reference[(8 + 1) * 4..(8 + 2) * 4], &[0, 0, 0, 255]);
    assert_eq!(&original[..4], &[0, 0, 0, 144]);
}

#[test]
fn a_coarse_group_prefilters_its_own_single_texture() {
    let scene = || {
        unbounded(
            layer(stack![
                canvas(Grid(10.)).width(1100.).height(1100.),
                layer(container(space()).width(32.).height(32.).style(|_| {
                    container::Style::default().background(Color::from_rgb(0., 0.8, 0.))
                }))
                .translate(Vector::new(64., 64.)),
            ])
            .opacity(0.5)
            .transform(TransformList::new().scale(0.125, 0.125))
            .transform_origin(TransformOrigin::TOP_LEFT),
        )
    };
    force_tiles(false);
    let before = iced_texture_cache::testing::tile_work().1;
    let whole = shot(headless_tiny_skia(), scene);
    assert_eq!(
        iced_texture_cache::testing::tile_work().1,
        before,
        "whole source must not tile"
    );
    force_tiles(true);
    let tiled = shot(headless_tiny_skia(), scene);
    assert!(
        iced_texture_cache::testing::tile_work().1 > before,
        "partition must use actual own tiles"
    );
    force_tiles(false);
    let first = whole
        .as_chunks::<4>()
        .0
        .iter()
        .zip(tiled.as_chunks::<4>().0.iter())
        .enumerate()
        .find(|(_, (a, b))| a != b);
    assert_eq!(worst(&whole, &tiled), 0, "first {first:?}");
}

/// Under steep perspective the near part of a layer is at full resolution
/// and its far part coarser; where the levels meet nothing shows: away from
/// its colours' edges the picture is the layer's in one texture.
fn assert_levels_meet_without_a_seam(renderer: fn() -> Renderer) {
    iced_texture_cache::testing::composition_runs(true);
    let scene = || -> El<'static> {
        let plane = layer(canvas(Grid(100.0)).width(4000.0).height(4000.0))
            .transform(TransformList::new().rotate_x(Degrees(-80.0)))
            .transform_origin(TransformOrigin::TOP_LEFT);
        layer(
            container(unbounded(plane))
                .width(WINDOW.width)
                .height(WINDOW.height),
        )
        .perspective(300.0)
        .perspective_origin(TransformOrigin::TOP_LEFT)
        .into()
    };
    force_tiles(false);
    let reference = shot(renderer(), scene);
    force_tiles(true);
    let _ = recorded_tile_levels();
    let tiled = shot(renderer(), scene);
    let levels = recorded_tile_levels();
    force_tiles(false);
    assert!(levels.count_ones() >= 2, "levels recorded: {levels:b}");
    let off = disagreements_away_from_edges(&tiled, &reference);
    assert_eq!(off, 0, "{off} pixels disagree");
}

/// A tiled group's surface is in tiles too: scrolled, only the tiles that
/// come into view are recorded, and a frame at rest records none.
fn assert_a_scroll_records_only_new_surface_tiles(renderer: fn() -> Renderer) {
    // 100 x 40 000: too tall for one texture on either backend; one tile
    // wide.
    let scene =
        |y: f32| -> El<'static> {
            let square =
                layer(container(space()).width(50.0).height(50.0).style(|_| {
                    container::Style::default().background(Color::from_rgb(0.0, 0.8, 0.0))
                }));
            let group = layer(stack![
                canvas(Grid(10.0)).width(100.0).height(40_000.0),
                square
            ])
            .opacity(0.5)
            .translate(Vector::new(0.0, -y));
            unbounded(group)
        };
    let mut window = Window::new(renderer());
    let _ = window.frame(scene(0.0));
    let _ = window.frame(scene(0.0));
    let before = surface_tile_records();
    let _ = window.frame(scene(0.0));
    assert_eq!(surface_tile_records() - before, 0, "at rest");
    // Within the tiles already there.
    let before = surface_tile_records();
    let _ = window.frame(scene(300.0));
    assert_eq!(
        surface_tile_records() - before,
        0,
        "a scroll over recorded tiles"
    );
    // One tile further: one new row of tiles comes into view (one tile wide).
    let before = surface_tile_records();
    let _ = window.frame(scene(1324.0));
    assert_eq!(surface_tile_records() - before, 1, "one new tile");
    // And back: the tiles behind were dropped only past the margin.
    let before = surface_tile_records();
    let _ = window.frame(scene(300.0));
    assert!(surface_tile_records() - before <= 1, "back");
}

/// Scrolling far through a genie-free huge layer and a far plane keeps the
/// textures held within the budget.
fn assert_memory_stays_within_budget(renderer: fn() -> Renderer) {
    let mut window = Window::new(renderer());
    let mut most = 0;
    for step in 0..12 {
        let z = -200.0 * step as f32;
        let plane = layer(canvas(Grid(250.0)).width(30_000.0).height(30_000.0))
            .transform(TransformList::new().translate_z(z).rotate_x(Degrees(60.0)))
            .transform_origin(TransformOrigin::TOP_LEFT);
        let root: El<'static> = layer(
            container(unbounded(plane))
                .width(WINDOW.width)
                .height(WINDOW.height),
        )
        .perspective(400.0)
        .perspective_origin(TransformOrigin::TOP_LEFT)
        .into();
        let _ = window.frame(root);
        let (bytes, kept, budget) = pyramid();
        assert!(bytes <= budget, "the pyramid holds {bytes} bytes");
        most = most.max(texture_count(&window.renderer) - kept as usize);
    }
    assert!(most <= 64 + 4, "{most} textures held besides the pyramid's");
}

/// A one-pixel checkerboard of black and white, `side` pixels square, as an
/// image.
#[cfg(feature = "image")]
fn checker_image(side: u32) -> iced::widget::image::Handle {
    let mut pixels = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let v = if (x + y) % 2 == 0 { 0 } else { 255 };
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    iced::widget::image::Handle::from_rgba(side, side, pixels)
}

/// Whether every pixel of the window's middle is linear-light half grey
/// (sRGB 188), within a level: what the area average of a one-pixel black
/// and white checkerboard is, at any minification.
#[cfg(feature = "image")]
fn is_area_filtered(shot: &[u8]) -> Result<(), String> {
    let (w, h) = (WINDOW.width as usize, WINDOW.height as usize);
    for y in h / 4..3 * h / 4 {
        for x in w / 4..3 * w / 4 {
            let p = &shot[(y * w + x) * 4..][..3];
            if p.iter().any(|c| c.abs_diff(188) > 1) {
                return Err(format!("({x}, {y}) is {p:?}"));
            }
        }
    }
    Ok(())
}

/// An image inside a tiled layer, minified so that the layer is shown at a
/// coarser level of detail: the level is built from the content at full
/// resolution by area averages in linear light, so a one-pixel checkerboard
/// is linear half grey — not the black, white or encoded-space grey (128)
/// iced's own image sampling gives at the coarser resolution.
#[cfg(feature = "image")]
fn assert_an_image_in_a_coarse_level_is_area_filtered(renderer: fn() -> Renderer) {
    let scene = || -> El<'static> {
        let picture = iced::widget::image(checker_image(2048))
            .width(2048.0)
            .height(2048.0);
        unbounded(
            layer(picture)
                .transform(TransformList::new().scale(0.4, 0.4))
                .transform_origin(TransformOrigin::TOP_LEFT),
        )
    };
    force_tiles(true);
    let _ = recorded_tile_levels();
    let tiled = shot(renderer(), scene);
    let levels = recorded_tile_levels();
    force_tiles(false);
    assert_eq!(levels, 0b10, "levels recorded: {levels:b}");
    is_area_filtered(&tiled).unwrap();
}

/// A member with one-pixel detail inside a tiled group shown at a coarser
/// level: composited into the group's coarse surface tiles from a level of
/// its own texture prefiltered for its footprint there, so the detail is
/// area-filtered (linear half grey), not aliased.
#[cfg(feature = "image")]
fn assert_a_member_in_a_coarse_surface_is_prefiltered(renderer: fn() -> Renderer) {
    let scene = || -> El<'static> {
        let member = layer(
            iced::widget::image(checker_image(512))
                .width(512.0)
                .height(512.0),
        );
        // Rounded corners make it a group of one picture.
        let group = layer(stack![space().width(2048.0).height(2048.0), member])
            .border_radius(2.0)
            .transform(TransformList::new().scale(0.4, 0.4))
            .transform_origin(TransformOrigin::TOP_LEFT);
        unbounded(group)
    };
    force_tiles(true);
    let _ = recorded_tile_levels();
    let tiled = shot(renderer(), scene);
    let levels = recorded_tile_levels();
    force_tiles(false);
    assert_eq!(levels, 0b10, "levels recorded: {levels:b}");
    is_area_filtered(&tiled).unwrap();
}

/// The tiled analogue of review finding 2: a tiled group's surface tiles
/// follow a change of its perspective (and its origin), which its members
/// are seen through, like any change of what they show.
fn assert_a_tiled_group_follows_its_perspective(renderer: fn() -> Renderer) {
    let scene =
        |distance: f32, origin: TransformOrigin| -> El<'static> {
            let member =
                layer(container(space()).width(400.0).height(400.0).style(|_| {
                    container::Style::default().background(Color::from_rgb(0.0, 0.8, 0.0))
                }))
                .transform(
                    TransformList::new()
                        .translate(20.0, 10.0)
                        .rotate_y(Degrees(40.0)),
                );
            let group = layer(stack![
                canvas(Grid(50.0)).width(3000.0).height(3000.0),
                member
            ])
            .border_radius(2.0)
            .perspective(distance)
            .perspective_origin(origin);
            unbounded(group)
        };
    force_tiles(true);
    let mut window = Window::new(renderer());
    let _ = window.frame(scene(300.0, TransformOrigin::TOP_LEFT));
    let _ = window.frame(scene(300.0, TransformOrigin::TOP_LEFT));
    let changed = window.frame(scene(900.0, TransformOrigin::CENTRE));
    let changed = {
        let _ = changed;
        window.frame(scene(900.0, TransformOrigin::CENTRE))
    };
    let fresh = shot(renderer(), || scene(900.0, TransformOrigin::CENTRE));
    force_tiles(false);
    assert_eq!(
        worst(&changed, &fresh),
        0,
        "the surface tiles kept the old perspective"
    );
}

/// A member tile recorded over a tiled group re-records only the group's
/// surface tiles it lands in: 40 000 px of group, a 20 000 px tiled member
/// 512 px down it. Scrolled 1 100 px, the group's third row of tiles comes
/// into view and the member records its fourth, which lands below it: the
/// one new surface tile is recorded, the two already there are not (with
/// one stamp for the whole surface, all three were).
fn assert_a_member_tile_rerecords_only_the_surface_tiles_it_lands_in(renderer: fn() -> Renderer) {
    let scene = |y: f32| -> El<'static> {
        let member = layer(canvas(Grid(10.0)).width(100.0).height(20_000.0))
            .translate(Vector::new(0.0, 512.0));
        let group = layer(stack![
            canvas(Grid(20.0)).width(100.0).height(40_000.0),
            member
        ])
        .opacity(0.5)
        .translate(Vector::new(0.0, -y));
        unbounded(group)
    };
    let mut window = Window::new(renderer());
    let _ = window.frame(scene(0.0));
    let _ = window.frame(scene(0.0));
    let before = surface_tile_records();
    let _ = window.frame(scene(1100.0));
    assert_eq!(surface_tile_records() - before, 1, "surface tiles recorded");
}

/// An image recorded into a layer shows on its first frame: on wgpu, iced
/// uploads a large raster on a later frame unless it is loaded first.
#[cfg(feature = "image")]
fn assert_an_image_shows_on_its_first_frame(renderer: fn() -> Renderer) {
    let mut window = Window::new(renderer());
    let first = window.frame(unbounded(layer(
        iced::widget::image(checker_image(1024))
            .width(1024.0)
            .height(1024.0),
    )));
    assert!(
        first.chunks(4).any(|p| p[0] < 10),
        "no black: the image is not drawn"
    );
}

/// A pane of glass over a layer too large for one texture (100 x 20 000,
/// past both backends' limits) reads it where it lies: its backdrop is the
/// layer's flattened picture there, built from its tiles into a surface the
/// size of the pane — no texture of the layer's visible region is needed.
/// Equal to the same over a layer one texture holds.
fn assert_glass_reads_a_layer_too_large_for_one_texture(renderer: fn() -> Renderer) {
    use iced_texture_cache::{TextureCache, cached, frosted};
    let scene = |source: &TextureCache, height: f32| -> El<'static> {
        stack![
            container(unbounded(cached(
                source.clone(),
                canvas(Quadrants).width(100.0).height(height),
            )))
            .width(WINDOW.width)
            .height(WINDOW.height),
            // An opaque sheet between the layer and the glass: only what the
            // glass reads shows.
            container(space())
                .width(WINDOW.width)
                .height(WINDOW.height)
                .style(|_| container::Style::default().background(Color::WHITE)),
            frosted(source.clone())
                .radius(1.0)
                .width(WINDOW.width)
                .height(WINDOW.height),
        ]
        .into()
    };
    let run = |height: f32| {
        let source = TextureCache::new();
        let mut window = Window::new(renderer());
        let mut last = Vec::new();
        for _ in 0..4 {
            last = window.frame(scene(&source, height));
        }
        last
    };
    let tiled = run(20_000.0);
    let reference = run(2_000.0);
    let at = |image: &[u8], x: usize, y: usize| {
        image[(y * WINDOW.width as usize + x) * 4..][..3].to_vec()
    };
    assert!(
        at(&tiled, 20, 40)[0] > 240 && at(&tiled, 20, 40)[1] < 15,
        "red under the glass: {:?}",
        at(&tiled, 20, 40)
    );
    assert!(
        at(&tiled, 75, 40)[1] > 190 && at(&tiled, 75, 40)[0] < 15,
        "green: {:?}",
        at(&tiled, 75, 40)
    );
    let difference = worst(&tiled, &reference);
    assert!(
        difference <= 1,
        "differs from the glass over one texture by {difference}"
    );
}

/// Squares of red and blue, 20 px a side, and a 10 px dot of `colour` at
/// (100, 100).
#[derive(Debug, Clone, Copy)]
struct Dot(Color);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Dot {
    type State = ();

    fn draw(
        &self,
        state: &(),
        renderer: &Renderer,
        theme: &iced::Theme,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut layers = <Grid as canvas::Program<Message, iced::Theme, Renderer>>::draw(
            &Grid(20.0),
            state,
            renderer,
            theme,
            bounds,
            cursor,
        );
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::new(100.0, 100.0), Size::new(10.0, 10.0), self.0);
        layers.push(frame.into_geometry());
        layers
    }
}

/// A 4 096 px layer of [`Dot`] shown at 0.4 (so at the half-resolution
/// level, from the reduction pyramid), under the named cache.
fn dotted(cache: &iced_texture_cache::TextureCache, colour: Color) -> El<'static> {
    unbounded(
        iced_texture_cache::cached(
            cache.clone(),
            canvas(Dot(colour)).width(4096.0).height(4096.0),
        )
        .transform(TransformList::new().scale(0.4, 0.4))
        .transform_origin(TransformOrigin::TOP_LEFT),
    )
}

/// Content draws, areas drawn and areas found changed since `before`, the
/// GPU's readings of the area hashes in flight waited for first.
fn draws_since(renderer: &Renderer, before: (u64, u64, u64, u64)) -> (u64, u64, u64) {
    settle_hashes(renderer);
    let now = content_draws();
    (now.0 - before.0, now.1 - before.1, now.3 - before.3)
}

/// A region invalidated draws again only the full-resolution areas it
/// overlaps (one here), reduces only those, and the picture is the one a
/// from-scratch build gives.
fn assert_invalidate_region_redraws_only_the_areas_it_overlaps(renderer: fn() -> Renderer) {
    force_tiles(true);
    let cache = iced_texture_cache::TextureCache::new();
    let mut window = Window::new(renderer());
    let _ = window.frame(dotted(&cache, Color::from_rgb(1.0, 1.0, 0.0)));
    let _ = window.frame(dotted(&cache, Color::from_rgb(1.0, 1.0, 0.0)));
    settle_hashes(&window.renderer);
    let before = content_draws();
    let stalls = synchronous_readbacks();
    cache.invalidate_region(Rectangle::new(
        Point::new(100.0, 100.0),
        Size::new(10.0, 10.0),
    ));
    let changed = window.frame(dotted(&cache, Color::from_rgb(0.0, 1.0, 0.0)));
    assert_eq!(synchronous_readbacks(), stalls, "a frame waited on the GPU");
    let (draws, areas, changes) = draws_since(&window.renderer, before);
    let fresh = shot(renderer(), || {
        dotted(
            &iced_texture_cache::TextureCache::new(),
            Color::from_rgb(0.0, 1.0, 0.0),
        )
    });
    force_tiles(false);
    assert_eq!(
        (draws, areas, changes),
        (1, 1, 1),
        "content draws, areas drawn, areas found changed"
    );
    assert_eq!(
        worst(&changed, &fresh),
        0,
        "differs from a from-scratch build"
    );
}

/// `invalidate` says everything may have changed: every area in use is
/// drawn again and hashed, and only the one whose bytes changed is found
/// changed (its reductions written again: on the CPU decided at once, on
/// wgpu on the GPU, without the frame waiting); the picture is the one a
/// from-scratch build gives.
fn assert_invalidate_reduces_only_the_areas_that_changed(renderer: fn() -> Renderer) {
    force_tiles(true);
    let cache = iced_texture_cache::TextureCache::new();
    let mut window = Window::new(renderer());
    let _ = window.frame(dotted(&cache, Color::from_rgb(1.0, 1.0, 0.0)));
    let _ = window.frame(dotted(&cache, Color::from_rgb(1.0, 1.0, 0.0)));
    let held = node_areas_in_use();
    settle_hashes(&window.renderer);
    let before = content_draws();
    let stalls = synchronous_readbacks();
    cache.invalidate();
    let changed = window.frame(dotted(&cache, Color::from_rgb(0.0, 1.0, 0.0)));
    // The hashes are compared on the GPU (wgpu) and read back later: the
    // frame never waits for them.
    assert_eq!(synchronous_readbacks(), stalls, "a frame waited on the GPU");
    let (_, areas, changes) = draws_since(&window.renderer, before);
    let fresh = shot(renderer(), || {
        dotted(
            &iced_texture_cache::TextureCache::new(),
            Color::from_rgb(0.0, 1.0, 0.0),
        )
    });
    force_tiles(false);
    assert!(
        areas >= 2 && areas == held,
        "{areas} areas drawn, {held} in use"
    );
    assert_eq!(changes, 1, "areas found changed");
    assert_eq!(
        worst(&changed, &fresh),
        0,
        "differs from a from-scratch build"
    );
}

/// The areas a layer's pyramid holds: its textures over its levels — here
/// one level per area.
fn node_areas_in_use() -> u64 {
    pyramid().1
}

/// A far region shown again draws nothing: its coarse tiles come back from
/// the reduction pyramid kept between frames.
fn assert_a_far_region_shown_again_draws_nothing(renderer: fn() -> Renderer) {
    force_tiles(true);
    let cache = iced_texture_cache::TextureCache::new();
    let scene = |away: f32| -> El<'static> {
        unbounded(
            iced_texture_cache::cached(
                cache.clone(),
                canvas(Dot(Color::from_rgb(1.0, 1.0, 0.0)))
                    .width(4096.0)
                    .height(4096.0),
            )
            .transform(TransformList::new().translate(away, 0.0).scale(0.4, 0.4))
            .transform_origin(TransformOrigin::TOP_LEFT),
        )
    };
    let mut window = Window::new(renderer());
    let _ = window.frame(scene(0.0));
    let first = window.frame(scene(0.0));
    // Out of view: its tiles are dropped.
    let _ = window.frame(scene(100_000.0));
    let _ = window.frame(scene(100_000.0));
    let before = content_draws();
    let _ = window.frame(scene(0.0));
    let again = window.frame(scene(0.0));
    let (draws, _, _) = draws_since(&window.renderer, before);
    force_tiles(false);
    assert_eq!(draws, 0, "content drawn to show it again");
    assert_eq!(worst(&first, &again), 0);
}

macro_rules! on_both {
    ($($(#[$meta:meta])* $name:ident => $assert:ident),* $(,)?) => {
        $(
            $(#[$meta])*
            #[test]
            fn $name() {
                $assert(headless_tiny_skia);
            }
        )*
        mod gpu {
            use super::*;
            fn headless_wgpu() -> Renderer {
                iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 128, || {
                    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                        iced::Font::DEFAULT,
                        iced::Pixels(16.0),
                        Some("wgpu"),
                    ))
                })
                .expect("a GPU adapter is available")
            }
            $(
                $(#[$meta])*
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*
        }
    };
}

on_both! {
    #[cfg(feature = "image")]
    an_image_in_a_coarse_level_is_area_filtered => assert_an_image_in_a_coarse_level_is_area_filtered,
    #[cfg(feature = "image")]
    a_member_in_a_coarse_surface_is_prefiltered => assert_a_member_in_a_coarse_surface_is_prefiltered,
    #[cfg(feature = "image")]
    an_image_shows_on_its_first_frame => assert_an_image_shows_on_its_first_frame,
    a_tiled_group_follows_its_perspective => assert_a_tiled_group_follows_its_perspective,
    glass_reads_a_layer_too_large_for_one_texture => assert_glass_reads_a_layer_too_large_for_one_texture,
    invalidate_region_redraws_only_the_areas_it_overlaps => assert_invalidate_region_redraws_only_the_areas_it_overlaps,
    invalidate_reduces_only_the_areas_that_changed => assert_invalidate_reduces_only_the_areas_that_changed,
    a_far_region_shown_again_draws_nothing => assert_a_far_region_shown_again_draws_nothing,
    a_member_tile_rerecords_only_the_surface_tiles_it_lands_in => assert_a_member_tile_rerecords_only_the_surface_tiles_it_lands_in,
    a_genie_shows_all_of_a_layer_past_the_budget => assert_a_genie_shows_all_of_a_layer_past_the_budget,
    a_far_group_under_perspective_is_one_group => assert_a_far_group_under_perspective_is_one_group,
    levels_meet_without_a_seam => assert_levels_meet_without_a_seam,
    a_scroll_records_only_new_surface_tiles => assert_a_scroll_records_only_new_surface_tiles,
    memory_stays_within_budget => assert_memory_stays_within_budget,
}
