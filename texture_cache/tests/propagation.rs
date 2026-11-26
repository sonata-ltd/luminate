//! A region of a layer that changed reaches every layer around it as a
//! region: carried through each one's map (translation, scale, rotation,
//! perspective) as the bounds of the carried region, cut at the eye's plane;
//! only where a map is not invertible does an ancestor learn "everything".
//! A tiled group around records again only the surface tiles the region
//! lands in, and the picture is the one a from-scratch build gives.
//!
//! The chain: `A` (a tiled group, half opacity, its members seen through
//! perspective) holds `B` (turned in 3D) holds `C` (scaled) holds `M`
//! (translated), whose patch changes. The test hooks act on the test's
//! thread only (see `testing`), so the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::{Color, Degrees, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    exact_sampling, force_tiles, headless_tiny_skia, log_received_regions, surface_tile_records,
    take_received_regions,
};
use iced_texture_cache::transform::{Matrix3d, TransformList, TransformOrigin};
use iced_texture_cache::{Renderer, TextureCache, cached};
use iced_texture_cache::{container, scrollable};

/// Video memory a GPU renderer of a test here is expected to use, in MiB,
/// where it is more than the file's default (`headless_wgpu`); measured
/// per test on an RTX 3050 laptop GPU, with a quarter's headroom.
const GPU_MIB: &[(&str, u64)] = &[("gpu::a_region_reaches_every_ancestor", 320)];

/// How far a change of `M`'s texels reaches once composited (`Node::reach`):
/// one texture at full resolution, one texel per unit, so three units (one
/// for the reductions, which it has none of, two for Catmull-Rom). `C` and
/// `B` are not groups: their members are drawn straight into `A`'s surface,
/// so nothing more is added on the way.
const REACH: f32 = 3.0;

/// Two by two of the group's 1 024 px surface tiles in view (three by three
/// with the margin kept).
const WINDOW: Size = Size::new(1600.0, 1200.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Where `M` lies, and the patch of it that changes, in its layout space.
const M_AT: Point = Point::new(170.0, 170.0);
const PATCH: Rectangle = Rectangle {
    x: 10.0,
    y: 10.0,
    width: 40.0,
    height: 30.0,
};

/// A grid of grey lines, `side` apart.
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::WHITE);
        let mut at = 0.0;
        while at < bounds.width.max(bounds.height) {
            frame.fill_rectangle(
                Point::new(at, 0.0),
                Size::new(2.0, bounds.height),
                Color::from_rgb(0.5, 0.5, 0.5),
            );
            frame.fill_rectangle(
                Point::new(0.0, at),
                Size::new(bounds.width, 2.0),
                Color::from_rgb(0.5, 0.5, 0.5),
            );
            at += self.0;
        }
        vec![frame.into_geometry()]
    }
}

/// `M`'s content: dark grey, with the patch in `colour`.
#[derive(Debug, Clone, Copy)]
struct Patch(Color);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Patch {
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::from_rgb(0.2, 0.2, 0.2));
        frame.fill_rectangle(PATCH.position(), PATCH.size(), self.0);
        vec![frame.into_geometry()]
    }
}

#[derive(Debug, Clone)]
struct Caches {
    a: TextureCache,
    b: TextureCache,
    c: TextureCache,
    m: TextureCache,
}

impl Caches {
    fn new() -> Self {
        Self {
            a: TextureCache::new(),
            b: TextureCache::new(),
            c: TextureCache::new(),
            m: TextureCache::new(),
        }
    }
}

fn panel(width: f32, height: f32, colour: Color) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    container(content)
        .padding(Padding::default().left(x).top(y))
        .into()
}

/// The chain; `singular` turns `C` edge-on, so that its map into `B` is not
/// invertible.
fn scene(caches: &Caches, colour: Color, singular: bool) -> El<'static> {
    let m = cached(
        caches.m.clone(),
        canvas(Patch(colour)).width(200.0).height(200.0),
    )
    .translate(Vector::new(30.0, 20.0));
    let c = cached(
        caches.c.clone(),
        stack![
            panel(300.0, 300.0, Color::from_rgb(1.0, 0.9, 0.2)),
            at(m, 20.0, 20.0)
        ],
    )
    .transform_origin(TransformOrigin::TOP_LEFT);
    let c = if singular {
        c.transform(TransformList::new().rotate_y(Degrees(90.0)))
    } else {
        c.scale(1.5)
    };
    let b = cached(
        caches.b.clone(),
        stack![
            panel(1500.0, 1300.0, Color::from_rgb(0.6, 0.8, 1.0)),
            at(c, 50.0, 50.0)
        ],
    )
    .transform(
        TransformList::new()
            .rotate(Degrees(15.0))
            .rotate_y(Degrees(25.0)),
    )
    .transform_origin(TransformOrigin::TOP_LEFT);
    let a = cached(
        caches.a.clone(),
        stack![
            canvas(Grid(50.0)).width(3000.0).height(3000.0),
            at(b, 100.0, 100.0)
        ],
    )
    .opacity(0.5)
    .perspective(1000.0)
    .perspective_origin(TransformOrigin::TOP_LEFT);
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    scrollable(a)
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .width(WINDOW.width)
        .height(WINDOW.height)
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
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }
}

const BEFORE: Color = Color::from_rgb(0.0, 0.6, 0.0);
const AFTER: Color = Color::from_rgb(0.9, 0.0, 0.6);

/// What a change of `M`'s patch tells each ancestor, the surface tiles it
/// records, the frames before and after, and the from-scratch frame.
struct Change {
    received: Vec<iced_texture_cache::testing::ReceivedRegions>,
    surface_records: u64,
    /// The surface tiles the first frame recorded: every one in use.
    first_records: u64,
    before: Vec<u8>,
    after: Vec<u8>,
    fresh: Vec<u8>,
}

fn change(renderer: fn() -> Renderer, caches: &Caches, singular: bool) -> Change {
    force_tiles(true);
    let mut window = Window::new(renderer());
    let first = surface_tile_records();
    let _ = window.frame(scene(caches, BEFORE, singular));
    let first_records = surface_tile_records() - first;
    for _ in 0..2 {
        let _ = window.frame(scene(caches, BEFORE, singular));
    }
    let before = window.frame(scene(caches, BEFORE, singular));
    log_received_regions(true);
    let records = surface_tile_records();
    caches
        .m
        .invalidate_region(PATCH + Vector::new(M_AT.x, M_AT.y));
    let after = window.frame(scene(caches, AFTER, singular));
    let surface_records = surface_tile_records() - records;
    let received = take_received_regions();
    log_received_regions(false);
    let after = {
        // The frame after settles nothing more.
        let again = window.frame(scene(caches, AFTER, singular));
        assert_eq!(again, after, "the frame after the change differs");
        after
    };
    let fresh = {
        let fresh = Caches::new();
        let mut window = Window::new(renderer());
        for _ in 0..3 {
            let _ = window.frame(scene(&fresh, AFTER, singular));
        }
        window.frame(scene(&fresh, AFTER, singular))
    };
    force_tiles(false);
    Change {
        received,
        surface_records,
        first_records,
        before,
        after,
        fresh,
    }
}

/// `rect` through `map` (projected), as bounds.
fn bounds_through(map: Matrix3d, rect: Rectangle) -> Rectangle {
    let corners = [
        (rect.x, rect.y),
        (rect.x + rect.width, rect.y),
        (rect.x, rect.y + rect.height),
        (rect.x + rect.width, rect.y + rect.height),
    ];
    let m = map.to_array();
    // Column-major 4×4: x' = m0 x + m4 y + m12, …, w = m3 x + m7 y + m15.
    let points: Vec<(f32, f32)> = corners
        .iter()
        .map(|&(x, y)| {
            let w = m[3] * x + m[7] * y + m[15];
            assert!(w > 0.0, "in front of the eye");
            (
                (m[0] * x + m[4] * y + m[12]) / w,
                (m[1] * x + m[5] * y + m[13]) / w,
            )
        })
        .collect();
    let (x0, y0) = points
        .iter()
        .fold((f32::MAX, f32::MAX), |(a, b), p| (a.min(p.0), b.min(p.1)));
    let (x1, y1) = points
        .iter()
        .fold((f32::MIN, f32::MIN), |(a, b), p| (a.max(p.0), b.max(p.1)));
    Rectangle::new(Point::new(x0, y0), Size::new(x1 - x0, y1 - y0))
}

fn about(origin: Point, map: Matrix3d) -> Matrix3d {
    Matrix3d::with_translation(origin.x, origin.y, 0.0)
        * map
        * Matrix3d::with_translation(-origin.x, -origin.y, 0.0)
}

fn close(a: Rectangle, b: Rectangle, within: f32) -> bool {
    (a.x - b.x).abs() <= within
        && (a.y - b.y).abs() <= within
        && (a.x + a.width - b.x - b.width).abs() <= within
        && (a.y + a.height - b.y - b.height).abs() <= within
}

/// The bounds of the pixels that differ between two frames.
fn changed_pixels(before: &[u8], after: &[u8]) -> Option<Rectangle> {
    let width = WINDOW.width as usize;
    let mut found: Option<(usize, usize, usize, usize)> = None;
    for (index, (old, new)) in before.chunks(4).zip(after.chunks(4)).enumerate() {
        if old != new {
            let (column, row) = (index % width, index / width);
            found = Some(
                found.map_or((column, row, column, row), |(x0, y0, x1, y1)| {
                    (x0.min(column), y0.min(row), x1.max(column), y1.max(row))
                }),
            );
        }
    }
    found.map(|(x0, y0, x1, y1)| {
        Rectangle::new(
            Point::new(x0 as f32, y0 as f32),
            Size::new((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32),
        )
    })
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

fn regions_of(change: &Change, cache: &TextureCache) -> Vec<Option<Vec<Rectangle>>> {
    change
        .received
        .iter()
        .filter(|(id, _, _)| *id == cache.id())
        .map(|(_, regions, _)| regions.clone())
        .collect()
}

/// Each of `C`, `B` and `A` is told the patch where it lies in its own
/// layout space; `A` records one of the nine surface tiles it uses (in view
/// and its margin); the picture is the from-scratch one, and what changed
/// on screen is within what `A` was told.
fn assert_a_region_reaches_every_ancestor(renderer: fn() -> Renderer) {
    exact_sampling(true);
    let caches = Caches::new();
    let change = change(renderer, &caches, false);
    let patch = PATCH + Vector::new(M_AT.x, M_AT.y);
    // M's reach first, then carried; C and B add none. M → C: translated.
    let in_c = patch.expand(REACH) + Vector::new(30.0, 20.0);
    // C → B: scaled about C's corner.
    let c_at = Point::new(150.0, 150.0);
    let in_b = bounds_through(about(c_at, Matrix3d::with_scale(1.5, 1.5, 1.0)), in_c);
    // B → A: turned about B's corner, then seen through A's perspective
    // from A's corner.
    let b_at = Point::new(100.0, 100.0);
    let turn = Matrix3d::with_rotation_z(Degrees(15.0)) * Matrix3d::with_rotation_y(Degrees(25.0));
    let in_a = bounds_through(
        Matrix3d::with_perspective(Some(1000.0)) * about(b_at, turn),
        in_b,
    );
    for (name, cache, expected) in [
        ("C", &caches.c, in_c),
        ("B", &caches.b, in_b),
        ("A", &caches.a, in_a),
    ] {
        let told = regions_of(&change, cache);
        assert_eq!(told.len(), 1, "{name} told {told:?}");
        let regions = told[0]
            .clone()
            .unwrap_or_else(|| panic!("{name} told everything"));
        assert_eq!(regions.len(), 1, "{name}: {regions:?}");
        assert!(
            close(regions[0], expected, 0.01),
            "{name}: {:?}, expected {expected:?}",
            regions[0]
        );
    }
    // Every pixel that changed on screen is in what A was told, and A was
    // told little more: the reach grown three times, carried.
    let shown = changed_pixels(&change.before, &change.after).expect("the patch changed");
    let told = in_a;
    assert!(
        told.x <= shown.x
            && told.y <= shown.y
            && told.x + told.width >= shown.x + shown.width
            && told.y + told.height >= shown.y + shown.height,
        "changed on screen {shown:?}, outside what A was told {told:?}"
    );
    assert!(
        close(shown, told, 3.0 * REACH),
        "changed on screen {shown:?}, A told {told:?}"
    );
    assert_eq!(change.first_records, 9, "A's surface tiles in use");
    assert_eq!(change.surface_records, 1, "A's surface tiles recorded");
    assert_eq!(
        worst(&change.after, &change.fresh),
        0,
        "differs from a from-scratch build"
    );
}

/// `C` edge-on: its map into `B` is not invertible, so `B` and `A` are told
/// everything (`C` still its region); `A` records every surface tile `B`'s
/// footprint meets, and the picture is the from-scratch one.
fn assert_a_singular_map_tells_everything(renderer: fn() -> Renderer) {
    exact_sampling(true);
    let caches = Caches::new();
    let change = change(renderer, &caches, true);
    let in_c = PATCH.expand(REACH) + Vector::new(M_AT.x + 30.0, M_AT.y + 20.0);
    assert_eq!(regions_of(&change, &caches.c), vec![Some(vec![in_c])], "C");
    assert_eq!(regions_of(&change, &caches.b), vec![None], "B");
    assert_eq!(regions_of(&change, &caches.a), vec![None], "A");
    // Told everything, A records the whole footprint B may cover — B and
    // C, each texture grown by its reach — not every tile it uses. B turned
    // 15° about its corner overflows A to the left (to x ≈ −240), so A's
    // surface grid starts there (overflow is visible); B's footprint meets
    // four of the nine tiles in use.
    assert_eq!(change.first_records, 9, "A's surface tiles in use");
    assert_eq!(change.surface_records, 4, "A's surface tiles recorded");
    assert_eq!(
        worst(&change.after, &change.fresh),
        0,
        "differs from a from-scratch build"
    );
}

#[test]
fn a_region_reaches_every_ancestor() {
    assert_a_region_reaches_every_ancestor(headless_tiny_skia);
}

#[test]
fn a_singular_map_tells_everything() {
    assert_a_singular_map_tells_everything(headless_tiny_skia);
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_region_reaches_every_ancestor() {
        assert_a_region_reaches_every_ancestor(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_singular_map_tells_everything() {
        assert_a_singular_map_tells_everything(headless_wgpu);
    }
}
