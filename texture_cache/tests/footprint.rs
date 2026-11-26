//! How far a change reaches, measured where sampling happens: a region
//! invalidated in a member is grown, at each composite that resamples it,
//! by three texels of the coarsest level shown there (one for the 2×2
//! reductions, two for Catmull-Rom), then carried into the next layout
//! space. Whatever the placement — strong minification (coarse levels and
//! prefiltered members), fractional offsets across a tile boundary, levels
//! of detail meeting under perspective — every pixel that changes on screen
//! lies in what the outermost layer is told, and the incremental picture
//! is the one a full redraw gives.
//!
//! Each scene: an outer layer `P` drawn in place (what it is told is in
//! screen pixels), a tiled group `A` inside it, a member `M` inside `A`
//! whose patch changes. Tiles are forced, on the test's thread only (see
//! `testing`), so the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::canvas;
use iced::{Color, Degrees, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    exact_sampling, force_tiles, headless_tiny_skia, log_received_regions, recorded_tile_levels,
    take_received_regions,
};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{Renderer, TextureCache, cached};
use iced_texture_cache::{container, scrollable};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Stripes one pixel wide, black and white: detail that every filter
/// spreads, so a change shows as far as it reaches.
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::WHITE);
        let mut x = 0.0;
        while x < bounds.width {
            frame.fill_rectangle(
                Point::new(x, 0.0),
                Size::new(1.0, bounds.height),
                Color::BLACK,
            );
            x += 2.0;
        }
        vec![frame.into_geometry()]
    }
}

/// `M`'s content: grey, its patch in `colour`.
#[derive(Debug, Clone, Copy)]
struct Patch(Rectangle, Color);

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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::from_rgb(0.4, 0.4, 0.4));
        frame.fill_rectangle(self.0.position(), self.0.size(), self.1);
        vec![frame.into_geometry()]
    }
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    container(content)
        .padding(Padding::default().left(x).top(y))
        .into()
}

/// One placement of the chain.
#[derive(Debug, Clone, Copy)]
struct Case {
    window: Size,
    /// `A`'s content size.
    extent: Size,
    /// Where `M` lies in `A`, and its translation.
    m_at: Point,
    m_offset: Vector,
    /// The patch, in `M`'s box.
    patch: Rectangle,
    /// `A`'s transform (about its corner) and `P`'s perspective.
    transform: fn() -> TransformList,
    perspective: Option<f32>,
}

#[derive(Debug, Clone)]
struct Caches {
    p: TextureCache,
    a: TextureCache,
    m: TextureCache,
}

impl Caches {
    fn new() -> Self {
        Self {
            p: TextureCache::new(),
            a: TextureCache::new(),
            m: TextureCache::new(),
        }
    }
}

fn scene(case: Case, caches: &Caches, colour: Color) -> El<'static> {
    let m = cached(
        caches.m.clone(),
        canvas(Patch(case.patch, colour)).width(400.0).height(400.0),
    )
    .translate(case.m_offset);
    let a = cached(
        caches.a.clone(),
        stack![
            canvas(Stripes)
                .width(case.extent.width)
                .height(case.extent.height),
            at(m, case.m_at.x, case.m_at.y),
        ],
    )
    .opacity(0.5)
    .transform((case.transform)())
    .transform_origin(TransformOrigin::TOP_LEFT);
    // (iced's `Stack` takes its size from its first child: `A` alone.)
    let p = cached(caches.p.clone(), a);
    let p = match case.perspective {
        Some(distance) => p
            .perspective(distance)
            .perspective_origin(TransformOrigin::TOP_LEFT),
        None => p,
    };
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    container(scrollable(p).direction(scrollable::Direction::Both {
        vertical: hidden(),
        horizontal: hidden(),
    }))
    .width(case.window.width)
    .height(case.window.height)
    .clip(true)
    .into()
}

struct Window {
    size: Size,
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer, size: Size) -> Self {
        Self {
            size,
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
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
        let physical = Size::new(self.size.width as u32, self.size.height as u32);
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }
}

const BEFORE: Color = Color::from_rgb(0.0, 0.6, 0.0);
const AFTER: Color = Color::from_rgb(0.9, 0.0, 0.6);

/// The pixels that differ, as (x, y).
fn changed(a: &[u8], b: &[u8], width: usize) -> Vec<(usize, usize)> {
    a.chunks(4)
        .zip(b.chunks(4))
        .enumerate()
        .filter(|(_, (old, new))| old != new)
        .map(|(index, _)| (index % width, index / width))
        .collect()
}

/// Changes `case`'s patch; asserts every changed screen pixel is in what
/// `P` was told, and that the frame of the change and the next equal a
/// full redraw. Returns the levels `A`'s tiles were recorded at.
fn assert_changed_pixels_lie_in_the_region(renderer: fn() -> Renderer, case: Case) -> u32 {
    exact_sampling(true);
    force_tiles(true);
    let caches = Caches::new();
    let mut window = Window::new(renderer(), case.window);
    let _ = recorded_tile_levels();
    for _ in 0..3 {
        let _ = window.frame(scene(case, &caches, BEFORE));
    }
    let levels = recorded_tile_levels();
    let before = window.frame(scene(case, &caches, BEFORE));
    log_received_regions(true);
    caches
        .m
        .invalidate_region(case.patch + Vector::new(case.m_at.x, case.m_at.y));
    let after = window.frame(scene(case, &caches, AFTER));
    let received = take_received_regions();
    log_received_regions(false);
    let next = window.frame(scene(case, &caches, AFTER));
    let full = {
        let caches = Caches::new();
        let mut window = Window::new(renderer(), case.window);
        for _ in 0..3 {
            let _ = window.frame(scene(case, &caches, AFTER));
        }
        window.frame(scene(case, &caches, AFTER))
    };
    force_tiles(false);
    let told: Vec<Rectangle> = received
        .iter()
        .filter(|(id, _, _)| *id == caches.p.id())
        .flat_map(|(_, regions, _)| regions.clone().expect("P told a region"))
        .collect();
    assert!(!told.is_empty(), "P was told nothing: {received:?}");
    let width = case.window.width as usize;
    let diff = |a: &[u8], b: &[u8]| changed(a, b, width).len();
    eprintln!(
        "FOOTPRINT levels {levels:b}; {} px changed; told {told:?}",
        diff(&before, &after)
    );
    let moved = changed(&before, &after, width);
    assert!(!moved.is_empty(), "nothing changed on screen");
    let outside: Vec<_> = moved
        .iter()
        .filter(|(x, y)| {
            let centre = Point::new(*x as f32 + 0.5, *y as f32 + 0.5);
            !told.iter().any(|region| region.contains(centre))
        })
        .collect();
    assert!(
        outside.is_empty(),
        "{} of {} changed pixels outside what P was told ({told:?}), e.g. {:?}",
        outside.len(),
        moved.len(),
        &outside[..outside.len().min(4)]
    );
    assert_eq!(
        after, full,
        "the frame of the change differs from a full redraw"
    );
    assert_eq!(next, full, "the frame after differs from a full redraw");
    levels
}

/// `A` at an eighth: its surface tiles and the member in them at a coarse
/// level, the member prefiltered there.
const MINIFIED: Case = Case {
    window: Size::new(800.0, 600.0),
    extent: Size::new(6000.0, 4000.0),
    m_at: Point::new(1000.0, 1000.0),
    m_offset: Vector::new(0.0, 0.0),
    patch: Rectangle {
        x: 100.0,
        y: 100.0,
        width: 40.0,
        height: 40.0,
    },
    transform: || TransformList::new().scale(0.125, 0.125),
    perspective: None,
};

/// `A` and `M` at fractional offsets; the patch across `A`'s surface tile
/// boundary at 1 024.
const FRACTIONAL: Case = Case {
    window: Size::new(1600.0, 800.0),
    extent: Size::new(3000.0, 1000.0),
    m_at: Point::new(980.0, 300.0),
    m_offset: Vector::new(10.3, 7.7),
    patch: Rectangle {
        x: 30.0,
        y: 10.0,
        width: 40.0,
        height: 40.0,
    },
    transform: || TransformList::new().translate(0.37, 0.61),
    perspective: None,
};

/// `A` tilted away under `P`'s perspective: its surface at several levels
/// of detail, meeting across the patch.
const TILTED: Case = Case {
    window: Size::new(1200.0, 900.0),
    extent: Size::new(1200.0, 6000.0),
    m_at: Point::new(400.0, 1800.0),
    m_offset: Vector::new(0.0, 0.0),
    patch: Rectangle {
        x: 20.0,
        y: 20.0,
        width: 360.0,
        height: 360.0,
    },
    transform: || TransformList::new().rotate_x(Degrees(-70.0)),
    perspective: Some(700.0),
};

fn minified(renderer: fn() -> Renderer) {
    let levels = assert_changed_pixels_lie_in_the_region(renderer, MINIFIED);
    assert!(levels >> 2 != 0, "A shown at a coarse level: {levels:b}");
}

fn fractional(renderer: fn() -> Renderer) {
    let _ = assert_changed_pixels_lie_in_the_region(renderer, FRACTIONAL);
}

fn tilted(renderer: fn() -> Renderer) {
    let levels = assert_changed_pixels_lie_in_the_region(renderer, TILTED);
    assert!(levels.count_ones() >= 2, "levels meeting: {levels:b}");
}

#[test]
fn a_change_under_strong_minification_stays_in_its_region() {
    minified(headless_tiny_skia);
}

#[test]
fn a_change_at_fractional_offsets_across_a_tile_boundary_stays_in_its_region() {
    fractional(headless_tiny_skia);
}

#[test]
fn a_change_where_levels_of_detail_meet_stays_in_its_region() {
    tilted(headless_tiny_skia);
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 224, || {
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
    fn a_change_under_strong_minification_stays_in_its_region() {
        minified(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_change_at_fractional_offsets_across_a_tile_boundary_stays_in_its_region() {
        fractional(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_change_where_levels_of_detail_meet_stays_in_its_region() {
        tilted(headless_wgpu);
    }
}
