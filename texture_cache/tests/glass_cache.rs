//! Glass inputs over tiled layers are kept: a part of a pane is recorded
//! and blurred again only when what it reads changed — its footprint, the
//! layer's map, or the tiles and members under it — and the picture is the
//! one a from-scratch build gives.
//!
//! The pane is cut on a grid anchored at the layer's corner, at a level
//! (a cell side of a power of two texels, 64 to 512) chosen by its
//! footprint and by what is kept: a full-width pane takes 512 (three cells
//! across this 1 300 × 80 window), a small one a small level. Panes with
//! the same blur over the same layer share cells. Tiles are forced; the
//! settings and counters are the test's thread's (see `testing`), so the
//! tests run in parallel.
//!
//! Since the finish pass (GLASS), a pane over a tiled layer off the device
//! lattice takes D56's canonical order cut to the pane, not the cells; the
//! cells remain for a layer with a CSS filter and a pane past one texture,
//! and are what these tests cover. The direct glass protocol and
//! `glass_in_cells` select the cell cache for these fixtures.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;
#[path = "support/direct_glass.rs"]
mod direct_glass;

use std::time::Duration;

use iced::Padding;
use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::{Color, Event, Point, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    blur_count, force_glass_level, force_tiles, glass_in_cells, glass_records, glass_texels,
    glass_uncached, headless_tiny_skia, last_glass_plan,
};
use iced_texture_cache::{Frost, Renderer, TextureCache, cached};
use iced_texture_cache::{container, scrollable};

const WINDOW: Size = Size::new(1300.0, 80.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Squares of red and blue, 20 px a side, and a white stripe every 97 px.
#[derive(Debug, Clone, Copy)]
struct Pattern;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Pattern {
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
        for y in (0..bounds.height as usize).step_by(20) {
            for x in (0..bounds.width as usize).step_by(20) {
                if (x / 20 + y / 20) % 2 == 0 {
                    frame.fill_rectangle(
                        Point::new(x as f32, y as f32),
                        Size::new(20.0, 20.0),
                        Color::from_rgb(1.0, 0.0, 0.0),
                    );
                }
            }
        }
        for x in (0..bounds.width as usize).step_by(97) {
            frame.fill_rectangle(
                Point::new(x as f32, 0.0),
                Size::new(3.0, bounds.height),
                Color::WHITE,
            );
        }
        vec![frame.into_geometry()]
    }
}

/// A square of one colour: the member under the first cell.
#[derive(Debug, Clone, Copy)]
struct Spot(Color);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Spot {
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), self.0);
        vec![frame.into_geometry()]
    }
}

/// What a frame shows: the member's colour, and the pane's left edge and
/// width.
#[derive(Debug, Clone, Copy)]
struct State {
    spot: Color,
    /// The pane's left edge and width.
    pane: (f32, f32),
    /// Its top and height.
    rows: (f32, f32),
    /// A second pane, with the same blur, at this left edge and width.
    second: Option<(f32, f32)>,
    /// The blur radius.
    radius: f32,
}

const STILL: State = State {
    spot: Color::from_rgb(0.0, 1.0, 0.0),
    pane: (0.0, 1300.0),
    rows: (0.0, 80.0),
    second: None,
    radius: 6.0,
};

fn scene(source: &TextureCache, member: &TextureCache, state: State) -> El<'static> {
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    stack![
        container(
            scrollable(cached(
                source.clone(),
                stack![
                    canvas(Pattern).width(4000.0).height(80.0),
                    container(cached(
                        member.clone(),
                        canvas(Spot(state.spot)).width(40.0).height(40.0)
                    ))
                    .padding(Padding::default().left(100.0).top(20.0)),
                ]
            ))
            .direction(scrollable::Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            })
        )
        .width(WINDOW.width)
        .height(WINDOW.height),
        container(space())
            .width(WINDOW.width)
            .height(WINDOW.height)
            .style(|_| container::Style::default().background(Color::WHITE)),
        pane(source, state.pane, state.rows, state.radius),
        state.second.map_or_else(
            || El::from(space()),
            |second| pane(source, second, state.rows, state.radius)
        ),
    ]
    .into()
}

fn pane(
    source: &TextureCache,
    (left, width): (f32, f32),
    (top, height): (f32, f32),
    radius: f32,
) -> El<'static> {
    let frost = Frost {
        radius,
        corners: 0.0.into(),
        filter: iced_animate::filter::FilterList::none(),
    };
    container(direct_glass::pane(
        source,
        frost,
        1.0,
        Size::new(width, height),
    ))
    .padding(Padding::default().left(left).top(top))
    .into()
}

/// A window drawing `scene`, frame by frame.
struct Window {
    renderer: Renderer,
    source: TextureCache,
    member: TextureCache,
    cache: user_interface::Cache,
    now: Instant,
    shown: Option<State>,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            source: TextureCache::new(),
            member: TextureCache::new(),
            cache: user_interface::Cache::default(),
            now: Instant::now(),
            shown: None,
        }
    }

    fn frame(&mut self, state: State) -> Vec<u8> {
        if self.shown.is_some_and(|shown| shown.spot != state.spot) {
            self.member.invalidate();
        }
        self.shown = Some(state);
        let root = scene(&self.source, &self.member, state);
        self.frame_of(root)
    }

    /// A frame of any tree.
    fn frame_of(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = std::mem::take(&mut self.cache);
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
        self.cache = ui.into_cache();
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }

    /// Glass inputs recorded and blurs run by `frame(state)`.
    fn counted(&mut self, state: State) -> (Vec<u8>, (u64, u64)) {
        let (records, blurs) = (glass_records(), blur_count(&self.renderer));
        let shot = self.frame(state);
        (
            shot,
            (
                glass_records() - records,
                blur_count(&self.renderer) - blurs,
            ),
        )
    }
}

/// The last of three frames of `state` from a fresh window.
fn from_scratch(renderer: Renderer, state: State) -> Vec<u8> {
    let mut window = Window::new(renderer);
    let _ = window.frame(state);
    let _ = window.frame(state);
    window.frame(state)
}

fn worst(a: &[u8], b: &[u8]) -> (u8, usize) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let pixels = a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count();
    (worst, pixels)
}

fn setup() -> direct_glass::CompositionRuns {
    force_tiles(true);
    glass_in_cells(true);
    direct_glass::CompositionRuns::select(false)
}

/// A static pane over static content records and blurs nothing after it
/// settles.
fn assert_a_static_pane_reblurs_nothing(renderer: fn() -> Renderer) {
    let _runs = setup();
    let mut window = Window::new(renderer());
    let (_, first) = window.counted(STILL);
    let _ = window.frame(STILL);
    let mut later = Vec::new();
    for _ in 0..3 {
        later.push(window.counted(STILL).1);
    }
    force_tiles(false);
    assert_eq!(first.0, 3, "the three cells recorded on the first frame");
    assert_eq!(later, vec![(0, 0); 3], "(records, blurs) on later frames");
}

/// A change of the member under the first cell records and blurs only that
/// cell's input; the picture is the from-scratch one.
fn assert_a_member_change_reblurs_only_its_part(renderer: fn() -> Renderer) {
    let _runs = setup();
    let mut window = Window::new(renderer());
    for _ in 0..3 {
        let _ = window.frame(STILL);
    }
    let changed = State {
        spot: Color::from_rgb(1.0, 0.0, 1.0),
        ..STILL
    };
    let (shot, counts) = window.counted(changed);
    let settled = window.counted(changed).1;
    let fresh = from_scratch(renderer(), changed);
    force_tiles(false);
    assert_eq!(counts, (1, 1), "(records, blurs) for the change");
    assert_eq!(settled, (0, 0), "(records, blurs) the frame after");
    assert_eq!(
        worst(&shot, &fresh),
        (0, 0),
        "differs from a from-scratch build"
    );
}

/// The cells, of `side` texels (one per unit here), a pane over `x0..x1`
/// reads.
fn cells(x0: f32, x1: f32, side: f32) -> std::ops::Range<i64> {
    (x0 / side).floor() as i64..(x1 / side).ceil() as i64
}

/// A pane that moves records and blurs only the cells it newly covers, on
/// the level it keeps; moved back, nothing; the picture is the from-scratch
/// one.
fn assert_moving_the_pane_reblurs_only_new_parts(renderer: fn() -> Renderer) {
    let _runs = setup();
    let mut window = Window::new(renderer());
    let left = State {
        pane: (0.0, 600.0),
        ..STILL
    };
    let right = State {
        pane: (600.0, 600.0),
        ..STILL
    };
    for _ in 0..3 {
        let _ = window.frame(left);
    }
    let before = last_glass_plan().0;
    let (shot, counts) = window.counted(right);
    let after = last_glass_plan().0;
    let back = window.counted(left).1;
    let fresh = from_scratch(renderer(), right);
    force_tiles(false);
    assert_eq!(before, after, "the level kept across the move");
    let old = cells(0.0, 600.0, before);
    let new: Vec<i64> = cells(600.0, 1200.0, after)
        .filter(|cell| !old.contains(cell))
        .collect();
    assert!(
        new.len() < cells(600.0, 1200.0, after).count(),
        "the move shares a cell"
    );
    let n = new.len() as u64;
    assert_eq!(
        counts,
        (n, n),
        "(records, blurs) for the move: cells {new:?} at {after}"
    );
    assert_eq!(back, (0, 0), "(records, blurs) moving back: still kept");
    assert_eq!(
        worst(&shot, &fresh),
        (0, 0),
        "differs from a from-scratch build"
    );
}

/// A small pane records small inputs: at most four cells of the level its
/// footprint `F` (gutter `g` included) asks for, each its cell grown by an
/// eighth, a downscale block and the gutter —
/// `4 · (1.25 · max(64, 2F) + 2(g + d))²` texels — and
/// under half of one cell of a fixed 512 grid.
fn assert_a_small_pane_records_bounded_work(renderer: fn() -> Renderer) {
    let _runs = setup();
    let mut window = Window::new(renderer());
    let small = State {
        pane: (300.0, 16.0),
        rows: (30.0, 16.0),
        ..STILL
    };
    let texels = glass_texels();
    let _ = window.frame(small);
    let texels = glass_texels() - texels;
    let (side, footprint, gutter, cells) = last_glass_plan();
    let fresh = from_scratch(renderer(), small);
    let shot = window.frame(small);
    force_tiles(false);
    // `d`, the downscale, is 2 here; 8 bounds it.
    let bound = 4.0 * (1.25 * (2.0 * footprint).max(64.0) + 2.0 * (gutter + 8.0)).powi(2);
    eprintln!(
        "GLASS small pane: side {side}, footprint {footprint}, gutter {gutter}, {cells} cells, {texels} texels (bound {bound})"
    );
    assert!(cells <= 4, "{cells} cells");
    assert!(
        texels as f32 <= bound,
        "{texels} texels recorded, bound {bound}"
    );
    // One cell of the fixed 512 px grid this replaces, with its gutter,
    // within the 80 px tall layer.
    let fixed = (512.0 + 2.0 * gutter) * 80.0;
    assert!(
        (texels as f32) < fixed / 2.0,
        "{texels} texels, a fixed 512 cell {fixed}"
    );
    assert_eq!(
        worst(&shot, &fresh),
        (0, 0),
        "differs from a from-scratch build"
    );
}

/// Resized back and forth across a level boundary, a pane keeps the level
/// whose cells it has: no level flips, nothing recorded after the first
/// two sizes; and the pictures equal the uncached ones (every input
/// recorded every frame, on the same cells).
fn assert_resizing_across_a_level_does_not_thrash(renderer: fn() -> Renderer) {
    let _runs = setup();
    // Footprints (the pane and the chain's reach, 33 texels, each side):
    // 246 and 326, either side of the 256 level.
    let narrow = State {
        pane: (100.0, 180.0),
        rows: (10.0, 60.0),
        ..STILL
    };
    let wide = State {
        pane: (100.0, 260.0),
        ..narrow
    };
    let sizes = [narrow, wide, narrow, wide, narrow, wide, narrow];
    let run = |uncached: bool| {
        glass_uncached(uncached);
        let mut window = Window::new(renderer());
        let mut out = Vec::new();
        for state in sizes {
            let records = glass_records();
            let shot = window.frame(state);
            let (side, footprint, _, _) = last_glass_plan();
            out.push((shot, glass_records() - records, side, footprint));
        }
        glass_uncached(false);
        out
    };
    let cached = run(false);
    let uncached = run(true);
    force_tiles(false);
    let ideal = |footprint: f32| {
        let mut side = 64.0_f32;
        while side < 512.0 && side < footprint {
            side *= 2.0;
        }
        side
    };
    assert_ne!(
        ideal(cached[0].3),
        ideal(cached[1].3),
        "the two sizes ask for different levels"
    );
    let sides: Vec<f32> = cached[2..].iter().map(|frame| frame.2).collect();
    assert!(
        sides.iter().all(|side| *side == sides[0]),
        "levels flip: {sides:?}"
    );
    let later: u64 = cached[2..].iter().map(|frame| frame.1).sum();
    assert_eq!(later, 0, "records after the first two sizes");
    for (index, (with, without)) in cached.iter().zip(&uncached).enumerate() {
        assert_eq!(
            worst(&with.0, &without.0),
            (0, 0),
            "frame {index} differs from uncached"
        );
    }
    // History never changes the picture: the narrow pane after all that
    // resizing, on the level it kept, equals it in a fresh window, which
    // takes another level.
    let last = cached.last().expect("frames");
    let fresh = from_scratch(renderer(), narrow);
    assert_eq!(
        worst(&last.0, &fresh),
        (0, 0),
        "differs from a fresh window"
    );
}

/// Two panes with the same blur over the same layer share cells: two in
/// the same place record and blur what one does; two overlapping, the
/// union of their cells.
fn assert_panes_share_cells(renderer: fn() -> Renderer) {
    let _runs = setup();
    let one = State {
        pane: (0.0, 600.0),
        ..STILL
    };
    let first = |state: State| {
        let mut window = Window::new(renderer());
        window.counted(state).1
    };
    let alone = first(one);
    let together = first(State {
        second: Some((0.0, 600.0)),
        ..one
    });
    let side = last_glass_plan().0;
    let overlapping = first(State {
        second: Some((300.0, 600.0)),
        ..one
    });
    force_tiles(false);
    assert_eq!(together, alone, "(records, blurs): two panes in one place");
    let union = cells(0.0, 900.0, side).count() as u64;
    assert_eq!(
        overlapping.0, union,
        "records for two overlapping panes at {side}"
    );
    assert!(overlapping.0 < 2 * alone.0, "they share");
}

/// The same pane cut at every level — 64 to 512 texels a side, so from
/// twelve cells and their parts down to one — is the same picture, byte
/// for byte, and that of a fresh window choosing for itself.
fn assert_every_level_gives_the_same_picture(renderer: fn() -> Renderer) {
    let _runs = setup();
    // σ 6 reduces by 2, σ 12 by 4 (`FrostPlan::block`): cells start on
    // multiples of that block, so their reductions fall on the layer's.
    for radius in [6.0, 12.0] {
        let state = State {
            pane: (100.0, 300.0),
            rows: (10.0, 60.0),
            radius,
            ..STILL
        };
        let chosen = from_scratch(renderer(), state);
        let mut cells = Vec::new();
        for side in [64.0, 128.0, 256.0, 512.0] {
            force_glass_level(Some(side));
            let shot = from_scratch(renderer(), state);
            let plan = last_glass_plan();
            force_glass_level(None);
            assert_eq!(plan.0, side, "the level forced");
            cells.push(plan.3);
            assert_eq!(
                worst(&shot, &chosen),
                (0, 0),
                "σ {radius}: {side}-texel cells differ"
            );
        }
        eprintln!("GLASS σ {radius}: cells per level: {cells:?}");
    }
    force_tiles(false);
}

/// Under strong minification (the layer at a sixteenth: a device pixel
/// spans sixteen texels, twice the smallest level's slack), cut at the
/// smallest level — parts along cell edges come down to single pixels —
/// the picture is the one the largest level gives, byte for byte: a pane
/// reads at pixel centres, so a one-pixel part needs only the input around
/// one point, which its cell holds.
fn assert_a_minified_layer_reads_alike_at_every_level(renderer: fn() -> Renderer) {
    let _runs = setup();
    let shots: Vec<Vec<u8>> = [64.0, 512.0]
        .into_iter()
        .map(|side| {
            force_glass_level(Some(side));
            let shot = minified_shot(renderer());
            let plan = last_glass_plan();
            force_glass_level(None);
            assert_eq!(plan.0, side, "the level forced");
            assert!(
                shot.chunks(4).any(|p| p[..3] != [255, 255, 255]),
                "the pane shows the layer"
            );
            shot
        })
        .collect();
    force_tiles(false);
    assert_eq!(worst(&shots[0], &shots[1]), (0, 0), "64 and 512 differ");
}

/// A 3 200 × 320 layer of the pattern at a sixteenth, a pane over it.
fn minified_shot(renderer: Renderer) -> Vec<u8> {
    let source = TextureCache::new();
    let root = || -> El<'static> {
        stack![
            container(
                cached(source.clone(), canvas(Pattern).width(3200.0).height(320.0))
                    .scale(1.0 / 16.0)
                    .transform_origin(iced_texture_cache::transform::TransformOrigin::TOP_LEFT)
            )
            .width(WINDOW.width)
            .height(WINDOW.height),
            container(space())
                .width(WINDOW.width)
                .height(WINDOW.height)
                .style(|_| container::Style::default().background(Color::WHITE)),
            pane(&source, (0.0, 200.0), (0.0, 20.0), 6.0),
        ]
        .into()
    };
    let mut window = Window::new(renderer);
    let _ = window.frame_of(root());
    let _ = window.frame_of(root());
    window.frame_of(root())
}

#[test]
fn a_static_pane_reblurs_nothing() {
    assert_a_static_pane_reblurs_nothing(headless_tiny_skia);
}

#[test]
fn a_member_change_reblurs_only_its_part() {
    assert_a_member_change_reblurs_only_its_part(headless_tiny_skia);
}

#[test]
fn moving_the_pane_reblurs_only_new_parts() {
    assert_moving_the_pane_reblurs_only_new_parts(headless_tiny_skia);
}

#[test]
fn every_level_gives_the_same_picture() {
    assert_every_level_gives_the_same_picture(headless_tiny_skia);
}

#[test]
fn a_minified_layer_reads_alike_at_every_level() {
    assert_a_minified_layer_reads_alike_at_every_level(headless_tiny_skia);
}

#[test]
fn a_small_pane_records_bounded_work() {
    assert_a_small_pane_records_bounded_work(headless_tiny_skia);
}

#[test]
fn resizing_across_a_level_does_not_thrash() {
    assert_resizing_across_a_level_does_not_thrash(headless_tiny_skia);
}

#[test]
fn panes_share_cells() {
    assert_panes_share_cells(headless_tiny_skia);
}

mod gpu {
    use super::*;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_level_gives_the_same_picture() {
        assert_every_level_gives_the_same_picture(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_minified_layer_reads_alike_at_every_level() {
        assert_a_minified_layer_reads_alike_at_every_level(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_small_pane_records_bounded_work() {
        assert_a_small_pane_records_bounded_work(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn resizing_across_a_level_does_not_thrash() {
        assert_resizing_across_a_level_does_not_thrash(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn panes_share_cells() {
        assert_panes_share_cells(headless_wgpu);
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
    fn a_static_pane_reblurs_nothing() {
        assert_a_static_pane_reblurs_nothing(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_member_change_reblurs_only_its_part() {
        assert_a_member_change_reblurs_only_its_part(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn moving_the_pane_reblurs_only_new_parts() {
        assert_moving_the_pane_reblurs_only_new_parts(headless_wgpu);
    }
}
