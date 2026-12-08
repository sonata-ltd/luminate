//! Glass over tiled layers through the unified composition-run pipeline:
//! a pane is filtered only when its source or placement changes, stays
//! cached at rest, and matches a from-scratch render byte-for-byte across
//! member updates, pane movement, resizing, multiple panes, and minification.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use std::time::Duration;

use iced::Padding;
use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::widget::{container, scrollable};
use iced::{Color, Event, Point, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{
    canonical_gpu_backdrop_filter_runs, canonical_software_backdrop_filter_runs, force_tiles,
    headless_tiny_skia,
};
use iced_texture_cache::{Layer, Renderer, TextureCache, frosted, stack};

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

/// A square of one colour: the member inside the tiled source.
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

/// What a frame shows: the member's colour, and the pane geometry.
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

fn canonical_filter_runs() -> u64 {
    canonical_software_backdrop_filter_runs() + canonical_gpu_backdrop_filter_runs()
}

fn scene(source: &TextureCache, member: &TextureCache, state: State) -> El<'static> {
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    stack![
        container(
            scrollable(Layer::with_cache(
                source.clone(),
                stack![
                    canvas(Pattern).width(4000.0).height(80.0),
                    container(Layer::with_cache(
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
    container(
        frosted(source.clone())
            .radius(radius)
            .width(width)
            .height(height),
    )
    .padding(Padding::default().left(left).top(top))
    .into()
}

struct ForceTilesGuard;

impl ForceTilesGuard {
    fn enable() -> Self {
        force_tiles(true);
        Self
    }
}

impl Drop for ForceTilesGuard {
    fn drop(&mut self) {
        force_tiles(false);
    }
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
        if self.shown.is_some_and(|was| was.spot != state.spot) {
            self.member.invalidate();
        }
        self.shown = Some(state);
        let root = scene(&self.source, &self.member, state);
        self.frame_of(root)
    }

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
        self.renderer.screenshot(
            Size::new(WINDOW.width as u32, WINDOW.height as u32),
            1.0,
            Color::WHITE,
        )
    }

    fn counted(&mut self, state: State) -> (Vec<u8>, u64) {
        let before = canonical_filter_runs();
        let shot = self.frame(state);
        (shot, canonical_filter_runs() - before)
    }
}

/// Settled from-scratch render of `state` (three frames so the tiled source
/// and published snapshot both settle).
fn from_scratch(renderer: Renderer, state: State) -> Vec<u8> {
    let mut window = Window::new(renderer);
    let _ = window.frame(state);
    let _ = window.frame(state);
    window.frame(state)
}

fn worst(a: &[u8], b: &[u8]) -> (u8, usize) {
    a.iter().zip(b).fold((0, 0), |(max, count), (x, y)| {
        let d = x.abs_diff(*y);
        (max.max(d), count + usize::from(d > 0))
    })
}

fn assert_a_static_pane_reblurs_nothing(renderer: fn() -> Renderer) {
    let _tiles = ForceTilesGuard::enable();
    let mut window = Window::new(renderer());
    let _ = window.frame(STILL);
    let settled = window.frame(STILL);
    let _ = window.frame(STILL);
    for frame in 0..4 {
        let (shot, runs) = window.counted(STILL);
        assert_eq!(runs, 0, "frame {frame} at rest re-ran canonical filter");
        assert_eq!(worst(&shot, &settled).1, 0, "frame {frame} drifted at rest");
    }
    let fresh = from_scratch(renderer(), STILL);
    assert_eq!(worst(&settled, &fresh), (0, 0), "settled matches fresh");
}

fn assert_a_member_change_updates_and_settles(renderer: fn() -> Renderer) {
    let _tiles = ForceTilesGuard::enable();
    let mut window = Window::new(renderer());
    let _ = window.frame(STILL);
    let _ = window.frame(STILL);

    let changed = State {
        spot: Color::from_rgb(1.0, 1.0, 0.0),
        ..STILL
    };
    let _ = window.frame(changed);
    let (shot, runs_update) = window.counted(changed);
    assert!(
        runs_update >= 1,
        "member change must re-evaluate canonical glass"
    );
    let fresh = from_scratch(renderer(), changed);
    assert_eq!(
        worst(&shot, &fresh),
        (0, 0),
        "updated pane must match from-scratch render"
    );

    let (again, runs_rest) = window.counted(changed);
    assert_eq!(
        runs_rest, 0,
        "settled frame after member change must hit cache"
    );
    assert_eq!(again, shot);
}

fn assert_moving_the_pane_matches_from_scratch(renderer: fn() -> Renderer) {
    let _tiles = ForceTilesGuard::enable();
    let mut window = Window::new(renderer());
    let start = State {
        pane: (0.0, 300.0),
        ..STILL
    };
    let _ = window.frame(start);
    let _ = window.frame(start);

    for left in [80.0_f32, 240.0, 620.0, 960.0] {
        let moved = State {
            pane: (left, 300.0),
            ..STILL
        };
        let shot = window.frame(moved);
        let fresh = from_scratch(renderer(), moved);
        assert_eq!(
            worst(&shot, &fresh),
            (0, 0),
            "moved pane at left={left} differs from fresh render"
        );
        let (settled, runs) = window.counted(moved);
        assert_eq!(runs, 0, "settled moved pane at left={left} re-filtered");
        assert_eq!(settled, shot);
    }
}

fn assert_resizing_the_pane_matches_from_scratch(renderer: fn() -> Renderer) {
    let _tiles = ForceTilesGuard::enable();
    let mut window = Window::new(renderer());
    let widths = [120.0_f32, 320.0, 640.0, 1000.0, 200.0];
    let initial = State {
        pane: (40.0, widths[0]),
        ..STILL
    };
    let _ = window.frame(initial);
    let _ = window.frame(initial);

    for width in widths {
        let resized = State {
            pane: (40.0, width),
            ..STILL
        };
        let shot = window.frame(resized);
        let fresh = from_scratch(renderer(), resized);
        assert_eq!(
            worst(&shot, &fresh),
            (0, 0),
            "resized pane width={width} differs from fresh render"
        );
        let (settled, runs) = window.counted(resized);
        assert_eq!(runs, 0, "settled resized pane width={width} re-filtered");
        assert_eq!(settled, shot);
    }
}

fn assert_two_panes_settle_cleanly(renderer: fn() -> Renderer) {
    let _tiles = ForceTilesGuard::enable();
    let state = State {
        pane: (40.0, 260.0),
        second: Some((500.0, 260.0)),
        ..STILL
    };
    let mut window = Window::new(renderer());
    let _ = window.frame(state);
    let shot = window.frame(state);
    let fresh = from_scratch(renderer(), state);
    assert_eq!(worst(&shot, &fresh), (0, 0), "two panes match fresh render");

    for frame in 0..3 {
        let (settled, runs) = window.counted(state);
        assert_eq!(runs, 0, "two panes re-filtered on settled frame {frame}");
        assert_eq!(settled, shot);
    }
}

fn assert_a_tiled_source_matches_one_texture(renderer: fn() -> Renderer) {
    let one_texture = tiled_vs_whole_shot(renderer(), false);
    let tiled = tiled_vs_whole_shot(renderer(), true);
    assert!(
        tiled
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[..3] != [255, 255, 255]),
        "tiled pane must render source content"
    );
    assert_eq!(
        worst(&tiled, &one_texture),
        (0, 0),
        "tiled source must match one-texture source"
    );
}

fn tiled_vs_whole_shot(renderer: Renderer, tiled: bool) -> Vec<u8> {
    force_tiles(tiled);
    let mut window = Window::new(renderer);
    let source = TextureCache::new();
    let build = || -> El<'static> {
        stack![
            container(Layer::with_cache(
                source.clone(),
                canvas(Pattern).width(1200.0).height(80.0),
            ))
            .width(WINDOW.width)
            .height(WINDOW.height),
            container(space())
                .width(WINDOW.width)
                .height(WINDOW.height)
                .style(|_| container::Style::default().background(Color::WHITE)),
            pane(&source, (0.0, 1200.0), (0.0, 80.0), 6.0),
        ]
        .into()
    };
    for _ in 0..3 {
        let _ = window.frame_of(build());
    }
    let shot = window.frame_of(build());
    force_tiles(false);
    shot
}

#[test]
fn a_static_pane_reblurs_nothing() {
    assert_a_static_pane_reblurs_nothing(headless_tiny_skia);
}

#[test]
fn a_member_change_updates_and_settles() {
    assert_a_member_change_updates_and_settles(headless_tiny_skia);
}

#[test]
fn moving_the_pane_matches_from_scratch() {
    assert_moving_the_pane_matches_from_scratch(headless_tiny_skia);
}

#[test]
fn resizing_the_pane_matches_from_scratch() {
    assert_resizing_the_pane_matches_from_scratch(headless_tiny_skia);
}

#[test]
fn two_panes_settle_cleanly() {
    assert_two_panes_settle_cleanly(headless_tiny_skia);
}

#[test]
fn a_tiled_source_matches_one_texture() {
    assert_a_tiled_source_matches_one_texture(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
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
    fn a_static_pane_reblurs_nothing() {
        assert_a_static_pane_reblurs_nothing(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_member_change_updates_and_settles() {
        assert_a_member_change_updates_and_settles(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn moving_the_pane_matches_from_scratch() {
        assert_moving_the_pane_matches_from_scratch(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn resizing_the_pane_matches_from_scratch() {
        assert_resizing_the_pane_matches_from_scratch(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn two_panes_settle_cleanly() {
        assert_two_panes_settle_cleanly(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_tiled_source_matches_one_texture() {
        assert_a_tiled_source_matches_one_texture(headless_wgpu);
    }

    /// Two canvases side by side in one layer (two meshes, each scissored to
    /// its own clip in iced's multisampled triangle pass) both draw, frame
    /// after frame. On wgpu's GL backend the MSAA resolve honoured the last
    /// mesh's scissor, so the first canvas was missing (white) or showed an
    /// earlier frame's texels; the GPU device now draws meshes single-sampled
    /// there (`compositor::request_gpu`). Exact: solid fills, no edges sampled.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_mesh_of_a_layer_draws() {
        let mut window = Window::new(headless_wgpu());
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        for left in [
            Color::from_rgb(1.0, 0.0, 0.0),
            Color::from_rgb(0.0, 1.0, 0.0),
            Color::from_rgb(1.0, 0.0, 0.0),
        ] {
            let root: El<'_> = iced::widget::row![
                canvas(Spot(left)).width(40.0).height(40.0),
                canvas(Spot(blue)).width(40.0).height(40.0),
            ]
            .into();
            let shot = window.frame_of(root);
            let px = |x: usize, y: usize| {
                let i = (y * WINDOW.width as usize + x) * 4;
                [shot[i], shot[i + 1], shot[i + 2], shot[i + 3]]
            };
            assert_eq!(px(20, 20), left.into_rgba8(), "the first canvas");
            assert_eq!(px(60, 20), blue.into_rgba8(), "the second canvas");
        }
    }
}
