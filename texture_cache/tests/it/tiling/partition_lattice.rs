//! The lattice a recording is drawn in is its LOGICAL
//! render target's, whatever the storage partitions it in. A group surface
//! drawn in one texture and the same surface drawn in tiles of several
//! sides (`testing::force_surface_tiles`) are partitions of one logical
//! surface: every tile is recorded in that surface's texel grid
//! (`TextureRenderer::record_in_grid`, the revision's P1), so the window
//! shows the same bytes whichever partition drew them.
//!
//! T1-a `reader_in_surface_tiles_is_partition_invariant`: the group's
//! members lie at fractional offsets, the group itself at a fractional
//! position, and one member moves every frame (tiles recorded again and
//! kept). The members-only scene tests P1 alone; the scene with a plain
//! `Backdrop::of` reader inside the group also needs the reader's
//! placement to come from the frame and not from the tile (P2).
//!
//! T1-b `nested_recordings_compose_phase` (a group in the group, both
//! moving), T1-c `reader_drawn_into_a_recording` (a reader in a recording
//! an owner placed reads in its grid, as one forced to) and T1-e
//! `reused_recording_follows_its_placement` (a kept surface moved by
//! fractions and whole pixels against a fresh window).
//!
//! On every backend one texture is compared with its tiles byte for byte
//! (a group surface is read texel by texel, never through the
//! hardware's filtering), also with the group rotated and scaled, and
//! across frames that move it between one texture and tiles.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer;
use iced::time::Instant;
use iced::widget::container;
use iced::widget::space;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::{force_surface_tiles, headless_tiny_skia};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{
    FilterQuality, FrameTarget, Layer, Renderer, TextureCache, TextureRenderer as _, layer,
};
use luminate_testkit::Sweep;

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// The window, logical.
const WINDOW: (f32, f32) = (480.0, 380.0);
/// The named source's place and size.
const SOURCE_AT: (f32, f32) = (20.0, 15.0);
const SOURCE: (f32, f32) = (420.0, 330.0);
/// The group's place (fractional) and its page's size.
const GROUP_AT: (f32, f32) = (31.4, 22.7);
const GROUP: (f32, f32) = (400.0, 300.0);
const FRAMES: usize = 5;
/// A source's opacity: painted, it changes no stored 8-bit value.
const FAINT: f32 = 0.0005;

fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb8(r, g, b)
}

fn at(x: f32, y: f32, content: impl Into<El<'static>>) -> El<'static> {
    container(content)
        .padding(iced::Padding {
            top: y,
            left: x,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

fn block(width: f32, height: f32, colour: Color) -> El<'static> {
    shape().width(width).height(height).fill(colour).into()
}

fn moved(cache: &TextureCache, x: f32, y: f32, content: El<'static>) -> El<'static> {
    Layer::with_cache(cache.clone(), content)
        .transform(TransformList::new().translate(x, y))
        .transform_origin(TransformOrigin::TOP_LEFT)
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

struct Caches {
    source: TextureCache,
    source_members: [TextureCache; 3],
    group: TextureCache,
    members: [TextureCache; 4],
    inner: TextureCache,
    inner_members: [TextureCache; 4],
}

impl Caches {
    fn new() -> Self {
        Self {
            source: TextureCache::new(),
            source_members: std::array::from_fn(|_| TextureCache::new()),
            group: TextureCache::new(),
            members: std::array::from_fn(|_| TextureCache::new()),
            inner: TextureCache::new(),
            inner_members: std::array::from_fn(|_| TextureCache::new()),
        }
    }
}

/// A plain `Backdrop::of(source)` reader with `edge`.
fn reader(caches: &Caches, edge: BackdropEdge) -> El<'static> {
    layer(space().width(150.0).height(110.0))
        .backdrop_filter(FilterList::new([
            Filter::Blur(Length::px(3.0)),
            Filter::Invert(1.0),
        ]))
        .backdrop(Backdrop::of(caches.source.clone()).edge(edge))
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// A group inside the group (T1-b): its own surface, at a fractional place
/// that moves with `frame`, with a member and a `Surrounding` reader.
fn inner_group(caches: &Caches, frame: usize) -> El<'static> {
    let m = &caches.inner_members;
    let mut members: Vec<El<'static>> = vec![
        block(180.0, 140.0, rgb(230, 90, 40)),
        moved(&m[0], 20.35, 15.85, block(60.0, 30.0, rgb(30, 30, 30))),
        moved(&m[1], 12.6, 20.2, reader(caches, BackdropEdge::Surrounding)),
    ];
    if OVERFLOW.with(std::cell::Cell::get) {
        // Past the inner group's box too, which moves with the outer one's
        // layout (each group joins its members again).
        members.push(moved(&m[3], 151.3, 112.6, block(50.0, 45.0, rgb(0, 90, 0))));
    }
    let x = 150.3 + 7.45 * frame as f32;
    moved(
        &m[2],
        x,
        100.7,
        Layer::with_cache(
            caches.inner.clone(),
            iced::widget::Stack::with_children(members),
        )
        .opacity(0.7)
        .filter_quality(FilterQuality::Bilinear)
        .into(),
    )
}

/// The named source a reader in the group reads: a page with squares.
fn source(caches: &Caches) -> El<'static> {
    let m = &caches.source_members;
    let members: Vec<El<'static>> = vec![
        block(SOURCE.0, SOURCE.1, rgb(240, 230, 200)),
        moved(&m[0], 47.3, 61.9, block(70.0, 50.0, rgb(200, 0, 0))),
        moved(&m[1], 150.6, 88.2, block(45.0, 80.0, rgb(0, 140, 40))),
        moved(&m[2], 101.1, 170.4, block(120.0, 20.0, rgb(20, 20, 160))),
    ];
    Layer::with_cache(
        caches.source.clone(),
        iced::widget::Stack::with_children(members),
    )
    .opacity(FAINT)
    .filter_quality(FilterQuality::Bilinear)
    .into()
}

thread_local! {
    /// Whether the group has its member overflowing its page (`group`):
    /// always, but in `assert_reused_recording_follows`, which runs both.
    static OVERFLOW: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Whether the group is drawn rotated and scaled (`group`).
    static TURNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What the scene holds inside the group besides its members.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Inside {
    /// Members only (P1).
    Members,
    /// Members and a `Backdrop::of(source)` reader with this edge (P1 + P2).
    Reader(BackdropEdge),
    /// Members and a group with a reader in it (T1-b).
    Nested,
}

/// The group on `frame`: half opaque, so a group surface, with members at
/// fractional offsets, one moving across its tiles.
fn group(caches: &Caches, frame: usize, inside: Inside) -> El<'static> {
    let m = &caches.members;
    let x = 13.3 + 61.7 * frame as f32;
    let mut members: Vec<El<'static>> = vec![
        block(GROUP.0, GROUP.1, rgb(60, 120, 200)),
        moved(&m[0], x, 40.6, block(40.0, 40.0, rgb(250, 200, 0))),
        moved(&m[1], 210.45, 130.15, block(90.0, 33.0, rgb(10, 160, 160))),
    ];
    if OVERFLOW.with(std::cell::Cell::get) {
        // Overflowing the group's page to the right and the bottom.
        members.push(moved(
            &m[2],
            371.8,
            271.3,
            block(50.0, 45.0, rgb(160, 0, 160)),
        ));
    }
    match inside {
        Inside::Members => {}
        Inside::Reader(edge) => members.push(moved(&m[3], 120.3, 90.6, reader(caches, edge))),
        Inside::Nested => members.push(inner_group(caches, frame)),
    }
    let group = Layer::with_cache(
        caches.group.clone(),
        iced::widget::Stack::with_children(members),
    )
    .opacity(0.5)
    .filter_quality(FilterQuality::Bilinear);
    if TURNED.with(std::cell::Cell::get) {
        // Resampled under a rotation and a scale: one texture and its
        // tiles through the same sampler.
        return group
            .transform(
                TransformList::new()
                    .rotate(iced::Degrees(7.5))
                    .scale(1.04, 1.07),
            )
            .transform_origin(TransformOrigin::TOP_LEFT)
            .into();
    }
    group.into()
}

fn scene(caches: &Caches, frame: usize, inside: Inside) -> El<'static> {
    scene_at(caches, frame, inside, (0.0, 0.0))
}

/// [`scene`] with the group moved by `by` from [`GROUP_AT`].
fn scene_at(caches: &Caches, frame: usize, inside: Inside, by: (f32, f32)) -> El<'static> {
    iced::widget::Stack::with_children([
        at(SOURCE_AT.0, SOURCE_AT.1, source(caches)),
        at(
            GROUP_AT.0 + by.0,
            GROUP_AT.1 + by.1,
            group(caches, frame, inside),
        ),
    ])
    .into()
}

struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    scale: f32,
}

impl Window {
    fn new(renderer: Renderer, scale: f32) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            scale,
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let size = Size::new(WINDOW.0, WINDOW.1);
        let physical = Size::new(
            (WINDOW.0 * self.scale).round() as u32,
            (WINDOW.1 * self.scale).round() as u32,
        );
        let target = FrameTarget::new(physical, self.scale).expect("valid");
        self.renderer.begin_frame(target).expect("not recording");
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, size, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        self.renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("drawn for its target")
    }
}

/// The frames of `inside` at `scale`, the group's surface in tiles of
/// `side` (`None`: one texture), and the surface tiles recorded.
fn run(
    renderer: fn() -> Renderer,
    side: Option<u32>,
    scale: f32,
    inside: Inside,
) -> (Vec<Vec<u8>>, u64) {
    force_surface_tiles(side);
    let caches = Caches::new();
    let mut window = Window::new(renderer(), scale);
    let before = iced_texture_cache::testing::surface_tile_records();
    let shots = (0..FRAMES)
        .map(|frame| window.frame(scene(&caches, frame, inside)))
        .collect();
    let tiles = iced_texture_cache::testing::surface_tile_records() - before;
    force_surface_tiles(None);
    (shots, tiles)
}

/// The frames of `inside` at `scale` (one texture) with the group moved
/// by `by[frame]` on each frame, frame `frame` of the scene.
fn run_moved(
    renderer: fn() -> Renderer,
    scale: f32,
    inside: Inside,
    by: &[(usize, (f32, f32))],
) -> Vec<Vec<u8>> {
    let caches = Caches::new();
    let mut window = Window::new(renderer(), scale);
    by.iter()
        .map(|&(frame, by)| window.frame(scene_at(&caches, frame, inside, by)))
        .collect()
}

fn differences(a: &[u8], b: &[u8]) -> (usize, u8, Option<usize>) {
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .fold((0, 0, None), |(count, worst, first), (index, (a, b))| {
            (count + 1, worst.max(a.abs_diff(*b)), first.or(Some(index)))
        })
}

/// Every partitioning of the group's surface against one texture, and the
/// partitionings against each other, byte for byte on every backend (a
/// group surface in one texture is read texel by texel, through the same
/// sampler as its tiles), on every frame, at scales 1, 1.25 and 2.
fn assert_partition_invariant(renderer: fn() -> Renderer, insides: &[Inside], scales: &[f32]) {
    let mut failures = Vec::new();
    for &inside in insides {
        for &scale in scales {
            let (whole, whole_tiles) = run(renderer, None, scale, inside);
            let mut first_tiled: Option<(u32, Vec<Vec<u8>>)> = None;
            if whole_tiles != 0 {
                failures.push(format!(
                    "{inside:?}, scale {scale}: one texture recorded {whole_tiles} surface tiles"
                ));
            }
            // A reader reads nothing on its first frame.
            if matches!(inside, Inside::Reader(_)) && whole[1] == whole[2] && whole[0] == whole[1] {
                failures.push(format!("{inside:?}, scale {scale}: nothing moves"));
            }
            for side in [128, 200, 512] {
                let (tiled, tiles) = run(renderer, Some(side), scale, inside);
                if tiles == 0 {
                    failures.push(format!(
                        "{inside:?}, scale {scale}, tiles of {side}: no surface tile recorded"
                    ));
                }
                let width = (WINDOW.0 * scale).round() as usize;
                for frame in 0..FRAMES {
                    let mut compared = vec![("one texture".to_owned(), &whole[frame])];
                    if let Some((other, shots)) = &first_tiled {
                        compared.push((format!("tiles of {other}"), &shots[frame]));
                    }
                    for (what, reference) in compared {
                        let (count, worst, first) = differences(reference, &tiled[frame]);
                        if count == 0 {
                            continue;
                        }
                        let pixel = first.map(|index| (index / 4 % width, index / 4 / width));
                        let line = format!(
                            "{inside:?}, scale {scale}, tiles of {side} vs {what}, frame {frame}: \
                             {count} values differ (up to {worst}, first at {pixel:?})"
                        );
                        println!("{line}");
                        failures.push(line);
                    }
                }
                if first_tiled.is_none() {
                    first_tiled = Some((side, tiled));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// [`assert_partition_invariant`] with the group rotated and scaled
/// ([`TURNED`]).
fn assert_turned_partition_invariant(renderer: fn() -> Renderer, insides: &[Inside]) {
    TURNED.with(|cell| cell.set(true));
    let result =
        std::panic::catch_unwind(|| assert_partition_invariant(renderer, insides, &SCALES));
    TURNED.with(|cell| cell.set(false));
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}

/// One window whose group surface goes from one texture to tiles and
/// back frame by frame (`None`, 128, `None`, 200, 512) shows on every
/// frame what a window keeping one texture shows, byte for byte.
fn assert_whole_tiled_transitions(renderer: fn() -> Renderer) {
    let sides: [Option<u32>; FRAMES] = [None, Some(128), None, Some(200), Some(512)];
    let mut failures = Vec::new();
    for scale in [1.0_f32, 1.25, 2.0] {
        let (whole, _) = run(renderer, None, scale, Inside::Members);
        let caches = Caches::new();
        let mut window = Window::new(renderer(), scale);
        for (frame, side) in sides.iter().enumerate() {
            force_surface_tiles(*side);
            let shot = window.frame(scene(&caches, frame, Inside::Members));
            force_surface_tiles(None);
            let (count, worst, first) = differences(&whole[frame], &shot);
            if count > 0 {
                failures.push(format!(
                    "scale {scale}, frame {frame} ({side:?}): {count} values differ from one \
                     texture (up to {worst}, first at {:?})",
                    first.map(pixel_of(scale))
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every scale the sweeps run at: whole, fractional (half a device pixel
/// off at 1.25) and double.
const SCALES: [f32; 3] = [1.0, 1.25, 2.0];

const READERS: [Inside; 2] = [
    Inside::Reader(BackdropEdge::Surrounding),
    Inside::Reader(BackdropEdge::Mirror),
];

#[test]
fn members_in_surface_tiles_are_partition_invariant() {
    assert_partition_invariant(headless_tiny_skia, &[Inside::Members], &SCALES);
}

#[test]
fn reader_in_surface_tiles_is_partition_invariant() {
    assert_partition_invariant(headless_tiny_skia, &READERS, &[1.25]);
}

/// T1-b: a group in a group, both moving by fractions, each with its own
/// surface, a reader in the inner one: every partitioning of the surfaces
/// against one texture. (The tile hook sets both levels' tiles at once.)
#[test]
fn nested_recordings_compose_phase() {
    assert_partition_invariant(headless_tiny_skia, &[Inside::Nested], &[1.25]);
}

#[test]
fn a_turned_group_is_partition_invariant() {
    assert_turned_partition_invariant(headless_tiny_skia, &[Inside::Members]);
}

#[test]
fn whole_and_tiled_surfaces_alternate_alike() {
    assert_whole_tiled_transitions(headless_tiny_skia);
}

/// The pixel of a shot's value `index` at `scale`.
fn pixel_of(scale: f32) -> impl Fn(usize) -> (usize, usize) {
    let width = (WINDOW.0 * scale).round() as usize;
    move |index| (index / 4 % width, index / 4 / width)
}

/// T1-c: a plain `Surrounding` reader drawn into a recording (an
/// opacity-0.5 group in one texture, and the nested group), as it reads by
/// default, against the same pane forced to read in its grid
/// (`force_grid_reads`): a recording its owner placed routes it to the grid
/// too, so byte for byte at every scale. (Glass there once placed the
/// pane in the recording's texels and the source by the store's placement,
/// up to 120 apart.)
fn assert_reader_in_a_recording(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    let still: Vec<(usize, (f32, f32))> = (0..FRAMES).map(|frame| (frame, (0.0, 0.0))).collect();
    for inside in [Inside::Reader(BackdropEdge::Surrounding), Inside::Nested] {
        for scale in [1.0_f32, 1.25, 2.0] {
            let glass = run_moved(renderer, scale, inside, &still);
            let grid = run_moved(renderer, scale, inside, &still);
            for frame in 1..FRAMES {
                let (count, worst, first) = differences(&glass[frame], &grid[frame]);
                if count == 0 {
                    continue;
                }
                let line = format!(
                    "{inside:?}, scale {scale}, frame {frame}: glass vs grid in a recording: \
                     {count} values differ (up to {worst}, first at {:?})",
                    first.map(pixel_of(scale))
                );
                println!("{line}");
                failures.push(line);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn reader_drawn_into_a_recording() {
    assert_reader_in_a_recording(headless_tiny_skia);
}

/// How long T1-e holds each place, so that what moved has settled (a
/// moving composite is drawn unsnapped; a reader reads nothing on its
/// first frame, before its source's first snapshot) before it is compared.
const HOLD: usize = 4;

/// T1-e: a group's surface holding a snapshot reader, kept from frame to
/// frame while the group moves by fractions and by whole pixels: each
/// frame equals a fresh window's drawn there, each held [`HOLD`] frames.
fn assert_reused_recording_follows(renderer: fn() -> Renderer, sweep: Sweep) {
    let mut failures = Vec::new();
    let steps = [
        (0.0, 0.0),
        (0.4, 0.3),
        (1.4, 0.3),
        (2.65, -1.15),
        (5.65, 1.85),
    ];
    // With the overflowing member too: the stock `Stack` draws it
    // inside a layer over the group's box, a clip its attachment holds in
    // the layout space, which a group moved by its layout alone must carry
    // to where it is now (a fresh window clips it there).
    let cases: Vec<_> = [false, true]
        .into_iter()
        .flat_map(|overflow| {
            [
                Inside::Members,
                Inside::Reader(BackdropEdge::Surrounding),
                Inside::Reader(BackdropEdge::Mirror),
                Inside::Nested,
            ]
            .map(move |inside| (overflow, inside))
        })
        .collect();
    // The pull-request tier: the overflowing member with a reader and a
    // nested group, at 1.25.
    let cases = sweep.pick(
        &cases,
        &[
            (true, Inside::Reader(BackdropEdge::Surrounding)),
            (true, Inside::Nested),
        ],
    );
    for (overflow, inside) in cases {
        OVERFLOW.with(|cell| cell.set(overflow));
        for scale in sweep.pick(&SCALES, &[1.25]) {
            let moving: Vec<_> = steps
                .iter()
                .flat_map(|&by| std::iter::repeat_n((0, by), HOLD))
                .collect();
            let kept = run_moved(renderer, scale, inside, &moving);
            for (step, &by) in steps.iter().enumerate().skip(1) {
                let frame = step * HOLD + HOLD - 1;
                let fresh = run_moved(renderer, scale, inside, &[(0, by); HOLD]);
                let (count, worst, first) = differences(&kept[frame], &fresh[HOLD - 1]);
                if count > 0 {
                    let line = format!(
                        "{inside:?}, overflow {overflow}, scale {scale}, frame {frame} (moved by \
                         {by:?}): kept vs fresh: {count} values differ (up to {worst}, first at \
                         {:?})",
                        first.map(pixel_of(scale))
                    );
                    println!("{line}");
                    failures.push(line);
                } else if kept[frame - HOLD] == kept[frame] {
                    failures.push(format!(
                        "{inside:?}, scale {scale}: moved by {by:?}, nothing moved"
                    ));
                }
            }
        }
    }
    OVERFLOW.with(|cell| cell.set(true));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn reused_recording_follows_its_placement() {
    assert_reused_recording_follows(headless_tiny_skia, Sweep::Pr);
}

/// The full grids of the sweeps above, on both backends: the nightly tier.
mod nightly {
    use super::*;

    #[test]
    #[ignore = "nightly: the full grid"]
    fn reader_in_surface_tiles_is_partition_invariant() {
        assert_partition_invariant(headless_tiny_skia, &READERS, &SCALES);
    }

    #[test]
    #[ignore = "nightly: the full grid"]
    fn reused_recording_follows_its_placement() {
        assert_reused_recording_follows(headless_tiny_skia, Sweep::Nightly);
    }

    #[test]
    #[ignore = "nightly: the full grid"]
    fn nested_recordings_compose_phase() {
        assert_partition_invariant(headless_tiny_skia, &[Inside::Nested], &SCALES);
    }

    #[cfg(feature = "wgpu")]
    mod gpu {
        use super::super::*;

        fn headless_wgpu() -> Renderer {
            luminate_testkit::gpu::wgpu(luminate_testkit::gpu::DEFAULT_MIB)
        }

        #[test]
        #[ignore = "nightly: the full grid; needs a GPU adapter"]
        fn reader_in_surface_tiles_is_partition_invariant() {
            assert_partition_invariant(headless_wgpu, &READERS, &SCALES);
        }

        #[test]
        #[ignore = "nightly: the full grid; needs a GPU adapter"]
        fn reused_recording_follows_its_placement() {
            assert_reused_recording_follows(headless_wgpu, Sweep::Nightly);
        }

        #[test]
        #[ignore = "nightly: the full grid; needs a GPU adapter"]
        fn nested_recordings_compose_phase() {
            assert_partition_invariant(headless_wgpu, &[Inside::Nested], &SCALES);
        }
    }
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu(160)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn members_in_surface_tiles_are_partition_invariant() {
        assert_partition_invariant(headless_wgpu, &[Inside::Members], &SCALES);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reader_in_surface_tiles_is_partition_invariant() {
        assert_partition_invariant(headless_wgpu, &READERS, &[1.25]);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn nested_recordings_compose_phase() {
        assert_partition_invariant(headless_wgpu, &[Inside::Nested], &[1.25]);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_turned_group_is_partition_invariant() {
        assert_turned_partition_invariant(headless_wgpu, &[Inside::Members]);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn whole_and_tiled_surfaces_alternate_alike() {
        assert_whole_tiled_transitions(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reader_drawn_into_a_recording() {
        assert_reader_in_a_recording(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reused_recording_follows_its_placement() {
        assert_reused_recording_follows(headless_wgpu, Sweep::Pr);
    }
}
